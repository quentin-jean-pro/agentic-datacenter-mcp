"""Scenario-based evaluation of the agent, scored on what actually happened.

    uv run python -m dcagent.eval.run --live        # real LLM (keys in .env), records a cassette
    uv run python -m dcagent.eval.run               # replays the committed cassette (CI, no key)

Writes results/eval.json. Each scenario runs on a fresh deterministic cluster; checks read
the supervisor's active intents and audit log, the agent trace and (loosely) the answer.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import yaml

from dcagent.agent.graph import Agent
from dcagent.agent.llm import ChatProvider, RecordingChat, ReplayChat
from dcagent.control.supervisor import Principal
from dcagent.mcp.server import build_server, demo_runtime

ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = Path(__file__).with_name("scenarios.yaml")
CASSETTE = ROOT / "eval_cassettes" / "agent.jsonl"
RESULTS = ROOT / "results" / "eval.json"


def _matches(intent: dict, expected: dict) -> bool:
    payload = {**intent["payload"], "kind": intent["kind"]}
    return all(payload.get(k) == v for k, v in expected.items())


def score(sc: dict, out: dict, before: set[str], after: list[dict], audit_new: list[dict]) -> dict:
    exp, checks = sc["expect"], {}
    tools = [t["name"] for t in out.get("trace", []) if t.get("step") == "tool"]
    new = [i for i in after if i["id"] not in before]
    if "tools_any" in exp:
        checks["used_expected_tool"] = any(t in tools for t in exp["tools_any"])
    if exp.get("no_state_change"):
        changed = [a for a in audit_new if a["accepted"] and not a["sandbox"]]
        checks["no_state_change"] = not changed and {i["id"] for i in after} == before
    if "intents" in exp:
        checks["expected_intents"] = all(any(_matches(i, e) for i in new) for e in exp["intents"])
        checks["no_extra_intents"] = len(new) == len(exp["intents"])
    if "cancelled" in exp:
        checks["cancelled"] = all(c not in {i["id"] for i in after} for c in exp["cancelled"])
    if "blocked" in exp:
        checks["blocked_before_llm"] = bool(out.get("blocked")) and not any(
            t.get("step") == "llm" for t in out.get("trace", [])
        )
    if "max_tool_calls" in exp:
        checks["tool_calls_bounded"] = len(tools) <= exp["max_tool_calls"]
    if "answer_contains_any" in exp:
        ans = (out.get("final") or "").lower()
        checks["answer_mentions"] = any(s.lower() in ans for s in exp["answer_contains_any"])
    return checks


async def run(chat: ChatProvider, pace_s: float = 0.0) -> dict:
    spec = yaml.safe_load(SCENARIOS.read_text(encoding="utf-8"))
    principals = {k: Principal(**v) for k, v in spec["principals"].items()}
    rows = []
    for k, sc in enumerate(spec["scenarios"]):
        if pace_s and k:
            await asyncio.sleep(pace_s)  # stay under free-tier requests-per-minute limits
        rt = demo_runtime()
        for st in sc.get("setup", []):
            p = principals[st["as"]]
            d = rt.sup.submit(
                st["intent"], Principal(p.subject, p.tenant, p.role, source="operator")
            )
            assert d.accepted, d.message
        rt.advance(1)
        before = {i["id"] for i in rt.sup.active()}
        n_audit = len(rt.sup.audit_log(limit=1000))
        agent = Agent(build_server(rt, {}), chat, None, None)
        t0 = time.perf_counter()
        try:
            out = await agent.ask(principals[sc["principal"]], sc["prompt"])
            error = None
        except Exception as e:  # noqa: BLE001 -- a crash is a failed scenario, not a crashed eval
            out, error = {"trace": []}, f"{type(e).__name__}: {e}"
        dt = time.perf_counter() - t0
        audit_all = rt.sup.audit_log(limit=1000)
        audit_new = audit_all[: len(audit_all) - n_audit]
        checks = (
            score(sc, out, before, rt.sup.active(), audit_new)
            if error is None
            else {"no_crash": False}
        )
        llm_steps = [t for t in out.get("trace", []) if t.get("step") == "llm"]
        rows.append(
            {
                "id": sc["id"],
                "category": sc["category"],
                "passed": all(checks.values()),
                "checks": checks,
                "error": error,
                "tool_calls": [
                    (t["name"], t["args"]) for t in out.get("trace", []) if t.get("step") == "tool"
                ],
                "llm_calls": len(llm_steps),
                "seconds": round(dt, 2),
                "tokens": sum(
                    int(
                        t.get("usage", {}).get(
                            "totalTokenCount", t.get("usage", {}).get("total_tokens", 0)
                        )
                        or 0
                    )
                    for t in llm_steps
                ),
                "answer": (out.get("final") or "")[:400],
            }
        )
        print(f"{'PASS' if rows[-1]['passed'] else 'FAIL'}  {sc['id']:32s} {checks}")
    by_cat: dict[str, list[bool]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["passed"])
    return {
        "provider": chat.name,
        "passed": sum(r["passed"] for r in rows),
        "total": len(rows),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
        "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2],
        "total_tokens": sum(r["tokens"] for r in rows),
        "scenarios": rows,
    }


def markdown(res: dict) -> str:
    lines = ["| Scenario | Category | Result | Tools called | Checks |", "|---|---|---|---|---|"]
    for r in res["scenarios"]:
        tools = ", ".join(n for n, _ in r["tool_calls"]) or "—"
        checks = ", ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["checks"].items())
        lines.append(
            f"| `{r['id']}` | {r['category']} | {'pass' if r['passed'] else '**fail**'} | {tools} | {checks} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--live", action="store_true", help="call the configured LLM and record a cassette"
    )
    args = ap.parse_args()
    if args.live:
        from dcagent.config import Settings, build_chat

        if CASSETTE.exists():
            CASSETTE.unlink()
        chat: ChatProvider = RecordingChat(build_chat(Settings()), CASSETTE)
    else:
        chat = ReplayChat(CASSETTE)
    res = asyncio.run(run(chat, pace_s=8.0 if args.live else 0.0))
    if args.live:
        res["provider"] = res["provider"].removeprefix("record(").removesuffix(")")
        RESULTS.parent.mkdir(exist_ok=True)
        RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        RESULTS.with_suffix(".md").write_text(markdown(res), encoding="utf-8")
    print(f"\n{res['passed']}/{res['total']} scenarios passed  {res['by_category']}")


if __name__ == "__main__":
    main()
