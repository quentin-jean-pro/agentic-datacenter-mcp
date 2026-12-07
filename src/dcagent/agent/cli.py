"""Interactive chat with the agent on a simulated cluster.

uv run dcagent-chat --as ops          # operator
uv run dcagent-chat --as team-a       # tenant
"""

from __future__ import annotations

import argparse
import asyncio

from dcagent.agent.graph import Agent
from dcagent.agent.memory import MemoryStore
from dcagent.config import Settings, build_chat, build_embeddings
from dcagent.control.supervisor import Principal
from dcagent.mcp.server import build_server, demo_runtime

ROLES = {
    "ops": Principal("alice", "ops", "operator"),
    "team-a": Principal("bob", "team-a", "tenant"),
    "team-b": Principal("carol", "team-b", "tenant"),
}


async def loop(principal: Principal) -> None:
    s = Settings()
    rt = demo_runtime()
    emb = build_embeddings(s)
    agent = Agent(build_server(rt, {}), build_chat(s), emb, MemoryStore(".dcagent_memory.duckdb"))
    print(
        f"Connected as {principal.subject} ({principal.role}, tenant {principal.tenant}); "
        f"memory space {emb.space}. Each message advances the simulation by 10 min. Ctrl-C to quit."
    )
    while True:
        try:
            msg = (await asyncio.to_thread(input, "\n> ")).strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not msg:
            continue
        out = await agent.ask(principal, msg)
        for t in out.get("trace", []):
            if t.get("step") == "tool":
                status = t["result"].get("status") if isinstance(t["result"], dict) else "?"
                print(f"  [tool] {t['name']}({t['args']}) -> {status}")
        print(out.get("final", ""))
        rt.advance(10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as", dest="who", choices=sorted(ROLES), default="ops")
    asyncio.run(loop(ROLES[ap.parse_args().who]))


if __name__ == "__main__":
    main()
