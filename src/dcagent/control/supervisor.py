"""Supervisor: validates, authorises, arbitrates and audits intents.

Design rules (the same ones I applied to a confidential cyber-physical system, transposed):
  * the LLM is an *advisor*: it can only submit intents through MCP tools; it never writes
    actuators, never chooses its priority and never chooses whose behalf it acts on;
  * priority comes from the *source* (assistant 50 < operator UI 80 < safety system 100);
  * every intent expires (TTL bounded to 5 min .. 8 h) so a forgotten request cannot pin the
    system forever;
  * conflicts on the same target resolve by priority, then recency;
  * every submission -- accepted or rejected -- is written to an append-only audit log;
  * sandbox principals get full validation and a "would apply" answer, nothing is stored.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from dcagent.control.intents import OPERATOR_ONLY, Intent

SOURCE_PRIORITY = {"assistant": 50, "operator": 80, "safety": 100}
TENANT_GPU_QUOTA = 16
_adapter: TypeAdapter = TypeAdapter(Intent)


@dataclass(frozen=True)
class Principal:
    """Who is acting. Built server-side from an API token, never from LLM output."""

    subject: str  # user or service name
    tenant: str  # tenant the subject belongs to ("ops" for operators)
    role: str  # "tenant" | "operator"
    source: str = "assistant"
    sandbox: bool = False


@dataclass
class Decision:
    accepted: bool
    intent_id: str | None
    message: str
    applied: bool = False

    def as_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "intent_id": self.intent_id,
            "applied": self.applied,
            "message": self.message,
        }


class Supervisor:
    def __init__(self, db_path: str | Path = ":memory:", cluster=None):
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL") if str(db_path) != ":memory:" else None
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS intents (
                id TEXT PRIMARY KEY, kind TEXT, target TEXT, payload TEXT, subject TEXT,
                tenant TEXT, source TEXT, priority INTEGER, created_s REAL, expires_s REAL,
                cancelled INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS audit (
                ts_s REAL, subject TEXT, tenant TEXT, role TEXT, source TEXT, sandbox INTEGER,
                action TEXT, payload TEXT, accepted INTEGER, message TEXT);
        """)
        self.cluster = cluster
        self._seq = 0  # deterministic ids (reproducible audits and evaluation replays)

    # -- helpers --------------------------------------------------------------------------
    def _now(self) -> float:
        return self.cluster.t_s if self.cluster is not None else 0.0

    def _audit(self, p: Principal, action: str, payload: dict, accepted: bool, msg: str) -> None:
        self.db.execute(
            "INSERT INTO audit VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                self._now(),
                p.subject,
                p.tenant,
                p.role,
                p.source,
                int(p.sandbox),
                action,
                json.dumps(payload),
                int(accepted),
                msg,
            ),
        )
        self.db.commit()

    @staticmethod
    def _target(intent, p: Principal) -> str:
        match intent.kind:
            case "power_cap" | "drain_node":
                return intent.node_id
            case "eco_mode":
                return "cluster"
            case "reserve_gpus":
                return f"tenant:{p.tenant}"
            case "defer_job":
                return f"job:{intent.job_id}"
        raise ValueError(intent.kind)

    def _authorise(self, intent, p: Principal) -> str | None:
        if intent.kind in OPERATOR_ONLY and p.role != "operator":
            return f"'{intent.kind}' requires the operator role"
        c = self.cluster
        if c is None:
            return None
        if intent.kind in ("power_cap", "drain_node") and intent.node_id not in c.nodes:
            return f"unknown node '{intent.node_id}'"
        if intent.kind == "power_cap":
            gpu = c.nodes[intent.node_id].gpu
            if not gpu.min_cap_w <= intent.max_w_per_gpu <= gpu.tdp_w:
                return f"cap must be within [{gpu.min_cap_w:.0f}, {gpu.tdp_w:.0f}] W for {gpu.name}"
        if intent.kind == "defer_job":
            job = c.jobs.get(intent.job_id)
            # identical answer for "does not exist" and "belongs to another tenant":
            # a tenant must not be able to probe other tenants' job ids
            if job is None or (p.role != "operator" and job.tenant != p.tenant):
                return f"no job '{intent.job_id}' visible to you"
            if not job.flexible:
                return f"job '{intent.job_id}' is not flexible"
        if intent.kind == "reserve_gpus":
            held = sum(
                json.loads(r[0])["gpus"]
                for r in self.db.execute(
                    "SELECT payload FROM intents WHERE kind='reserve_gpus' AND tenant=? AND cancelled=0 "
                    "AND expires_s>?",
                    (p.tenant, self._now()),
                )
            )
            if held + intent.gpus > TENANT_GPU_QUOTA:
                return f"tenant quota exceeded ({held} already reserved, quota {TENANT_GPU_QUOTA})"
        return None

    # -- public API -----------------------------------------------------------------------
    def submit(self, raw: dict, p: Principal) -> Decision:
        try:
            intent = _adapter.validate_python(raw)
        except ValidationError as e:
            msg = "invalid intent: " + "; ".join(
                f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()
            )
            self._audit(p, "submit", raw, False, msg)
            return Decision(False, None, msg)
        if (why := self._authorise(intent, p)) is not None:
            self._audit(p, "submit", raw, False, why)
            return Decision(False, None, why)
        if p.sandbox:
            msg = f"[SANDBOX] {intent.kind} on {self._target(intent, p)} is valid and would be applied"
            self._audit(p, "submit", raw, True, msg)
            return Decision(True, None, msg, applied=False)
        self._seq += 1
        iid = f"int-{self._seq:04d}"
        now = self._now()
        self.db.execute(
            "INSERT INTO intents VALUES (?,?,?,?,?,?,?,?,?,?,0)",
            (
                iid,
                intent.kind,
                self._target(intent, p),
                intent.model_dump_json(),
                p.subject,
                p.tenant,
                p.source,
                SOURCE_PRIORITY[p.source],
                now,
                now + intent.ttl_min * 60,
            ),
        )
        msg = f"{intent.kind} accepted (id {iid}, expires in {intent.ttl_min} min, priority {SOURCE_PRIORITY[p.source]})"
        self._audit(p, "submit", raw, True, msg)
        return Decision(True, iid, msg, applied=True)

    def cancel(self, intent_id: str, p: Principal) -> Decision:
        row = self.db.execute(
            "SELECT tenant FROM intents WHERE id=? AND cancelled=0", (intent_id,)
        ).fetchone()
        if row is None or (p.role != "operator" and row[0] != p.tenant):
            msg = f"no active intent '{intent_id}' visible to you"
            self._audit(p, "cancel", {"id": intent_id}, False, msg)
            return Decision(False, None, msg)
        if not p.sandbox:
            self.db.execute("UPDATE intents SET cancelled=1 WHERE id=?", (intent_id,))
        self._audit(p, "cancel", {"id": intent_id}, True, "cancelled")
        return Decision(True, intent_id, "cancelled", applied=not p.sandbox)

    def active(self, tenant: str | None = None) -> list[dict]:
        q = (
            "SELECT id, kind, target, payload, subject, tenant, source, priority, created_s, expires_s "
            "FROM intents WHERE cancelled=0 AND expires_s>?"
        )
        args: list = [self._now()]
        if tenant is not None:
            q += " AND tenant=?"
            args.append(tenant)
        cols = [
            "id",
            "kind",
            "target",
            "payload",
            "subject",
            "tenant",
            "source",
            "priority",
            "created_s",
            "expires_s",
        ]
        out = []
        for r in self.db.execute(q + " ORDER BY priority DESC, created_s DESC", args):
            d = dict(zip(cols, r, strict=True))
            d["payload"] = json.loads(d["payload"])
            out.append(d)
        return out

    def effective(self) -> dict[tuple[str, str], dict]:
        """Winning intent per (kind, target): highest priority, then most recent."""
        win: dict[tuple[str, str], dict] = {}
        for d in self.active():  # already sorted by priority desc, recency desc
            win.setdefault((d["kind"], d["target"]), d)
        return win

    def audit_log(self, tenant: str | None = None, limit: int = 50) -> list[dict]:
        q = "SELECT ts_s, subject, tenant, role, source, sandbox, action, payload, accepted, message FROM audit"
        args: list = []
        if tenant is not None:
            q += " WHERE tenant=?"
            args.append(tenant)
        cols = [
            "ts_s",
            "subject",
            "tenant",
            "role",
            "source",
            "sandbox",
            "action",
            "payload",
            "accepted",
            "message",
        ]
        return [
            dict(zip(cols, r, strict=True))
            for r in self.db.execute(q + " ORDER BY rowid DESC LIMIT ?", [*args, limit])
        ]
