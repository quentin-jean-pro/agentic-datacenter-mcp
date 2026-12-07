"""Deterministic controller: the only component that writes node power caps and places jobs.

Precedence (highest first), applied every tick:
  1. thermal safety  -- linear derating above 80 °C, floor cap above 85 °C (never overridable);
  2. facility budget -- total IT power above the budget scales all caps down (to the floor);
  3. arbitrated intents from the supervisor (eco mode, per-node caps, drains);
  4. defaults (TDP).
Job placement: earliest deadline first, best-fit on the coolest eligible node, honouring
reservations and drains; flexible jobs with a deferral intent wait while the grid is above
their carbon threshold *unless* waiting would endanger their deadline.

Every decision keeps a human-readable reason (served by the MCP `explain` tool), so the
assistant can explain *why* without being able to change *how*.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dcagent.control.supervisor import Supervisor
from dcagent.sim.cluster import Cluster, Job

T_DERATE_C = 80.0
T_CRIT_C = 85.0
DERATE_W_PER_K = 40.0
FACILITY_BUDGET_KW = 17.0
DEADLINE_SAFETY = 1.3  # keep 30 % slack when deciding whether a deferred job can still wait


@dataclass
class Explanations:
    nodes: dict[str, list[str]] = field(default_factory=dict)
    jobs: dict[str, str] = field(default_factory=dict)


class Controller:
    def __init__(self, cluster: Cluster, supervisor: Supervisor):
        self.c, self.sup = cluster, supervisor
        self.explain = Explanations()

    # -- power ------------------------------------------------------------------------------
    def _caps(self, eff: dict) -> None:
        c, ex = self.c, self.explain
        eco = eff.get(("eco_mode", "cluster"))
        for n in c.nodes.values():
            why: list[str] = []
            cap = n.gpu.tdp_w
            if eco:
                lvl = eco["payload"]["level"]
                cap = max(n.gpu.min_cap_w, lvl * n.gpu.tdp_w)
                why.append(f"eco mode {lvl:.0%} ({eco['id']}, {eco['source']})")
            pc = eff.get(("power_cap", n.node_id))
            if pc:
                cap = min(cap, pc["payload"]["max_w_per_gpu"])
                why.append(
                    f"power cap {pc['payload']['max_w_per_gpu']:.0f} W ({pc['id']}, {pc['source']})"
                )
            if n.t_gpu_c > T_CRIT_C:
                cap = n.gpu.min_cap_w
                why.append(f"THERMAL SAFETY: {n.t_gpu_c:.1f} °C > {T_CRIT_C} °C, floor cap")
            elif n.t_gpu_c > T_DERATE_C:
                cap = max(n.gpu.min_cap_w, cap - DERATE_W_PER_K * (n.t_gpu_c - T_DERATE_C))
                why.append(f"thermal derating at {n.t_gpu_c:.1f} °C")
            n.drained = ("drain_node", n.node_id) in eff
            if n.drained:
                why.append(f"drained ({eff[('drain_node', n.node_id)]['id']})")
            n.power_cap_w = cap
            ex.nodes[n.node_id] = why or ["no restriction (TDP)"]

        # facility power budget (projected at the new caps)
        def projected_kw() -> float:
            tot = 0.0
            for n in c.nodes.values():
                busy = n.busy_gpus(c.jobs)
                tot += busy * n.power_cap_w + (n.n_gpus - busy) * 0.12 * n.gpu.tdp_w
            return tot / 1000

        if (p := projected_kw()) > FACILITY_BUDGET_KW:
            k = FACILITY_BUDGET_KW / p
            for n in c.nodes.values():
                if n.busy_gpus(c.jobs):
                    n.power_cap_w = max(n.gpu.min_cap_w, n.power_cap_w * k)
                    ex.nodes[n.node_id].append(
                        f"facility budget {FACILITY_BUDGET_KW} kW (scaled ×{k:.2f})"
                    )

    # -- placement --------------------------------------------------------------------------
    def _reserved(self, eff: dict) -> dict[str, int]:
        return {
            d["target"].split(":", 1)[1]: d["payload"]["gpus"]
            for (kind, _), d in eff.items()
            if kind == "reserve_gpus"
        }

    def _est_runtime_s(self, j: Job) -> float:
        return j.remaining_gpu_h / j.gpus * 3600.0

    def _place(self, eff: dict) -> None:
        c, ex = self.c, self.explain
        reserved = self._reserved(eff)
        used = {t: 0 for t in reserved}
        for j in c.jobs.values():
            if j.state == "running" and j.tenant in used:
                used[j.tenant] += j.gpus
        pending = sorted(
            (j for j in c.jobs.values() if j.state == "pending"),
            key=lambda j: j.deadline_s if j.deadline_s is not None else float("inf"),
        )
        for j in pending:
            note = ""
            if c.t_s < j.not_before_s:
                ex.jobs[j.job_id] = "waiting for its start time"
                continue
            defer = eff.get(("defer_job", f"job:{j.job_id}"))
            if defer and c.carbon() > defer["payload"]["max_carbon_g_kwh"]:
                slack = (j.deadline_s - c.t_s) if j.deadline_s is not None else float("inf")
                if slack > DEADLINE_SAFETY * self._est_runtime_s(j):
                    ex.jobs[j.job_id] = (
                        f"deferred: grid {c.carbon():.0f} g/kWh > "
                        f"{defer['payload']['max_carbon_g_kwh']:.0f} ({defer['id']})"
                    )
                    continue
                note = " (deferral overridden: deadline at risk)"
            # GPUs other tenants hold but do not use are not available to this job
            held_by_others = sum(
                max(0, g - used.get(t, 0)) for t, g in reserved.items() if t != j.tenant
            )
            free_total = sum(c.free_gpus(n) for n in c.nodes.values() if not n.drained)
            if free_total - held_by_others < j.gpus:
                ex.jobs[j.job_id] = "queued: not enough unreserved GPUs"
                continue
            candidates = [n for n in c.nodes.values() if not n.drained and c.free_gpus(n) >= j.gpus]
            if not candidates:
                ex.jobs[j.job_id] = "queued: no node with enough free GPUs"
                continue
            node = min(
                candidates, key=lambda n: (c.free_gpus(n), n.t_gpu_c)
            )  # best fit, then coolest
            node.jobs.append(j.job_id)
            j.node, j.state = node.node_id, "running"
            if j.tenant in used:
                used[j.tenant] += j.gpus
            ex.jobs[j.job_id] = f"running on {node.node_id}{note}"

    def tick(self) -> None:
        eff = self.sup.effective()
        self._place(eff)
        self._caps(eff)
