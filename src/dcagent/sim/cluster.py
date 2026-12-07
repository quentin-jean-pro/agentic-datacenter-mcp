"""Discrete-time simulator of a small GPU cluster and its facility.

Deliberately simple but *dynamic* and physically consistent, so that agent decisions have
measurable consequences:

* GPU thermal: one lumped node per server,  C dT/dt = P_gpu - (T - T_inlet) / R  (tau ~ 90 s,
  ~80 °C at TDP with 25 °C inlet). Hardware slowdown above 87 °C.
* Inlet air: CRAH supply set-point, degraded when the outdoor temperature exceeds the chiller
  rating (heatwave), plus hot-aisle recirculation proportional to rack power.
* Performance under a power cap is sub-linear: throughput = (P_cap / P_demand)^0.35 when
  capped -- capping a GPU to 70 % of its demand keeps ~88 % of its throughput, the effect
  that makes power capping worthwhile in practice.
* Facility: PUE grows with outdoor temperature (free cooling below 15 °C); grid carbon
  intensity follows a daily profile (synthetic, documented in the README).

Nothing here talks to an LLM; the only writer of node power caps is the deterministic
controller (dcagent.control.controller).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

DT_S = 60.0


@dataclass
class GpuModel:
    name: str
    tdp_w: float
    min_cap_w: float


H100 = GpuModel("H100-SXM", 700.0, 280.0)
A100 = GpuModel("A100-SXM", 400.0, 160.0)


@dataclass
class Job:
    job_id: str
    tenant: str
    kind: str  # "training" | "inference" | "batch"
    gpus: int
    work_gpu_h: float  # GPU-hours at full speed
    deadline_s: float | None  # simulated time, None = best effort
    flexible: bool  # may be shifted to a low-carbon window
    demand_frac: float = 0.95  # fraction of TDP drawn when uncapped
    node: str | None = None
    done_gpu_h: float = 0.0
    state: str = "pending"  # pending | running | done
    not_before_s: float = 0.0
    finished_s: float | None = None

    @property
    def remaining_gpu_h(self) -> float:
        return max(0.0, self.work_gpu_h - self.done_gpu_h)


@dataclass
class Node:
    node_id: str
    gpu: GpuModel
    n_gpus: int = 8
    r_th: float = 55.0 / 700.0  # K/W per GPU (80 °C at TDP with 25 °C inlet)
    tau_s: float = 90.0
    t_gpu_c: float = 35.0
    power_cap_w: float = 0.0  # per GPU, set by the controller only
    jobs: list[str] = field(default_factory=list)
    drained: bool = False
    power_w: float = 0.0  # total GPU power of the node
    throughput: float = 1.0  # relative speed of the jobs running on it

    def __post_init__(self):
        self.power_cap_w = self.power_cap_w or self.gpu.tdp_w
        self.r_th = 55.0 / self.gpu.tdp_w

    def busy_gpus(self, jobs: dict[str, Job]) -> int:
        return sum(jobs[j].gpus for j in self.jobs)


@dataclass
class Weather:
    t_min_c: float = 24.0
    t_max_c: float = 38.0  # heatwave day by default

    def outdoor(self, t_s: float) -> float:
        h = (t_s / 3600.0) % 24
        return self.t_min_c + (self.t_max_c - self.t_min_c) * 0.5 * (
            1 - math.cos(2 * math.pi * (h - 4) / 24)
        )


def carbon_intensity(t_s: float) -> float:
    """Synthetic grid intensity [gCO2/kWh]: evening peak, midday solar dip, low at night."""
    h = (t_s / 3600.0) % 24
    return (
        180
        + 90 * math.exp(-((h - 19) ** 2) / 6)
        - 70 * math.exp(-((h - 13) ** 2) / 8)
        - 40 * math.exp(-((h - 3) ** 2) / 10)
    )


class Cluster:
    def __init__(self, weather: Weather | None = None, start_hour: float = 14.0):
        self.t_s = start_hour * 3600.0
        self.weather = weather or Weather()
        self.nodes: dict[str, Node] = {
            "node-a": Node("node-a", H100),
            "node-b": Node("node-b", H100),
            "node-c": Node("node-c", H100),
            "node-d": Node("node-d", A100),
        }
        self.jobs: dict[str, Job] = {}
        self.energy_it_kwh = 0.0
        self.energy_facility_kwh = 0.0
        self.co2_kg = 0.0
        self.history: list[dict] = []

    # -- environment ----------------------------------------------------------------------
    def outdoor_c(self) -> float:
        return self.weather.outdoor(self.t_s)

    def supply_c(self) -> float:
        # chiller rated for 30 °C outdoor; beyond that the supply air drifts up
        return 22.0 + 0.6 * max(0.0, self.outdoor_c() - 30.0)

    def inlet_c(self) -> float:
        rack_kw = sum(n.power_w for n in self.nodes.values()) / 1000.0
        return self.supply_c() + 0.12 * rack_kw  # hot-aisle recirculation

    def pue(self) -> float:
        return 1.08 + 0.012 * max(0.0, self.outdoor_c() - 15.0)

    def carbon(self) -> float:
        return carbon_intensity(self.t_s)

    # -- jobs ------------------------------------------------------------------------------
    def submit(self, job: Job) -> None:
        self.jobs[job.job_id] = job

    def free_gpus(self, node: Node) -> int:
        return node.n_gpus - node.busy_gpus(self.jobs)

    # -- dynamics ------------------------------------------------------------------------
    def step(self, dt: float = DT_S) -> None:
        t_in = self.inlet_c()
        total_w = 0.0
        for n in self.nodes.values():
            busy = n.busy_gpus(self.jobs)
            demand = [self.jobs[j] for j in n.jobs]
            p_gpu_demand = max((j.demand_frac for j in demand), default=0.0) * n.gpu.tdp_w
            p_gpu = min(p_gpu_demand, n.power_cap_w) if busy else 0.12 * n.gpu.tdp_w  # idle
            # hardware thermal slowdown (what happens if nobody manages the heat)
            if n.t_gpu_c > 87.0:
                p_gpu = min(p_gpu, 0.6 * n.gpu.tdp_w)
            n.throughput = (p_gpu / p_gpu_demand) ** 0.35 if busy and p_gpu < p_gpu_demand else 1.0
            n.power_w = p_gpu * max(busy, 1) + 0.12 * n.gpu.tdp_w * (n.n_gpus - busy)
            # exact first-order update of the per-GPU temperature
            t_eq = t_in + p_gpu * n.r_th
            n.t_gpu_c = t_eq + (n.t_gpu_c - t_eq) * math.exp(-dt / n.tau_s)
            total_w += n.power_w
            for jid in list(n.jobs):
                j = self.jobs[jid]
                j.done_gpu_h += j.gpus * n.throughput * dt / 3600.0
                if j.remaining_gpu_h <= 0:
                    j.state, j.finished_s = "done", self.t_s + dt
                    n.jobs.remove(jid)
        it_kwh = total_w * dt / 3.6e6
        self.energy_it_kwh += it_kwh
        self.energy_facility_kwh += it_kwh * self.pue()
        self.co2_kg += it_kwh * self.pue() * self.carbon() / 1000.0
        self.history.append(self.snapshot())
        self.t_s += dt

    def snapshot(self) -> dict:
        return {
            "t_s": self.t_s,
            "outdoor_c": round(self.outdoor_c(), 2),
            "inlet_c": round(self.inlet_c(), 2),
            "pue": round(self.pue(), 3),
            "carbon_g_kwh": round(self.carbon(), 1),
            "it_power_kw": round(sum(n.power_w for n in self.nodes.values()) / 1000, 3),
            "nodes": {
                n.node_id: {
                    "t_gpu_c": round(n.t_gpu_c, 2),
                    "cap_w": round(n.power_cap_w),
                    "power_kw": round(n.power_w / 1000, 3),
                    "throughput": round(n.throughput, 3),
                    "busy_gpus": n.busy_gpus(self.jobs),
                    "drained": n.drained,
                }
                for n in self.nodes.values()
            },
        }
