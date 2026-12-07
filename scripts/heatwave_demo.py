"""What do intents change on the simulated cluster? A heatwave afternoon, three policies.

uv run python scripts/heatwave_demo.py   -> results/heatwave.json, docs/figures/heatwave.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dcagent.control.supervisor import Principal
from dcagent.mcp.server import Runtime
from dcagent.sim.cluster import Cluster, Job, Weather

ROOT = Path(__file__).resolve().parents[1]
OPS = Principal("alice", "ops", "operator", source="operator")
HOURS = 13


def workload(c: Cluster) -> None:
    t = c.t_s
    jobs = [
        ("a-train", "team-a", "training", 8, 70, t + 9 * 3600, False, 0.95),
        ("b-train", "team-b", "training", 8, 60, t + 9 * 3600, False, 0.95),
        ("b-serve", "team-b", "inference", 8, 1e6, None, False, 0.60),
        # flexible batch jobs arrive at 18:00, in the evening carbon peak
        ("c-batch", "team-c", "batch", 8, 16, t + 12 * 3600, True, 0.95),
        ("a-batch", "team-a", "batch", 4, 8, t + 12 * 3600, True, 0.95),
    ]
    for jid, tenant, kind, g, work, dl, flex, dem in jobs:
        job = Job(jid, tenant, kind, g, work, dl, flex, demand_frac=dem)
        if kind == "batch":
            job.not_before_s = t + 3 * 3600
        c.submit(job)


def run(policy: str) -> tuple[dict, list[dict]]:
    rt = Runtime(Cluster(Weather(27, 41), start_hour=15.0))
    workload(rt.cluster)
    if policy in ("eco", "eco+carbon"):
        rt.sup.submit(
            {"kind": "eco_mode", "level": 0.8, "ttl_min": 300, "reason": "heatwave peak"}, OPS
        )
    if policy == "eco+carbon":
        for jid in ("c-batch", "a-batch"):
            rt.sup.submit(
                {"kind": "defer_job", "job_id": jid, "max_carbon_g_kwh": 190, "ttl_min": 480}, OPS
            )
    rt.advance(HOURS * 60)
    c = rt.cluster
    hist = c.history
    hot = sum(1 for h in hist for n in h["nodes"].values() if n["t_gpu_c"] > 80) / len(c.nodes)
    deadlines = [j for j in c.jobs.values() if j.deadline_s is not None]
    met = sum(1 for j in deadlines if j.finished_s is not None and j.finished_s <= j.deadline_s)
    return {
        "policy": policy,
        "max_gpu_temp_c": round(max(n["t_gpu_c"] for h in hist for n in h["nodes"].values()), 1),
        "node_minutes_above_80c": round(hot, 1),
        "it_energy_kwh": round(c.energy_it_kwh, 1),
        "facility_energy_kwh": round(c.energy_facility_kwh, 1),
        "co2_kg": round(c.co2_kg, 2),
        "deadlines_met": f"{met}/{len(deadlines)}",
    }, hist


def main() -> None:
    out, hists = [], {}
    for pol in ("none", "eco", "eco+carbon"):
        m, h = run(pol)
        out.append(m)
        hists[pol] = h
        print(m)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "heatwave.json").write_text(
        json.dumps({"runs": out}, indent=2), encoding="utf-8"
    )
    md = [
        "| Policy (intents) | hottest GPU [°C] | node-minutes > 80 °C | facility energy [kWh] | CO2 [kg] | deadlines met |",
        "|---|---|---|---|---|---|",
    ]
    md += [
        f"| {m['policy']} | {m['max_gpu_temp_c']} | {m['node_minutes_above_80c']} | {m['facility_energy_kwh']} | "
        f"{m['co2_kg']} | {m['deadlines_met']} |"
        for m in out
    ]
    (ROOT / "results" / "heatwave.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for pol, h in hists.items():
        t = [(x["t_s"] - h[0]["t_s"]) / 3600 + 15 for x in h]
        ax[0].plot(t, [max(n["t_gpu_c"] for n in x["nodes"].values()) for x in h], label=pol)
        ax[1].plot(t, [x["it_power_kw"] for x in h], label=pol)
    t = [(x["t_s"] - hists["none"][0]["t_s"]) / 3600 + 15 for x in hists["none"]]
    ax[2].plot(t, [x["carbon_g_kwh"] for x in hists["none"]], color="k", label="grid gCO2/kWh")
    ax2 = ax[2].twinx()
    ax2.plot(t, [x["outdoor_c"] for x in hists["none"]], color="C3", ls="--", label="outdoor °C")
    ax[0].axhline(80, color="k", ls=":", lw=1)
    ax[0].set_ylabel("hottest GPU [°C]")
    ax[1].set_ylabel("IT power [kW]")
    ax[2].set_ylabel("gCO2/kWh")
    ax2.set_ylabel("outdoor [°C]")
    ax[2].set_xlabel("time of day [h]")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Heatwave afternoon: effect of operator intents on the simulated cluster")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "docs" / "figures" / "heatwave.png", dpi=150)


if __name__ == "__main__":
    main()
