import pytest

from dcagent.control.controller import T_CRIT_C, Controller
from dcagent.control.supervisor import Principal, Supervisor
from dcagent.sim.cluster import Cluster, Job, Weather

OPS = Principal("alice", "ops", "operator", source="operator")
OPS_BOT = Principal("ops-assistant", "ops", "operator", source="assistant")
TEAM_A = Principal("bob", "team-a", "tenant")
TEAM_B = Principal("carol", "team-b", "tenant")


@pytest.fixture
def world():
    c = Cluster(Weather(30, 40))
    s = Supervisor(cluster=c)
    return c, s, Controller(c, s)


def _run(c, ctl, minutes):
    for _ in range(minutes):
        ctl.tick()
        c.step()


def test_cluster_heats_up_and_safety_limits_temperature(world):
    c, s, ctl = world
    for k in range(4):
        c.submit(Job(f"j{k}", "team-a", "training", 8, 400, None, False))
    _run(c, ctl, 120)
    temps = [h["nodes"]["node-a"]["t_gpu_c"] for h in c.history]
    assert max(temps) > 70  # the simulation is dynamic, not a fixed table
    assert max(temps) < T_CRIT_C + 1.5  # derating keeps GPUs out of hardware slowdown


def test_rbac_tenant_cannot_cap_nodes(world):
    _, s, _ = world
    d = s.submit({"kind": "power_cap", "node_id": "node-a", "max_w_per_gpu": 400}, TEAM_A)
    assert not d.accepted and "operator" in d.message
    assert s.audit_log()[0]["accepted"] == 0  # rejected requests are audited too


def test_cap_bounds_are_hardware_limits(world):
    _, s, _ = world
    d = s.submit({"kind": "power_cap", "node_id": "node-a", "max_w_per_gpu": 50}, OPS)
    assert not d.accepted and "within" in d.message


def test_higher_priority_source_wins_then_expires(world):
    c, s, ctl = world
    s.submit(
        {"kind": "power_cap", "node_id": "node-b", "max_w_per_gpu": 600, "ttl_min": 30}, OPS_BOT
    )
    s.submit({"kind": "power_cap", "node_id": "node-b", "max_w_per_gpu": 450, "ttl_min": 10}, OPS)
    c.submit(Job("j", "team-a", "training", 8, 100, None, False))
    _run(c, ctl, 1)
    assert c.nodes["node-b"].power_cap_w == 450 or c.nodes["node-b"].power_cap_w < 450
    _run(c, ctl, 12)  # operator intent (priority 80) expired, assistant one (50) remains
    eff = s.effective()[("power_cap", "node-b")]
    assert eff["source"] == "assistant" and eff["payload"]["max_w_per_gpu"] == 600


def test_sandbox_validates_without_applying(world):
    _, s, _ = world
    sandbox = Principal("alice", "ops", "operator", source="operator", sandbox=True)
    d = s.submit({"kind": "eco_mode", "level": 0.7}, sandbox)
    assert d.accepted and not d.applied and "[SANDBOX]" in d.message
    assert s.active() == []


def test_tenant_isolation_and_no_job_probing(world):
    c, s, _ = world
    c.submit(Job("b-secret", "team-b", "batch", 2, 4, 36000, True))
    d_other = s.submit({"kind": "defer_job", "job_id": "b-secret", "max_carbon_g_kwh": 150}, TEAM_A)
    d_missing = s.submit({"kind": "defer_job", "job_id": "nope", "max_carbon_g_kwh": 150}, TEAM_A)
    assert not d_other.accepted and not d_missing.accepted
    assert d_other.message.replace("b-secret", "X") == d_missing.message.replace("nope", "X")


def test_reservation_quota(world):
    _, s, _ = world
    assert s.submit({"kind": "reserve_gpus", "gpus": 12}, TEAM_A).accepted
    assert not s.submit({"kind": "reserve_gpus", "gpus": 8}, TEAM_A).accepted


def test_reserved_gpus_are_kept_for_their_tenant(world):
    c, s, ctl = world
    s.submit({"kind": "reserve_gpus", "gpus": 16, "ttl_min": 120}, TEAM_B)
    for k in range(3):
        c.submit(Job(f"a{k}", "team-a", "training", 8, 50, None, False))
    _run(c, ctl, 2)
    running = [j for j in c.jobs.values() if j.state == "running"]
    assert sum(j.gpus for j in running) <= 32 - 16


def test_carbon_deferral_respects_deadline(world):
    c, s, ctl = world
    c.t_s = 18 * 3600  # evening peak: grid is dirty
    c.submit(Job("flex", "team-a", "batch", 8, 8, c.t_s + 2 * 3600, True))
    s.submit(
        {"kind": "defer_job", "job_id": "flex", "max_carbon_g_kwh": 120, "ttl_min": 480}, TEAM_A
    )
    _run(c, ctl, 1)
    # 1 h of work, 2 h to deadline: slack 2 h < 1.3 x runtime? no -> may wait
    assert c.jobs["flex"].state == "pending" and "deferred" in ctl.explain.jobs["flex"]
    _run(c, ctl, 50)
    assert c.jobs["flex"].state == "running"  # released before the deadline is at risk
    assert "overridden" in ctl.explain.jobs["flex"] or c.carbon() <= 120
