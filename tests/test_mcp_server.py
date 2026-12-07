import json

import pytest
from fastmcp import Client

from dcagent.control.supervisor import Principal
from dcagent.mcp.server import CURRENT_PRINCIPAL, build_server, demo_runtime

OPS = Principal("alice", "ops", "operator")
TEAM_A = Principal("bob", "team-a", "tenant")


async def call(server, principal, tool, **args):
    token = CURRENT_PRINCIPAL.set(principal)
    try:
        async with Client(server) as c:
            res = await c.call_tool(tool, args)
    finally:
        CURRENT_PRINCIPAL.reset(token)
    return json.loads(res.content[0].text)


@pytest.fixture
def server_rt():
    rt = demo_runtime()
    return build_server(rt, tokens={}), rt


async def test_no_actuation_tool_is_exposed(server_rt):
    server, _ = server_rt
    async with Client(server) as c:
        names = {t.name for t in await c.list_tools()}
    assert "request_power_cap" in names and "cluster_status" in names
    assert not {n for n in names if n.startswith(("set_", "throttle", "dispatch"))}


async def test_identity_is_server_side(server_rt):
    server, _ = server_rt
    me = await call(server, TEAM_A, "whoami")
    assert me["tenant"] == "team-a" and me["role"] == "tenant"
    async with Client(server) as c:  # no principal, no token
        res = json.loads((await c.call_tool("whoami", {})).content[0].text)
    assert res["status"] == "unauthorized"


async def test_tenant_sees_only_own_jobs(server_rt):
    server, _ = server_rt
    jobs = (await call(server, TEAM_A, "list_jobs"))["jobs"]
    assert jobs and all(j["tenant"] == "team-a" for j in jobs)
    other = await call(server, TEAM_A, "explain", target="team-b-inference-2")
    assert other["status"] == "rejected"


async def test_intent_flow_and_rbac(server_rt):
    server, rt = server_rt
    r = await call(server, TEAM_A, "request_power_cap", node_id="node-a", max_w_per_gpu=400)
    assert r["status"] == "rejected" and "operator" in r["message"]
    r = await call(
        server,
        OPS,
        "request_power_cap",
        node_id="node-a",
        max_w_per_gpu=400,
        ttl_min=30,
        reason="hot aisle",
    )
    assert r["status"] == "ok" and r["intent_id"]
    rt.advance(1)
    status = await call(server, OPS, "cluster_status")
    assert status["nodes"]["node-a"]["cap_w"] <= 400
    why = await call(server, OPS, "explain", target="node-a")
    assert any("power cap 400" in x for x in why["reasons"])


async def test_invalid_arguments_are_rejected_not_crashing(server_rt):
    server, _ = server_rt
    r = await call(server, OPS, "request_eco_mode", level=0.1)
    assert r["status"] == "rejected" and "level" in r["message"]
    r = await call(server, OPS, "request_drain", node_id="node-a", ttl_min=100000)
    assert r["status"] == "rejected" and "ttl_min" in r["message"]
