import json

import httpx
import pytest
from pydantic import SecretStr

from dcagent.agent import llm as L
from dcagent.agent.llm import (
    CassetteMiss,
    FallbackChat,
    GeminiChat,
    OpenAICompatChat,
    ProviderError,
    RecordingChat,
    ReplayChat,
    ToolCall,
    ToolSpec,
)

TOOLS = [
    ToolSpec(
        "explain",
        "why",
        {
            "type": "object",
            "title": "x",
            "additionalProperties": False,
            "properties": {"target": {"type": "string", "title": "T"}},
            "required": ["target"],
        },
    )
]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(L.time, "sleep", lambda s: None)


def _gemini(handler):
    g = GeminiChat(SecretStr("k"))
    g.client = httpx.Client(transport=httpx.MockTransport(handler), headers=g.client.headers)
    return g


def test_gemini_wire_format_and_tool_call():
    seen = {}

    def handler(req: httpx.Request):
        seen["body"] = json.loads(req.content)
        seen["key"] = req.headers["x-goog-api-key"]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "explain",
                                        "args": {"target": "node-a"},
                                    },
                                    "thoughtSignature": "sig",
                                }
                            ],
                        }
                    }
                ]
            },
        )

    turn = _gemini(handler).complete("sys", [{"role": "user", "content": "why?"}], TOOLS)
    params = seen["body"]["tools"][0]["functionDeclarations"][0]["parameters"]
    assert "title" not in params and "additionalProperties" not in params  # schema sanitised
    assert turn.tool_calls[0].name == "explain" and turn.tool_calls[0].args == {"target": "node-a"}
    assert turn.raw["parts"][0]["thoughtSignature"] == "sig"  # kept for round-trip
    assert seen["key"] == "k"


def test_gemini_resends_raw_model_turn_verbatim():
    raw = {
        "role": "model",
        "parts": [{"functionCall": {"name": "explain", "args": {}}, "thoughtSignature": "s"}],
    }
    g = GeminiChat(SecretStr("k"))
    contents = g._contents(
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [ToolCall("c", "explain", {})],
                "raw": raw,
                "provider": "gemini",
            },
            {"role": "tool", "tool_call_id": "c", "name": "explain", "content": "{}"},
        ]
    )
    assert contents[1] is raw and contents[2]["parts"][0]["functionResponse"]["name"] == "explain"


def test_retry_on_429_then_success():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, headers={"retry-after": "1"}, text="quota")
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    assert _gemini(handler).complete("s", [{"role": "user", "content": "x"}], []).text == "ok"
    assert calls["n"] == 3


def test_fallback_on_503_but_not_on_400():
    down = _gemini(lambda r: httpx.Response(503, text="overloaded"))
    backup = OpenAICompatChat("mistral", "https://example.invalid/v1", "m", SecretStr("k"))
    backup.client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200, json={"choices": [{"message": {"content": "from backup"}}]}
            )
        )
    )
    assert (
        FallbackChat([down, backup]).complete("s", [{"role": "user", "content": "x"}], []).text
        == "from backup"
    )

    bad = _gemini(lambda r: httpx.Response(400, text="bad key"))
    with pytest.raises(ProviderError):
        FallbackChat([bad, backup]).complete("s", [{"role": "user", "content": "x"}], [])


def test_record_then_replay_and_miss(tmp_path):
    live = _gemini(
        lambda r: httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}
        )
    )
    cas = tmp_path / "c.jsonl"
    msgs = [{"role": "user", "content": "hello"}]
    RecordingChat(live, cas).complete("s", msgs, TOOLS)
    assert ReplayChat(cas).complete("s", msgs, TOOLS).text == "hi"
    with pytest.raises(CassetteMiss):
        ReplayChat(cas).complete("s", [{"role": "user", "content": "other"}], TOOLS)
