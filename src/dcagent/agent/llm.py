"""Chat providers with tool calling: Gemini (default), any OpenAI-compatible endpoint
(Mistral, OpenAI, Groq, a local Ollama...), plus record/replay for deterministic tests.

Plain REST over httpx on purpose: no framework hides the tool-calling wire format, and the
retry / fallback behaviour is explicit:
  * 429 and 5xx are retried with exponential backoff (honouring Retry-After);
  * after the retries, `FallbackChat` moves to the next provider in the chain;
  * 4xx other than 429 are configuration errors and are raised immediately.
API keys are SecretStr and never logged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import SecretStr

log = logging.getLogger("dcagent.llm")
RETRYABLE = {429, 500, 502, 503, 504}


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Turn:
    """One assistant turn: text and/or tool calls. `raw` keeps the provider's native message
    so it can be sent back verbatim (Gemini thought signatures must round-trip)."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None
    provider: str = ""
    usage: dict = field(default_factory=dict)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict


class ProviderError(RuntimeError):
    def __init__(self, provider: str, status: int | None, message: str):
        super().__init__(f"{provider}: HTTP {status}: {message}")
        self.provider, self.status = provider, status


class ChatProvider(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> Turn: ...


def _server_delay(r: httpx.Response, cap_s: float = 60.0) -> float:
    """Delay requested by the server: Retry-After header, or Google's RetryInfo in the body
    (e.g. {"@type": ".../RetryInfo", "retryDelay": "31s"}). Capped; 0 if absent."""
    try:
        if r.headers.get("retry-after"):
            return min(cap_s, float(r.headers["retry-after"]))
        for d in r.json().get("error", {}).get("details", []):
            if "retryDelay" in d:
                return min(cap_s, float(str(d["retryDelay"]).rstrip("s")) + 0.5)
    except (ValueError, AttributeError):
        pass
    return 0.0


def _post_with_retry(
    client: httpx.Client, provider: str, url: str, *, retries: int = 3, **kw
) -> dict:
    for attempt in range(retries + 1):
        try:
            r = client.post(url, **kw)
        except httpx.TransportError as e:
            if attempt == retries:
                raise ProviderError(provider, None, str(e)) from e
            time.sleep(min(8.0, 2**attempt) + random.random())
            continue
        if r.status_code < 400:
            return r.json()
        if r.status_code not in RETRYABLE or attempt == retries:
            raise ProviderError(provider, r.status_code, r.text[:300])
        wait = _server_delay(r) or min(8.0, 2**attempt) + random.random()
        log.warning("%s HTTP %s, retry in %.1fs", provider, r.status_code, wait)
        time.sleep(wait)
    raise AssertionError("unreachable")


# --------------------------------------------------------------------------- Gemini
_GEMINI_DROP = {"title", "additionalProperties", "$schema", "default", "examples"}


def _gemini_schema(s: Any) -> Any:
    """Gemini accepts an OpenAPI subset: drop unsupported keys, flatten `anyOf: [x, null]`."""
    if isinstance(s, dict):
        if "anyOf" in s:
            non_null = [x for x in s["anyOf"] if x.get("type") != "null"]
            if len(non_null) == 1:
                merged = {**{k: v for k, v in s.items() if k != "anyOf"}, **non_null[0]}
                return _gemini_schema(merged)
        return {k: _gemini_schema(v) for k, v in s.items() if k not in _GEMINI_DROP}
    if isinstance(s, list):
        return [_gemini_schema(x) for x in s]
    return s


class GeminiChat:
    name = "gemini"

    def __init__(
        self,
        api_key: SecretStr,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 60,
    ):
        self.model, self.base = model, base_url
        self.client = httpx.Client(
            timeout=timeout, headers={"x-goog-api-key": api_key.get_secret_value()}
        )

    def _contents(self, messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "parts": [{"text": m["content"]}]})
            elif m["role"] == "assistant":
                if m.get("raw") and m.get("provider") == self.name:
                    out.append(m["raw"])  # verbatim, keeps thought signatures
                else:
                    parts = ([{"text": m["content"]}] if m.get("content") else []) + [
                        {"functionCall": {"name": c.name, "args": c.args}}
                        for c in m.get("tool_calls", [])
                    ]
                    out.append({"role": "model", "parts": parts})
            elif m["role"] == "tool":
                part = {
                    "functionResponse": {"name": m["name"], "response": {"result": m["content"]}}
                }
                if (
                    out
                    and out[-1]["role"] == "user"
                    and all("functionResponse" in p for p in out[-1]["parts"])
                ):
                    out[-1]["parts"].append(part)  # parallel calls answered in one turn
                else:
                    out.append({"role": "user", "parts": [part]})
        return out

    def complete(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> Turn:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": self._contents(messages),
            "generationConfig": {"temperature": 0.0},
        }
        if tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": _gemini_schema(t.parameters),
                        }
                        for t in tools
                    ]
                }
            ]
        data = _post_with_retry(
            self.client, self.name, f"{self.base}/models/{self.model}:generateContent", json=body
        )
        cand = (data.get("candidates") or [{}])[0]
        content = cand.get("content", {"role": "model", "parts": []})
        text = "".join(p.get("text", "") for p in content.get("parts", []) if not p.get("thought"))
        calls = [
            ToolCall(
                id=f"call-{i}",
                name=p["functionCall"]["name"],
                args=p["functionCall"].get("args", {}),
            )
            for i, p in enumerate(content.get("parts", []))
            if "functionCall" in p
        ]
        return Turn(
            text=text,
            tool_calls=calls,
            raw=content,
            provider=self.name,
            usage=data.get("usageMetadata", {}),
        )


# --------------------------------------------------------------------------- OpenAI-compatible
class OpenAICompatChat:
    """OpenAI chat-completions wire format: OpenAI, Mistral, Groq, vLLM, Ollama (/v1)..."""

    def __init__(
        self,
        name: str,
        base_url: str,
        model: str,
        api_key: SecretStr | None = None,
        timeout: float = 60,
    ):
        self.name, self.model, self.base = name, model, base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_key.get_secret_value()}"} if api_key else {}
        self.client = httpx.Client(timeout=timeout, headers=headers)

    def complete(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> Turn:
        msgs: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant":
                msgs.append(
                    {
                        "role": "assistant",
                        "content": m.get("content") or None,
                        "tool_calls": [
                            {
                                "id": c.id,
                                "type": "function",
                                "function": {"name": c.name, "arguments": json.dumps(c.args)},
                            }
                            for c in m.get("tool_calls", [])
                        ]
                        or None,
                    }
                )
            elif m["role"] == "tool":
                msgs.append(
                    {"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]}
                )
            else:
                msgs.append({"role": "user", "content": m["content"]})
        body: dict[str, Any] = {"model": self.model, "messages": msgs, "temperature": 0}
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        data = _post_with_retry(self.client, self.name, f"{self.base}/chat/completions", json=body)
        msg = data["choices"][0]["message"]
        calls = [
            ToolCall(
                id=c["id"],
                name=c["function"]["name"],
                args=json.loads(c["function"].get("arguments") or "{}"),
            )
            for c in msg.get("tool_calls") or []
        ]
        return Turn(
            text=msg.get("content") or "",
            tool_calls=calls,
            provider=self.name,
            usage=data.get("usage", {}),
        )


# --------------------------------------------------------------------------- composition
class FallbackChat:
    """Try providers in order; move on only for retryable/transport failures."""

    def __init__(self, providers: list[ChatProvider]):
        if not providers:
            raise ValueError("no chat provider configured (set GEMINI_API_KEY or another key)")
        self.providers = providers
        self.name = "+".join(p.name for p in providers)

    def complete(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> Turn:
        last: Exception | None = None
        for p in self.providers:
            try:
                return p.complete(system, messages, tools)
            except ProviderError as e:
                if e.status is not None and e.status not in RETRYABLE:
                    raise
                log.warning("provider %s unavailable (%s), falling back", p.name, e)
                last = e
        raise last  # type: ignore[misc]


def _key(system: str, messages: list[dict], tools: list[ToolSpec]) -> str:
    canon = json.dumps(
        {
            "system": system,
            "messages": [
                {
                    k: (v if k != "tool_calls" else [(c.name, c.args) for c in v])
                    for k, v in m.items()
                    if k not in ("raw", "provider")
                }
                for m in messages
            ],
            "tools": sorted(t.name for t in tools),
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(canon.encode()).hexdigest()[:24]


class CassetteMiss(KeyError):
    pass


class RecordingChat:
    """Wraps a live provider and appends every exchange to a JSONL cassette."""

    def __init__(self, inner: ChatProvider, path: Path):
        self.inner, self.path, self.name = inner, Path(path), f"record({inner.name})"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def complete(self, system, messages, tools) -> Turn:
        turn = self.inner.complete(system, messages, tools)
        rec = {
            "key": _key(system, messages, tools),
            "text": turn.text,
            "provider": turn.provider,
            "tool_calls": [c.__dict__ for c in turn.tool_calls],
            "raw": turn.raw,
            "usage": turn.usage,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return turn


class ReplayChat:
    """Serves recorded turns by request hash. A miss is an error, never a made-up answer."""

    name = "replay"

    def __init__(self, path: Path):
        self.turns: dict[str, dict] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                self.turns[rec["key"]] = rec

    def complete(self, system, messages, tools) -> Turn:
        k = _key(system, messages, tools)
        if k not in self.turns:
            raise CassetteMiss(f"no recorded answer for request {k}: re-record the cassette")
        r = self.turns[k]
        return Turn(
            text=r["text"],
            tool_calls=[ToolCall(**c) for c in r["tool_calls"]],
            raw=r["raw"],
            provider=r["provider"],
            usage=r.get("usage", {}),
        )
