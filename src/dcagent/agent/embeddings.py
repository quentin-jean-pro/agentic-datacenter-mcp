"""Embedding providers with an explicit *embedding space* identity.

A vector is only comparable to vectors from the same model at the same dimension. Every
provider exposes `space` = "<provider>/<model>@<dim>"; the memory store records it with each
vector and only ever compares within one space. Consequences, by design:
  * switching provider/model never silently mixes spaces -- it requires `reindex`;
  * there is NO fallback between embedding providers (unlike chat): if the configured one is
    down, memory degrades to "unavailable" instead of writing incomparable vectors.
All vectors are L2-normalised (required for truncated Gemini/Matryoshka dimensions).
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import httpx
import numpy as np
from pydantic import SecretStr

from dcagent.agent.llm import _post_with_retry


class EmbeddingProvider(Protocol):
    space: str
    dim: int

    def embed(self, texts: list[str], task: str = "document") -> np.ndarray: ...


def _normalise(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(n == 0, 1, n)


class GeminiEmbeddings:
    def __init__(
        self,
        api_key: SecretStr,
        model: str = "gemini-embedding-001",
        dim: int = 768,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    ):
        self.model, self.dim, self.base = model, dim, base_url
        self.space = f"gemini/{model}@{dim}"
        self.client = httpx.Client(
            timeout=30, headers={"x-goog-api-key": api_key.get_secret_value()}
        )

    def embed(self, texts: list[str], task: str = "document") -> np.ndarray:
        task_type = "RETRIEVAL_QUERY" if task == "query" else "RETRIEVAL_DOCUMENT"
        body = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task_type,
                    "outputDimensionality": self.dim,
                }
                for t in texts
            ]
        }
        data = _post_with_retry(
            self.client,
            "gemini-embed",
            f"{self.base}/models/{self.model}:batchEmbedContents",
            json=body,
        )
        return _normalise(np.array([e["values"] for e in data["embeddings"]], dtype=np.float32))


class OpenAICompatEmbeddings:
    """OpenAI /embeddings format. `dim=None` means the model's native size (e.g. mistral-embed
    is fixed at 1024); when given, it is sent as `dimensions` (OpenAI v3 models)."""

    def __init__(
        self,
        provider: str,
        base_url: str,
        model: str,
        native_dim: int,
        api_key: SecretStr | None = None,
        dim: int | None = None,
    ):
        self.model, self.base = model, base_url.rstrip("/")
        self.dim = dim or native_dim
        self.space = f"{provider}/{model}@{self.dim}"
        self._send_dim = dim is not None
        headers = {"Authorization": f"Bearer {api_key.get_secret_value()}"} if api_key else {}
        self.client = httpx.Client(timeout=30, headers=headers)
        self.provider = provider

    def embed(self, texts: list[str], task: str = "document") -> np.ndarray:
        body: dict = {"model": self.model, "input": texts}
        if self._send_dim:
            body["dimensions"] = self.dim
        data = _post_with_retry(
            self.client, f"{self.provider}-embed", f"{self.base}/embeddings", json=body
        )
        vecs = np.array(
            [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])],
            dtype=np.float32,
        )
        if vecs.shape[1] != self.dim:
            raise ValueError(f"{self.space}: provider returned dim {vecs.shape[1]}")
        return _normalise(vecs)


class HashingEmbeddings:
    """Deterministic, offline, *lexical* embeddings (feature hashing of word uni/bi-grams).
    Not semantic -- used for tests and as an explicit 'no API key' mode, never mixed with a
    real model thanks to its distinct space id."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.space = f"local/hashing-v1@{dim}"

    def embed(self, texts: list[str], task: str = "document") -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = re.findall(r"[a-z0-9\-]+", t.lower())
            for g in toks + [a + " " + b for a, b in zip(toks, toks[1:], strict=False)]:
                h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalise(out)
