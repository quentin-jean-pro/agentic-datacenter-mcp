"""Per-tenant semantic memory of past operations, in DuckDB.

* Isolation: every query is filtered by tenant *and* embedding space.
* Relevance gate: only memories with cosine distance below a threshold are returned; if
  nothing is close enough, nothing is injected into the prompt (no context pollution).
* Space safety: inserting a vector whose space/dimension differs from the provider's is
  refused; `reindex` re-embeds the texts into a new space explicitly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import duckdb
import numpy as np

from dcagent.agent.embeddings import EmbeddingProvider

MAX_COSINE_DISTANCE = 0.40


@dataclass
class Memory:
    text: str
    distance: float
    created: float


class MemoryStore:
    def __init__(self, path: str = ":memory:"):
        self.db = duckdb.connect(path)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                tenant VARCHAR, space VARCHAR, dim INTEGER, text VARCHAR, vec FLOAT[], created DOUBLE)
        """)

    def add(self, tenant: str, text: str, emb: EmbeddingProvider) -> None:
        v = emb.embed([text], task="document")[0]
        if v.shape[0] != emb.dim:
            raise ValueError(f"vector dim {v.shape[0]} does not match space {emb.space}")
        self.db.execute(
            "INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?)",
            [tenant, emb.space, emb.dim, text, v.tolist(), time.time()],
        )

    def search(
        self,
        tenant: str,
        query: str,
        emb: EmbeddingProvider,
        k: int = 3,
        max_distance: float = MAX_COSINE_DISTANCE,
    ) -> list[Memory]:
        rows = self.db.execute(
            "SELECT text, vec, created FROM memories WHERE tenant=? AND space=?",
            [tenant, emb.space],
        ).fetchall()
        if not rows:
            return []
        q = emb.embed([query], task="query")[0]
        mat = np.array([r[1] for r in rows], dtype=np.float32)
        dist = 1.0 - mat @ q  # vectors are unit-norm
        order = np.argsort(dist)[:k]
        return [
            Memory(rows[i][0], float(dist[i]), rows[i][2]) for i in order if dist[i] < max_distance
        ]

    def spaces(self) -> dict[str, int]:
        return dict(
            self.db.execute("SELECT space, count(*) FROM memories GROUP BY space").fetchall()
        )

    def reindex(self, emb: EmbeddingProvider, batch: int = 32) -> int:
        """Re-embed every distinct (tenant, text) into `emb`'s space; old spaces are kept until
        dropped explicitly, so a rollback is possible."""
        rows = self.db.execute(
            "SELECT DISTINCT tenant, text FROM memories WHERE space<>?", [emb.space]
        ).fetchall()
        for i in range(0, len(rows), batch):
            chunk = rows[i : i + batch]
            vecs = emb.embed([t for _, t in chunk], task="document")
            for (tenant, text), v in zip(chunk, vecs, strict=True):
                self.db.execute(
                    "INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?)",
                    [tenant, emb.space, emb.dim, text, v.tolist(), time.time()],
                )
        return len(rows)

    def drop_space(self, space: str) -> None:
        self.db.execute("DELETE FROM memories WHERE space=?", [space])
