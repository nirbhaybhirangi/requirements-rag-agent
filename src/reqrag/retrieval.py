"""Top-k retrieval: dense (vector store), sparse (BM25) or hybrid via reciprocal rank fusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .embeddings import Embedder
from .store import VectorStore
from .textutils import tokenize

MODES = ("dense", "bm25", "hybrid")


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    """Combine ranked id lists: score(d) = sum over lists of 1 / (k + rank(d)), rank from 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        mode: str = "hybrid",
        rrf_k: int = 60,
        candidate_pool: int = 20,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.store = store
        self.embedder = embedder
        self.mode = mode
        self.rrf_k = rrf_k
        self.candidate_pool = candidate_pool
        self._by_id = {c.chunk_id: c for c in store.chunks}
        corpus = [tokenize(c.text) or ["_empty_"] for c in store.chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def _dense(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        return self.store.search(self.embedder.embed([query])[0], k)

    def _sparse(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [(self.store.chunks[i], float(scores[i])) for i in order]

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if not self.store.chunks:
            return []
        if self.mode == "dense":
            return [
                RetrievedChunk(c, s, {"dense": r})
                for r, (c, s) in enumerate(self._dense(query, k), 1)
            ]
        if self.mode == "bm25":
            return [
                RetrievedChunk(c, s, {"bm25": r})
                for r, (c, s) in enumerate(self._sparse(query, k), 1)
            ]
        pool = max(k, self.candidate_pool)
        dense = [c.chunk_id for c, _ in self._dense(query, pool)]
        sparse = [c.chunk_id for c, _ in self._sparse(query, pool)]
        fused = reciprocal_rank_fusion([dense, sparse], k=self.rrf_k)
        ordered = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]
        results = []
        for cid in ordered:
            ranks = {}
            if cid in dense:
                ranks["dense"] = dense.index(cid) + 1
            if cid in sparse:
                ranks["bm25"] = sparse.index(cid) + 1
            results.append(RetrievedChunk(self._by_id[cid], fused[cid], ranks))
        return results


def build_store(chunks: list[Chunk], embedder: Embedder, backend: str = "auto") -> VectorStore:
    store = VectorStore(embedder.dim, embedder.name, backend=backend)
    if chunks:
        store.add(embedder.embed([c.text for c in chunks]), chunks)
    return store
