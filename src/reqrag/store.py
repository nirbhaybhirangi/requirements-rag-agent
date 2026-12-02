"""Vector store: FAISS ``IndexFlatIP`` on normalised vectors, numpy fallback.

On disk a store is a directory with:

* ``manifest.json`` - embedder name, dimension, backend, chunk count
* ``chunks.jsonl``  - one chunk (text + metadata) per line, in index order
* ``index.faiss``   - the FAISS index (FAISS backend), or
* ``vectors.npy``   - the raw matrix (numpy backend)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .chunking import Chunk

logger = logging.getLogger(__name__)

try:  # faiss is a core dependency, but keep working if its wheel is unavailable
    import faiss  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - exercised only on platforms without wheels
    faiss = None


def faiss_available() -> bool:
    return faiss is not None


class VectorStore:
    def __init__(self, dim: int, embedder_name: str = "unknown", backend: str = "auto"):
        if backend not in {"auto", "faiss", "numpy"}:
            raise ValueError("backend must be 'auto', 'faiss' or 'numpy'")
        if backend == "faiss" and faiss is None:
            raise ImportError("faiss-cpu is not installed; use backend='numpy'")
        self.backend = "faiss" if backend in {"auto", "faiss"} and faiss is not None else "numpy"
        self.dim = dim
        self.embedder_name = embedder_name
        self.chunks: list[Chunk] = []
        self._matrix = np.zeros((0, dim), dtype=np.float32)
        self._index = faiss.IndexFlatIP(dim) if self.backend == "faiss" else None

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if len(vectors) != len(chunks):
            raise ValueError("vectors and chunks must have the same length")
        if self._index is not None:
            self._index.add(vectors)
        else:
            self._matrix = np.vstack([self._matrix, vectors])
        self.chunks.extend(chunks)

    def search(self, query: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the ``k`` most similar chunks with their cosine similarity."""
        if not self.chunks:
            return []
        k = min(k, len(self.chunks))
        query = np.ascontiguousarray(query, dtype=np.float32).reshape(1, self.dim)
        if self._index is not None:
            scores, ids = self._index.search(query, k)
            pairs = zip(ids[0].tolist(), scores[0].tolist(), strict=True)
        else:
            sims = self._matrix @ query[0]
            order = np.argsort(-sims, kind="stable")[:k]
            pairs = ((int(i), float(sims[i])) for i in order)
        return [(self.chunks[i], float(score)) for i, score in pairs if i >= 0]

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for stale in ("index.faiss", "vectors.npy"):
            (directory / stale).unlink(missing_ok=True)
        if self._index is not None:
            faiss.write_index(self._index, str(directory / "index.faiss"))
        else:
            np.save(directory / "vectors.npy", self._matrix)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        manifest = {
            "embedder": self.embedder_name,
            "dim": self.dim,
            "backend": self.backend,
            "chunks": len(self.chunks),
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        logger.info("Saved %d chunks to %s (%s)", len(self.chunks), directory, self.backend)
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> VectorStore:
        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"No index found in {directory}. Build one first with `reqrag ingest <files>`."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        chunks = [
            Chunk.from_dict(json.loads(line))
            for line in (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        dim = int(manifest["dim"])
        faiss_file = directory / "index.faiss"
        if faiss_file.is_file():
            if faiss is None:
                raise ImportError(f"{faiss_file} needs faiss-cpu to load")
            store = cls(dim, manifest["embedder"], backend="faiss")
            store._index = faiss.read_index(str(faiss_file))
        else:
            store = cls(dim, manifest["embedder"], backend="numpy")
            store._matrix = np.load(directory / "vectors.npy").astype(np.float32)
        store.chunks = chunks
        if store._index is not None and store._index.ntotal != len(chunks):
            raise ValueError("index.faiss and chunks.jsonl are out of sync")
        return store
