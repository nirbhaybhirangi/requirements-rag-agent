"""Text embedders.

* :class:`HashingEmbedder` - deterministic feature hashing in numpy. No model download,
  no network; the default and the one used in tests. It captures lexical overlap
  (stemmed words, word bigrams and character trigrams), not meaning.
* :class:`SentenceTransformerEmbedder` - ``all-MiniLM-L6-v2`` via sentence-transformers
  (optional extra ``[embeddings]``) for real semantic similarity.

Every embedder returns float32, L2-normalised rows, so inner product == cosine similarity.
"""

from __future__ import annotations

import logging
import zlib
from collections.abc import Sequence
from itertools import pairwise
from typing import Protocol, runtime_checkable

import numpy as np

from .config import get_setting
from .textutils import tokenize

logger = logging.getLogger(__name__)


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dim), float32, L2-normalised rows."""
        ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Signed feature hashing of words, word bigrams and character trigrams.

    Each feature is hashed with CRC32 (stable across runs, unlike Python's ``hash``) into
    one of ``dim`` buckets; a second hash bit picks the sign to reduce collision bias.
    Counts are dampened with ``1 + log(tf)`` before L2 normalisation.
    """

    def __init__(self, dim: int = 1024, char_ngrams: int = 3, char_weight: float = 0.4):
        if dim < 16:
            raise ValueError("dim must be at least 16")
        self.dim = dim
        self.char_ngrams = char_ngrams
        self.char_weight = char_weight
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> dict[str, float]:
        words = tokenize(text)
        feats: dict[str, float] = {}
        for word in words:
            feats["w:" + word] = feats.get("w:" + word, 0.0) + 1.0
            padded = f"<{word}>"
            for i in range(len(padded) - self.char_ngrams + 1):
                key = "c:" + padded[i : i + self.char_ngrams]
                feats[key] = feats.get(key, 0.0) + self.char_weight
        for a, b in pairwise(words):
            key = f"b:{a}_{b}"
            feats[key] = feats.get(key, 0.0) + 1.0
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, count in self._features(text).items():
                h = zlib.crc32(feature.encode("utf-8"))
                sign = 1.0 if (h >> 31) & 1 == 0 else -1.0
                matrix[row, h % self.dim] += sign * (1.0 + np.log(count) if count >= 1 else count)
        return _normalize(matrix)


class SentenceTransformerEmbedder:
    """Wrapper around sentence-transformers (install with ``pip install -e '.[embeddings]'``)."""

    def __init__(self, model_name: str | None = None, device: str = "cpu", batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "SentenceTransformerEmbedder needs the [embeddings] extra: "
                "pip install -e '.[embeddings]'"
            ) from exc
        self.model_name = model_name or get_setting("REQRAG_ST_MODEL") or ""
        self._model = SentenceTransformer(self.model_name, device=device)
        self.batch_size = batch_size
        get_dim = getattr(self._model, "get_embedding_dimension", None) or (
            self._model.get_sentence_embedding_dimension
        )
        self.dim = int(get_dim())
        self.name = f"st:{self.model_name}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32).reshape(len(texts), self.dim)


def get_embedder(name: str | None = None) -> Embedder:
    """Build an embedder by name: ``hashing`` (default) or ``sentence-transformers``."""
    choice = (name or get_setting("REQRAG_EMBEDDER") or "hashing").lower()
    if choice in {"hashing", "hash"}:
        return HashingEmbedder()
    if choice in {"sentence-transformers", "st", "minilm"}:
        return SentenceTransformerEmbedder()
    if choice.startswith("st:"):
        return SentenceTransformerEmbedder(choice[3:])
    raise ValueError(f"Unknown embedder {name!r}; use 'hashing' or 'sentence-transformers'")


def embedder_from_name(stored_name: str) -> Embedder:
    """Recreate the embedder recorded in a saved index manifest."""
    if stored_name.startswith("hashing-"):
        return HashingEmbedder(dim=int(stored_name.split("-", 1)[1]))
    if stored_name.startswith("st:"):
        return SentenceTransformerEmbedder(stored_name[3:])
    raise ValueError(f"Cannot recreate embedder {stored_name!r}")
