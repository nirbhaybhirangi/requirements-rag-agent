import numpy as np
import pytest

from reqrag.chunking import Chunk
from reqrag.embeddings import HashingEmbedder, embedder_from_name, get_embedder
from reqrag.retrieval import Retriever, build_store, reciprocal_rank_fusion
from reqrag.store import VectorStore, faiss_available
from reqrag.textutils import stem, tokenize

TEXTS = [
    "Patients must be able to book appointments online from their phone.",
    "All patient records must be encrypted at rest and access must be logged.",
    "Search results should load within 2 seconds for 95% of requests.",
    "Receptionists need to reschedule appointments when a doctor is unavailable.",
    "The clinic currently uses a paper register at the front desk.",
]


def make_chunks() -> list[Chunk]:
    return [
        Chunk(f"doc-p1-c{i}", "doc", 1, text, 0, len(text)) for i, text in enumerate(TEXTS, 1)
    ]


def test_tokenize_and_stem():
    assert stem("bookings") == "book"
    assert stem("booked") == "book"
    assert stem("policies") == "policy"
    assert tokenize("The Portal is booking 99.5% uptime") == ["portal", "book", "99.5%", "uptime"]


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder(dim=256)
    a = emb.embed(TEXTS)
    b = HashingEmbedder(dim=256).embed(TEXTS)
    assert a.shape == (5, 256) and a.dtype == np.float32
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, rtol=1e-5)


def test_hashing_embedder_similarity_tracks_overlap():
    emb = HashingEmbedder()
    q, close, far = emb.embed(
        ["book an appointment online", "Patients book appointments online", "encrypt data at rest"]
    )
    assert q @ close > q @ far


def test_hashing_embedder_handles_empty_text():
    vec = HashingEmbedder(dim=64).embed([""])
    assert vec.shape == (1, 64) and not np.isnan(vec).any()


def test_get_embedder_names():
    assert get_embedder("hashing").name == "hashing-1024"
    assert embedder_from_name("hashing-512").dim == 512
    with pytest.raises(ValueError):
        get_embedder("word2vec")


@pytest.mark.parametrize("backend", ["numpy", "faiss"])
def test_store_search_save_load(tmp_path, backend):
    if backend == "faiss" and not faiss_available():
        pytest.skip("faiss-cpu not installed")
    emb = HashingEmbedder(dim=256)
    store = build_store(make_chunks(), emb, backend=backend)
    assert store.backend == backend
    query = emb.embed(["encrypted patient records"])[0]
    top = store.search(query, k=2)
    assert top[0][0].chunk_id == "doc-p1-c2"
    assert top[0][1] >= top[1][1]

    store.save(tmp_path / "idx")
    loaded = VectorStore.load(tmp_path / "idx")
    assert loaded.backend == backend
    assert len(loaded) == 5
    assert loaded.search(query, k=1)[0][0].chunk_id == "doc-p1-c2"


def test_store_validation_and_missing_index(tmp_path):
    store = VectorStore(8, backend="numpy")
    assert store.search(np.zeros(8, np.float32)) == []
    with pytest.raises(ValueError):
        store.add(np.zeros((2, 4), np.float32), make_chunks()[:2])
    with pytest.raises(ValueError):
        store.add(np.zeros((1, 8), np.float32), make_chunks()[:2])
    with pytest.raises(FileNotFoundError, match="reqrag ingest"):
        VectorStore.load(tmp_path / "nothing")


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused["a"] == pytest.approx(fused["b"])
    assert fused["a"] > fused["c"] > 0
    assert fused["c"] == pytest.approx(fused["d"])


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_retriever_modes(mode):
    store = build_store(make_chunks(), HashingEmbedder(), backend="numpy")
    retriever = Retriever(store, HashingEmbedder(), mode=mode)
    results = retriever.search("reschedule appointment doctor unavailable", k=3)
    assert len(results) == 3
    assert results[0].chunk.chunk_id == "doc-p1-c4"
    assert mode in results[0].ranks or mode == "hybrid"


def test_hybrid_reports_component_ranks():
    store = build_store(make_chunks(), HashingEmbedder(), backend="numpy")
    top = Retriever(store, HashingEmbedder(), mode="hybrid").search("encrypted records", k=1)[0]
    assert set(top.ranks) == {"dense", "bm25"}


def test_retriever_rejects_unknown_mode():
    store = build_store(make_chunks(), HashingEmbedder(), backend="numpy")
    with pytest.raises(ValueError):
        Retriever(store, HashingEmbedder(), mode="colbert")
