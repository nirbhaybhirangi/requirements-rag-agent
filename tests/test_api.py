import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient  # noqa: E402

from conftest import SAMPLE_DIR  # noqa: E402
from reqrag.api import create_app  # noqa: E402
from reqrag.chunking import Chunk  # noqa: E402
from reqrag.embeddings import HashingEmbedder  # noqa: E402
from reqrag.retrieval import build_store  # noqa: E402

TRANSCRIPT = SAMPLE_DIR / "synthetic_meeting_transcript.txt"


@pytest.fixture
def index_dir(tmp_path):
    texts = ["Sessions must time out after 15 minutes.", "Patients book appointments online."]
    chunks = [Chunk(f"d-p1-c{i}", "d", 1, t, 0, len(t)) for i, t in enumerate(texts, 1)]
    build_store(chunks, HashingEmbedder()).save(tmp_path / "idx")
    return str(tmp_path / "idx")


def test_health(index_dir):
    body = TestClient(create_app(index_dir)).get("/health").json()
    assert body["status"] == "ok" and "tesseract" in body


def test_generate_from_upload(index_dir):
    client = TestClient(create_app(index_dir))
    with TRANSCRIPT.open("rb") as fh:
        response = client.post(
            "/generate",
            files={"files": (TRANSCRIPT.name, fh, "text/plain")},
            data={"provider": "heuristic"},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["metadata"]["provider"] == "heuristic"
    assert any(r["id"] == "NFR-001" for r in body["requirements"])


def test_generate_rejects_bad_input(index_dir):
    client = TestClient(create_app(index_dir))
    bad_type = client.post("/generate", files={"files": ("x.exe", b"MZ", "application/octet-stream")})
    assert bad_type.status_code == 415
    bad_provider = client.post(
        "/generate", files={"files": ("a.txt", b"Users must log in.", "text/plain")},
        data={"provider": "gpt"},
    )  # fmt: skip
    assert bad_provider.status_code == 422


def test_search(index_dir, tmp_path):
    client = TestClient(create_app(index_dir))
    hits = client.post("/search", json={"query": "session timeout", "k": 1}).json()
    assert hits[0]["chunk_id"] == "d-p1-c1"
    missing = TestClient(create_app(str(tmp_path / "none"))).post("/search", json={"query": "x"})
    assert missing.status_code == 404
