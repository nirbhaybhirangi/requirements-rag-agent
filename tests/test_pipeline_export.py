import csv
import json

import pytest

from conftest import SAMPLE_DIR
from reqrag.chunking import Chunk
from reqrag.export import export, to_markdown, traceability_rows
from reqrag.pipeline import PipelineConfig, dedupe, generate, run_pipeline
from reqrag.providers import HeuristicProvider
from reqrag.retrieval import Retriever, build_store
from reqrag.embeddings import HashingEmbedder
from reqrag.schema import Requirement, RequirementSet, RunMetadata, SourceRef

TRANSCRIPT = SAMPLE_DIR / "synthetic_meeting_transcript.txt"
BRIEF = SAMPLE_DIR / "synthetic_brief.pdf"


@pytest.fixture(scope="module")
def sample_result():
    return run_pipeline([BRIEF, TRANSCRIPT], "heuristic", config=PipelineConfig(ocr=False))


def test_pipeline_on_samples(sample_result):
    rs = sample_result.requirement_set
    assert len(rs.functional) >= 10 and len(rs.non_functional) >= 10
    assert [r.id for r in rs.functional][:3] == ["FR-001", "FR-002", "FR-003"]
    assert all(r.source_refs for r in rs.requirements)
    assert {s.doc_id for s in rs.metadata.sources} == {"synthetic_brief", "synthetic_meeting_transcript"}
    fast = next(r for r in rs.requirements if "fast" in r.statement)
    assert {"AMBIGUOUS_TERM", "UNVERIFIABLE"} <= {w.code for w in fast.quality_warnings}
    assert "generation mode: full" in rs.metadata.notes


def make_req(rid, statement, chunk_id="d-p1-c1", priority="Should"):
    return Requirement(
        id=rid,
        type="functional",
        statement=statement,
        priority=priority,
        source_refs=[SourceRef(doc="d", page=1, chunk_id=chunk_id, quote=statement)],
    )


def test_dedupe_merges_sources_and_keeps_strongest_priority():
    reqs = [
        make_req("FR-001", "The system shall export reports to CSV."),
        make_req("FR-002", "The system shall export reports to CSV.", "d-p2-c3", "Must"),
        make_req("FR-003", "The system shall print the day list."),
    ]
    merged = dedupe(reqs)
    assert len(merged) == 2
    assert merged[0].priority.value == "Must"
    assert [r.chunk_id for r in merged[0].source_refs] == ["d-p1-c1", "d-p2-c3"]


class RecordingProvider:
    name = "recording"
    model = None
    needs_full_context = False

    def __init__(self):
        self.calls = []

    def generate_requirements(self, context_chunks, instructions=""):
        self.calls.append((list(context_chunks), instructions))
        return RequirementSet(metadata=RunMetadata(provider=self.name))


def test_themed_mode_retrieves_context_per_theme():
    chunks = [
        Chunk(f"d-p1-c{i}", "d", 1, text, 0, len(text))
        for i, text in enumerate(
            ["Pages must load in 2 seconds.", "Data must be encrypted.", "Patients book online."]
        )
    ]
    retriever = Retriever(build_store(chunks, HashingEmbedder()), HashingEmbedder())
    provider = RecordingProvider()
    _, notes = generate(chunks, provider, retriever, PipelineConfig(mode="themed", top_k=2))
    assert len(provider.calls) == 8
    assert all(len(ctx) == 2 for ctx, _ in provider.calls)
    assert notes[0] == "generation mode: themed"
    _, notes = generate(chunks, RecordingProvider(), retriever, PipelineConfig())
    assert notes[0] == "generation mode: full"  # small document


def test_exports(sample_result, tmp_path):
    rs = sample_result.requirement_set
    paths = export(rs, tmp_path, ["md", "csv", "json", "docx"])
    names = sorted(p.name for p in paths)
    assert names == [
        "requirements.csv",
        "requirements.docx",
        "requirements.json",
        "requirements.md",
        "traceability.csv",
    ]
    md = (tmp_path / "requirements.md").read_text(encoding="utf-8")
    assert "## Functional requirements" in md and "## Traceability matrix" in md
    assert "| FR-001 |" in md
    rows = list(csv.DictReader((tmp_path / "requirements.csv").open(encoding="utf-8")))
    assert len(rows) == len(rs.requirements)
    trace = list(csv.DictReader((tmp_path / "traceability.csv").open(encoding="utf-8")))
    assert len(trace) == len(traceability_rows(rs))
    data = json.loads((tmp_path / "requirements.json").read_text(encoding="utf-8"))
    assert RequirementSet.model_validate(data).requirements == rs.requirements

    import docx

    document = docx.Document(str(tmp_path / "requirements.docx"))
    assert len(document.tables) == 3
    with pytest.raises(ValueError):
        export(rs, tmp_path, ["pdf"])


def test_markdown_escapes_pipes():
    req = make_req("FR-001", "The system shall accept A | B inputs.")
    md = to_markdown(RequirementSet(requirements=[req], metadata=RunMetadata(provider="x")))
    assert "A \\| B" in md
