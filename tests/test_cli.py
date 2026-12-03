import json

from typer.testing import CliRunner

from conftest import SAMPLE_DIR
from reqrag.cli import app

runner = CliRunner()
TRANSCRIPT = str(SAMPLE_DIR / "synthetic_meeting_transcript.txt")
BRIEF = str(SAMPLE_DIR / "synthetic_brief.pdf")


def test_lint_command():
    bad = runner.invoke(app, ["lint", "The portal should be fast."])
    assert bad.exit_code == 1
    assert "MISSING_SHALL" in bad.output and "AMBIGUOUS_TERM" in bad.output
    good = runner.invoke(app, ["lint", "The system shall respond within 2 seconds.", "--nfr"])
    assert good.exit_code == 0 and "OK" in good.output


def test_generate_command(tmp_path):
    result = runner.invoke(
        app,
        ["generate", BRIEF, TRANSCRIPT, "--provider", "heuristic", "--out", str(tmp_path),
         "--format", "md,json", "--no-ocr"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "functional" in result.output
    data = json.loads((tmp_path / "requirements.json").read_text(encoding="utf-8"))
    assert data["metadata"]["provider"] == "heuristic"
    assert (tmp_path / "requirements.md").exists()


def test_generate_rejects_unknown_format(tmp_path):
    result = runner.invoke(app, ["generate", TRANSCRIPT, "--format", "pdf", "--out", str(tmp_path)])
    assert result.exit_code != 0


def test_ingest_and_search(tmp_path):
    index = tmp_path / "idx"
    ingested = runner.invoke(app, ["ingest", TRANSCRIPT, "--index-dir", str(index)])
    assert ingested.exit_code == 0, ingested.output
    assert (index / "manifest.json").exists()
    found = runner.invoke(
        app, ["search", "how long until a session times out", "--index-dir", str(index), "-k", "1"]
    )
    assert found.exit_code == 0
    assert "synthetic_meeting_transcript" in found.output


def test_search_without_index(tmp_path):
    result = runner.invoke(app, ["search", "x", "--index-dir", str(tmp_path / "missing")])
    assert result.exit_code == 1
