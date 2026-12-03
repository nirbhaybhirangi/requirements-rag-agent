"""Exporters: Markdown, CSV, JSON, DOCX and a requirement -> source traceability matrix."""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterable
from pathlib import Path

from .schema import Requirement, RequirementSet

logger = logging.getLogger(__name__)

FORMATS = ("md", "csv", "json", "docx")


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _warnings(req: Requirement) -> str:
    return ", ".join(sorted({w.code for w in req.quality_warnings})) or "-"


def traceability_rows(rs: RequirementSet) -> list[dict[str, str]]:
    rows = []
    for req in rs.requirements:
        for ref in req.source_refs:
            rows.append(
                {
                    "requirement_id": req.id,
                    "doc": ref.doc,
                    "page": str(ref.page),
                    "chunk_id": ref.chunk_id,
                    "quote": " ".join(ref.quote.split()),
                }
            )
    return rows


def to_markdown(rs: RequirementSet, title: str = "Software Requirements") -> str:
    meta = rs.metadata
    lines = [
        f"# {title}",
        "",
        f"Generated {meta.generated_at:%Y-%m-%d %H:%M} UTC by provider `{meta.provider}`"
        + (f" (model `{meta.model}`)" if meta.model else "")
        + f", embedder `{meta.embedder}`.",
        "",
        "Sources: "
        + ", ".join(
            f"`{s.doc_id}` ({s.pages} page(s)"
            + (
                f", OCR on pages {s.ocr_pages}, mean confidence {s.mean_ocr_confidence}"
                if s.ocr_pages
                else ""
            )
            + ")"
            for s in meta.sources
        ),
        "",
    ]
    groups = [
        ("Functional requirements", rs.functional),
        ("Non-functional requirements", rs.non_functional),
    ]
    for heading, reqs in groups:
        lines += [f"## {heading}", ""]
        if not reqs:
            lines += ["None found.", ""]
            continue
        lines += [
            "| ID | Category | Priority | Statement | Acceptance criteria | Confidence | Lint |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in reqs:
            criteria = "<br>".join(_cell(c) for c in r.acceptance_criteria) or "-"
            lines.append(
                f"| {r.id} | {r.category.value} | {r.priority.value} | {_cell(r.statement)} | "
                f"{criteria} | {r.confidence:.2f} | {_warnings(r)} |"
            )
        lines.append("")
    flagged = [r for r in rs.requirements if r.quality_warnings]
    lines += ["## Quality warnings", ""]
    if flagged:
        for r in flagged:
            for w in r.quality_warnings:
                lines.append(f"- **{r.id}** `{w.code}`: {w.message}")
    else:
        lines.append("No warnings.")
    lines += [
        "",
        "## Traceability matrix",
        "",
        "| Requirement | Document | Page | Chunk | Source quote |",
    ]
    lines.append("|---|---|---|---|---|")
    for row in traceability_rows(rs):
        lines.append(
            f"| {row['requirement_id']} | {row['doc']} | {row['page']} | {row['chunk_id']} | "
            f"{_cell(row['quote'])} |"
        )
    return "\n".join(lines) + "\n"


def write_csv(rs: RequirementSet, path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["id", "type", "category", "priority", "statement", "rationale",
             "acceptance_criteria", "confidence", "sources", "warnings"]
        )  # fmt: skip
        for r in rs.requirements:
            writer.writerow(
                [
                    r.id,
                    r.type.value,
                    r.category.value,
                    r.priority.value,
                    r.statement,
                    r.rationale,
                    " | ".join(r.acceptance_criteria),
                    f"{r.confidence:.2f}",
                    "; ".join(f"{s.doc} p{s.page} ({s.chunk_id})" for s in r.source_refs),
                    "; ".join(w.code for w in r.quality_warnings),
                ]
            )
    return path


def write_traceability_csv(rs: RequirementSet, path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["requirement_id", "doc", "page", "chunk_id", "quote"]
        )
        writer.writeheader()
        writer.writerows(traceability_rows(rs))
    return path


def write_docx(rs: RequirementSet, path: Path, title: str = "Software Requirements") -> Path:
    import docx

    document = docx.Document()
    document.add_heading(title, level=0)
    meta = rs.metadata
    document.add_paragraph(
        f"Generated {meta.generated_at:%Y-%m-%d %H:%M} UTC by provider '{meta.provider}'. "
        f"Sources: {', '.join(s.doc_id for s in meta.sources) or 'n/a'}."
    )
    for heading, reqs in (
        ("Functional requirements", rs.functional),
        ("Non-functional requirements", rs.non_functional),
    ):
        document.add_heading(heading, level=1)
        if not reqs:
            document.add_paragraph("None found.")
            continue
        table = document.add_table(rows=1, cols=5)
        table.style = "Light Grid Accent 1"
        for cell, name in zip(
            table.rows[0].cells,
            ["ID", "Priority", "Statement", "Acceptance criteria", "Lint"],
            strict=True,
        ):
            cell.text = name
        for r in reqs:
            cells = table.add_row().cells
            cells[0].text = r.id
            cells[1].text = r.priority.value
            cells[2].text = r.statement
            cells[3].text = "\n".join(r.acceptance_criteria) or "-"
            cells[4].text = _warnings(r)
    document.add_heading("Traceability matrix", level=1)
    table = document.add_table(rows=1, cols=4)
    table.style = "Light Grid Accent 1"
    for cell, name in zip(
        table.rows[0].cells, ["Requirement", "Document", "Page", "Quote"], strict=True
    ):
        cell.text = name
    for row in traceability_rows(rs):
        cells = table.add_row().cells
        cells[0].text, cells[1].text, cells[2].text, cells[3].text = (
            row["requirement_id"], row["doc"], row["page"], row["quote"],
        )  # fmt: skip
    document.save(str(path))
    return path


def export(
    rs: RequirementSet,
    out_dir: str | Path,
    formats: Iterable[str] = FORMATS,
    stem: str = "requirements",
) -> list[Path]:
    """Write the requested formats to ``out_dir`` and return the written paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        fmt = fmt.strip().lower()
        if fmt == "md":
            path = out / f"{stem}.md"
            path.write_text(to_markdown(rs), encoding="utf-8")
            written.append(path)
        elif fmt == "csv":
            written.append(write_csv(rs, out / f"{stem}.csv"))
            written.append(write_traceability_csv(rs, out / "traceability.csv"))
        elif fmt == "json":
            path = out / f"{stem}.json"
            path.write_text(rs.model_dump_json(indent=2), encoding="utf-8")
            written.append(path)
        elif fmt == "docx":
            written.append(write_docx(rs, out / f"{stem}.docx"))
        else:
            raise ValueError(f"Unknown export format {fmt!r}; choose from {', '.join(FORMATS)}")
    logger.info("Wrote %s", ", ".join(str(p) for p in written))
    return written
