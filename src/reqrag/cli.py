"""Command-line interface: ``reqrag ingest | search | generate | lint``."""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from .config import get_setting
from .embeddings import embedder_from_name, get_embedder
from .export import FORMATS, export
from .ingest.ocr import PreprocessConfig
from .pipeline import PipelineConfig, ingest, run_pipeline
from .providers import PROVIDERS, ProviderError
from .quality import lint_statement
from .retrieval import MODES, Retriever, build_store
from .store import VectorStore

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Turn unstructured and scanned documents into structured, traceable requirements.",
)


def _index_dir(value: Path | None) -> Path:
    return value or Path(get_setting("REQRAG_INDEX_DIR") or ".reqrag")


def _config(no_ocr: bool, no_preprocess: bool, dpi: int) -> PipelineConfig:
    preprocess = PreprocessConfig.disabled() if no_preprocess else PreprocessConfig()
    return PipelineConfig(ocr=not no_ocr, preprocess=preprocess, dpi=dpi)


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Show progress logs.")):
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command("ingest")
def ingest_cmd(
    paths: list[Path] = typer.Argument(..., help="Files or directories to index."),
    index_dir: Path | None = typer.Option(None, "--index-dir", help="Where to save the index."),
    embedder: str | None = typer.Option(None, help="hashing (default) or sentence-transformers."),
    no_ocr: bool = typer.Option(False, "--no-ocr", help="Skip scanned pages instead of OCR."),
    no_preprocess: bool = typer.Option(False, "--no-preprocess", help="Raw renders to OCR."),
    dpi: int = typer.Option(300, help="Render resolution for scanned PDF pages."),
):
    """Load, OCR and chunk documents, then build and save a vector index."""
    documents, chunks = ingest(paths, _config(no_ocr, no_preprocess, dpi))
    emb = get_embedder(embedder)
    target = build_store(chunks, emb).save(_index_dir(index_dir))
    for doc in documents:
        ocr = f", OCR pages {doc.ocr_pages}" if doc.ocr_pages else ""
        typer.echo(f"{doc.doc_id}: {len(doc.pages)} page(s){ocr}")
    typer.echo(f"Indexed {len(chunks)} chunks with {emb.name} into {target}")


@app.command("search")
def search_cmd(
    query: str = typer.Argument(..., help="Natural-language query."),
    index_dir: Path | None = typer.Option(None, "--index-dir"),
    k: int = typer.Option(5, "--top-k", "-k", min=1),
    mode: str = typer.Option("hybrid", help=f"One of {', '.join(MODES)}."),
):
    """Search a saved index and print the best matching chunks."""
    try:
        store = VectorStore.load(_index_dir(index_dir))
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    retriever = Retriever(store, embedder_from_name(store.embedder_name), mode=mode)
    for rank, hit in enumerate(retriever.search(query, k=k), start=1):
        c = hit.chunk
        preview = " ".join(c.text.split())[:160]
        typer.echo(
            f"{rank}. [{c.chunk_id}] {c.doc_id} p{c.page} score={hit.score:.4f}\n   {preview}"
        )


@app.command("generate")
def generate_cmd(
    paths: list[Path] = typer.Argument(..., help="Files or directories to analyse."),
    provider: str | None = typer.Option(
        None, "--provider", "-p", help=f"{' | '.join(PROVIDERS)} (default: $REQRAG_PROVIDER)."
    ),
    out: Path = typer.Option(Path("out"), "--out", "-o", help="Output directory."),
    fmt: str = typer.Option("md,csv,json,docx", "--format", "-f", help="Comma-separated formats."),
    embedder: str | None = typer.Option(None, help="hashing (default) or sentence-transformers."),
    mode: str = typer.Option("auto", help="auto | full | themed (retrieval per theme)."),
    top_k: int = typer.Option(8, "--top-k", min=1, help="Chunks per theme in themed mode."),
    no_ocr: bool = typer.Option(False, "--no-ocr"),
    no_preprocess: bool = typer.Option(False, "--no-preprocess"),
    dpi: int = typer.Option(300),
):
    """Extract requirements and write them in the requested formats."""
    formats = [f.strip() for f in fmt.split(",") if f.strip()]
    unknown = [f for f in formats if f not in FORMATS]
    if unknown:
        raise typer.BadParameter(f"unknown format(s) {unknown}; choose from {FORMATS}")
    config = _config(no_ocr, no_preprocess, dpi)
    config.mode, config.top_k = mode, top_k
    try:
        result = run_pipeline(paths, provider, get_embedder(embedder), config)
    except (ProviderError, FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    rs = result.requirement_set
    written = export(rs, out, formats)
    flagged = sum(1 for r in rs.requirements if r.quality_warnings)
    typer.echo(
        f"{len(rs.functional)} functional and {len(rs.non_functional)} non-functional "
        f"requirements from {len(result.documents)} document(s); {flagged} with lint warnings."
    )
    for path in written:
        typer.echo(f"  wrote {path}")


@app.command("lint")
def lint_cmd(
    statement: str = typer.Argument(..., help="A requirement statement to check."),
    nfr: bool = typer.Option(False, "--nfr", help="Treat it as non-functional (verifiability)."),
):
    """Lint one requirement statement against the 29148-inspired rules."""
    warnings = lint_statement(statement, "non_functional" if nfr else None)
    if not warnings:
        typer.echo("OK: no issues found.")
        return
    for w in warnings:
        typer.echo(f"{w.code}: {w.message}")
    raise typer.Exit(1)


if __name__ == "__main__":  # pragma: no cover
    app()
