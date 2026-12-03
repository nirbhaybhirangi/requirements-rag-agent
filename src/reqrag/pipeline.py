"""End-to-end pipeline: ingest -> chunk -> embed/index -> retrieve -> provider -> dedupe -> lint."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import Chunk, chunk_documents
from .config import get_int, get_setting
from .embeddings import Embedder, HashingEmbedder, get_embedder
from .ingest import Document, PreprocessConfig, TesseractOCR, find_tesseract, load_documents
from .providers import LLMProvider, assign_ids, get_provider
from .quality import lint_requirements
from .retrieval import Retriever, build_store
from .schema import PRIORITY_RANK, Requirement, RequirementSet, RunMetadata, SourceDocument
from .store import VectorStore

logger = logging.getLogger(__name__)

# Retrieval queries used in themed mode: one LLM call per theme with its top-k chunks.
THEMES: dict[str, str] = {
    "functional": "features users need: book, create, view, edit, cancel, search, upload, print",
    "performance": "performance response time seconds concurrent users load speed",
    "security": "security privacy encryption authentication login password access logging",
    "availability": "availability uptime reliability backup restore failure recovery",
    "usability": "usability accessibility language user-friendly design mobile",
    "compliance": "compliance regulation law data retention audit",
    "data": "reports export import data storage records history",
    "interface": "integration SMS email notifications gateway API third-party",
}


@dataclass
class PipelineConfig:
    max_chars: int = 600
    overlap_chars: int = 150
    top_k: int = 8
    retrieval_mode: str = "hybrid"
    mode: str = "auto"  # auto | full | themed
    small_doc_chars: int = 12000
    merge_threshold: float = 0.92
    duplicate_threshold: float = 0.85
    ocr: bool = True
    dpi: int = 300
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)


@dataclass
class PipelineResult:
    requirement_set: RequirementSet
    documents: list[Document]
    chunks: list[Chunk]
    store: VectorStore


def make_ocr(config: PipelineConfig) -> TesseractOCR | None:
    if not config.ocr:
        return None
    cmd = find_tesseract()
    if cmd is None:
        logger.warning("Tesseract not found; scanned pages and images cannot be read")
        return None
    lang = get_setting("REQRAG_OCR_LANG") or "eng"
    return TesseractOCR(cmd=cmd, lang=lang, preprocess_config=config.preprocess)


def ingest(
    paths: Iterable[str | Path], config: PipelineConfig | None = None
) -> tuple[list[Document], list[Chunk]]:
    config = config or PipelineConfig()
    dpi = config.dpi or get_int("REQRAG_OCR_DPI")
    documents = load_documents(paths, ocr=make_ocr(config), dpi=dpi)
    chunks = chunk_documents(documents, config.max_chars, config.overlap_chars)
    logger.info("Ingested %d document(s) into %d chunk(s)", len(documents), len(chunks))
    return documents, chunks


def dedupe(
    requirements: list[Requirement], embedder: Embedder | None = None, threshold: float = 0.92
) -> list[Requirement]:
    """Merge near-identical statements (cosine >= threshold): keep the first, union sources."""
    if len(requirements) < 2:
        return list(requirements)
    embedder = embedder or HashingEmbedder()
    vectors = embedder.embed([r.statement for r in requirements])
    kept: list[int] = []
    merged: dict[int, Requirement] = {}
    for i, req in enumerate(requirements):
        match = next(
            (
                k
                for k in kept
                if requirements[k].type == req.type and vectors[i] @ vectors[k] >= threshold
            ),
            None,
        )
        if match is None:
            kept.append(i)
            merged[i] = req.model_copy(deep=True)
            continue
        target = merged[match]
        known = {(r.chunk_id, r.quote) for r in target.source_refs}
        target.source_refs.extend(r for r in req.source_refs if (r.chunk_id, r.quote) not in known)
        if PRIORITY_RANK[req.priority] < PRIORITY_RANK[target.priority]:
            target.priority = req.priority
        target.confidence = max(target.confidence, req.confidence)
    return [merged[i] for i in kept]


def _order_by_source(requirements: list[Requirement], chunks: list[Chunk]) -> list[Requirement]:
    position = {c.chunk_id: i for i, c in enumerate(chunks)}

    def key(req: Requirement) -> tuple[int, int]:
        first = min((position.get(r.chunk_id, len(chunks)) for r in req.source_refs), default=0)
        return (0 if req.type.value == "functional" else 1, first)

    return sorted(requirements, key=key)


def generate(
    chunks: list[Chunk],
    provider: LLMProvider,
    retriever: Retriever | None = None,
    config: PipelineConfig | None = None,
) -> tuple[list[Requirement], list[str]]:
    """Call the provider in full-context or themed mode and collect raw requirements."""
    config = config or PipelineConfig()
    total_chars = sum(len(c.text) for c in chunks)
    mode = config.mode
    if mode == "auto":
        full = provider.needs_full_context or total_chars <= config.small_doc_chars
        mode = "full" if full else "themed"
    notes = [f"generation mode: {mode}"]
    if mode == "full" or retriever is None:
        result = provider.generate_requirements(chunks)
        return result.requirements, notes + result.metadata.notes
    collected: list[Requirement] = []
    for theme, query in THEMES.items():
        context = [hit.chunk for hit in retriever.search(query, k=config.top_k)]
        context.sort(key=lambda c: chunks.index(c))
        instructions = f"Extract the requirements related to: {theme} ({query})."
        result = provider.generate_requirements(context, instructions)
        collected.extend(result.requirements)
        notes.extend(f"{theme}: {n}" for n in result.metadata.notes)
    return collected, notes


def run_pipeline(
    paths: Iterable[str | Path],
    provider: LLMProvider | str | None = None,
    embedder: Embedder | None = None,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    config = config or PipelineConfig()
    if provider is None or isinstance(provider, str):
        provider = get_provider(provider)
    embedder = embedder or get_embedder()
    documents, chunks = ingest(paths, config)
    store = build_store(chunks, embedder)
    retriever = Retriever(store, embedder, mode=config.retrieval_mode) if chunks else None

    raw, notes = generate(chunks, provider, retriever, config)
    requirements = dedupe(raw, threshold=config.merge_threshold)
    requirements = assign_ids(_order_by_source(requirements, chunks))
    lint_requirements(requirements, duplicate_threshold=config.duplicate_threshold)

    sources = []
    for doc in documents:
        confidences = [p.ocr_confidence for p in doc.pages if p.ocr_confidence is not None]
        sources.append(
            SourceDocument(
                doc_id=doc.doc_id,
                path=doc.path,
                pages=len(doc.pages),
                ocr_pages=doc.ocr_pages,
                mean_ocr_confidence=round(sum(confidences) / len(confidences), 1)
                if confidences
                else None,
            )
        )
    metadata = RunMetadata(
        provider=provider.name,
        model=provider.model,
        embedder=embedder.name,
        retrieval_mode=config.retrieval_mode,
        sources=sources,
        chunk_count=len(chunks),
        notes=[*notes, f"{len(raw) - len(requirements)} duplicate(s) merged"],
    )
    requirement_set = RequirementSet(requirements=requirements, metadata=metadata)
    return PipelineResult(requirement_set, documents, chunks, store)
