"""FastAPI service (extra ``[api]``): ``uvicorn reqrag.api:app``.

* ``GET  /health``   - liveness, provider default, Tesseract availability
* ``POST /generate`` - multipart file upload -> RequirementSet JSON
* ``POST /search``   - query the index built by ``reqrag ingest`` ($REQRAG_INDEX_DIR)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import __version__
from .config import get_setting
from .embeddings import embedder_from_name, get_embedder
from .ingest import SUPPORTED_SUFFIXES, find_tesseract
from .pipeline import PipelineConfig, run_pipeline
from .providers import PROVIDERS, ProviderError, get_provider
from .retrieval import Retriever
from .schema import RequirementSet
from .store import VectorStore


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    mode: str = "hybrid"


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    page: int
    score: float
    text: str


def create_app(index_dir: str | None = None) -> FastAPI:
    api = FastAPI(title="reqrag", version=__version__)

    @api.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "default_provider": get_setting("REQRAG_PROVIDER"),
            "tesseract": find_tesseract() is not None,
        }

    @api.post("/generate", response_model=RequirementSet)
    def generate(
        files: list[UploadFile] = File(...),
        provider: str = Form("heuristic"),
        mode: str = Form("auto"),
    ) -> RequirementSet:
        if provider not in PROVIDERS:
            raise HTTPException(422, f"provider must be one of {PROVIDERS}")
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for upload in files:
                name = Path(upload.filename or "upload.txt").name
                if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
                    raise HTTPException(415, f"Unsupported file type: {name}")
                path = Path(tmp) / name
                path.write_bytes(upload.file.read())
                paths.append(path)
            try:
                result = run_pipeline(
                    paths, get_provider(provider), get_embedder(), PipelineConfig(mode=mode)
                )
            except ProviderError as exc:
                raise HTTPException(502, str(exc)) from exc
        return result.requirement_set

    @api.post("/search", response_model=list[SearchHit])
    def search(request: SearchRequest) -> list[SearchHit]:
        directory = index_dir or get_setting("REQRAG_INDEX_DIR") or ".reqrag"
        try:
            store = VectorStore.load(directory)
            retriever = Retriever(store, embedder_from_name(store.embedder_name), mode=request.mode)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return [
            SearchHit(
                chunk_id=h.chunk.chunk_id,
                doc_id=h.chunk.doc_id,
                page=h.chunk.page,
                score=h.score,
                text=h.chunk.text,
            )
            for h in retriever.search(request.query, k=request.k)
        ]

    return api


app = create_app()
