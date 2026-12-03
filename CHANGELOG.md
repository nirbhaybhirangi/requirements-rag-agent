# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-02

### Added
- Document ingestion for digital and scanned PDFs, images, `.docx`, `.txt` and `.md`, with
  automatic routing of text-less PDF pages to OCR and paragraph recovery for PDF text.
- OCR preprocessing with OpenCV (grayscale, median / non-local-means denoise, projection or
  `minAreaRect` deskew, adaptive threshold, despeckle), every step toggleable, and Tesseract
  with per-page confidence.
- Heading- and paragraph-aware chunker with overlap and character spans.
- Hashing and sentence-transformers embedders, FAISS / numpy vector store, BM25 and hybrid
  retrieval with reciprocal rank fusion.
- Pydantic requirement schema, ISO/IEC/IEEE 29148-inspired quality linter.
- Providers: offline heuristic (default), Ollama and Anthropic, with citation grounding.
- End-to-end pipeline, Markdown / CSV / JSON / DOCX exports and a traceability matrix.
- `reqrag` CLI, FastAPI service, Streamlit UI and Dockerfile.
- Synthetic sample documents and evaluation scripts for OCR CER, retrieval and extraction.
