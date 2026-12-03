# requirements-rag-agent

Turn meeting notes, client briefs, transcripts and scanned documents into structured, traceable software requirements.

![CI](https://github.com/nirbhaybhirangi/requirements-rag-agent/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)

## Overview

Requirements rarely arrive as a clean specification. They are buried in kickoff notes, stakeholder wish lists, workshop transcripts and old scanned forms. `reqrag` reads those documents, including scans that need OCR, and produces a list of requirements in the usual "The system shall ..." form. Each requirement has a type, a category, a MoSCoW priority and acceptance criteria. It also links back to the document, page and sentence it came from. A linter based on ISO/IEC/IEEE 29148 then flags statements that are vague, compound or cannot be verified.

Extraction is pluggable. The default provider is rule-based and runs fully offline. You can switch to a local LLM through Ollama, or to Claude through the Anthropic API. The LLM providers get their context from a retrieval index (FAISS or numpy, plus BM25), and every chunk id they cite is checked against that context.

## Features

- **Ingestion** of digital PDFs (pdfplumber, with paragraph and heading recovery), scanned PDFs, images (PNG, JPEG, multi-page TIFF), `.docx`, `.txt` and `.md`. A PDF page with almost no text layer is sent to OCR automatically.
- **OCR pipeline**: the page is rendered with pypdfium2, then cleaned with OpenCV. The steps are grayscale, denoise (median or non-local means), deskew (projection profile or `minAreaRect`), adaptive threshold and despeckle. Each step can be turned off. Tesseract runs last and reports a confidence score for every page.
- **Chunking** that follows headings and paragraphs and adds overlap. Chunks never cross a page boundary, and each keeps `doc_id`, `page`, `chunk_id` and its character span.
- **Retrieval** with two embedders: `HashingEmbedder` (deterministic, no download) and `all-MiniLM-L6-v2` (optional). Vectors go into a FAISS `IndexFlatIP`, with a numpy fallback. BM25 and a hybrid mode that uses reciprocal rank fusion are also available.
- **Providers**: `heuristic` (offline, the default), `ollama` (JSON-schema constrained output) and `anthropic` (structured outputs, streaming, adaptive thinking and server-side refusal fallback).
- **Quality linter** with these codes: `AMBIGUOUS_TERM`, `ESCAPE_CLAUSE`, `OPEN_ENDED`, `MISSING_SHALL`, `COMPOUND`, `UNVERIFIABLE`, `PASSIVE_VAGUE`, `TBD` and `DUPLICATE` (based on embedding similarity).
- **Exports** to Markdown (FR and NFR tables), CSV, JSON and DOCX, plus a traceability matrix that maps each requirement to its document, page, chunk and quote.
- **Interfaces**: a Typer CLI, a FastAPI service, a Streamlit review UI and a Dockerfile.

## Architecture

```mermaid
flowchart LR
    A[PDF / image / docx / txt / md] --> B{Text layer?}
    B -- yes --> C[pdfplumber text<br/>paragraph recovery]
    B -- no --> D[pypdfium2 render] --> E[OpenCV: grayscale, denoise,<br/>deskew, adaptive threshold, despeckle] --> F[Tesseract<br/>+ page confidence]
    C --> G[Heading/paragraph chunker<br/>doc, page, chunk id, span]
    F --> G
    G --> H[Embedder<br/>hashing or MiniLM] --> I[(FAISS / numpy<br/>+ BM25)]
    I --> J[Retriever<br/>dense / BM25 / hybrid RRF]
    J --> K{Provider}
    G -. small docs or heuristic: all chunks .-> K
    K --> L[heuristic rules]
    K --> M[Ollama JSON schema]
    K --> N[Claude structured output]
    L & M & N --> O[Ground citations, dedupe,<br/>renumber FR/NFR]
    O --> P[29148 linter] --> Q[Markdown / CSV / JSON / DOCX<br/>+ traceability matrix]
```

Pages that have a text layer are read directly. Pages without one are rendered, cleaned and sent through Tesseract. All text is split into page-bounded chunks and indexed. The heuristic provider, and any small document, sees every chunk at once. For larger inputs an LLM provider is called once per requirement theme (performance, security and so on) with the top-k chunks the hybrid retriever returns for that theme. The pipeline then checks the chunk ids each requirement cites, merges near-duplicates, numbers the results FR-001 and NFR-001 in source order, and runs the linter.

## Quickstart (offline, no API key)

You need Python 3.11 or newer and [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) for scanned input (`apt install tesseract-ocr`, or the UB Mannheim installer on Windows).

```bash
git clone https://github.com/nirbhaybhirangi/requirements-rag-agent && cd requirements-rag-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .
reqrag generate data/sample/synthetic_brief_scanned.pdf --provider heuristic --out out/
```

The input is an image-only PDF, so every page goes through OCR. The output folder contains `requirements.md`, `requirements.csv`, `traceability.csv`, `requirements.json` and `requirements.docx`. Running this command on the synthetic scan prints:

```text
9 functional and 11 non-functional requirements from 1 document(s); 6 with lint warnings.
```

Here are some rows from that run's `out/requirements.md`, unedited apart from dropping columns:

| ID | Priority | Statement | Lint | Source (page, chunk) |
|---|---|---|---|---|
| FR-004 | Must | The system shall send an SMS reminder 24 hours before each appointment. | - | p1, `synthetic_brief_scanned-p1-c3` |
| FR-008 | Should | The system shall allow patients to upload PDF referral letters up to 10 MB. | - | p2, `synthetic_brief_scanned-p2-c7` |
| NFR-001 | Should | The system shall be fast and user-friendly. | AMBIGUOUS_TERM, UNVERIFIABLE | p2, `synthetic_brief_scanned-p2-c5` |
| NFR-002 | Must | The system shall ensure that search results for available slots load within 2 seconds for 95% of requests. | - | p2, `synthetic_brief_scanned-p2-c5` |
| NFR-007 | Should | The system shall ensure that nightly backups are kept for 30 days and restored as appropriate. | ESCAPE_CLAUSE | p2, `synthetic_brief_scanned-p2-c6` |
| NFR-009 | Must | The system shall comply with applicable data protection regulations. | UNVERIFIABLE | p2, `synthetic_brief_scanned-p2-c6` |

FR-008 comes from the meeting-notes sentence "Dr. Rao asked about referral letters; the team agreed that patients should be able to upload PDF referral letters up to 10 MB." The quote and page are kept in the traceability matrix.

## Usage

### CLI

```bash
# Build a searchable index (saved to .reqrag/ by default)
reqrag ingest data/sample --index-dir .reqrag
reqrag search "when do sessions time out?" --top-k 3   # --mode dense|bm25|hybrid

# Extract requirements; --format accepts any of md,csv,json,docx
reqrag generate data/sample --provider heuristic --out out/ --format md,csv,json,docx
reqrag generate brief.pdf --provider ollama --mode themed --top-k 8 --out out/
reqrag generate brief.pdf --no-preprocess        # send raw renders to Tesseract

# Lint one statement (exit code 1 when there are warnings)
reqrag lint "The portal should be fast and user-friendly, etc."
```

```text
AMBIGUOUS_TERM: Ambiguous term 'fast': replace it with a measurable criterion (a number, unit or named standard).
AMBIGUOUS_TERM: Ambiguous term 'user-friendly': replace it with a measurable criterion (a number, unit or named standard).
OPEN_ENDED: Open-ended wording 'etc.': list every case explicitly.
MISSING_SHALL: No binding 'shall' (found 'should'): write it as 'The system shall ...'.
```

### Python

```python
from reqrag.pipeline import run_pipeline
from reqrag.export import export

result = run_pipeline(["data/sample/synthetic_brief.pdf"], provider="heuristic")
for req in result.requirement_set.requirements:
    print(req.id, req.priority.value, req.statement, [w.code for w in req.quality_warnings])
export(result.requirement_set, "out", ["md", "json"])
```

### API and UI

```bash
pip install -e ".[api]"
uvicorn reqrag.api:app --port 8000
curl -F "files=@data/sample/synthetic_meeting_transcript.txt" -F provider=heuristic localhost:8000/generate
curl -H "Content-Type: application/json" -d '{"query": "session timeout", "k": 3}' localhost:8000/search
curl localhost:8000/health

pip install -e ".[ui]"
streamlit run app/streamlit_app.py

docker build -t reqrag . && docker run -p 8000:8000 reqrag   # Tesseract is installed in the image
```

### Providers

| Provider | Needs | Notes |
|---|---|---|
| `heuristic` (default) | nothing | Rule-based. It splits sentences, detects requirement clauses (shall, must, should, need to, want to, would like, be able to, ability to, *actor* can, and "will" when the system is the subject), skips questions, undecided items and out-of-scope items, rewrites each clause as "The system shall ...", classifies it with a keyword lexicon and maps the wording to MoSCoW. Acceptance criteria are generic templates. |
| `ollama` | A running [Ollama](https://ollama.com) server with the model pulled, e.g. `ollama pull llama3.1:8b` | Calls `/api/chat` with `format` set to the JSON schema of the requirement draft, then validates the reply with Pydantic. **Not run against a live Ollama in this repo**: the request and response handling is tested with `httpx.MockTransport`. |
| `anthropic` | `pip install -e ".[anthropic]"` and `ANTHROPIC_API_KEY` | Uses the official SDK. The call is `client.beta.messages.stream(...)` with `output_format=` the Pydantic draft model (structured outputs), adaptive thinking with an effort setting, and the server-side refusal fallback beta (`fallbacks="default"`). Refusals and `max_tokens` truncation raise clear errors. **Not run against the live API in this repo**: it is tested with a fake client, and the request it builds was checked offline against the real SDK through a mock transport. |

Both LLM providers return a simplified "draft" schema. The pipeline then fills in the ids, document and page itself, so none of these come from the model. A cited chunk id that is not in the context is dropped. Confidence is `0.5 + 0.4 × (fraction of quotes found in the cited chunk)`.

## Configuration

Every setting comes from the environment or from a `.env` file (see `.env.example`). None is required.

| Variable | Default | Purpose |
|---|---|---|
| `REQRAG_PROVIDER` | `heuristic` | Default provider: `heuristic`, `ollama` or `anthropic` |
| `REQRAG_EMBEDDER` | `hashing` | `hashing` or `sentence-transformers` (needs the `[embeddings]` extra) |
| `REQRAG_ST_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Model for the sentence-transformers embedder |
| `REQRAG_INDEX_DIR` | `.reqrag` | Index directory for `reqrag ingest`, `reqrag search` and the API's `/search` |
| `TESSERACT_CMD` | auto | Path to the Tesseract binary. If unset, the PATH is searched, then `C:\Program Files\Tesseract-OCR\tesseract.exe` on Windows |
| `REQRAG_OCR_LANG` | `eng` | Tesseract language |
| `REQRAG_OCR_DPI` | `300` | Render resolution for scanned PDF pages |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | `llama3.1:8b` | Ollama model |
| `ANTHROPIC_API_KEY` | none | API key for the `anthropic` provider |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Claude model |
| `ANTHROPIC_EFFORT` | `medium` | `output_config.effort` |
| `REQRAG_MAX_TOKENS` | `32000` | `max_tokens` for the Claude request |

## Results

All numbers below were measured on the **synthetic** sample documents in `data/sample/`, using the commands shown. The data is very small: one 3-page brief, its scanned copy and a 1-page transcript. Treat the numbers as a check that the pipeline works, not as a benchmark. The raw outputs are in [`docs/results/`](docs/results).

### OCR: character error rate on the synthetic scan

`python scripts/eval_ocr.py`

The input is `synthetic_brief_scanned.pdf`. Its pages were rendered at 150 DPI, rotated by +2.0°, -3.0° and +3.5°, shaded, blurred, noised, speckled and saved as JPEG. The evaluation renders them at 300 DPI. The reference text is the text layer of the digital PDF. CER is the Levenshtein distance divided by the reference length, after whitespace normalisation, and is pooled over the 3 pages.

| Preprocessing | CER | Mean Tesseract confidence |
|---|---|---|
| None (raw render to Tesseract) | 19.51% | 77.6 |
| Grayscale + deskew | 9.20% | 81.1 |
| Grayscale + median denoise + deskew | **0.04%** | 94.2 |
| Full default (+ adaptive threshold + despeckle) | 0.15% | 94.5 |
| Full, despeckle off | 4.45% | 85.1 |

The default deskew method (projection profile) recovered the true page rotations of 2.0°, -3.0° and 3.5° exactly, at its search resolution of 0.05°. On these pages adaptive thresholding brings no gain. On its own it adds speckle, and the despeckle step removes most of that again. The default pipeline keeps the threshold because it is meant for uneven lighting, which these synthetic pages barely have. You can turn it off with `PreprocessConfig(threshold=False)`. The defaults were chosen on a separate development scan (different seed and rotation angles), not on this file.

![Raw scan vs preprocessed page](docs/ocr_preprocessing.png)

### Retrieval: Recall@5 and MRR

`python scripts/eval_retrieval.py --minilm`

There are 22 hand-written paraphrase queries in `data/eval/retrieval_queries.jsonl`. The corpus is the digital brief plus the transcript, cut into 17 chunks of at most 300 characters with no overlap. A chunk counts as relevant if it contains the labelled answer phrase.

| Retriever | Recall@5 | MRR |
|---|---|---|
| BM25 | 0.909 | 0.785 |
| HashingEmbedder (dense) | 0.955 | 0.720 |
| Hybrid: Hashing + BM25 (RRF) | 0.955 | 0.782 |
| all-MiniLM-L6-v2 (dense) | 0.955 | 0.854 |
| Hybrid: MiniLM + BM25 (RRF) | 0.955 | **0.881** |

With only 17 chunks, Recall@5 hardly separates the methods. MRR does: semantic embeddings rank the answer higher on paraphrased questions. The MiniLM rows need the `[embeddings]` extra and ran on CPU.

### Extraction: heuristic provider vs hand labels

`python scripts/eval_extraction.py`

`data/eval/extraction_gold.jsonl` lists 29 requirements: 20 from the brief and 9 from the transcript, written in the labeller's own words. A predicted requirement matches a gold one when the rapidfuzz `token_set_ratio` of the two statements is at least 70. The "The system shall (allow / ensure that)" boilerplate is removed first, and matches are greedy and one-to-one.

| Input | Predicted | Gold | Precision | Recall | Type (FR/NFR) accuracy on matches |
|---|---|---|---|---|---|
| Brief, digital PDF | 20 | 20 | 0.90 | 0.90 | 1.00 |
| Brief, scanned PDF (through OCR) | 20 | 20 | 0.90 | 0.90 | 1.00 |
| Transcript (.txt) | 9 | 9 | 1.00 | 1.00 | 1.00 |

Read these numbers carefully:

- The rules were written while looking at these same synthetic documents, and the same person wrote the gold labels. This is an in-sample check, so expect lower scores on real documents.
- Both "misses" on the brief are matching failures, not extraction failures. The extracted statements ("nightly backups are kept for 30 days and restored as appropriate", "failed SMS deliveries are handled appropriately") are worded too differently from the gold paraphrases to pass the threshold.
- The `ollama` and `anthropic` providers were not evaluated, because no model was available in this environment.

## Project structure

```text
src/reqrag/
  ingest/        pdf.py (pdfplumber + scan detection), ocr.py (OpenCV + Tesseract), loaders.py
  chunking.py    heading/paragraph-aware chunks with spans
  embeddings.py  HashingEmbedder, SentenceTransformerEmbedder
  store.py       FAISS / numpy vector store with save/load
  retrieval.py   dense, BM25, hybrid (RRF)
  rules.py       sentence splitting, requirement detection, normalisation, classification
  providers/     heuristic.py, ollama_provider.py, anthropic_provider.py, base.py
  schema.py      Pydantic models (Requirement, RequirementSet, LLM draft schema)
  quality.py     29148-inspired linter
  pipeline.py    end-to-end orchestration, dedupe, numbering
  export.py      Markdown, CSV, JSON, DOCX, traceability matrix
  cli.py, api.py, evaluation.py, config.py
app/streamlit_app.py
scripts/         make_samples.py, eval_ocr.py, eval_retrieval.py, eval_extraction.py
data/sample/     synthetic_* inputs      data/eval/  labels and OCR ground truth
docs/            results/*.json, ocr_preprocessing.png
```

## Testing

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

The tests are deterministic, build their PDFs and images inside fixtures, and never download a model or call a network service. The Anthropic provider is tested with a fake client and the Ollama provider with `httpx.MockTransport`. Tests marked `tesseract` are skipped when the binary is missing. CI installs `tesseract-ocr`, so they run there.

## Roadmap

These parts are not done yet:

- Run and report the `ollama` and `anthropic` providers on the extraction benchmark. They have been implemented and tested only against fakes.
- Build a larger, independently labelled evaluation set from real (anonymised) documents. The current sets are small, synthetic and in-sample.
- Make matching in the extraction evaluation tolerant of paraphrase, for example by embedding similarity or an LLM judge.
- OCR layout handling for tables and multi-column scans. At the moment Tesseract's page segmentation is used as is.
- Detect conflicting requirements, not only duplicates.
- Build the Docker image in CI. It has not been built in this environment.

## License

MIT. See [LICENSE](LICENSE). The sample documents are synthetic and describe a fictional clinic, and all names in them are invented.
