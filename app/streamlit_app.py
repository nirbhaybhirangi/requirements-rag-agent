"""Streamlit UI (extra ``[ui]``): ``streamlit run app/streamlit_app.py``.

Upload documents, pick a provider, review the requirements with their lint warnings and
download the exports.
"""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from reqrag.embeddings import get_embedder
from reqrag.export import export
from reqrag.ingest import SUPPORTED_SUFFIXES, find_tesseract
from reqrag.pipeline import PipelineConfig, run_pipeline
from reqrag.providers import PROVIDERS, ProviderError, get_provider

st.set_page_config(page_title="reqrag", layout="wide")
st.title("Requirements from documents")
st.caption("Upload briefs, meeting notes, transcripts or scans. Output is traceable to its source.")

with st.sidebar:
    provider_name = st.selectbox("Provider", PROVIDERS, index=0)
    mode = st.selectbox("Generation mode", ["auto", "full", "themed"], index=0)
    preprocess = st.checkbox("OCR preprocessing", value=True)
    st.write(f"Tesseract found: {'yes' if find_tesseract() else 'no'}")
    if provider_name != "heuristic":
        st.info("LLM providers need a running Ollama server or ANTHROPIC_API_KEY.")

uploads = st.file_uploader(
    "Documents", accept_multiple_files=True, type=sorted(s.lstrip(".") for s in SUPPORTED_SUFFIXES)
)

if uploads and st.button("Extract requirements", type="primary"):
    with tempfile.TemporaryDirectory() as tmp, st.spinner("Reading, indexing and extracting..."):
        paths = []
        for upload in uploads:
            path = Path(tmp) / Path(upload.name).name
            path.write_bytes(upload.getvalue())
            paths.append(path)
        config = PipelineConfig(mode=mode)
        if not preprocess:
            from reqrag.ingest.ocr import PreprocessConfig

            config.preprocess = PreprocessConfig.disabled()
        try:
            result = run_pipeline(paths, get_provider(provider_name), get_embedder(), config)
        except ProviderError as exc:
            st.error(str(exc))
            st.stop()
        out_dir = Path(tmp) / "out"
        written = export(result.requirement_set, out_dir)
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zf:
            for file in written:
                zf.write(file, file.name)
        st.session_state["result"] = result.requirement_set
        st.session_state["zip"] = archive.getvalue()

rs = st.session_state.get("result")
if rs is not None:
    st.subheader(f"{len(rs.functional)} functional, {len(rs.non_functional)} non-functional")
    rows = [
        {
            "ID": r.id,
            "Category": r.category.value,
            "Priority": r.priority.value,
            "Statement": r.statement,
            "Confidence": round(r.confidence, 2),
            "Lint": ", ".join(sorted({w.code for w in r.quality_warnings})),
            "Sources": "; ".join(f"{s.doc} p{s.page}" for s in r.source_refs),
        }
        for r in rs.requirements
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    with st.expander("Lint warnings"):
        for r in rs.requirements:
            for w in r.quality_warnings:
                st.write(f"**{r.id}** `{w.code}`: {w.message}")
    with st.expander("Traceability"):
        for r in rs.requirements:
            for s in r.source_refs:
                st.write(f"**{r.id}** - {s.doc}, page {s.page}, `{s.chunk_id}`: _{s.quote}_")
    st.download_button("Download exports (zip)", st.session_state["zip"], "requirements.zip")
    st.download_button("Download JSON", rs.model_dump_json(indent=2), "requirements.json")
