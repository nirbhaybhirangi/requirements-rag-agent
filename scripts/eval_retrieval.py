"""Retrieval evaluation: Recall@5 and MRR on hand-written queries over the synthetic samples.

Corpus: data/sample/synthetic_brief.pdf + synthetic_meeting_transcript.txt, chunked with
max_chars=300 and no overlap (finer chunks make ranking harder than the 600-char default).
Labels (data/eval/retrieval_queries.jsonl) give a phrase that answers each query; every
chunk containing that phrase counts as relevant. Phrases are used instead of chunk ids so
the labels survive changes to the chunker.

Usage:  python scripts/eval_retrieval.py [--minilm]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reqrag.embeddings import HashingEmbedder
from reqrag.evaluation import recall_at_k, reciprocal_rank
from reqrag.pipeline import PipelineConfig, ingest
from reqrag.retrieval import Retriever, build_store

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "data" / "eval" / "retrieval_queries.jsonl"
CORPUS = [
    ROOT / "data" / "sample" / "synthetic_brief.pdf",
    ROOT / "data" / "sample" / "synthetic_meeting_transcript.txt",
]


def relevant_ids(chunks, phrases: list[str]) -> set[str]:
    def norm(s: str) -> str:
        return " ".join(s.split()).lower()

    return {c.chunk_id for c in chunks if any(norm(p) in norm(c.text) for p in phrases)}


def evaluate(retriever: Retriever, queries: list[dict], chunks, k: int = 5) -> dict:
    recalls, rrs = [], []
    for item in queries:
        relevant = relevant_ids(chunks, item["answer_contains"])
        if not relevant:
            raise ValueError(f"no chunk contains the answer for {item['query']!r}")
        ranked = [hit.chunk.chunk_id for hit in retriever.search(item["query"], k=len(chunks))]
        recalls.append(recall_at_k(ranked, relevant, k))
        rrs.append(reciprocal_rank(ranked, relevant))
    return {"recall@5": round(float(np.mean(recalls)), 3), "mrr": round(float(np.mean(rrs)), 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minilm", action="store_true", help="also evaluate all-MiniLM-L6-v2")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "retrieval.json")
    args = parser.parse_args()

    queries = [
        json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line
    ]
    _, chunks = ingest(CORPUS, PipelineConfig(ocr=False, max_chars=300, overlap_chars=0))
    systems = {}
    hashing = HashingEmbedder()
    hashing_store = build_store(chunks, hashing)
    systems["BM25"] = Retriever(hashing_store, hashing, mode="bm25")
    systems["HashingEmbedder (dense)"] = Retriever(hashing_store, hashing, mode="dense")
    systems["Hybrid: Hashing + BM25 (RRF)"] = Retriever(hashing_store, hashing, mode="hybrid")
    if args.minilm:
        from reqrag.embeddings import SentenceTransformerEmbedder

        minilm = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
        minilm_store = build_store(chunks, minilm)
        systems["MiniLM-L6-v2 (dense)"] = Retriever(minilm_store, minilm, mode="dense")
        systems["Hybrid: MiniLM + BM25 (RRF)"] = Retriever(minilm_store, minilm, mode="hybrid")

    results = {"queries": len(queries), "chunks": len(chunks), "systems": {}}
    print(f"{len(queries)} queries, {len(chunks)} chunks")
    print(f"{'system':32s} {'Recall@5':>9s} {'MRR':>6s}")
    for name, retriever in systems.items():
        scores = evaluate(retriever, queries, chunks)
        results["systems"][name] = scores
        print(f"{name:32s} {scores['recall@5']:9.3f} {scores['mrr']:6.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
