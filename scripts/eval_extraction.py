"""Extraction evaluation: precision / recall of the heuristic provider against hand labels.

Gold labels (data/eval/extraction_gold.jsonl) list the requirements a human analyst would
record from the synthetic brief (20) and the synthetic transcript (9), written in the
labeller's own words. Matching (reqrag.evaluation.match_requirements):

* remove the "The system shall (allow/provide/ensure that)" boilerplate, lowercase
* score every predicted/gold pair with rapidfuzz token_set_ratio (0-100)
* greedily accept the best pairs first, one-to-one, while score >= threshold (default 70)

Inputs: the digital brief, the scanned brief (through OCR with default preprocessing, if
Tesseract is available) and the transcript.

Usage:  python scripts/eval_extraction.py [--threshold 70]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reqrag.evaluation import match_requirements
from reqrag.ingest import find_tesseract
from reqrag.pipeline import PipelineConfig, run_pipeline
from reqrag.providers import HeuristicProvider

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
GOLD = ROOT / "data" / "eval" / "extraction_gold.jsonl"

INPUTS = {
    "brief (digital PDF)": ("brief", SAMPLE / "synthetic_brief.pdf"),
    "brief (scanned PDF, OCR)": ("brief", SAMPLE / "synthetic_brief_scanned.pdf"),
    "transcript (txt)": ("transcript", SAMPLE / "synthetic_meeting_transcript.txt"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=70.0)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "extraction.json")
    args = parser.parse_args()

    gold = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line]
    results = {"threshold": args.threshold, "inputs": {}}
    totals = {"matched": 0, "predicted": 0, "gold": 0, "type_ok": 0}
    print(
        f"{'input':28s} {'pred':>4s} {'gold':>4s} {'match':>5s} "
        f"{'P':>6s} {'R':>6s} {'F1':>6s} {'type acc':>8s}"
    )
    for name, (doc, path) in INPUTS.items():
        if path.name.endswith("_scanned.pdf") and find_tesseract() is None:
            print(f"{name:28s} skipped (Tesseract not found)")
            continue
        result = run_pipeline([path], HeuristicProvider(), config=PipelineConfig())
        predicted = result.requirement_set.requirements
        doc_gold = [g for g in gold if g["doc"] == doc]
        match = match_requirements(
            [r.statement for r in predicted], [g["statement"] for g in doc_gold], args.threshold
        )
        type_ok = sum(predicted[i].type.value == doc_gold[j]["type"] for i, j, _ in match.matches)
        unmatched_pred = [
            predicted[i].statement
            for i in range(len(predicted))
            if i not in {m[0] for m in match.matches}
        ]
        missed = [
            doc_gold[j]["statement"]
            for j in range(len(doc_gold))
            if j not in {m[1] for m in match.matches}
        ]
        type_acc = type_ok / len(match.matches) if match.matches else 0.0
        results["inputs"][name] = {
            "predicted": match.n_predicted,
            "gold": match.n_gold,
            "matched": len(match.matches),
            "precision": round(match.precision, 3),
            "recall": round(match.recall, 3),
            "f1": round(match.f1, 3),
            "type_accuracy_on_matches": round(type_acc, 3),
            "false_positives": unmatched_pred,
            "missed": missed,
        }
        if not name.startswith("brief (scanned"):
            totals["matched"] += len(match.matches)
            totals["predicted"] += match.n_predicted
            totals["gold"] += match.n_gold
            totals["type_ok"] += type_ok
        print(
            f"{name:28s} {match.n_predicted:4d} {match.n_gold:4d} {len(match.matches):5d} "
            f"{match.precision:6.3f} {match.recall:6.3f} {match.f1:6.3f} {type_acc:8.3f}"
        )
    p = totals["matched"] / totals["predicted"]
    r = totals["matched"] / totals["gold"]
    results["pooled_digital_brief_and_transcript"] = {
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(2 * p * r / (p + r), 3),
        "type_accuracy_on_matches": round(totals["type_ok"] / totals["matched"], 3),
    }
    print(f"pooled (digital brief + transcript): P={p:.3f} R={r:.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
