"""OCR evaluation: character error rate on the synthetic scanned brief.

Reference text = the text layer of data/sample/synthetic_brief.pdf (see
data/eval/ocr_ground_truth.json). Hypothesis = Tesseract output for the image-only copy
data/sample/synthetic_brief_scanned.pdf, rendered at 300 DPI, under several preprocessing
configurations. CER is computed after whitespace normalisation (reqrag.evaluation.cer).

Usage:  python scripts/eval_ocr.py [--dpi 300] [--out PATH] [--figure PATH]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from reqrag.evaluation import cer
from reqrag.ingest.ocr import (
    PreprocessConfig,
    TesseractOCR,
    find_tesseract,
    preprocess,
    render_pdf_page,
)

ROOT = Path(__file__).resolve().parents[1]
SCANNED = ROOT / "data" / "sample" / "synthetic_brief_scanned.pdf"
GROUND_TRUTH = ROOT / "data" / "eval" / "ocr_ground_truth.json"

CONFIGS = {
    "no preprocessing": PreprocessConfig.disabled(),
    "grayscale + deskew": PreprocessConfig(denoise=None, threshold=False),
    "grayscale + denoise + deskew": PreprocessConfig(threshold=False),
    "full (+ adaptive threshold + despeckle)": PreprocessConfig(),
    "full without despeckle": PreprocessConfig(despeckle=False),
}


def save_figure(page: np.ndarray, path: Path) -> None:
    """Side-by-side crop: raw scan vs preprocessed image fed to Tesseract."""
    processed = preprocess(page, PreprocessConfig()).image
    h, w = processed.shape[:2]
    crop = (slice(int(h * 0.06), int(h * 0.30)), slice(int(w * 0.05), int(w * 0.75)))
    raw = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)[crop]
    after = processed[crop]
    gap = np.full((raw.shape[0], 20), 255, np.uint8)
    figure = np.hstack([raw, gap, after])
    figure = cv2.resize(figure, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), figure, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "ocr.json")
    parser.add_argument("--figure", type=Path, default=ROOT / "docs" / "ocr_preprocessing.png")
    args = parser.parse_args()
    if find_tesseract() is None:
        raise SystemExit("Tesseract not found; install it or set TESSERACT_CMD")

    truth = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))["pages"]
    pages = [render_pdf_page(SCANNED, i, dpi=args.dpi) for i in range(len(truth))]
    results = {}
    print(
        f"{'configuration':42s} {'CER p1':>7s} {'CER p2':>7s} {'CER p3':>7s} "
        f"{'mean':>7s} {'conf':>5s}"
    )
    for name, config in CONFIGS.items():
        ocr = TesseractOCR(preprocess_config=config)
        start = time.perf_counter()
        per_page, confs, angles = [], [], []
        for page, ref in zip(pages, truth, strict=True):
            out = ocr.ocr_image(page)
            per_page.append(cer(out.text, ref["text"]))
            confs.append(out.confidence)
            angles.append(out.skew_angle)
        # Pool characters across pages so long pages weigh more (micro average).
        total_ref = sum(len(" ".join(r["text"].split())) for r in truth)
        pooled = sum(
            c * len(" ".join(r["text"].split())) for c, r in zip(per_page, truth, strict=True)
        )
        results[name] = {
            "cer_per_page": [round(c, 4) for c in per_page],
            "cer": round(pooled / total_ref, 4),
            "mean_tesseract_confidence": round(float(np.mean(confs)), 1),
            "estimated_skew": angles,
            "true_skew": [r["angle"] for r in truth],
            "seconds": round(time.perf_counter() - start, 1),
        }
        cells = " ".join(f"{c:7.2%}" for c in per_page)
        print(f"{name:42s} {cells} {results[name]['cer']:7.2%} {np.mean(confs):5.1f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    save_figure(pages[1], args.figure)
    print(f"wrote {args.out} and {args.figure}")


if __name__ == "__main__":
    main()
