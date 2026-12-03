"""OCR for scanned pages: OpenCV preprocessing followed by Tesseract.

Preprocessing pipeline (every step can be switched off through :class:`PreprocessConfig`):

1. grayscale       - drop colour, Tesseract only needs intensity
2. denoise         - median filter (default) or non-local means to remove scanner noise
3. deskew          - estimate the page rotation and rotate it back to horizontal
4. threshold       - adaptive (local) binarisation, robust to uneven lighting
5. despeckle       - drop tiny connected components that thresholding turns into dots

The defaults (median 5x5, threshold block 51 / C 25, despeckle <= 12 px) were chosen on a
separately generated development scan, not on the evaluation sample, and assume pages
rendered at about 300 DPI.

Skew is estimated with one of two classic methods:

* ``projection``: rotate the binarised page over a range of candidate angles and keep the
  angle whose horizontal projection profile is the sharpest. Text lines then fall into
  distinct rows, which maximises the squared differences between neighbouring row sums.
* ``min_area_rect``: smear characters into line blobs with a wide dilation, fit
  ``cv2.minAreaRect`` to each line-shaped contour and take the median angle.

Sign convention: a positive skew angle means the content is rotated counter-clockwise as
seen on screen (the same convention as ``cv2.getRotationMatrix2D``).
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
DENOISE_METHODS = ("nlmeans", "median")
DESKEW_METHODS = ("projection", "min_area_rect")


@dataclass
class PreprocessConfig:
    grayscale: bool = True
    denoise: str | None = "median"
    deskew: bool = True
    deskew_method: str = "projection"
    threshold: bool = True
    despeckle: bool = True
    max_skew: float = 10.0
    median_ksize: int = 5
    nlmeans_h: float = 15.0
    threshold_block_size: int = 51
    threshold_c: int = 25
    despeckle_max_area: int = 12

    def __post_init__(self) -> None:
        if self.denoise is not None and self.denoise not in DENOISE_METHODS:
            raise ValueError(f"denoise must be one of {DENOISE_METHODS} or None")
        if self.deskew_method not in DESKEW_METHODS:
            raise ValueError(f"deskew_method must be one of {DESKEW_METHODS}")
        if self.threshold_block_size % 2 == 0 or self.threshold_block_size < 3:
            raise ValueError("threshold_block_size must be an odd number >= 3")
        if self.median_ksize % 2 == 0 or self.median_ksize < 3:
            raise ValueError("median_ksize must be an odd number >= 3")

    @classmethod
    def disabled(cls) -> PreprocessConfig:
        """No preprocessing at all: the raw render goes straight to Tesseract."""
        return cls(grayscale=False, denoise=None, deskew=False, threshold=False, despeckle=False)


# --------------------------------------------------------------------------- preprocessing


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(
    gray: np.ndarray, method: str = "median", median_ksize: int = 5, nlmeans_h: float = 15.0
) -> np.ndarray:
    if method == "median":
        return cv2.medianBlur(gray, median_ksize)
    if method == "nlmeans":
        return cv2.fastNlMeansDenoising(
            gray, None, h=nlmeans_h, templateWindowSize=7, searchWindowSize=21
        )
    raise ValueError(f"Unknown denoise method {method!r}")


def _text_mask(gray: np.ndarray) -> np.ndarray:
    """Binary mask with text pixels = 255 (Otsu threshold, inverted)."""
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


def rotate(image: np.ndarray, angle: float, border_value: int = 255) -> np.ndarray:
    """Rotate ``image`` counter-clockwise by ``angle`` degrees about its centre."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    border = border_value if image.ndim == 2 else (border_value,) * image.shape[2]
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def _profile_score(mask: np.ndarray, angle: float) -> float:
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    profile = rotated.sum(axis=1, dtype=np.float64)
    return float(np.sum(np.diff(profile) ** 2))


def _skew_projection(gray: np.ndarray, max_angle: float) -> float:
    mask = _text_mask(gray)
    # Work on a smaller copy: the profile shape survives downscaling and search gets ~10x faster.
    scale = min(1.0, 1000.0 / max(mask.shape))
    if scale < 1.0:
        mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def best(candidates: np.ndarray) -> float:
        # Rotating by -a undoes a skew of a; the right a gives the sharpest profile.
        scores = [_profile_score(mask, -float(a)) for a in candidates]
        return float(candidates[int(np.argmax(scores))])

    coarse = best(np.arange(-max_angle, max_angle + 1e-9, 0.5))
    fine = best(np.arange(coarse - 0.5, coarse + 0.5 + 1e-9, 0.05))
    return round(fine, 2)


def _skew_min_area_rect(gray: np.ndarray, max_angle: float) -> float:
    mask = _text_mask(gray)
    w = mask.shape[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 40), 3))
    lines = cv2.dilate(mask, kernel, iterations=1)
    contours, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles: list[float] = []
    for contour in contours:
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        long_side, short_side = max(rw, rh), min(rw, rh)
        if long_side < w * 0.15 or short_side == 0 or long_side / short_side < 5:
            continue  # not a text-line shaped blob
        # OpenCV's angle convention for minAreaRect changed between versions, so measure the
        # direction of the rectangle's longest edge from its corner points instead.
        corners = cv2.boxPoints(rect)
        edges = [corners[(i + 1) % 4] - corners[i] for i in range(4)]
        dx, dy = max(edges, key=lambda e: float(np.hypot(e[0], e[1])))
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if angle > 90:
            angle -= 180
        elif angle <= -90:
            angle += 180
        # Image y grows downward, so flip the sign to get a counter-clockwise-positive skew.
        skew = -angle
        if abs(skew) <= max_angle:
            angles.append(skew)
    if not angles:
        logger.debug("min_area_rect deskew found no text lines; assuming 0 degrees")
        return 0.0
    return round(float(np.median(angles)), 2)


def estimate_skew(gray: np.ndarray, method: str = "projection", max_angle: float = 10.0) -> float:
    """Estimate the skew (degrees, counter-clockwise positive) of a grayscale page."""
    gray = to_grayscale(gray)
    if method == "projection":
        return _skew_projection(gray, max_angle)
    if method == "min_area_rect":
        return _skew_min_area_rect(gray, max_angle)
    raise ValueError(f"Unknown deskew method {method!r}")


def deskew(gray: np.ndarray, method: str = "projection", max_angle: float = 10.0):
    """Return ``(deskewed_image, estimated_skew_angle)``."""
    angle = estimate_skew(gray, method=method, max_angle=max_angle)
    if abs(angle) < 0.05:
        return gray, angle
    return rotate(gray, -angle), angle


def adaptive_threshold(gray: np.ndarray, block_size: int = 51, c: int = 25) -> np.ndarray:
    """Gaussian-weighted local threshold: a pixel is ink if darker than its neighbourhood."""
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c
    )


def despeckle(binary: np.ndarray, max_area: int = 12) -> np.ndarray:
    """Remove black connected components of at most ``max_area`` pixels from a binary page."""
    ink = (binary < 128).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    small = np.zeros(count, dtype=bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] <= max_area
    cleaned = binary.copy()
    cleaned[small[labels]] = 255
    return cleaned


@dataclass
class PreprocessResult:
    image: np.ndarray
    skew_angle: float | None = None
    steps: list[str] = field(default_factory=list)


def preprocess(image: np.ndarray, config: PreprocessConfig | None = None) -> PreprocessResult:
    """Run the enabled preprocessing steps in order and report what was applied."""
    config = config or PreprocessConfig()
    out = image
    steps: list[str] = []
    skew: float | None = None
    needs_gray = config.grayscale or config.denoise or config.deskew or config.threshold
    if needs_gray:
        out = to_grayscale(out)
        steps.append("grayscale")
    if config.denoise:
        out = denoise(out, config.denoise, config.median_ksize, config.nlmeans_h)
        steps.append(f"denoise:{config.denoise}")
    if config.deskew:
        out, skew = deskew(out, method=config.deskew_method, max_angle=config.max_skew)
        steps.append(f"deskew:{config.deskew_method}")
    if config.threshold:
        out = adaptive_threshold(out, config.threshold_block_size, config.threshold_c)
        steps.append("threshold:adaptive")
        if config.despeckle:
            out = despeckle(out, config.despeckle_max_area)
            steps.append("despeckle")
    return PreprocessResult(image=out, skew_angle=skew, steps=steps)


# --------------------------------------------------------------------------- tesseract


def find_tesseract() -> str | None:
    """Locate the Tesseract binary: $TESSERACT_CMD, then PATH, then the Windows default."""
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd:
        return env_cmd if Path(env_cmd).exists() or shutil.which(env_cmd) else None
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    if platform.system() == "Windows" and WINDOWS_TESSERACT.exists():
        return str(WINDOWS_TESSERACT)
    return None


class TesseractNotFoundError(RuntimeError):
    pass


@dataclass
class OcrResult:
    text: str
    confidence: float
    word_count: int
    skew_angle: float | None = None
    steps: list[str] = field(default_factory=list)


def _words_to_text(data: dict) -> tuple[str, list[float]]:
    """Rebuild reading-order text from ``pytesseract.image_to_data`` output.

    Words are grouped by (block, paragraph, line); paragraphs are separated by a blank line
    so the downstream chunker can see paragraph boundaries.
    """
    paragraphs: dict[tuple[int, int], dict[int, list[str]]] = {}
    confidences: list[float] = []
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        if not word:
            continue
        conf = float(data["conf"][i])
        if conf >= 0:
            confidences.append(conf)
        para_key = (int(data["block_num"][i]), int(data["par_num"][i]))
        line_no = int(data["line_num"][i])
        paragraphs.setdefault(para_key, {}).setdefault(line_no, []).append(word)
    blocks = []
    for para_key in sorted(paragraphs):
        lines = paragraphs[para_key]
        blocks.append("\n".join(" ".join(lines[n]) for n in sorted(lines)))
    return "\n\n".join(blocks), confidences


class TesseractOCR:
    """Thin wrapper around pytesseract with configurable preprocessing."""

    def __init__(
        self,
        cmd: str | None = None,
        lang: str = "eng",
        psm: int = 3,
        preprocess_config: PreprocessConfig | None = None,
    ) -> None:
        self.cmd = cmd or find_tesseract()
        self.lang = lang
        self.psm = psm
        self.preprocess_config = preprocess_config or PreprocessConfig()

    def _pytesseract(self):
        if not self.cmd:
            raise TesseractNotFoundError(
                "Tesseract OCR was not found. Install it (apt install tesseract-ocr, or the "
                "UB Mannheim installer on Windows) or set TESSERACT_CMD to the binary path."
            )
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = self.cmd
        return pytesseract

    def ocr_image(self, image: np.ndarray) -> OcrResult:
        pytesseract = self._pytesseract()
        prepared = preprocess(image, self.preprocess_config)
        data = pytesseract.image_to_data(
            prepared.image,
            lang=self.lang,
            config=f"--oem 1 --psm {self.psm}",
            output_type=pytesseract.Output.DICT,
        )
        text, confidences = _words_to_text(data)
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        return OcrResult(
            text=text,
            confidence=round(mean_conf, 2),
            word_count=len(confidences),
            skew_angle=prepared.skew_angle,
            steps=prepared.steps,
        )


# --------------------------------------------------------------------------- rendering


def render_pdf_page(path: str | Path, page_index: int, dpi: int = 300) -> np.ndarray:
    """Render one PDF page to a BGR ``numpy`` image using pypdfium2."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        page = pdf[page_index]
        bitmap = page.render(scale=dpi / 72.0)
        pil_image = bitmap.to_pil().convert("RGB")
        page.close()
    finally:
        pdf.close()
    return cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)


def read_image(path: str | Path) -> list[np.ndarray]:
    """Read an image file (multi-page TIFF supported) as a list of BGR arrays."""
    from PIL import Image, ImageSequence

    frames = []
    with Image.open(path) as img:
        for frame in ImageSequence.Iterator(img):
            rgb = np.asarray(frame.convert("RGB"))
            frames.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return frames
