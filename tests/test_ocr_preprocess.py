import numpy as np
import pytest

from reqrag.ingest.ocr import (
    PreprocessConfig,
    _words_to_text,
    adaptive_threshold,
    denoise,
    deskew,
    despeckle,
    estimate_skew,
    find_tesseract,
    preprocess,
    rotate,
    to_grayscale,
)


@pytest.mark.parametrize("method", ["projection", "min_area_rect"])
@pytest.mark.parametrize("angle", [3.0, -2.5, 4.5, -6.0])
def test_estimate_skew_recovers_known_rotation(text_page_image, method, angle):
    rotated = rotate(text_page_image, angle)
    estimated = estimate_skew(to_grayscale(rotated), method=method)
    assert abs(estimated - angle) <= 1.0


def test_deskew_straightens_the_page(text_page_image):
    gray = to_grayscale(rotate(text_page_image, 3.5))
    straightened, angle = deskew(gray)
    assert abs(angle - 3.5) <= 1.0
    assert abs(estimate_skew(straightened)) <= 0.5


def test_unrotated_page_has_near_zero_skew(text_page_image):
    assert abs(estimate_skew(to_grayscale(text_page_image))) <= 0.5


def test_grayscale_handles_gray_bgr_and_bgra():
    bgr = np.zeros((10, 10, 3), np.uint8)
    bgra = np.zeros((10, 10, 4), np.uint8)
    assert to_grayscale(bgr).shape == (10, 10)
    assert to_grayscale(bgra).shape == (10, 10)
    assert to_grayscale(bgr[:, :, 0]).shape == (10, 10)


@pytest.mark.parametrize("method", ["nlmeans", "median"])
def test_denoise_reduces_noise(method):
    rng = np.random.default_rng(0)
    clean = np.full((120, 120), 200, np.uint8)
    noisy = np.clip(clean + rng.normal(0, 12, clean.shape), 0, 255).astype(np.uint8)
    assert denoise(noisy, method).std() < noisy.std() * 0.6


def test_adaptive_threshold_is_binary(text_page_image):
    binary = adaptive_threshold(to_grayscale(text_page_image))
    assert set(np.unique(binary)) <= {0, 255}


def test_adaptive_threshold_copes_with_uneven_lighting(text_page_image):
    gray = to_grayscale(text_page_image).astype(np.float32)
    gradient = np.linspace(0.45, 1.0, gray.shape[1], dtype=np.float32)
    shaded = (gray * gradient[None, :]).astype(np.uint8)
    binary = adaptive_threshold(shaded)
    # The darkened left side must not turn into a solid black block.
    left = binary[:, : gray.shape[1] // 4]
    assert (left == 255).mean() > 0.8


def test_steps_can_be_toggled(text_page_image):
    rotated = rotate(text_page_image, 3.0)
    full = preprocess(rotated, PreprocessConfig())
    assert full.steps == [
        "grayscale",
        "denoise:median",
        "deskew:projection",
        "threshold:adaptive",
        "despeckle",
    ]
    assert full.skew_angle is not None

    off = preprocess(rotated, PreprocessConfig.disabled())
    assert off.steps == []
    assert off.image is rotated

    only_deskew = preprocess(rotated, PreprocessConfig(denoise=None, threshold=False))
    assert only_deskew.steps == ["grayscale", "deskew:projection"]


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        PreprocessConfig(denoise="gaussian")
    with pytest.raises(ValueError):
        PreprocessConfig(deskew_method="hough")
    with pytest.raises(ValueError):
        PreprocessConfig(threshold_block_size=30)
    with pytest.raises(ValueError):
        PreprocessConfig(median_ksize=4)


def test_despeckle_removes_dots_but_keeps_strokes():
    page = np.full((60, 60), 255, np.uint8)
    page[10, 10] = 0  # 1 px speck
    page[20:22, 30:32] = 0  # 4 px speck
    page[40:44, 5:55] = 0  # a 200 px stroke
    cleaned = despeckle(page, max_area=12)
    assert cleaned[10, 10] == 255 and cleaned[20, 30] == 255
    assert (cleaned[40:44, 5:55] == 0).all()


def test_words_to_text_rebuilds_lines_and_paragraphs():
    data = {
        "text": ["Hello", "world", "", "Second", "line", "New", "para"],
        "conf": [90, 80, -1, 70, 60, 95, 85],
        "block_num": [1, 1, 1, 1, 1, 2, 2],
        "par_num": [1, 1, 1, 1, 1, 1, 1],
        "line_num": [1, 1, 1, 2, 2, 1, 1],
    }
    text, confs = _words_to_text(data)
    assert text == "Hello world\nSecond line\n\nNew para"
    assert confs == [90, 80, 70, 60, 95, 85]


def test_find_tesseract_respects_env(monkeypatch, tmp_path):
    fake = tmp_path / "tesseract.exe"
    fake.write_text("")
    monkeypatch.setenv("TESSERACT_CMD", str(fake))
    assert find_tesseract() == str(fake)
    monkeypatch.setenv("TESSERACT_CMD", str(tmp_path / "missing.exe"))
    assert find_tesseract() is None
