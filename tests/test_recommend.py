from pathlib import Path

import numpy as np
from PIL import Image

from team05 import recommend_pipeline


def _make_clean_image() -> Image.Image:
    """Brightness ~117, contrast ~69, haze ~0.04, noise < 0.2 (no step needed)."""
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:32, :32] = (240, 10, 10)
    arr[:32, 32:] = (10, 240, 10)
    arr[32:, :32] = (240, 240, 10)
    arr[32:, 32:] = (10, 10, 200)
    return Image.fromarray(arr)


def _make_hazy_image() -> Image.Image:
    rng = np.random.default_rng(0)
    blocks = rng.uniform(50, 230, size=(8, 12, 3))
    dark = rng.integers(0, 3, size=(8, 12))
    blocks[np.arange(8)[:, None], np.arange(12), dark] = rng.uniform(0, 10, size=(8, 12))
    scene = np.kron(blocks, np.ones((8, 8, 1)))
    hazy = scene * 0.4 + 230 * 0.6
    return Image.fromarray(np.clip(hazy, 0, 255).round().astype(np.uint8))


def test_clean_image_returns_empty_list() -> None:
    assert recommend_pipeline(_make_clean_image()) == []


def test_dark_image_recommends_adjust_gamma() -> None:
    dark = Image.new("RGB", (64, 64), color=(40, 40, 40))
    recs = recommend_pipeline(dark)
    by_func = {r["func"]: r for r in recs}
    assert "adjust_gamma" in by_func
    assert 0.3 <= by_func["adjust_gamma"]["params"]["gamma"] <= 1.0
    assert isinstance(by_func["adjust_gamma"]["reason"], str)


def test_low_contrast_image_recommends_apply_clahe() -> None:
    grad = np.tile(np.linspace(110, 140, 64), (64, 1))
    rgb = np.stack([grad] * 3, axis=-1).round().astype(np.uint8)
    recs = recommend_pipeline(Image.fromarray(rgb))
    by_func = {r["func"]: r for r in recs}
    assert "apply_clahe" in by_func
    assert 2.0 <= by_func["apply_clahe"]["params"]["clip_limit"] <= 4.0


def test_noisy_image_recommends_denoise_bilateral() -> None:
    grad = np.tile(np.linspace(60, 190, 96), (64, 1))
    noisy = grad + np.random.default_rng(0).normal(0, 10, grad.shape)
    rgb = np.stack([noisy] * 3, axis=-1)
    img = Image.fromarray(np.clip(rgb, 0, 255).round().astype(np.uint8))
    recs = recommend_pipeline(img)
    by_func = {r["func"]: r for r in recs}
    assert "denoise_bilateral" in by_func
    assert 25.0 <= by_func["denoise_bilateral"]["params"]["sigma_color"] <= 120.0


def test_hazy_image_recommends_dehaze_dark_channel() -> None:
    recs = recommend_pipeline(_make_hazy_image())
    by_func = {r["func"]: r for r in recs}
    assert "dehaze_dark_channel" in by_func
    assert 0.80 <= by_func["dehaze_dark_channel"]["params"]["omega"] <= 0.95


def test_overexposed_image_does_not_recommend_dehaze() -> None:
    overexposed = Image.new("RGB", (64, 64), color=(245, 245, 245))
    funcs = [r["func"] for r in recommend_pipeline(overexposed)]
    assert "dehaze_dark_channel" not in funcs


def test_path_and_pil_input_return_same_recommendations(tmp_path: Path) -> None:
    img = Image.new("RGB", (64, 64), color=(35, 35, 35))
    img_path = tmp_path / "dark.png"
    img.save(img_path)
    assert recommend_pipeline(str(img_path)) == recommend_pipeline(img)