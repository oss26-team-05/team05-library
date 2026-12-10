import numpy as np
import pytest
from PIL import Image

from team05 import analyze_image


def _to_image(arr: np.ndarray) -> Image.Image:
    """Convert a float array in [0, 255] to an 8-bit RGB image."""
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8))


def _gradient(low: float, high: float) -> np.ndarray:
    """Return a smooth 64x96 horizontal gradient between ``low`` and ``high``."""
    return np.tile(np.linspace(low, high, 96), (64, 1))


def _colorful_scene() -> np.ndarray:
    """Return a 64x96 haze-free scene: every block has one channel near zero."""
    rng = np.random.default_rng(0)
    blocks = rng.uniform(50, 230, size=(8, 12, 3))
    dark = rng.integers(0, 3, size=(8, 12))
    blocks[np.arange(8)[:, None], np.arange(12), dark] = rng.uniform(0, 10, size=(8, 12))
    return np.kron(blocks, np.ones((8, 8, 1)))


def test_returns_four_float_measurements():
    stats = analyze_image(_to_image(_gradient(0, 255)))
    assert set(stats) == {"brightness", "contrast", "noise", "haze"}
    assert all(isinstance(value, float) for value in stats.values())


def test_black_image_scores_zero():
    stats = analyze_image(_to_image(np.zeros((64, 96))))
    assert stats == {"brightness": 0.0, "contrast": 0.0, "noise": 0.0, "haze": 0.0}


def test_brightness_is_lower_for_dark_image():
    dark = analyze_image(_to_image(_gradient(0, 60)))
    bright = analyze_image(_to_image(_gradient(150, 255)))
    assert dark["brightness"] < bright["brightness"]


def test_contrast_is_lower_for_flat_image():
    flat = analyze_image(_to_image(_gradient(110, 140)))
    wide = analyze_image(_to_image(_gradient(0, 255)))
    assert flat["contrast"] < wide["contrast"]


def test_noise_estimate_matches_added_noise():
    clean = _gradient(60, 190)
    noisy = clean + np.random.default_rng(0).normal(0, 10, clean.shape)
    assert analyze_image(_to_image(clean))["noise"] < 1.0
    assert analyze_image(_to_image(noisy))["noise"] == pytest.approx(10, abs=1.5)


def test_haze_is_higher_for_hazy_image():
    scene = _colorful_scene()
    hazy = scene * 0.4 + 230 * 0.6  # transmission 0.4, airlight 230
    assert analyze_image(_to_image(scene))["haze"] < 0.1
    assert analyze_image(_to_image(hazy))["haze"] > 0.5


def test_path_and_pil_input_give_same_result(tmp_path):
    img = _to_image(_colorful_scene())
    path = tmp_path / "scene.png"
    img.save(path)
    assert analyze_image(str(path)) == analyze_image(img)


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        analyze_image("does/not/exist.png")
