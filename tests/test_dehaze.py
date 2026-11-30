import numpy as np
import pytest
from PIL import Image

from team05 import dehaze_dark_channel


def _make_scene(seed: int = 0) -> np.ndarray:
    """Return a colorful 64x96 haze-free scene with values in [0, 1]."""
    rng = np.random.default_rng(seed)
    blocks = rng.uniform(0.2, 0.9, size=(8, 12, 3))
    # Dark channel prior: each haze-free patch has one channel near zero.
    dark = rng.integers(0, 3, size=(8, 12))
    blocks[np.arange(8)[:, None], np.arange(12), dark] = rng.uniform(0.0, 0.05, size=(8, 12))
    return np.kron(blocks, np.ones((8, 8, 1)))


def _save(arr: np.ndarray, path) -> str:
    Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype(np.uint8)).save(path)
    return str(path)


def test_returns_rgb_image_with_same_size(tmp_path):
    path = _save(_make_scene(), tmp_path / "scene.png")
    result = dehaze_dark_channel(path)
    assert result.mode == "RGB"
    assert result.size == (96, 64)


def test_omega_zero_keeps_image_unchanged(tmp_path):
    path = _save(_make_scene(), tmp_path / "scene.png")
    result = np.asarray(dehaze_dark_channel(path, omega=0.0), dtype=int)
    original = np.asarray(Image.open(path), dtype=int)
    assert np.abs(result - original).max() <= 1


def test_removes_synthetic_haze(tmp_path):
    scene = _make_scene()
    # Haze gets thicker with distance: t = 0.9 at the bottom, 0.05 at the top.
    transmission = np.linspace(0.05, 0.9, scene.shape[0])[:, None, None]
    airlight = 0.9
    hazy = scene * transmission + airlight * (1 - transmission)
    path = _save(hazy, tmp_path / "hazy.png")

    restored = np.asarray(dehaze_dark_channel(path), dtype=float) / 255.0
    error_before = np.abs(hazy - scene).mean()
    error_after = np.abs(restored - scene).mean()
    # omega < 1 keeps a little haze on purpose and the haziest rows are
    # below the t0 floor, so we expect a clear improvement, not perfection.
    assert error_after < 0.7 * error_before
    assert restored.std() > hazy.std()  # contrast is recovered


@pytest.mark.parametrize("omega", [-0.1, 1.5])
def test_rejects_omega_out_of_range(tmp_path, omega):
    path = _save(_make_scene(), tmp_path / "scene.png")
    with pytest.raises(ValueError):
        dehaze_dark_channel(path, omega=omega)


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        dehaze_dark_channel("does/not/exist.png")
