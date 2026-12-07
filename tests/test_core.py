from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from team05.core import adjust_gamma, measure_brightness


def test_measure_brightness_black_image() -> None:
    black = Image.new("RGB", (10, 10), color=(0, 0, 0))
    assert measure_brightness(black) == pytest.approx(0.0)


def test_measure_brightness_white_image() -> None:
    white = Image.new("RGB", (10, 10), color=(255, 255, 255))
    assert measure_brightness(white) == pytest.approx(255.0)


def test_measure_brightness_rgb_weights() -> None:
    red = Image.new("RGB", (10, 10), color=(255, 0, 0))
    assert measure_brightness(red) == pytest.approx(0.299 * 255, rel=1e-3)


def test_measure_brightness_from_file_path(tmp_path: Path) -> None:
    img_path = tmp_path / "gray.png"
    Image.new("RGB", (10, 10), color=(128, 128, 128)).save(img_path)
    assert measure_brightness(img_path) == pytest.approx(128.0)
    assert measure_brightness(str(img_path)) == pytest.approx(128.0)


def test_measure_brightness_invalid_input(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        measure_brightness(123)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        measure_brightness(tmp_path / "does_not_exist.png")


def test_adjust_gamma_identity() -> None:
    img = Image.new("RGB", (10, 10), color=(128, 128, 128))
    result = adjust_gamma(img, gamma=1.0)
    assert isinstance(result, Image.Image)
    assert result.size == img.size
    assert np.allclose(np.asarray(result), np.asarray(img), atol=1)


def test_adjust_gamma_brightens_when_gamma_less_than_one() -> None:
    dark = Image.new("RGB", (10, 10), color=(50, 50, 50))
    brighter = adjust_gamma(dark, gamma=0.5)
    assert measure_brightness(brighter) > measure_brightness(dark)


def test_adjust_gamma_darkens_when_gamma_greater_than_one() -> None:
    bright = Image.new("RGB", (10, 10), color=(200, 200, 200))
    darker = adjust_gamma(bright, gamma=2.0)
    assert measure_brightness(darker) < measure_brightness(bright)


def test_adjust_gamma_invalid_gamma() -> None:
    img = Image.new("RGB", (10, 10), color=(100, 100, 100))
    with pytest.raises(ValueError):
        adjust_gamma(img, gamma=0.0)
    with pytest.raises(ValueError):
        adjust_gamma(img, gamma=-1.5)
