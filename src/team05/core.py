"""Core image preprocessing functions for ClearVision."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

ImageInput = Union[str, Path, Image.Image]


def _load_rgb(image: ImageInput) -> Image.Image:
    """Load an image from a file path or PIL Image and convert it to RGB.

    Args:
        image (str | Path | PIL.Image.Image): Path to an input image file or
            an already opened PIL Image object.

    Returns:
        PIL.Image.Image: RGB image ready for preprocessing.

    Raises:
        TypeError: If ``image`` is not a path or ``PIL.Image.Image``.
        FileNotFoundError: If the given file path does not exist.
    """
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    raise TypeError("image must be a file path (str, Path) or PIL.Image.Image")


def adjust_gamma(path: ImageInput, gamma: float = 0.5) -> Image.Image:
    """Adjust image brightness using non-linear gamma correction for low-light images.

    Args:
        path (str | Path | PIL.Image.Image): Path to the input image file or a
            PIL Image object.
        gamma (float): Gamma correction factor. Values < 1.0 brighten dark regions.

    Returns:
        PIL.Image.Image: Brightness-adjusted RGB image preserving original resolution.

    Raises:
        ValueError: If ``gamma`` is not positive.
        TypeError: If ``path`` is not a valid path or ``PIL.Image.Image``.
        FileNotFoundError: If ``path`` is a file path that does not exist.

    Examples:
        >>> img = adjust_gamma("samples/night.jpg", gamma=0.5)
        >>> img.mode
        'RGB'
    """
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    img = _load_rgb(path)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    corrected = np.clip((arr ** gamma) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(corrected)


def apply_clahe(
    path: ImageInput, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)
) -> Image.Image:
    """Enhance local contrast using Contrast Limited Adaptive Histogram Equalization.

    Args:
        path (str | Path | PIL.Image.Image): Path to the input image file or a
            PIL Image object.
        clip_limit (float): Threshold for contrast limiting to prevent noise amplification.
        tile_grid_size (tuple[int, int]): Size of grid for histogram equalization.

    Returns:
        PIL.Image.Image: Contrast-enhanced RGB image.

    Raises:
        ValueError: If ``clip_limit`` is not positive.

    Examples:
        >>> img = apply_clahe("samples/night.jpg", clip_limit=2.0)
        >>> img.size[0] > 0
        True
    """
    raise NotImplementedError


def denoise_bilateral(
    path: ImageInput, d: int = 9, sigma_color: float = 75.0, sigma_space: float = 75.0
) -> Image.Image:
    """Reduce high-frequency sensor noise while preserving sharp edges.

    Args:
        path (str | Path | PIL.Image.Image): Path to the input image file or a
            PIL Image object.
        d (int): Diameter of each pixel neighborhood used during filtering.
        sigma_color (float): Filter sigma in the color space.
        sigma_space (float): Filter sigma in the coordinate space.

    Returns:
        PIL.Image.Image: Denoised RGB image with preserved edges.

    Raises:
        ValueError: If ``d`` is not a positive integer.

    Examples:
        >>> img = denoise_bilateral("samples/noisy.jpg", d=9)
        >>> img.mode
        'RGB'
    """
    raise NotImplementedError


def dehaze_dark_channel(path: ImageInput, omega: float = 0.95) -> Image.Image:
    """Remove haze and atmospheric scattering using Dark Channel Prior.

    Args:
        path (str | Path | PIL.Image.Image): Path to the input hazy image file
            or a PIL Image object.
        omega (float): Haze removal retention factor between 0.0 and 1.0.

    Returns:
        PIL.Image.Image: Dehazed RGB image with restored visibility.

    Raises:
        ValueError: If ``omega`` is not between 0.0 and 1.0.

    Examples:
        >>> img = dehaze_dark_channel("samples/foggy.jpg", omega=0.95)
        >>> img.mode
        'RGB'
    """
    raise NotImplementedError

def measure_brightness(path: ImageInput) -> float:
    """Measure the average perceived brightness of an image.

    Args:
        path (str | Path | PIL.Image.Image): Path to the input image file or a
            PIL Image object.

    Returns:
        float: Mean luminance value in the range [0.0, 255.0].

    Raises:
        TypeError: If ``path`` is not a valid path or ``PIL.Image.Image``.
        FileNotFoundError: If ``path`` is a file path that does not exist.

    Examples:
        >>> brightness = measure_brightness("samples/night.jpg")
        >>> 0.0 <= brightness <= 255.0
        True
    """
    img = _load_rgb(path)
    arr = np.asarray(img, dtype=np.float64)
    luminance = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return float(np.mean(luminance))
