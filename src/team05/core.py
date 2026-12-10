"""Core image preprocessing functions for ClearVision."""

from __future__ import annotations

from pathlib import Path
from typing import Union
from typing import Any, Union

import cv2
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
    if clip_limit <= 0:
        raise ValueError("clip_limit must be positive")

    img = _load_rgb(path)
    arr = np.asarray(img, dtype=np.uint8)

    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )
    l = clahe.apply(l)

    enhanced_lab = cv2.merge((l, a, b))
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

    return Image.fromarray(enhanced_rgb)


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
    if d <= 0:
        raise ValueError("d must be a positive integer")

    import cv2

    img = _load_rgb(path)
    arr = np.asarray(img, dtype=np.uint8)

    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    denoised_bgr = cv2.bilateralFilter(bgr, d, sigma_color, sigma_space)
    denoised_rgb = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2RGB)

    return Image.fromarray(denoised_rgb)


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
    if not 0.0 <= omega <= 1.0:
        raise ValueError("omega must be between 0.0 and 1.0")
    img = _load_rgb(path)
    hazy = np.asarray(img, dtype=np.float64) / 255.0

    # 1. Dark channel: per-pixel minimum over RGB, then over a local patch.
    dark = _min_filter(hazy.min(axis=2), _DEHAZE_PATCH_RADIUS)

    # 2. Atmospheric light A: brightest input pixels among the top 0.1%
    #    of the dark channel (the most haze-opaque region).
    n_top = max(1, dark.size // 1000)
    top = np.argpartition(dark.ravel(), -n_top)[-n_top:]
    candidates = hazy.reshape(-1, 3)[top]
    atmosphere = np.maximum(candidates[candidates.sum(axis=1).argmax()], 1e-6)

    # 3. Transmission t(x) = 1 - omega * dark_channel(I / A), refined with
    #    a guided filter so edges stay sharp (no blocky halos).
    normalized_dark = _min_filter((hazy / atmosphere).min(axis=2), _DEHAZE_PATCH_RADIUS)
    transmission = 1.0 - omega * normalized_dark
    transmission = _guided_filter(hazy.mean(axis=2), transmission, radius=30, eps=1e-3)
    transmission = np.clip(transmission, _DEHAZE_MIN_TRANSMISSION, 1.0)

    # 4. Scene radiance J = (I - A) / t + A.
    restored = (hazy - atmosphere) / transmission[..., None] + atmosphere
    return Image.fromarray(np.clip(restored * 255.0, 0, 255).round().astype(np.uint8))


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


def analyze_image(path: ImageInput) -> dict[str, float]:
    """Measure brightness, contrast, noise and haze to describe image quality.

    Each value is linked to the preprocessing function that fixes it:
    low ``brightness`` → ``adjust_gamma``, low ``contrast`` → ``apply_clahe``,
    high ``noise`` → ``denoise_bilateral``, high ``haze`` → ``dehaze_dark_channel``.

    Args:
        path (str | Path | PIL.Image.Image): Path to the input image file or a
            PIL Image object.

    Returns:
        dict[str, float]: Measured values with the following keys.

        - ``brightness``: Mean luminance in [0.0, 255.0] (same as ``measure_brightness``).
        - ``contrast``: Standard deviation of luminance in [0.0, 127.5].
        - ``noise``: Estimated standard deviation of noise on the 0–255 scale
          (Immerkær, 1996).
        - ``haze``: Mean of the dark channel in [0.0, 1.0]. Very bright scenes
          such as snow or overexposed photos also score high.

    Raises:
        TypeError: If ``path`` is not a valid path or ``PIL.Image.Image``.
        FileNotFoundError: If ``path`` is a file path that does not exist.

    Examples:
        >>> stats = analyze_image("samples/foggy.jpg")
        >>> sorted(stats)
        ['brightness', 'contrast', 'haze', 'noise']
    """
    img = _load_rgb(path)
    rgb = np.asarray(img, dtype=np.float64)
    luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    dark_channel = _min_filter(rgb.min(axis=2) / 255.0, _DEHAZE_PATCH_RADIUS)
    return {
        "brightness": measure_brightness(img),
        "contrast": float(luminance.std()),
        "noise": _estimate_noise(luminance),
        "haze": float(dark_channel.mean()),
    }
def recommend_pipeline(path: ImageInput) -> list[dict[str, Any]]:
    """Recommend preprocessing functions and parameters from image metrics.

    Uses :func:`analyze_image` to inspect brightness, contrast, noise, and haze,
    then returns an ordered list of recommended steps following the pipeline
    order defined in ``docs/proposal.md``.

    Args:
        path (str | Path | PIL.Image.Image): Path to the input image file or a
            PIL Image object.

    Returns:
        list[dict[str, Any]]: Ordered recommendations where each item has
            ``func`` (function name), ``params`` (keyword argument dict), and
            ``reason`` (human-readable explanation with measured value).
            Returns an empty list if no enhancement is needed.

    Raises:
        TypeError: If ``path`` is not a valid path or ``PIL.Image.Image``.
        FileNotFoundError: If ``path`` is a file path that does not exist.

    Examples:
        >>> recs = recommend_pipeline("samples/night.jpg")
        >>> isinstance(recs, list)
        True
    """
    metrics = analyze_image(path)
    brightness = metrics["brightness"]
    contrast = metrics["contrast"]
    noise = metrics["noise"]
    haze = metrics["haze"]

    recommendations: list[dict[str, Any]] = []

    # 1. 저조도 밝기 보정: 평균 밝기를 중간(0.5)으로 맞추는 감마 추정 (0.3~1.0 제한)
    if brightness < 90.0:
        ratio = max(brightness / 255.0, 1e-3)
        raw_gamma = float(np.log(0.5) / np.log(ratio))
        gamma = round(max(0.3, min(1.0, raw_gamma)), 2)
        recommendations.append(
            {
                "func": "adjust_gamma",
                "params": {"gamma": gamma},
                "reason": f"평균 밝기 {brightness:.1f}/255 (기준 90 미만)",
            }
        )

    # 2. 국소 대비 개선: 휘도 표준편차가 낮을수록 clip_limit을 2.0~4.0 범위로 상향
    if contrast < 40.0:
        clip_limit = round(min(4.0, max(2.0, 4.0 - (contrast / 40.0) * 2.0)), 2)
        recommendations.append(
            {
                "func": "apply_clahe",
                "params": {"clip_limit": clip_limit, "tile_grid_size": (8, 8)},
                "reason": f"휘도 대비(표준편차) {contrast:.1f} (기준 40 미만)",
            }
        )

    # 3. 노이즈 제거: Immerkær 추정치(0~255 스케일)에 비례해 sigma_color 설정
    if noise >= 3.0:
        sigma_color = round(min(120.0, max(25.0, noise * 10.0)), 1)
        recommendations.append(
            {
                "func": "denoise_bilateral",
                "params": {
                    "d": 9,
                    "sigma_color": sigma_color,
                    "sigma_space": sigma_color,
                },
                "reason": f"추정 노이즈 {noise:.2f} (기준 3.0 이상)",
            }
        )

    # 4. 안개 제거: 다크 채널 평균이 높고 너무 어둡거나 과노출이 아닌 경우
    if haze >= 0.35 and 60.0 <= brightness <= 215.0:
        omega = round(min(0.95, max(0.80, 0.80 + (haze - 0.35) * 0.3)), 2)
        recommendations.append(
            {
                "func": "dehaze_dark_channel",
                "params": {"omega": omega},
                "reason": f"다크 채널 평균(안개 지수) {haze:.2f} (기준 0.35 이상)",
            }
        )

    return recommendations


def _estimate_noise(gray: np.ndarray) -> float:
    """Estimate the noise standard deviation of a grayscale image (Immerkær, 1996).

    A 3x3 Laplacian-difference kernel cancels smooth regions and edges, so the
    remaining response is mostly noise.
    """
    height, width = gray.shape
    if height < 3 or width < 3:
        return 0.0
    # Kernel [[1, -2, 1], [-2, 4, -2], [1, -2, 1]] applied with array slicing.
    response = (
        gray[:-2, :-2] - 2 * gray[:-2, 1:-1] + gray[:-2, 2:]
        - 2 * gray[1:-1, :-2] + 4 * gray[1:-1, 1:-1] - 2 * gray[1:-1, 2:]
        + gray[2:, :-2] - 2 * gray[2:, 1:-1] + gray[2:, 2:]
    )
    return float(np.sqrt(np.pi / 2) * np.abs(response).sum() / (6 * (width - 2) * (height - 2)))


_DEHAZE_PATCH_RADIUS = 7  # 15x15 patch, as in He et al. (2009)
_DEHAZE_MIN_TRANSMISSION = 0.3  # lower bound t0; keeps dense fog from amplifying JPEG noise


def _min_filter(arr: np.ndarray, radius: int) -> np.ndarray:
    """Return the minimum over a (2r+1)x(2r+1) window, computed separably."""
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        padded = np.pad(arr, pad, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=axis)
        arr = windows.min(axis=-1)
    return arr


def _box_mean(arr: np.ndarray, radius: int) -> np.ndarray:
    """Return the mean over a (2r+1)x(2r+1) window using cumulative sums."""
    size = 2 * radius + 1
    padded = np.pad(arr, radius + 1, mode="edge")
    summed = padded.cumsum(axis=0).cumsum(axis=1)
    window = summed[size:, size:] - summed[:-size, size:] - summed[size:, :-size] + summed[:-size, :-size]
    return window[: arr.shape[0], : arr.shape[1]] / (size * size)


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Edge-preserving smoothing of ``src`` guided by ``guide`` (He et al., 2010)."""
    mean_g = _box_mean(guide, radius)
    mean_s = _box_mean(src, radius)
    cov_gs = _box_mean(guide * src, radius) - mean_g * mean_s
    var_g = _box_mean(guide * guide, radius) - mean_g * mean_g
    a = cov_gs / (var_g + eps)
    b = mean_s - a * mean_g
    return _box_mean(a, radius) * guide + _box_mean(b, radius)
