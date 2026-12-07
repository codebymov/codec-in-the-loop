"""Signal-quality metrics: PSNR and SSIM."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def _on_gpu(a) -> bool:
    return type(a).__module__.split(".")[0] == "cupy"


def squared_error_sum(a, b) -> float:
    """Sum of squared differences (NumPy or CuPy input); lets callers pool MSE over chunks."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    d = a.astype(np.float64) - b.astype(np.float64)
    return float((d * d).sum())


def mse(a, b) -> float:
    return squared_error_sum(a, b) / a.size


def psnr_from_mse(m: float, peak: float = 255.0) -> float:
    """PSNR in dB; ``inf`` for identical inputs (never capped)."""
    return float("inf") if m == 0 else float(10 * np.log10(peak * peak / m))


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    """PSNR over everything in the arrays (for a clip: MSE pooled over frames)."""
    return psnr_from_mse(mse(a, b), peak)


def ssim(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    """Mean SSIM of one 2-D plane (Wang et al. 2004: 11-tap Gaussian, sigma 1.5).

    The 5-pixel border, where the window is incomplete, is excluded.
    """
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("ssim expects two 2-D planes of equal shape")
    x, y = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2

    if _on_gpu(a):
        from cupyx.scipy.ndimage import gaussian_filter as gauss
    else:
        gauss = gaussian_filter

    def blur(z):
        return gauss(z, sigma=1.5, truncate=3.5, mode="reflect")  # radius 5

    mx, my = blur(x), blur(y)
    vx = blur(x * x) - mx * mx
    vy = blur(y * y) - my * my
    cxy = blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(s[5:-5, 5:-5].mean())


def ssim_clip(a: np.ndarray, b: np.ndarray) -> float:
    """Mean per-frame SSIM for planes stacked as [T, H, W]."""
    return float(np.mean([ssim(fa, fb) for fa, fb in zip(a, b, strict=True)]))
