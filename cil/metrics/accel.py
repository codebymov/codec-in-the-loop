"""Clip-level metric helpers that run on the GPU when CuPy is available.

They call the same functions as the NumPy path (cil.metrics.colour and
cil.metrics.signal accept either array kind), in chunks that fit GPU memory.
tests/test_accel.py checks that both paths agree.
"""

from __future__ import annotations

import numpy as np

from cil.metrics import colour, signal

CHUNK = 16


def _cupy():
    try:
        import cupy

        cupy.cuda.runtime.getDeviceCount()
        return cupy
    except Exception:
        return None


def _chunks(n: int):
    return (slice(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK))


def rgb_to_planes(rgb: np.ndarray, chroma: str, use_gpu: bool = True):
    cp = _cupy() if use_gpu else None
    if cp is None:
        return colour.rgb_to_planes(rgb, chroma)
    parts = [
        [cp.asnumpy(p) for p in colour.rgb_to_planes(cp.asarray(rgb[s]), chroma)]
        for s in _chunks(len(rgb))
    ]
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))


def planes_to_rgb(y, u, v, chroma: str, mode: str = "bilinear", use_gpu: bool = True) -> np.ndarray:
    cp = _cupy() if use_gpu else None
    if cp is None:
        return colour.planes_to_rgb(y, u, v, chroma, mode)
    return np.concatenate(
        [
            cp.asnumpy(
                colour.planes_to_rgb(
                    cp.asarray(y[s]), cp.asarray(u[s]), cp.asarray(v[s]), chroma, mode
                )
            )
            for s in _chunks(len(y))
        ]
    )


def signal_metrics(
    rgb: np.ndarray, src_y: np.ndarray, dec_y, dec_u, dec_v, chroma: str, use_gpu: bool = True
) -> dict[str, float]:
    """psnr_y, psnr_rgb (after conversion back to RGB) and mean per-frame SSIM of a clip."""
    cp = _cupy() if use_gpu else None
    to = cp.asarray if cp is not None else (lambda a: a)
    se_y = se_rgb = 0.0
    ssims = []
    for s in _chunks(len(rgb)):
        y0, y1 = to(src_y[s]), to(dec_y[s])
        out = colour.planes_to_rgb(y1, to(dec_u[s]), to(dec_v[s]), chroma)
        se_y += signal.squared_error_sum(y0, y1)
        se_rgb += signal.squared_error_sum(to(rgb[s]), out)
        ssims += [signal.ssim(a, b) for a, b in zip(y0, y1, strict=True)]
    return {
        "psnr_y": signal.psnr_from_mse(se_y / src_y.size),
        "psnr_rgb": signal.psnr_from_mse(se_rgb / rgb.size),
        "ssim": float(np.mean(ssims)),
    }
