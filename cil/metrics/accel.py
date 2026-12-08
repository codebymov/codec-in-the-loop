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


def limit_gpu_memory(megabytes: int | None) -> bool:
    """Cap CuPy's memory pool in this process. The pool otherwise keeps every block it has
    ever used; with a cap it reuses or frees them first. Results are unaffected."""
    cp = _cupy()
    if cp is None or not megabytes:
        return False
    cp.get_default_memory_pool().set_limit(size=int(megabytes) << 20)
    return True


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


_GPU_LUT: dict = {}


def _lut_on_gpu(cp, lut: np.ndarray):
    key = id(lut)
    if key not in _GPU_LUT:
        _GPU_LUT.clear()
        _GPU_LUT[key] = (lut, cp.asarray(lut))  # the host table is kept so its id stays unique
    return _GPU_LUT[key][1]


def _classify(xp, rgb, lut):
    """Same table lookup as cil.metrics.physics.classify, for either array kind."""
    idx = (rgb[..., 0].astype(xp.uint32) << 16) | (rgb[..., 1].astype(xp.uint32) << 8)
    return lut[idx | rgb[..., 2]]


def classify(rgb: np.ndarray, lut: np.ndarray, use_gpu: bool = True) -> np.ndarray:
    """Class map of a uint8 RGB clip. Exact table lookup, so both paths give identical maps."""
    cp = _cupy() if use_gpu else None
    if cp is None:
        return _classify(np, rgb, lut)
    table = _lut_on_gpu(cp, lut)
    return np.concatenate(
        [cp.asnumpy(_classify(cp, cp.asarray(rgb[s]), table)) for s in _chunks(len(rgb))]
    )


def planes_to_labels(y, u, v, chroma: str, lut: np.ndarray, use_gpu: bool = True) -> np.ndarray:
    """Decoded planes -> RGB (bilinear chroma) -> class map, without moving the RGB to the host."""
    cp = _cupy() if use_gpu else None
    if cp is None:
        return _classify(np, colour.planes_to_rgb(y, u, v, chroma), lut)
    table = _lut_on_gpu(cp, lut)
    return np.concatenate(
        [
            cp.asnumpy(
                _classify(
                    cp,
                    colour.planes_to_rgb(
                        cp.asarray(y[s]), cp.asarray(u[s]), cp.asarray(v[s]), chroma
                    ),
                    table,
                )
            )
            for s in _chunks(len(y))
        ]
    )
