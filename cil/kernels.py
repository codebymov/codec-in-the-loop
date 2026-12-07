"""Python access to the native NV12 -> RGB kernel, and its benchmark (X2)."""

from __future__ import annotations

import time

import numpy as np

try:
    from cil import _native
except ImportError:  # built by scripts/build_native.sh
    _native = None


def available() -> list[str]:
    if _native is None:
        return []
    return ["scalar", "avx2"] if _native.has_avx2() else ["scalar"]


def planes_to_nv12(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Planar 4:2:0 -> (Y, interleaved UV [H/2, W])."""
    uv = np.empty((u.shape[0], u.shape[1] * 2), np.uint8)
    uv[:, 0::2], uv[:, 1::2] = u, v
    return np.ascontiguousarray(y), uv


def nv12_to_rgb(y: np.ndarray, uv: np.ndarray, impl: str = "scalar") -> np.ndarray:
    if _native is None:
        raise RuntimeError("native kernel not built; run scripts/build_native.sh")
    return _native.nv12_to_rgb(y, uv, impl)


def benchmark(
    resolution: int, impl: str, min_seconds: float = 0.5, repeats: int = 5, seed: int = 0
) -> dict:
    """Single-thread throughput on one random frame. Returns the best of ``repeats``."""
    rng = np.random.default_rng(seed)
    y = rng.integers(16, 236, (resolution, resolution), dtype=np.uint8)
    uv = rng.integers(16, 241, (resolution // 2, resolution), dtype=np.uint8)
    nv12_to_rgb(y, uv, impl)  # warm up
    best = float("inf")
    for _ in range(repeats):
        n, t0 = 0, time.perf_counter()
        while (elapsed := time.perf_counter() - t0) < min_seconds:
            nv12_to_rgb(y, uv, impl)
            n += 1
        best = min(best, elapsed / n)
    return {
        "kernel": "nv12_to_rgb",
        "impl": impl,
        "resolution": resolution,
        "threads": 1,
        "seconds_per_frame": best,
        "frames_per_second": 1 / best,
        "megapixels_per_second": resolution * resolution / best / 1e6,
    }
