"""Reference colour conversion, in NumPy.

All RGB<->YUV maths in the benchmark goes through this module so that the
conversion is fixed, documented and independent of any FFmpeg scaler setting:

- matrix: BT.601, limited ("TV") range, 8 bit;
- 4:2:0 / 4:2:2 downsampling: box average (chroma sited at the block centre);
- chroma upsampling: ``bilinear`` (default for metrics) or ``nearest``
  (sample replication, what the native NV12 kernel implements).

Every function accepts NumPy or CuPy arrays and returns the same kind, so the
runners can do the identical arithmetic on the GPU.
"""

from __future__ import annotations

import numpy as np


def _xp(a):
    """NumPy, or CuPy if ``a`` lives on the GPU."""
    if type(a).__module__.split(".")[0] == "cupy":
        import cupy

        return cupy
    return np


# BT.601 luma coefficients.
KR, KG, KB = 0.299, 0.587, 0.114

CHROMA_SHIFT = {"yuv420p": (1, 1), "yuv422p": (0, 1), "yuv444p": (0, 0)}  # (vertical, horizontal)


def rgb_to_yuv444(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB [..., H, W, 3] -> uint8 YUV [..., H, W, 3], BT.601 limited range."""
    xp = _xp(rgb)
    f = rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = KR * r + KG * g + KB * b
    cb = (b - y) / (2 * (1 - KB))
    cr = (r - y) / (2 * (1 - KR))
    out = xp.stack([16 + y * (219 / 255), 128 + cb * (224 / 255), 128 + cr * (224 / 255)], axis=-1)
    return xp.clip(xp.rint(out), 0, 255).astype(np.uint8)


def yuv444_to_rgb(yuv: np.ndarray) -> np.ndarray:
    """uint8 YUV [..., H, W, 3] -> uint8 RGB, inverse of :func:`rgb_to_yuv444`."""
    xp = _xp(yuv)
    f = yuv.astype(np.float32)
    y = (f[..., 0] - 16) * (255 / 219)
    cb = (f[..., 1] - 128) * (255 / 224)
    cr = (f[..., 2] - 128) * (255 / 224)
    r = y + 2 * (1 - KR) * cr
    b = y + 2 * (1 - KB) * cb
    g = (y - KR * r - KB * b) / KG
    return xp.clip(xp.rint(xp.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


def subsample(plane: np.ndarray, chroma: str) -> np.ndarray:
    """Box-average a full-resolution chroma plane [..., H, W] for ``chroma``."""
    sv, sh = CHROMA_SHIFT[chroma]
    p = plane.astype(np.uint16)
    if sh:
        p = p[..., :, 0::2] + p[..., :, 1::2]
    if sv:
        p = p[..., 0::2, :] + p[..., 1::2, :]
    n = (1 << sv) * (1 << sh)
    return ((p + n // 2) // n).astype(np.uint8)


def _upsample_axis(p: np.ndarray, axis: int, mode: str) -> np.ndarray:
    xp = _xp(p)
    if mode == "nearest":
        return xp.repeat(p, 2, axis=axis)
    # Bilinear for centre-sited chroma: outputs at +-1/4 sample from each input.
    p = xp.moveaxis(p.astype(np.float32), axis, -1)
    prev = xp.concatenate([p[..., :1], p[..., :-1]], axis=-1)
    nxt = xp.concatenate([p[..., 1:], p[..., -1:]], axis=-1)
    out = xp.empty(p.shape[:-1] + (p.shape[-1] * 2,), np.float32)
    out[..., 0::2] = 0.75 * p + 0.25 * prev
    out[..., 1::2] = 0.75 * p + 0.25 * nxt
    return xp.moveaxis(out, -1, axis)


def upsample(plane: np.ndarray, chroma: str, mode: str = "bilinear") -> np.ndarray:
    """Upsample a chroma plane [..., h, w] back to full resolution (float32 or uint8)."""
    if mode not in ("bilinear", "nearest"):
        raise ValueError(mode)
    sv, sh = CHROMA_SHIFT[chroma]
    p = plane
    if sh:
        p = _upsample_axis(p, -1, mode)
    if sv:
        p = _upsample_axis(p, -2, mode)
    return p


def rgb_to_planes(rgb: np.ndarray, chroma: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """uint8 RGB [..., H, W, 3] -> planar (Y, U, V) for pix_fmt ``chroma``."""
    yuv = rgb_to_yuv444(rgb)
    return yuv[..., 0], subsample(yuv[..., 1], chroma), subsample(yuv[..., 2], chroma)


def planes_to_rgb(
    y: np.ndarray, u: np.ndarray, v: np.ndarray, chroma: str, mode: str = "bilinear"
) -> np.ndarray:
    """Planar (Y, U, V) -> uint8 RGB [..., H, W, 3]."""
    xp = _xp(y)
    uf = upsample(u, chroma, mode).astype(np.float32)
    vf = upsample(v, chroma, mode).astype(np.float32)
    return yuv444_to_rgb(xp.stack([y.astype(np.float32), uf, vf], axis=-1))


def plane_shapes(width: int, height: int, chroma: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """((H, W) of luma, (h, w) of each chroma plane)."""
    sv, sh = CHROMA_SHIFT[chroma]
    return (height, width), (height >> sv, width >> sh)


def frame_bytes(width: int, height: int, chroma: str) -> int:
    (h, w), (ch, cw) = plane_shapes(width, height, chroma)
    return h * w + 2 * ch * cw
