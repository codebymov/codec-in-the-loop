"""The CUDA NV12 -> tensor kernel (native/cuda/nv12_to_tensor.cu), compiled with NVRTC.

``nv12_to_tensor(nv12)`` takes an NVDEC frame as a (1.5 H, W) uint8 CuPy array
(Y rows, then interleaved UV rows) and returns, in one kernel launch:

- ``layout="hwc_u8"``: packed RGB, bit-exact with the CPU kernel (cil.kernels);
- ``layout="chw_f32"`` or ``"chw_f16"``: planar RGB, ``(rgb / 255 - mean) / std``.

The reference it replaces is ``prep_reference``: NVDEC's own RGB output, then
transpose, cast and normalise in CuPy, as a loader would write it.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "native/cuda/nv12_to_tensor.cu"
BLOCK = (32, 8)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@cache
def _module():
    import cupy as cp

    return cp.RawModule(code=SOURCE.read_text(), options=("--std=c++17",))


@cache
def _affine(mean: tuple, std: tuple):
    import cupy as cp

    scale = cp.asarray([1 / (255 * s) for s in std], cp.float32)
    offset = cp.asarray([-m / s for m, s in zip(mean, std, strict=True)], cp.float32)
    return scale, offset


def nv12_to_tensor(nv12, layout: str = "chw_f32", mean=IMAGENET_MEAN, std=IMAGENET_STD,
                   out=None, stream=None):
    import cupy as cp

    rows, width = nv12.shape
    height = rows * 2 // 3
    if width % 2 or height % 2 or rows != height * 3 // 2:
        raise ValueError(f"not an NV12 frame of even size: {nv12.shape}")
    if nv12.dtype != cp.uint8 or nv12.strides[1] != 1:
        raise ValueError("NV12 must be uint8 with contiguous rows")
    pitch = nv12.strides[0]
    grid = ((width // 2 + BLOCK[0] - 1) // BLOCK[0], (height // 2 + BLOCK[1] - 1) // BLOCK[1])
    kernel = _module().get_function(f"nv12_to_{'rgb_u8' if layout == 'hwc_u8' else layout}")
    if layout == "hwc_u8":
        out = cp.empty((height, width, 3), cp.uint8) if out is None else out
        args = (nv12, out, cp.int32(width), cp.int32(height), cp.int32(pitch))
    elif layout in ("chw_f32", "chw_f16"):
        dtype = cp.float32 if layout == "chw_f32" else cp.float16
        out = cp.empty((3, height, width), dtype) if out is None else out
        scale, offset = _affine(tuple(mean), tuple(std))
        args = (nv12, out, cp.int32(width), cp.int32(height), cp.int32(pitch), scale, offset)
    else:
        raise ValueError(f"unknown layout {layout!r}")
    kernel(grid, BLOCK, args, stream=stream)
    return out


def prep_reference(rgb_hwc, mean=IMAGENET_MEAN, std=IMAGENET_STD, dtype=None):
    """What a loader typically does with an RGB frame: CHW, float, /255, normalise."""
    import cupy as cp

    dtype = dtype or cp.float32
    m = cp.asarray(mean, dtype).reshape(3, 1, 1)
    s = cp.asarray(std, dtype).reshape(3, 1, 1)
    x = cp.ascontiguousarray(rgb_hwc.transpose(2, 0, 1)).astype(dtype) / 255
    return (x - m) / s


STREAM_SOURCE = SOURCE.with_name("stream_colour.cu")


@cache
def _stream_module():
    import cupy as cp

    return cp.RawModule(code=STREAM_SOURCE.read_text(), options=("--std=c++17",))


def rgb_to_nv12(rgb, out=None, stream=None):
    """Packed RGB uint8 [H, W, 3] on the GPU -> NV12 [1.5 H, W]; bit-exact with
    cil.metrics.colour.rgb_to_planes(..., "yuv420p")."""
    import cupy as cp

    height, width, _ = rgb.shape
    if width % 2 or height % 2 or rgb.dtype != cp.uint8:
        raise ValueError("rgb must be uint8 with even width and height")
    rgb = cp.ascontiguousarray(rgb)
    out = cp.empty((height * 3 // 2, width), cp.uint8) if out is None else out
    grid = ((width // 2 + BLOCK[0] - 1) // BLOCK[0], (height // 2 + BLOCK[1] - 1) // BLOCK[1])
    _stream_module().get_function("rgb_to_nv12")(
        grid, BLOCK, (rgb, out, cp.int32(width), cp.int32(height), cp.int32(out.strides[0])),
        stream=stream)
    return out


def nv12_to_rgb_bilinear(nv12, out=None, stream=None):
    """NV12 [1.5 H, W] on the GPU -> packed RGB uint8; bit-exact with
    cil.metrics.colour.planes_to_rgb(..., "yuv420p", "bilinear")."""
    import cupy as cp

    rows, width = nv12.shape
    height = rows * 2 // 3
    if nv12.dtype != cp.uint8 or nv12.strides[1] != 1 or rows != height * 3 // 2:
        raise ValueError(f"not an NV12 frame: {nv12.shape}")
    out = cp.empty((height, width, 3), cp.uint8) if out is None else out
    grid = ((width + BLOCK[0] - 1) // BLOCK[0], (height + BLOCK[1] - 1) // BLOCK[1])
    _stream_module().get_function("nv12_to_rgb_bilinear")(
        grid, BLOCK, (nv12, out, cp.int32(width), cp.int32(height), cp.int32(nv12.strides[0])),
        stream=stream)
    return out
