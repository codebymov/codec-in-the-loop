"""R1: the closed-loop coding round trip on the host path and on the GPU path.

For each frame size, codes the same frames three ways, one frame at a time with
zero delay, as a policy loop does:

  host            cil.policy.stream.FrameStream: NumPy colour conversion, PyAV
                  (FFmpeg hevc_nvenc, NVDEC hwaccel); host frame in, host frame out
  gpu_from_host   cil.policy.gpu_stream.GpuFrameStream with host frames: upload,
                  CUDA colour kernels, PyNvVideoCodec NVENC and NVDEC, download
  gpu_resident    the same with frames already on the GPU (a GPU simulator such as
                  Kinetix): no copies

Frames: LIBERO's scene camera from a finished B1 run (cache/b1/object/none,
example_frames.npz), resized to each size. Every frame gets an NVTX range per stage
for Nsight Systems. Writes one JSON line per (size, path): time per frame (median
and mean after warm-up), bytes per frame, PSNR of the returned frame against the
source.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATHS = ["host", "gpu_from_host", "gpu_resident"]


def frames(size: int, n: int) -> np.ndarray:
    from cil.policy.stream import resample

    src = np.load(ROOT / "cache/b1/object/none/eval/example_frames.npz")
    clip = np.concatenate([src["observation.images.image_env0_source"],
                           src["observation.images.image_env1_source"]])
    return np.stack([resample(clip[i % len(clip)], size) for i in range(n)])


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)


def run(path: str, spec, clip: np.ndarray, warmup: int) -> dict:
    import cupy as cp
    from cupy.cuda import nvtx

    from cil.policy.gpu_stream import GpuFrameStream
    from cil.policy.stream import FrameStream

    stream = FrameStream(spec) if path == "host" else GpuFrameStream(spec)
    inputs = cp.asarray(clip) if path == "gpu_resident" else clip
    times, bytes_, scores = [], [], []
    for i in range(len(clip)):
        before = stream.n_bytes
        nvtx.RangePush(f"{path}_frame" if i >= warmup else "warmup")
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        out = stream.push(inputs[i])
        cp.cuda.Device().synchronize()
        dt = time.perf_counter() - t
        nvtx.RangePop()
        if i >= warmup:
            times.append(dt * 1e3)
            bytes_.append(stream.n_bytes - before)
            scores.append(psnr(clip[i], out if isinstance(out, np.ndarray) else out.get()))
    stream.close()
    return {
        "path": path, "size": spec.width, "qp": spec.qp, "frames": len(times),
        "ms_median": statistics.median(times), "ms_mean": statistics.fmean(times),
        "bytes_per_frame": statistics.fmean(bytes_), "psnr_db": statistics.fmean(scores),
    }


def main() -> int:
    from cil.codec.spec import EncodeSpec

    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[160, 360, 1024])
    ap.add_argument("--paths", nargs="+", default=PATHS, choices=PATHS)
    ap.add_argument("--frames", type=int, default=438)
    ap.add_argument("--warmup", type=int, default=38)
    ap.add_argument("--qp", type=int, default=34)
    args = ap.parse_args()
    for size in args.sizes:
        clip = frames(size, args.frames)
        spec = EncodeSpec(codec="hevc", width=size, height=size, fps=20, bpp=None,
                          rate_control="constqp", qp=args.qp, gop_length=100_000)
        for path in args.paths:
            print(json.dumps(run(path, spec, clip, args.warmup)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
