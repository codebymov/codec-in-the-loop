"""Decode one E0 stream on one backend with NVTX ranges per stage, for Nsight Systems.

Same three paths as E0 (cil/runner/e0.py), one stream, one process:

  nvdec_zero_copy   NVDEC -> RGB in device memory -> CuPy tensor (DLPack, no copy)
  nvdec_roundtrip   as above, then device -> host -> device (what a host-side loader does)
  nvdec_roundtrip_pinned  the same round trip into preallocated pinned host and device
                    buffers (the usual fix for a host-side loader)
  sw_to_gpu         FFmpeg software decode -> NV12 on the host -> AVX2 NV12->RGB -> device

Run under nsys (scripts/trace_decode.sh); each frame gets NVTX ranges named after its
stage, and a "frame" range around all of them, so the trace can be cut per stage.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    backends = ["nvdec_zero_copy", "nvdec_roundtrip", "nvdec_roundtrip_pinned", "sw_to_gpu"]
    ap.add_argument("backend", choices=backends)
    ap.add_argument("path")
    ap.add_argument("--codec", default="hevc")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--frames", type=int, default=320, help="including warm-up")
    ap.add_argument("--warmup", type=int, default=64)
    args = ap.parse_args()

    import cupy as cp
    from cupy.cuda import nvtx

    sync = cp.cuda.Stream.null.synchronize
    cp.zeros(1).get()
    n = 0

    def mark(name: str):
        # warm-up frames get their own range names, so the analysis can drop them
        nvtx.RangePush(name if n >= args.warmup else f"warmup_{name}")

    def done():
        nvtx.RangePop()

    if args.backend.startswith("nvdec"):
        import PyNvVideoCodec as nvc

        demuxer = nvc.CreateDemuxer(filename=args.path)
        decoder = nvc.CreateDecoder(
            gpuid=0,
            codec=demuxer.GetNvCodecId(),
            usedevicememory=True,
            outputColorType=nvc.OutputColorType.RGB,
        )
        pinned = staged = None
        for packet in demuxer:
            mark("decode")
            frames = decoder.Decode(packet)
            sync()
            done()
            for frame in frames:
                mark("frame")
                mark("to_tensor")
                tensor = cp.from_dlpack(frame)
                sync()
                done()
                if args.backend == "nvdec_roundtrip":
                    mark("copy_d2h")
                    host = cp.asnumpy(tensor)
                    done()
                    mark("copy_h2d")
                    tensor = cp.asarray(host)
                    sync()
                    done()
                elif args.backend == "nvdec_roundtrip_pinned":
                    if pinned is None:  # allocated once, at the first frame's size
                        mem = cp.cuda.alloc_pinned_memory(tensor.nbytes)
                        pinned = np.frombuffer(mem, tensor.dtype, tensor.size)
                        pinned = pinned.reshape(tensor.shape)
                        staged = cp.empty_like(tensor)
                    mark("copy_d2h")
                    tensor.get(out=pinned)
                    done()
                    mark("copy_h2d")
                    staged.set(pinned)
                    tensor = staged
                    sync()
                    done()
                done()
                n += 1
                if n >= args.frames:
                    return 0
    else:
        from cil import config, kernels, tools

        decoder = config.load_codec(args.codec)["software"]["decoder"]
        cmd = [tools.ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin"]
        cmd += ["-c:v", decoder, "-i", args.path]
        cmd += ["-frames:v", str(args.frames), "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"]
        w = h = args.size
        size = w * h * 3 // 2
        kernel = "avx2" if "avx2" in kernels.available() else "scalar"
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        while n < args.frames:
            mark("frame")
            mark("read_decoded")  # waiting on FFmpeg's software decoder
            raw = proc.stdout.read(size)
            done()
            if len(raw) < size:
                done()
                break
            a = np.frombuffer(raw, np.uint8)
            mark("nv12_to_rgb")
            y, uv = a[: w * h].reshape(h, w), a[w * h :].reshape(h // 2, w)
            rgb = kernels.nv12_to_rgb(y, uv, kernel)
            done()
            mark("copy_h2d")
            tensor = cp.asarray(rgb)
            sync()
            done()
            done()
            n += 1
        proc.stdout.close()
        proc.wait()
    del tensor
    print(f"{args.backend}: {n} frames", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
