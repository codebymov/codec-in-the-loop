"""E0: decode-to-tensor throughput.

Each stream is its own process (no shared interpreter lock) decoding one
concatenated bitstream into RGB uint8 tensors on the GPU:

- ``nvdec_zero_copy``: NVDEC surface, colour-converted on the GPU by the
  decoder, wrapped as a CuPy array through DLPack. No host copy.
- ``nvdec_roundtrip``: the same, then downloaded to host memory and uploaded
  again. The two copies are timed.
- ``sw_to_gpu``: software decode in an FFmpeg process, NV12 to RGB with the
  native AVX2 kernel, then one upload. The upload is the timed copy.

The first ``warmup_frames`` of every stream are discarded. Throughput is
counted over the window in which all streams are measuring.
"""

from __future__ import annotations

import multiprocessing as mp
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from cil import config, kernels, tools
from cil.codec import nvcodec as nv
from cil.codec.spec import EncodeSpec, Planes
from cil.runner import common
from cil.sim import rollout as ro

BACKENDS = ("sw_to_gpu", "nvdec_roundtrip", "nvdec_zero_copy")


def _worker(
    backend: str, path: str, codec: str, width: int, height: int, warmup: int, ready, go, out
) -> None:
    """Decode one stream; report (stamps after warm-up, copy seconds, error)."""
    try:
        import cupy as cp

        sync = cp.cuda.Stream.null.synchronize
        cp.zeros(1).get()  # create the CUDA context before the start signal
        stamps: list[float] = []
        copy_s = 0.0
        n = 0
        ready.set()
        go.wait()
        if backend in ("nvdec_zero_copy", "nvdec_roundtrip"):
            import PyNvVideoCodec as nvc

            demuxer = nvc.CreateDemuxer(filename=path)
            decoder = nvc.CreateDecoder(
                gpuid=0,
                codec=demuxer.GetNvCodecId(),
                usedevicememory=True,
                outputColorType=nvc.OutputColorType.RGB,
            )
            for packet in demuxer:
                for frame in decoder.Decode(packet):
                    tensor = cp.from_dlpack(frame)
                    if backend == "nvdec_roundtrip":
                        sync()
                        t = time.perf_counter()
                        host = cp.asnumpy(tensor)
                        tensor = cp.asarray(host)
                        sync()
                        if n >= warmup:
                            copy_s += time.perf_counter() - t
                    else:
                        sync()
                    n += 1
                    if n > warmup:
                        stamps.append(time.perf_counter())
                    elif n == warmup:
                        stamps.append(time.perf_counter())  # start of the measured span
        elif backend == "sw_to_gpu":
            decoder = config.load_codec(codec)["software"]["decoder"]
            cmd = [
                tools.ffmpeg(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-c:v",
                decoder,
                "-i",
                path,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "nv12",
                "pipe:1",
            ]
            size = width * height * 3 // 2
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            while True:
                raw = proc.stdout.read(size)
                if len(raw) < size:
                    break
                a = np.frombuffer(raw, np.uint8)
                y = a[: width * height].reshape(height, width)
                uv = a[width * height :].reshape(height // 2, width)
                rgb = kernels.nv12_to_rgb(
                    y, uv, "avx2" if "avx2" in kernels.available() else "scalar"
                )
                t = time.perf_counter()
                tensor = cp.asarray(rgb)
                sync()
                if n >= warmup:
                    copy_s += time.perf_counter() - t
                n += 1
                if n >= warmup:
                    stamps.append(time.perf_counter())
            err = proc.stderr.read().decode(errors="replace").strip()
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg exited {proc.returncode}: {err[-300:]}")
        else:
            raise ValueError(backend)
        if len(stamps) < 2:
            raise RuntimeError(
                f"only {n} frames decoded; need more than the {warmup} warm-up frames"
            )
        out.put((stamps, copy_s, None))
    except Exception as exc:
        ready.set()
        out.put(([], 0.0, " ".join(f"{type(exc).__name__}: {exc}".split())[:400]))


class GpuSampler:
    """Samples GPU utilisation, decoder utilisation and board power with nvidia-smi."""

    def __init__(self, period_ms: int = 100):
        self.samples: list[tuple[float, float, float, float]] = []
        self.error: str | None = None
        try:
            self._proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,utilization.decoder,power.draw",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    str(period_ms),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except OSError as exc:
            self._proc, self.error = None, str(exc)
            return
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        for line in self._proc.stdout:
            try:
                g, d, p = (float(x) for x in line.split(","))
            except ValueError:
                continue
            self.samples.append((time.perf_counter(), g, d, p))

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait()

    def mean(self, t0: float, t1: float) -> dict[str, float | str]:
        inside = [s for s in self.samples if t0 <= s[0] <= t1]
        if not inside:
            return {
                "gpu_utilisation": "",
                "decoder_utilisation": "",
                "power_watts": "",
                "gpu_samples": 0,
            }
        a = np.array(inside)
        return {
            "gpu_utilisation": a[:, 1].mean() / 100,
            "decoder_utilisation": a[:, 2].mean() / 100,
            "power_watts": a[:, 3].mean(),
            "gpu_samples": len(inside),
        }


def measure_cell(
    backend: str, codec: str, resolution: int, stream_files: list[str], warmup: int
) -> dict:
    ctx = mp.get_context("spawn")
    go, out = ctx.Event(), ctx.Queue()
    readies, procs = [], []
    for path in stream_files:
        ready = ctx.Event()
        p = ctx.Process(
            target=_worker,
            args=(backend, path, codec, resolution, resolution, warmup, ready, go, out),
            daemon=True,
        )
        p.start()
        readies.append(ready)
        procs.append(p)
    for r in readies:
        r.wait(timeout=120)
    sampler = GpuSampler()
    go.set()
    results = [out.get(timeout=1800) for _ in procs]
    sampler.stop()
    for p in procs:
        p.join(timeout=30)
    errors = [e for _, _, e in results if e]
    if errors:
        raise RuntimeError(errors[0])
    t0 = max(s[0] for s, _, _ in results)  # all streams are past warm-up
    t1 = min(s[-1] for s, _, _ in results)  # the first stream finishes
    if t1 <= t0:
        raise RuntimeError("streams do not overlap after warm-up; use more frames per stream")
    frames = sum(sum(t0 < t <= t1 for t in s) for s, _, _ in results)
    gaps = np.concatenate([np.diff(s) for s, _, _ in results]) * 1e3
    span = sum(s[-1] - s[0] for s, _, _ in results)
    fps = frames / (t1 - t0)
    row = {
        "frames_per_second": fps,
        "latency_ms_p50": float(np.percentile(gaps, 50)),
        "latency_ms_p99": float(np.percentile(gaps, 99)),
        "copy_share": sum(c for _, c, _ in results) / span,
        "measured_frames": frames,
        "window_seconds": t1 - t0,
        **sampler.mean(t0, t1),
    }
    watts = row["power_watts"]
    row["frames_per_joule"] = fps / watts if isinstance(watts, float) and watts > 0 else ""
    return row


def run(ctx: common.RunContext) -> int:
    cfg = ctx.cfg
    grid = dict(cfg["grid"])
    repeats, warmup = cfg["measure"]["repeats"], cfg["measure"]["warmup_frames"]
    if ctx.tiny:
        grid["codec"], grid["streams"], repeats = grid["codec"][:1], grid["streams"][:2], 2
    clips = common.content_clips(ctx)
    if not clips:
        raise SystemExit("no content clips")
    # A tiny run has one clip; it is decoded 8 times per stream so that the
    # measured window is long enough to sample utilisation and power.
    loops = 8 if ctx.tiny else 1
    src_cfg, fps = cfg["source_encode"], cfg["content"]["fps"]
    src_dir = ctx.path("cache/e0/")

    # One fixed encode per (codec, resolution, clip); a stream is a concatenation of clips.
    sources: dict[tuple[str, int], list[bytes]] = {}
    for codec in grid["codec"]:
        for res in grid["resolution"]:
            spec = EncodeSpec(
                codec=codec,
                width=res,
                height=res,
                fps=fps,
                bpp=src_cfg["bpp"],
                preset=src_cfg["preset"],
                tune=src_cfg["tune"],
                rate_control=src_cfg["rate_control"],
                gop_type=src_cfg["gop"]["type"],
                gop_length=src_cfg["gop"]["length"],
                chroma=src_cfg["chroma"],
            )
            try:
                sources[(codec, res)] = [
                    common.hw_encode(
                        ctx, spec, Planes.from_rgb(ro.load_frames(c["dir"], res), spec.chroma)
                    ).bitstream
                    for c in clips
                ]
            except Exception as exc:
                ctx.fail(f"source encode {spec.key}", exc)

    rows = []
    cells = config.expand(grid)
    for i, cell in enumerate(cells):
        codec, backend, res, streams = (
            cell[k] for k in ("codec", "backend", "resolution", "streams")
        )
        base = {
            "experiment": cfg["id"],
            "platform": "x86_dgpu",
            **cell,
            "clips_per_stream": len(clips) * loops,
            "warmup_frames": warmup,
        }
        if (codec, res) not in sources:
            rows.append({**base, "repeat": "", "status": "failed", "error": "source encode failed"})
            continue
        files = []
        for s in range(streams):  # every stream decodes all clips, starting at a different one
            order = (
                sources[(codec, res)][s % len(clips) :] + sources[(codec, res)][: s % len(clips)]
            )
            path = Path(src_dir) / f"{codec}_{res}_stream{s}{nv.EXTENSION[codec]}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"".join(order * loops))
            files.append(str(path))
        for rep in range(repeats):
            try:
                rows.append(
                    {
                        **base,
                        "repeat": rep,
                        "status": "ok",
                        **measure_cell(backend, codec, res, files, warmup),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        **base,
                        "repeat": rep,
                        "status": "failed",
                        "error": " ".join(str(exc).split())[:300],
                    }
                )
                ctx.fail(f"{codec} {backend} {res}px x{streams} repeat {rep}", exc)
                break  # the same failure would repeat
        last = rows[-1]
        ctx.log(
            f"cell {i + 1}/{len(cells)} {codec} {backend} {res}px x{streams}: "
            + (
                f"{last['frames_per_second']:.0f} fps, copy share {last['copy_share']:.2f}"
                if last["status"] == "ok"
                else "FAILED"
            )
        )
    csv_path = common.write_csv(ctx.path(cfg["output"]["csv"]), rows)

    kernel_rows = []
    for impl in cfg["kernels"]["nv12_to_rgb"]:
        for res in grid["resolution"]:
            if impl in kernels.available():
                kernel_rows.append({**kernels.benchmark(res, impl), "status": "ok"})
            else:
                kernel_rows.append(
                    {
                        "kernel": "nv12_to_rgb",
                        "impl": impl,
                        "resolution": res,
                        "status": "not_available",
                        "error": "not built for this platform in v0.1",
                    }
                )
    kernel_csv = common.write_csv(
        ctx.path(cfg["output"]["csv"]).with_name("e0_kernels.csv"), kernel_rows
    )
    skipped = [p["name"] for p in cfg["platform"] if p["name"] != "x86_dgpu"]
    ctx.notes += [
        f"platforms not run on this host: {', '.join(skipped)}",
        "nsight_systems profile not captured: nsys is not installed",
        "power_watts is whole-board power from nvidia-smi, desktop load included",
        "frames_per_second counts frames inside the window where all streams are measuring",
    ]
    ctx.write_manifest(
        cfg["output"]["manifest"],
        cells=len(cells),
        repeats=repeats,
        clips=[c["clip_id"] for c in clips],
        rows=len(rows),
        kernel_csv=str(kernel_csv),
    )
    ctx.log(f"wrote {csv_path} ({len(rows)} rows) and {kernel_csv}; {len(ctx.failures)} failures")
    return 0
