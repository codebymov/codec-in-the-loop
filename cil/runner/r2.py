"""R2: random-access decode for training.

For each codec, keyframe interval, B-frame setting and resolution, the content
is encoded at a fixed QP into a few MP4 files. A single loader process then
draws samples the way a training data loader does and delivers each one as an
RGB uint8 tensor on the GPU:

- ``sw_seek``: PyAV. Seek to the previous keyframe, decode forward on the CPU,
  convert to RGB with libswscale, upload.
- ``hw_seek``: PyNvVideoCodec ``SimpleDecoder``. Frames are requested by index
  and arrive as RGB in device memory.

Before timing, each backend's frames are checked against the lossless source:
a returned frame must be at least as close to the frame that was asked for as
to its two neighbours. Samples that fail are counted in ``wrong_frames``.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np

from cil import config, tools
from cil.codec import ffmpeg as ff
from cil.codec.spec import EncodeSpec, Planes
from cil.runner import common
from cil.sim import rollout as ro

PATTERN_FRAMES = {"single": 1, "clip16": 16, "sequential": 16}


def frames_before_target(keyframes: list[int], index: int) -> int:
    """Frames between the last keyframe at or before ``index`` and ``index`` (display order)."""
    previous = [k for k in keyframes if k <= index]
    if not previous:
        raise ValueError(f"no keyframe at or before frame {index}")
    return index - previous[-1]


def sample_positions(
    pattern: str, n_videos: int, n_frames: int, count: int, seed: int
) -> list[tuple[int, int]]:
    """(video, first frame) of every sample; the same for every cell with this seed."""
    if pattern == "sequential":
        return [(v, i) for v in range(n_videos) for i in range(0, n_frames - 15, 16)]
    rng = np.random.default_rng(seed)
    span = PATTERN_FRAMES[pattern]
    videos = rng.integers(0, n_videos, count)
    starts = rng.integers(0, n_frames - span + 1, count)
    return list(zip(videos.tolist(), starts.tolist(), strict=True))


def video_spec(cfg: dict, codec: str, interval: int, b_frames: int, res: int) -> EncodeSpec:
    enc = cfg["encode"]
    gop_type = "intra_only" if interval == 1 else ("b_frames" if b_frames else "ippp")
    return EncodeSpec(
        codec=codec,
        width=res,
        height=res,
        fps=cfg["content"]["fps"],
        bpp=None,
        preset=enc["preset"],
        tune=enc["tune"],
        rate_control=enc["rate_control"],
        qp=enc["qp"][codec],
        gop_type=gop_type,
        gop_length=interval,
        b_frames=b_frames,
        chroma=enc["chroma"],
    )


def encode_video(spec: EncodeSpec, clip_dirs: list[str], path: Path) -> None:
    """Encode the clips, in order, into one MP4 with FFmpeg's NVENC wrapper."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        tools.ffmpeg(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        *ff._raw_input(spec),
        *ff.hardware_args(spec),
        "-an",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for d in clip_dirs:
            planes = Planes.from_rgb(ro.load_frames(d, spec.width), spec.chroma)
            proc.stdin.write(ff._raw_bytes(planes))
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode(errors="replace").strip()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg exited {proc.returncode}: {err[-400:]}")


def keyframe_indices(path: Path) -> tuple[list[int], int]:
    """Display-order indices of the keyframes, and the number of frames, from the container."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        step = 1 / (stream.average_rate * stream.time_base)  # pts ticks per frame
        packets = [p for p in container.demux(stream) if p.size and p.pts is not None]
    first = min(p.pts for p in packets)
    keys = sorted(round((p.pts - first) / step) for p in packets if p.is_keyframe)
    return keys, len(packets)


class SoftwareSeek:
    name = "sw_seek"

    def __init__(self, paths: list[Path]):
        import av
        import cupy as cp

        self._cp = cp
        self._containers = [av.open(str(p)) for p in paths]
        self._streams = []
        for c in self._containers:
            s = c.streams.video[0]
            s.codec_context.thread_type = "AUTO"  # frame and slice threads, FFmpeg's own default
            self._streams.append(s)

    def _upload(self, frames: list) -> object:
        batch = self._cp.asarray(np.stack([f.to_ndarray(format="rgb24") for f in frames]))
        self._cp.cuda.Stream.null.synchronize()
        return batch

    def get(self, video: int, start: int, count: int):
        container, stream = self._containers[video], self._streams[video]
        step = 1 / (stream.average_rate * stream.time_base)
        target = round(start * step) + (stream.start_time or 0)
        container.seek(target, stream=stream, backward=True, any_frame=False)
        wanted = []
        for frame in container.decode(stream):
            if frame.pts >= target:
                wanted.append(frame)
                if len(wanted) == count:
                    break
        if len(wanted) != count:
            raise RuntimeError(f"decoded {len(wanted)} of {count} frames from frame {start}")
        return self._upload(wanted)

    def read_all(self, video: int, count: int):
        """Every frame in order, ``count`` at a time, without seeking between batches."""
        container, stream = self._containers[video], self._streams[video]
        container.seek(0, stream=stream)
        pending = []
        for frame in container.decode(stream):
            pending.append(frame)
            if len(pending) == count:
                yield self._upload(pending)
                pending = []

    def close(self) -> None:
        for c in self._containers:
            c.close()


class HardwareSeek:
    name = "hw_seek"

    def __init__(self, paths: list[Path]):
        import cupy as cp
        import PyNvVideoCodec as nvc

        self._cp = cp
        self._decoders = [
            nvc.SimpleDecoder(
                str(p),
                gpu_id=0,
                use_device_memory=True,
                output_color_type=nvc.OutputColorType.RGB,
            )
            for p in paths
        ]

    def get(self, video: int, start: int, count: int):
        cp = self._cp
        frames = self._decoders[video].get_batch_frames_by_index(list(range(start, start + count)))
        if len(frames) != count:
            raise RuntimeError(f"decoded {len(frames)} of {count} frames from frame {start}")
        # The decoder reuses its surfaces, so the batch is copied out on the GPU.
        batch = cp.stack([cp.from_dlpack(f) for f in frames])
        cp.cuda.Stream.null.synchronize()
        return batch

    def read_all(self, video: int, count: int):
        """Every frame in order, ``count`` at a time, by consecutive index ranges."""
        for start in range(0, len(self._decoders[video]) - count + 1, count):
            yield self.get(video, start, count)

    def close(self) -> None:
        self._decoders.clear()


BACKENDS = {"sw_seek": SoftwareSeek, "hw_seek": HardwareSeek}


def check_accuracy(backend, reference: dict[int, np.ndarray], indices: list[int]) -> int:
    """Number of ``indices`` (video 0) whose frame is closer to a neighbour than to itself."""
    import cupy as cp

    def mse(a, b):
        return float(((a.astype(np.int32) - b.astype(np.int32)) ** 2).mean())

    wrong = 0
    for i in indices:
        got = cp.asnumpy(backend.get(0, i, 1))[0]
        own = mse(got, reference[i])
        others = [mse(got, reference[j]) for j in (i - 1, i + 1) if j in reference]
        if others and own > min(others):
            wrong += 1
    return wrong


def measure(backend, positions: list[tuple[int, int]], count: int, warmup: int) -> dict:
    for video, start in positions[:warmup]:
        backend.get(video, start, count)
    latencies = []
    t0 = time.perf_counter()
    for video, start in positions:
        t = time.perf_counter()
        backend.get(video, start, count)
        latencies.append((time.perf_counter() - t) * 1e3)
    seconds = time.perf_counter() - t0
    return {
        "samples": len(positions),
        "frames_per_sample": count,
        "samples_per_second": len(positions) / seconds,
        "frames_per_second": len(positions) * count / seconds,
        "latency_ms_p50": common.percentile(latencies, 50),
        "latency_ms_p99": common.percentile(latencies, 99),
    }


def measure_sequential(backend, n_videos: int, count: int) -> dict:
    latencies = []
    t0 = t = time.perf_counter()
    for video in range(n_videos):
        for _ in backend.read_all(video, count):
            now = time.perf_counter()
            latencies.append((now - t) * 1e3)
            t = now
    seconds = time.perf_counter() - t0
    return {
        "samples": len(latencies),
        "frames_per_sample": count,
        "samples_per_second": len(latencies) / seconds,
        "frames_per_second": len(latencies) * count / seconds,
        "latency_ms_p50": common.percentile(latencies, 50),
        "latency_ms_p99": common.percentile(latencies, 99),
    }


def run(ctx: common.RunContext) -> int:
    cfg = ctx.cfg
    grid, meas = dict(cfg["grid"]), dict(cfg["measure"])
    samples, repeats, per_video = (
        dict(meas["samples"]),
        meas["repeats"],
        cfg["content"]["clips_per_video"],
    )
    if ctx.limit_levels is None:
        ctx.limit_levels = cfg["content"].get("limit_levels")
    if ctx.tiny:
        grid["codec"], grid["keyframe_interval"], grid["b_frames"] = grid["codec"][:1], [8, 60], [0]
        samples, repeats, per_video = {"single": 30, "clip16": 15}, 1, 1
    clips = common.content_clips(ctx)
    if not clips:
        raise SystemExit("no content clips")
    groups = [clips[i : i + per_video] for i in range(0, len(clips) - per_video + 1, per_video)]
    n_frames = per_video * cfg["content"]["frames_per_rollout"]
    video_dir = ctx.path(cfg["output"]["videos"])

    rng = np.random.default_rng(meas["seed"])
    check = sorted(set(rng.integers(1, n_frames - 1, meas["accuracy_check"]).tolist()))
    needed = sorted({j for i in check for j in (i - 1, i, i + 1)})

    rows, dropped = [], []
    file_cells = config.expand(
        {k: grid[k] for k in ("codec", "keyframe_interval", "b_frames", "resolution")}
    )
    reference_cache: dict[int, dict[int, np.ndarray]] = {}
    for n, fc in enumerate(file_cells):
        codec, interval, bf, res = (
            fc[k] for k in ("codec", "keyframe_interval", "b_frames", "resolution")
        )
        if interval == 1 and bf:
            dropped.append({**fc, "reason": "an intra-only stream has no B-frames"})
            continue
        spec = video_spec(cfg, codec, interval, bf, res)
        base = {
            "experiment": cfg["id"],
            **fc,
            "qp": spec.qp,
            "videos": len(groups),
            "frames_per_video": n_frames,
        }
        try:
            paths = []
            for v, group in enumerate(groups):
                path = video_dir / spec.key / f"video{v}.mp4"
                if ctx.fresh or not path.exists() or path.stat().st_size == 0:
                    encode_video(spec, [c["dir"] for c in group], path)
                paths.append(path)
            keys, counted = keyframe_indices(paths[0])
            if counted != n_frames:
                raise RuntimeError(f"{paths[0].name} holds {counted} frames, expected {n_frames}")
            stored = sum(p.stat().st_size for p in paths) * 8 / (len(paths) * n_frames * res * res)
            if res not in reference_cache:  # lossless frames of video 0 around the checked samples
                frames = np.concatenate([ro.load_frames(c["dir"], res) for c in groups[0]])
                reference_cache[res] = {j: frames[j].copy() for j in needed}
                del frames
        except Exception as exc:
            ctx.fail(f"videos {spec.key}", exc)
            rows.append({**base, "status": "failed", "error": " ".join(str(exc).split())[:300]})
            continue
        base.update(stored_bpp=stored, keyframes_per_video=len(keys))
        for name in grid["backend"]:
            try:
                backend = BACKENDS[name](paths)
                wrong = check_accuracy(backend, reference_cache[res], check)
            except Exception as exc:
                ctx.fail(f"{name} {spec.key}", exc)
                rows.append(
                    {
                        **base,
                        "backend": name,
                        "status": "failed",
                        "error": " ".join(str(exc).split())[:300],
                    }
                )
                continue
            for pattern in grid["pattern"]:
                count = PATTERN_FRAMES[pattern]
                positions = sample_positions(
                    pattern, len(paths), n_frames, samples.get(pattern, 0), meas["seed"]
                )
                sequential = pattern == "sequential"
                # Sequential reading never seeks, so it has no frames before the target.
                before = (
                    ""
                    if sequential
                    else float(np.mean([frames_before_target(keys, s) for _, s in positions]))
                )
                for rep in range(repeats):
                    row = {
                        **base,
                        "backend": name,
                        "pattern": pattern,
                        "repeat": rep,
                        "frames_before_target": before,
                        "wrong_frames": wrong,
                        "checked_frames": len(check),
                    }
                    try:
                        if sequential:
                            row.update(measure_sequential(backend, len(paths), count))
                        else:
                            row.update(measure(backend, positions, count, meas["warmup_samples"]))
                        row["status"] = "ok"
                    except Exception as exc:
                        row.update(status="failed", error=" ".join(str(exc).split())[:300])
                        ctx.fail(f"{name} {pattern} {spec.key} repeat {rep}", exc)
                    rows.append(row)
                    if row["status"] != "ok":
                        break
            backend.close()
        done = [
            r
            for r in rows
            if r.get("status") == "ok" and r["pattern"] == "single" and r["repeat"] == 0
        ][-2:]
        ctx.log(
            f"videos {n + 1}/{len(file_cells)} {spec.key}: {stored:.4f} bpp, single frame "
            + ", ".join(
                f"{r['backend']} {r['samples_per_second']:.0f}/s (wrong {r['wrong_frames']})"
                for r in done
            )
        )
    csv_path = common.write_csv(ctx.path(cfg["output"]["csv"]), rows)
    ctx.notes += [
        "stored_bpp includes the MP4 container overhead",
        "one loader process; latency is per sample, with the decoders already open",
        "sw_seek converts to RGB with libswscale; hw_seek converts on the GPU",
        "frames_before_target is counted in display order from the container's keyframe flags",
    ]
    ctx.write_manifest(
        cfg["output"]["manifest"],
        file_cells=len(file_cells),
        cells_dropped=dropped,
        clips=[c["clip_id"] for g in groups for c in g],
        samples=samples,
        repeats=repeats,
        rows=len(rows),
    )
    ctx.log(f"wrote {csv_path} ({len(rows)} rows, {len(ctx.failures)} failures)")
    return 0
