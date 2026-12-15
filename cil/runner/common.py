"""Shared pieces of the experiment runners."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path

from cil import config, manifest
from cil.codec import ffmpeg as ff
from cil.codec import nvcodec as nv
from cil.codec.spec import CodecError, EncodeSpec, Planes
from cil.metrics import accel
from cil.sim import rollout as ro
from cil.tools import REPO_ROOT

TINY_BPP = [0.02, 0.10]
TINY_QP_STEPS = [1, 4]


@dataclass
class RunContext:
    config_path: Path
    cfg: dict
    tiny: bool = False
    backend: str = "pynvvideocodec"  # hardware encode path: pynvvideocodec | ffmpeg
    out_dir: Path | None = None  # where "results/" and "cache/<exp>/" paths are rebased
    sim_root: Path = REPO_ROOT / "cache" / "sim"
    checkpoint: Path = REPO_ROOT / "cache" / "checkpoints" / "sfl-1m-envs"
    limit_levels: int | None = None  # first N levels only, for staged scale-up
    limit_rollouts: int | None = None  # first N rollouts per level and policy only
    workers: int = 1  # clips measured in parallel (E1, E2); E0 is always serial
    gpu_mem_mb: int | None = None  # cap on each process's CuPy memory pool
    fresh: bool = False  # ignore per-clip parts left by an earlier run
    retry_failed: bool = False  # re-run clips whose part holds a failed row
    results_subdir: str | None = None  # "results/x.csv" becomes "results/<subdir>/x.csv"
    conditions: list[str] | None = None  # policy runner: only these condition keys
    failures: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def path(self, configured: str) -> Path:
        """Resolve an output path from the config; tiny runs never write to results/."""
        p = Path(configured)
        if self.results_subdir and p.parts[:1] == ("results",):
            p = Path("results", self.results_subdir, *p.parts[1:])
        if self.out_dir is not None:
            return self.out_dir / p
        return REPO_ROOT / p

    def fail(self, where: str, exc: Exception | str, **extra) -> None:
        entry = {"where": where, "error": " ".join(str(exc).split())[:500], **extra}
        self.failures.append(entry)
        print(f"FAILED {where}: {entry['error']}", file=sys.stderr, flush=True)

    def log(self, message: str) -> None:
        print(message, flush=True)

    def write_manifest(self, configured: str, **extra) -> Path:
        m = manifest.collect(
            self.config_path,
            extra={
                "experiment": self.cfg["id"],
                "tiny": self.tiny,
                "hardware_backend": self.backend,
                "failures": self.failures,
                "notes": self.notes,
                **extra,
            },
        )
        return manifest.write(self.path(configured), m)


def _roll_missing(missing: list[tuple], checkpoint: Path, n_frames: int, sim_root: Path):
    """Roll out clips in a process of their own, so the simulator's GPU memory is released."""
    failures = []
    for level, policy, k in missing:
        try:
            roller = ro.get_roller(level, checkpoint if policy == "teacher" else None)
            ro.roll_and_save(roller, policy, k, n_frames, (256, 512, 1024), sim_root)
            print(f"rolled out {ro.clip_id(level, policy, k)}", flush=True)
        except Exception as exc:
            failures.append((ro.clip_id(level, policy, k), f"{type(exc).__name__}: {exc}"))
    return failures


def content_clips(ctx: RunContext) -> list[dict]:
    """Metadata of the clips the config asks for, rolling out any that are missing."""
    content = ctx.cfg["content"]
    levels = config.load_levels(content["levels"])[: ctx.limit_levels]
    policies = content["policy"] if isinstance(content["policy"], list) else [content["policy"]]
    rollouts = min(
        content["rollouts_per_level"], ctx.limit_rollouts or content["rollouts_per_level"]
    )
    if ctx.tiny:
        levels, policies, rollouts = levels[:1], policies[:1], 1
    n_frames = content["frames_per_rollout"]
    wanted = [(lv, pol, k) for lv in levels for pol in policies for k in range(rollouts)]
    missing = [w for w in wanted if not (ctx.sim_root / ro.clip_id(*w) / "meta.json").exists()]
    rollout_errors: dict[str, str] = {}
    if missing:
        ctx.log(f"rolling out {len(missing)} missing clips")
        spawn = multiprocessing.get_context("spawn")
        try:
            with ProcessPoolExecutor(max_workers=1, mp_context=spawn) as pool:
                args = (missing, ctx.checkpoint, n_frames, ctx.sim_root)
                rollout_errors = dict(pool.submit(_roll_missing, *args).result())
        except Exception as exc:
            ctx.fail("content rollout process", exc)
    clips = []
    for w in wanted:
        cid = ro.clip_id(*w)
        try:
            if cid in rollout_errors:
                raise RuntimeError(rollout_errors[cid])
            meta = ro.load_meta(ctx.sim_root / cid)
            if meta["n_frames"] != n_frames or meta["fps"] != content["fps"]:
                raise ValueError(f"clip has {meta['n_frames']} frames at {meta['fps']} fps")
            clips.append({**meta, "dir": str(ctx.sim_root / cid)})
        except Exception as exc:
            ctx.fail(f"content {cid}", exc)
    return clips


def hw_encode(ctx: RunContext, spec: EncodeSpec, planes: Planes):
    return nv.encode(spec, planes) if ctx.backend == "pynvvideocodec" else ff.encode(spec, planes)


def hw_probe(ctx: RunContext, spec: EncodeSpec) -> str | None:
    return nv.probe(spec) if ctx.backend == "pynvvideocodec" else ff.probe(spec)


def decode_for_metrics(path: Path, spec: EncodeSpec) -> tuple[Planes, str]:
    """Decode a bitstream for measurement: NVDEC, or software where NVDEC cannot.

    Returns the planes and the name of the decoder used.
    """
    try:
        return nv.decode(path, spec), "nvdec"
    except CodecError as nvdec_error:
        try:
            return ff.decode(path, spec), "ffmpeg_software"
        except Exception as sw_error:
            raise CodecError(f"{nvdec_error}; software fallback: {sw_error}") from sw_error


def extension(spec: EncodeSpec) -> str:
    return nv.EXTENSION[spec.codec]


def write_csv(path: Path, rows: list[dict]) -> Path:
    """Write rows with the union of their keys, in first-seen order. Missing values are empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: dict[str, None] = {}
    for row in rows:
        columns.update(dict.fromkeys(row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def percentile(values, q: float) -> float:
    import numpy as np

    return float(np.percentile(values, q)) if len(values) else float("nan")


# --- resumable, parallel per-clip execution ---------------------------------------------
#
# E1 and E2 are measured clip by clip. Each finished clip is written to its own "part"
# file, so an interrupted run continues where it stopped and the final CSV is assembled
# from the parts in task order: the result does not depend on the number of workers or on
# how often the run was resumed.


def fingerprint(*parts) -> str:
    """Short hash naming the set of parts that belong to one run definition."""
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def _plain(value):
    if hasattr(value, "item"):  # NumPy and CuPy scalars
        return value.item()
    raise TypeError(f"cannot store {type(value).__name__} in a part file")


def _part_is_usable(part: dict, retry_failed: bool) -> bool:
    if not retry_failed:
        return True
    return not part["failures"] and all(r.get("status") != "failed" for r in part["rows"])


def _run_part(work, ctx: RunContext, task: dict, part_path: Path) -> dict:
    """Measure one clip and store its rows. Runs in a worker process when workers > 1."""
    local = dataclasses.replace(ctx, failures=[], notes=[])
    accel.limit_gpu_memory(ctx.gpu_mem_mb)
    t0 = time.perf_counter()
    part = work(local, task)
    part.update(clip_id=task["clip_id"], failures=local.failures)
    part["seconds"] = time.perf_counter() - t0
    tmp = part_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(part, default=_plain))
    os.replace(tmp, part_path)  # atomic: a part file is either absent or complete
    return part


def run_clips(ctx: RunContext, tasks: list[dict], work, parts_dir: Path) -> tuple[list[dict], dict]:
    """Run `work(ctx, task)` once per task, reusing parts from earlier runs.

    `work` must be a module-level function returning {"rows": [...], ...}. Returns the
    parts in task order and a summary for the manifest. A task that raises, or whose
    worker dies, leaves no part: it is recorded as a failure and retried by the next run.
    """
    parts_dir.mkdir(parents=True, exist_ok=True)
    paths = {t["clip_id"]: parts_dir / f"{t['clip_id']}.json" for t in tasks}
    done: dict[str, dict] = {}
    if not ctx.fresh:
        for cid, path in paths.items():
            if path.exists():
                part = json.loads(path.read_text())
                if _part_is_usable(part, ctx.retry_failed):
                    done[cid] = part
    todo = [t for t in tasks if t["clip_id"] not in done]
    resumed = len(done)
    ctx.log(
        f"{len(tasks)} clips: {resumed} already measured in {parts_dir}, "
        f"{len(todo)} to run with {ctx.workers} worker(s)"
    )
    t0 = time.perf_counter()

    def finished(part: dict) -> None:
        done[part["clip_id"]] = part
        n = len(done) - resumed
        eta = (time.perf_counter() - t0) / n * (len(todo) - n)
        ctx.log(
            f"clip {len(done)}/{len(tasks)} {part['clip_id']}: {len(part['rows'])} rows, "
            f"{len(part['failures'])} failures, {part['seconds']:.0f} s; "
            f"about {eta / 60:.0f} min left"
        )

    if ctx.workers <= 1:
        for task in todo:
            try:
                finished(_run_part(work, ctx, task, paths[task["clip_id"]]))
            except Exception as exc:
                ctx.fail(f"clip {task['clip_id']} (not measured)", exc)
    else:
        # spawn: each worker gets its own CUDA context; fork would share a broken one.
        # One clip per process, so a crash inside a driver library costs one clip, and a
        # dead worker (which breaks the whole pool) only triggers a new pool for the rest.
        spawn = multiprocessing.get_context("spawn")
        pending, errors, restarts = list(todo), {}, 0
        while pending:
            before = len(done)
            errors = {}
            with ProcessPoolExecutor(
                max_workers=ctx.workers, mp_context=spawn, max_tasks_per_child=1
            ) as pool:
                futures = {
                    pool.submit(_run_part, work, ctx, t, paths[t["clip_id"]]): t["clip_id"]
                    for t in pending
                }
                for future in as_completed(futures):
                    try:
                        finished(future.result())
                    except Exception as exc:
                        errors[futures[future]] = exc
            pending = [t for t in pending if t["clip_id"] not in done]
            crashed = any(isinstance(e, BrokenProcessPool) for e in errors.values())
            if not pending or not crashed:
                break
            # Stop when two pools in a row measured nothing: the crash is then not a one-off.
            restarts = restarts + 1 if len(done) == before else 0
            if restarts >= 2:
                break
            ctx.notes.append(
                f"a worker process died after {len(done)} clips; "
                f"new pool for the remaining {len(pending)}"
            )
            ctx.log(ctx.notes[-1])
        for cid, exc in errors.items():
            if cid not in done:
                ctx.fail(f"clip {cid} (not measured)", exc)
    ordered = [done[t["clip_id"]] for t in tasks if t["clip_id"] in done]
    for part in ordered:
        ctx.failures.extend(part["failures"])
    summary = {
        "workers": ctx.workers,
        "gpu_mem_mb_per_worker": ctx.gpu_mem_mb,
        "parts_dir": str(parts_dir),
        "clips_resumed_from_parts": resumed,
        "clips_measured_this_run": len(done) - resumed,
        "clips_not_measured": [t["clip_id"] for t in tasks if t["clip_id"] not in done],
    }
    return ordered, summary
