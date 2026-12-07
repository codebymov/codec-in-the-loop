"""Shared pieces of the experiment runners."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

from cil import config, manifest
from cil.codec import ffmpeg as ff
from cil.codec import nvcodec as nv
from cil.codec.spec import CodecError, EncodeSpec, Planes
from cil.sim import rollout as ro
from cil.tools import REPO_ROOT

TINY_BPP = [0.02, 0.10]


@dataclass
class RunContext:
    config_path: Path
    cfg: dict
    tiny: bool = False
    backend: str = "pynvvideocodec"  # hardware encode path: pynvvideocodec | ffmpeg
    out_dir: Path | None = None  # where "results/" and "cache/<exp>/" paths are rebased
    sim_root: Path = REPO_ROOT / "cache" / "sim"
    checkpoint: Path = REPO_ROOT / "cache" / "checkpoints" / "sfl-1m-envs"
    failures: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def path(self, configured: str) -> Path:
        """Resolve an output path from the config; tiny runs never write to results/."""
        p = Path(configured)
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


def content_clips(ctx: RunContext) -> list[dict]:
    """Metadata of the clips the config asks for, rolling out any that are missing."""
    content = ctx.cfg["content"]
    levels = config.load_levels(content["levels"])
    policies = content["policy"] if isinstance(content["policy"], list) else [content["policy"]]
    rollouts = content["rollouts_per_level"]
    if ctx.tiny:
        levels, policies, rollouts = levels[:1], policies[:1], 1
    n_frames = content["frames_per_rollout"]
    clips = []
    for level in levels:
        for policy in policies:
            for k in range(rollouts):
                cid = ro.clip_id(level, policy, k)
                d = ctx.sim_root / cid
                try:
                    if not (d / "meta.json").exists():
                        roller = ro.get_roller(
                            level, ctx.checkpoint if policy == "teacher" else None
                        )
                        ro.roll_and_save(
                            roller, policy, k, n_frames, (256, 512, 1024), ctx.sim_root
                        )
                        ctx.log(f"rolled out {cid}")
                    meta = ro.load_meta(d)
                    if meta["n_frames"] != n_frames or meta["fps"] != content["fps"]:
                        raise ValueError(f"clip has {meta['n_frames']} frames at {meta['fps']} fps")
                    clips.append({**meta, "dir": str(d)})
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
