"""E1: rate against signal quality."""

from __future__ import annotations

import numpy as np

from cil import config
from cil.codec import ffmpeg as ff
from cil.codec import probe
from cil.codec.spec import CodecError, EncodeSpec, Planes
from cil.metrics import accel
from cil.runner import common
from cil.sim import rollout as ro


def grid_specs(ctx: common.RunContext, grid_name: str) -> list[EncodeSpec]:
    grid = dict(ctx.cfg[grid_name])
    rate_control = grid.pop("rate_control", ctx.cfg["rate_control"])
    grid.pop("results_subdir", None)
    ladders = grid.pop("qp", None)  # constant QP: one ladder per codec, indexed by qp_step
    if ctx.tiny:
        grid["codec"] = grid["codec"][:1]
        if ladders is None:
            grid["bpp"] = [b for b in grid["bpp"] if b in common.TINY_BPP]
        else:
            grid["qp_step"] = [s for s in grid["qp_step"] if s in common.TINY_QP_STEPS]
    fps = ctx.cfg["content"]["fps"]
    cells = config.expand(grid)
    if ladders is not None:
        cells = [{**c, "qp": ladders[c["codec"]][c.pop("qp_step")]} for c in cells]
    return [EncodeSpec.from_cell(c, fps, rate_control) for c in cells]


def measure(
    ctx: common.RunContext,
    spec: EncodeSpec,
    clip: dict,
    rgb: np.ndarray,
    src: Planes,
    bitstream_dir,
    vmaf_state: dict,
) -> dict:
    row = {
        "experiment": ctx.cfg["id"],
        "clip_id": clip["clip_id"],
        "level": clip["level"],
        "policy": clip["policy"],
        "rollout": clip["rollout"],
        "cell": spec.key,
        **spec.as_row(),
        "target_bitrate": spec.bitrate if spec.bpp is not None else "",
        "status": "failed",
    }
    try:
        result = common.hw_encode(ctx, spec, src)
        path = bitstream_dir / spec.key / f"{clip['clip_id']}{common.extension(spec)}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(result.bitstream)
        row.update(
            encoder=result.encoder,
            encode_backend=result.backend,
            bitstream_bytes=len(result.bitstream),
            actual_bpp=result.actual_bpp(spec),
            encode_fps=result.n_frames / result.seconds,
            encode_latency_ms_p50=common.percentile(result.latencies_ms, 50),
            n_b_frames=result.picture_types.count(1) if result.picture_types else "",
        )
        decoded, decoder = common.decode_for_metrics(path, spec)
        if len(decoded) != len(src):
            raise CodecError(f"decoded {len(decoded)} frames, expected {len(src)}")
        row.update(
            decode_backend=decoder,
            **accel.signal_metrics(rgb, src.y, decoded.y, decoded.u, decoded.v, spec.chroma),
        )
    except Exception as exc:
        row["error"] = " ".join(str(exc).split())[:300]
        ctx.fail(f"{spec.key} {clip['clip_id']}", exc)
        return row
    row["status"] = "ok"
    # VMAF needs libvmaf from the FFmpeg build. If it is unavailable the column
    # stays empty and the reason is recorded once; nothing is substituted.
    if vmaf_state.get("error") is None:
        try:
            row["vmaf"] = ff.vmaf(src, decoded, spec)
        except Exception as exc:
            vmaf_state["error"] = " ".join(str(exc).split())[:300]
            ctx.fail("vmaf (column left empty for this run)", exc)
    return row


def measure_clip(ctx: common.RunContext, task: dict) -> dict:
    """All supported cells for one clip. The unit of work of a resumable run."""
    clip, vmaf_state, rows = task["clip"], {"error": None}, []
    by_res: dict[int, tuple[np.ndarray, dict[str, Planes]]] = {}
    for spec in task["specs"]:
        if spec.width not in by_res:
            by_res[spec.width] = (ro.load_frames(clip["dir"], spec.width), {})
        rgb, planes = by_res[spec.width]
        if spec.chroma not in planes:
            planes[spec.chroma] = Planes.from_rgb(rgb, spec.chroma)
        row = measure(ctx, spec, clip, rgb, planes[spec.chroma], task["bitstream_dir"], vmaf_state)
        # Encode speed is measured while this many clips share the GPU and CPU.
        row["parallel_workers"] = ctx.workers
        rows.append(row)
    return {"rows": rows, "vmaf_error": vmaf_state["error"]}


def run(ctx: common.RunContext, grid_name: str = "grid_v01") -> int:
    ctx.results_subdir = ctx.cfg[grid_name].get("results_subdir")
    specs = grid_specs(ctx, grid_name)
    kept, dropped = (specs, [])
    if ctx.cfg.get("capability_probe", False):
        kept, dropped = probe.probe_specs(specs, lambda s: common.hw_probe(ctx, s))
    ctx.log(f"{len(specs)} cells, {len(kept)} supported, {len(dropped)} dropped by the probe")
    for d in dropped[:6]:
        ctx.log(f"  dropped {d['cell']}: {d['reason'][:140]}")
    clips = common.content_clips(ctx)
    bitstream_dir = ctx.path(ctx.cfg["output"]["bitstreams"])
    run_id = common.fingerprint(ctx.cfg["id"], grid_name, [s.key for s in kept], ctx.backend)
    tasks = [
        {"clip_id": c["clip_id"], "clip": c, "specs": kept, "bitstream_dir": bitstream_dir}
        for c in clips
    ]
    parts, summary = common.run_clips(ctx, tasks, measure_clip, bitstream_dir / "_rows" / run_id)
    rows = [row for part in parts for row in part["rows"]]
    vmaf_errors = sorted({p["vmaf_error"] for p in parts if p["vmaf_error"]})
    csv_path = common.write_csv(ctx.path(ctx.cfg["output"]["csv"]), rows)
    ctx.write_manifest(
        ctx.cfg["output"]["manifest"],
        grid=grid_name,
        cells_total=len(specs),
        cells_run=[s.key for s in kept],
        cells_dropped=dropped,
        clips=[c["clip_id"] for c in clips],
        rows=len(rows),
        execution=summary,
        vmaf_errors=vmaf_errors,
        software_reference="not run in v0.1",
    )
    ctx.log(f"wrote {csv_path} ({len(rows)} rows, {len(ctx.failures)} failures)")
    if summary["clips_not_measured"]:
        ctx.log(f"{len(summary['clips_not_measured'])} clips not measured: run again to resume")
        return 1
    return 0
