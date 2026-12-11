"""E2: rate against physical fidelity. Reuses the E1 bitstreams."""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

from cil import config
from cil.codec.spec import CodecError, EncodeSpec
from cil.metrics import accel, palette
from cil.metrics import physics as ph
from cil.runner import common
from cil.sim import rollout as ro
from cil.sim import truth as tr
from cil.tools import REPO_ROOT

E1_CONFIG = REPO_ROOT / "configs" / "experiments" / "e1_rate_quality.yaml"


def _estimate(labels, ref_labels, gt, resolution: int) -> dict:
    est = ph.estimate_clip(labels, gt, tr.contact_gap_px(resolution))
    return ph.clip_metrics(est, gt, labels, ref_labels, resolution)


@functools.lru_cache(maxsize=1)
def _lut():
    return palette.kinetix_lut()


def measure_clip(ctx: common.RunContext, task: dict) -> dict:
    """Floor rows and one row per E1 bitstream of a clip. The unit of work of a resumable run."""
    clip_id, clip_rows, lut, rows = task["clip_id"], task["e1_rows"], _lut(), []
    clip_dir = ctx.sim_root / clip_id
    meta, truth = ro.load_meta(clip_dir), ro.load_truth(clip_dir)
    base = {
        "experiment": ctx.cfg["id"],
        "clip_id": clip_id,
        "level": meta["level"],
        "policy": meta["policy"],
        "rollout": meta["rollout"],
    }
    reference: dict[int, tuple] = {}
    for res in sorted({int(r["width"]) for r in clip_rows}):
        gt = tr.ground_truth(truth, meta, res)
        ref_labels = accel.classify(ro.load_frames(clip_dir, res), lut)
        reference[res] = (gt, ref_labels)
    # Level filter, decided on the lossless frame at each resolution: a level whose
    # same-role entities merge at 256 px but not at 1024 px loses only its 256 px rows.
    skipped = []
    if ctx.cfg["estimator"]["level_filter"] == "separable_only":
        for res, (gt, ref_labels) in list(reference.items()):
            if not tr.is_separable(ref_labels[0], gt):
                skipped.append({"clip_id": clip_id, "level": meta["level"], "resolution": res})
                del reference[res]
    for res, (gt, ref_labels) in reference.items():
        # Floor: the same estimator on the uncompressed frames.
        rows.append(
            {
                **base,
                "cell": f"floor_{res}",
                "codec": "lossless",
                "width": res,
                "height": res,
                "status": "ok",
                **_estimate(ref_labels, ref_labels, gt, res),
            }
        )
    for r in clip_rows:
        res = int(r["width"])
        if res not in reference:
            continue
        gt, ref_labels = reference[res]
        spec = EncodeSpec(
            codec=r["codec"],
            width=res,
            height=int(r["height"]),
            fps=float(r["fps"]),
            bpp=float(r["bpp"]) if r["bpp"] != "" else None,
            qp=int(r["qp"]) if r.get("qp") not in (None, "") else None,
            preset=r["preset"],
            tune=r["tune"],
            rate_control=r["rate_control"],
            gop_type=r["gop_type"],
            gop_length=int(r["gop_length"]),
            b_frames=int(r["b_frames"]),
            chroma=r["chroma"],
        )
        row = {
            **base,
            "cell": spec.key,
            **spec.as_row(),
            "actual_bpp": r["actual_bpp"],
            "status": "failed",
        }
        path = Path(task["bitstream_dir"]) / spec.key / f"{clip_id}{common.extension(spec)}"
        try:
            # The bitstream must be the one E1 measured, not a later overwrite.
            if r.get("bitstream_bytes") and path.stat().st_size != int(r["bitstream_bytes"]):
                raise CodecError(
                    f"bitstream is {path.stat().st_size} bytes, E1 measured "
                    f"{r['bitstream_bytes']}: re-run E1 for this clip"
                )
            decoded, decoder = common.decode_for_metrics(path, spec)
            if len(decoded) != meta["n_frames"]:
                raise CodecError(f"decoded {len(decoded)} frames, expected {meta['n_frames']}")
            labels = accel.planes_to_labels(decoded.y, decoded.u, decoded.v, spec.chroma, lut)
            row.update(decode_backend=decoder, **_estimate(labels, ref_labels, gt, res))
            row["status"] = "ok"
        except Exception as exc:
            row["error"] = " ".join(str(exc).split())[:300]
            ctx.fail(f"{spec.key} {clip_id}", exc)
        rows.append(row)
    return {"rows": rows, "skipped": skipped}


def run(ctx: common.RunContext, grid_name: str | None = None) -> int:
    grid_name = grid_name or ctx.cfg["input"]["grid"]
    e1_cfg = config.load(E1_CONFIG)
    ctx.results_subdir = e1_cfg[grid_name].get("results_subdir")
    e1_csv = ctx.path(e1_cfg["output"]["csv"])
    if not e1_csv.exists():
        raise SystemExit(f"{e1_csv} not found: run E1 with the same grid first")
    e1_rows = [r for r in common.read_csv(e1_csv) if r["status"] == "ok"]
    bitstream_dir = ctx.path(ctx.cfg["input"]["bitstreams"])
    by_clip: dict[str, list[dict]] = {}
    for r in e1_rows:
        by_clip.setdefault(r["clip_id"], []).append(r)
    tasks = [
        {"clip_id": cid, "e1_rows": rows, "bitstream_dir": str(bitstream_dir)}
        for cid, rows in by_clip.items()
    ]
    # Parts are tied to the E1 CSV they were measured from: a new E1 run starts E2 afresh.
    e1_digest = hashlib.sha256(e1_csv.read_bytes()).hexdigest()
    run_id = common.fingerprint(ctx.cfg["id"], grid_name, e1_digest, ctx.cfg["estimator"])
    parts_dir = ctx.path("cache/e2/") / "_rows" / run_id
    parts, summary = common.run_clips(ctx, tasks, measure_clip, parts_dir)
    rows = [row for part in parts for row in part["rows"]]
    skipped = [x for p in parts for x in p.get("skipped", [])]
    by_level: dict[str, set] = {}
    for x in skipped:
        by_level.setdefault(x["level"], set()).add(x["resolution"])

    csv_path = common.write_csv(ctx.path(ctx.cfg["output"]["csv"]), rows)
    ctx.write_manifest(
        ctx.cfg["output"]["manifest"],
        grid=grid_name,
        e1_csv=str(e1_csv),
        e1_csv_sha256=e1_digest,
        rows=len(rows),
        execution=summary,
        level_filter="separable_only, decided per resolution on the lossless frame at t = 0",
        resolutions_skipped_not_separable={k: sorted(v) for k, v in sorted(by_level.items())},
        clip_resolutions_skipped=len(skipped),
        estimator={
            "palette_colours": len(palette.KINETIX.colours),
            "chroma_upsampling": "bilinear",
            "scored_entities": "role entities entirely inside the frame",
            "contact_gap_px": {r: tr.contact_gap_px(r) for r in (256, 512, 1024)},
        },
    )
    ctx.log(f"wrote {csv_path} ({len(rows)} rows, {len(ctx.failures)} failures)")
    if summary["clips_not_measured"]:
        ctx.log(f"{len(summary['clips_not_measured'])} clips not measured: run again to resume")
        return 1
    return 0
