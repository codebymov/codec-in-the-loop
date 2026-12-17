"""Command line entry point: ``cil <command>``."""

from __future__ import annotations

import argparse
import json
import sys

POLICY_CONFIGS = {"p1": "p1_policy_pusht.yaml", "p2": "p2_policy_libero.yaml"}


def _cmd_env(args: argparse.Namespace) -> int:
    from cil import manifest

    m = manifest.collect()
    if args.out:
        manifest.write(args.out, m)
    print(json.dumps(m, indent=2, sort_keys=True))
    return 0


def _cmd_sim(args: argparse.Namespace) -> int:
    import time
    from pathlib import Path

    from cil import config, manifest
    from cil.sim import rollout as ro

    levels = config.load_levels(args.levels)[: args.limit_levels]
    checkpoint = args.checkpoint if "teacher" in args.policies else None
    out = Path(args.out)
    clips, failures = [], []
    for level in levels:
        for policy in args.policies:
            for k in range(args.rollouts):
                cid = ro.clip_id(level, policy, k)
                if (out / cid / "meta.json").exists() and not args.force:
                    clips.append(ro.load_meta(out / cid))
                    continue
                t0 = time.perf_counter()
                try:
                    roller = ro.get_roller(level, checkpoint)
                    clip = ro.roll_and_save(
                        roller, policy, k, args.frames, tuple(args.resolutions), out
                    )
                except Exception as exc:  # recorded in the manifest, never hidden
                    failures.append({"clip_id": cid, "error": f"{type(exc).__name__}: {exc}"[:500]})
                    print(f"FAILED {cid}: {exc}", file=sys.stderr)
                    continue
                clips.append(clip)
                print(
                    f"{cid}: {clip['n_episodes']} episodes, {clip['n_goal_contacts']} goal "
                    f"contacts, {time.perf_counter() - t0:.1f} s",
                    flush=True,
                )
    run_args = {k: v for k, v in vars(args).items() if k != "func"}
    m = manifest.collect(extra={"clips": clips, "failures": failures, "args": run_args})
    manifest.write(out / "manifest.json", m)
    print(f"{len(clips)} clips in {out}, {len(failures)} failures")
    return 1 if failures else 0


def _cmd_run(args: argparse.Namespace) -> int:
    from pathlib import Path

    from cil import config
    from cil.runner import common
    from cil.tools import REPO_ROOT

    cfg = config.load(args.config)
    out_dir = Path(args.out_dir) if args.out_dir else None
    if args.tiny and out_dir is None:
        out_dir = REPO_ROOT / "cache" / "tiny"  # tiny runs never write to results/
    ctx = common.RunContext(
        config_path=Path(args.config),
        cfg=cfg,
        tiny=args.tiny,
        backend=args.hw_backend,
        out_dir=out_dir,
        limit_levels=args.limit_levels,
        limit_rollouts=args.limit_rollouts,
        workers=args.workers,
        gpu_mem_mb=args.gpu_mem_mb,
        fresh=args.fresh,
        retry_failed=args.retry_failed,
        conditions=args.conditions,
    )
    if cfg["id"] == "e0_decode":
        from cil.runner import e0

        return e0.run(ctx)
    if cfg["id"] == "e1_rate_quality":
        from cil.runner import e1

        return e1.run(ctx, args.grid or "grid_v01")
    if cfg["id"] == "e2_rate_physics":
        from cil.runner import e2

        return e2.run(ctx, args.grid)
    if cfg["id"] == "r2_random_access":
        from cil.runner import r2

        return r2.run(ctx)
    if cfg.get("runner") == "policy":
        from cil.runner import policy

        return policy.run(ctx)
    raise SystemExit(f"no runner for experiment {cfg['id']!r}")


def _report_overview(base) -> int:
    """Headline figure: PushT (4:2:0 and 4:4:4) and LIBERO on shared axes."""
    from cil.report import figures
    from cil.runner import common

    def rows(name: str) -> list[dict]:
        path = base / "results" / f"{name}.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found")
        return [r for r in common.read_csv(path) if r.get("status") == "ok"]

    p1, p2, x3 = rows("p1_policy_pusht"), rows("p2_policy_libero"), rows("x3_policy_pusht_chroma")
    p3 = (
        rows("p3_policy_libero_96")
        if (base / "results" / "p3_policy_libero_96.csv").exists()
        else []
    )
    # PushT has two untouched runs (P1 and X3) with the same seeds; both series use their pool.
    pusht_none = [r for r in p1 + x3 if r["kind"] == "none"]
    pusht_ref = sum(int(r["successes"]) for r in pusht_none) / sum(
        int(r["episodes"]) for r in pusht_none
    )
    libero_ref = next(float(r["success_rate"]) for r in p2 if r["kind"] == "none")
    series = [
        {
            "label": "LIBERO, SmolVLA, 360 px, 4:2:0",
            "colour": figures.POLICY_CODECS[0][2],
            "rows": [r for r in p2 if r["kind"] == "codec"],
            "reference": libero_ref,
        },
        {
            "label": "PushT, diffusion, 96 px, 4:2:0",
            "colour": figures.POLICY_CODECS[1][2],
            "rows": [r for r in p1 if r["kind"] == "codec"],
            "reference": pusht_ref,
        },
        {
            "label": "PushT, HEVC 4:4:4 (X3)",
            "colour": figures.POLICY_CODECS[2][2],
            "rows": [r for r in x3 if r["kind"] == "codec"],
            "reference": pusht_ref,
        },
    ]
    if p3:
        # Rate per pixel of the 360 px camera, as for P2.
        # Reference: the 96 px run without a codec.
        series.insert(
            1,
            {
                "label": "LIBERO, SmolVLA, camera at 96 px (P3)",
                "colour": "#7b4fb0",
                "rows": [r for r in p3 if r["kind"] == "codec"],
                "reference": next(
                    float(r["success_rate"]) for r in p3 if r["kind"] == "none" and r.get("resize")
                ),
            },
        )
    fig = figures.policy_overview(
        series,
        base / "results" / "fig_overview_policies.png",
        "500 episodes per point; line: mean over codecs at each QP step",
    )
    print(f"wrote {fig}")
    return 0


def _report_t1(base) -> int:
    """T1: tables and verdicts of the two fine-tuned policies, and their figure."""
    from cil.report import analysis, figures
    from cil.runner import common

    paths = {arm: base / "results" / f"t1_eval_{arm}.csv" for arm in ("clean", "coded")}
    for path in paths.values():
        if not path.exists():
            raise SystemExit(f"{path} not found")
    rows = {arm: common.read_csv(path) for arm, path in paths.items()}
    result = analysis.t1_analysis(rows["clean"], rows["coded"])
    out = base / "results" / "t1_analysis.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(analysis.t1_markdown(result))
    p1 = base / "results" / "p1_policy_pusht.csv"
    series = [
        {
            "label": "public checkpoint (P1)",
            "colour": "#c2c2c2",
            "rows": common.read_csv(p1) if p1.exists() else [],
        },
        {"label": "fine-tuned on clean frames", "colour": "#257de0", "rows": rows["clean"]},
        {"label": "fine-tuned on coded frames", "colour": "#f47230", "rows": rows["coded"]},
    ]
    fig = figures.t1_success(
        series, base / "results" / "fig_t1_finetune.png", "PushT, 500 episodes per bar"
    )
    print(f"wrote {out}\nwrote {fig}")
    return 0


def _report_b1(base) -> int:
    """B1: tables and verdicts across LIBERO suites, and their figure."""
    from cil.report import analysis, figures
    from cil.runner import common

    rows = {}
    for suite in analysis.B1_SUITES:
        path = base / "results" / f"b1_libero_{suite}.csv"
        if path.exists():
            rows[suite] = common.read_csv(path)
        else:
            print(f"{path} not found; {suite} left out")
    if not rows:
        raise SystemExit("no B1 results found")
    # libero_spatial for comparison: P3 for the untouched and 96 px runs, P2 for QP 46
    spatial = []
    for name, keys in (
        ("p3_policy_libero_96.csv", {"none", "none_r96", "hevc_qp34_yuv420p_pad160_r96"}),
        ("p2_policy_libero.csv", {"hevc_qp46_yuv420p"}),
    ):
        path = base / "results" / name
        if path.exists():
            spatial += [r for r in common.read_csv(path) if r["condition"] in keys]
    result = analysis.b1_analysis(rows, spatial or None)
    out = base / "results" / "b1_analysis.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(analysis.b1_markdown(result))
    groups = [{"label": "libero_spatial\n(P2, P3)", "rows": spatial}] if spatial else []
    groups += [{"label": f"libero_{s}", "rows": r} for s, r in rows.items()]
    fig = figures.b1_success(
        groups,
        base / "results" / "fig_b1_suites.png",
        "SmolVLA on four LIBERO suites (320 episodes per bar; libero_spatial 500)",
    )
    print(f"wrote {out}\nwrote {fig}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from pathlib import Path

    from cil import config
    from cil.report import analysis, figures
    from cil.runner import common
    from cil.tools import REPO_ROOT

    base = (
        Path(args.out_dir)
        if args.out_dir
        else (REPO_ROOT / "cache" / "tiny" if args.tiny else REPO_ROOT)
    )
    if args.experiment == "r2":
        r2_cfg = config.load(REPO_ROOT / "configs/experiments/r2_random_access.yaml")
        r2_csv = base / r2_cfg["output"]["csv"]
        if not r2_csv.exists():
            raise SystemExit(f"{r2_csv} not found: run R2 first")
        fig = figures.r2_storage_throughput(
            common.read_csv(r2_csv),
            base / r2_cfg["output"]["figure"],
            "tiny grid, not a result" if args.tiny else "",
        )
        print(f"wrote {fig}")
        return 0
    if args.experiment == "overview":
        return _report_overview(base)
    if args.experiment == "t1":
        return _report_t1(base)
    if args.experiment == "b1":
        return _report_b1(base)
    if args.experiment in POLICY_CONFIGS:
        cfg = config.load(REPO_ROOT / "configs/experiments" / POLICY_CONFIGS[args.experiment])
        csv_path = base / cfg["output"]["csv"]
        if not csv_path.exists():
            raise SystemExit(f"{csv_path} not found: run {cfg['id']} first")
        rows = common.read_csv(csv_path)
        out = csv_path.with_name(f"{cfg['id']}_analysis.json")
        out.write_text(json.dumps(analysis.policy_analysis(rows, cfg), indent=2) + "\n")
        workload = cfg["workload"]
        per_task = workload["episodes"] if not args.tiny else "8"
        fig = figures.policy_success(
            rows,
            base / cfg["output"]["figure"],
            f"{workload['lerobot_args'][0].split('=', 1)[1]}, {per_task} episodes per task and "
            "condition, error bars: 95 % Wilson interval",
            "tiny grid, not a result" if args.tiny else "",
        )
        print(f"wrote {out} and {fig}")
        return 0
    e1_cfg = config.load(REPO_ROOT / "configs/experiments/e1_rate_quality.yaml")
    e2_cfg = config.load(REPO_ROOT / "configs/experiments/e2_rate_physics.yaml")
    boot = e2_cfg["analysis"]["bootstrap"]
    bootstrap = {"resamples": boot["resamples"], "confidence": boot["confidence"]}
    note = "tiny grid, not a result" if args.tiny else ""
    subdir = e1_cfg[args.grid].get("results_subdir")

    def out_path(configured: str) -> Path:
        p = Path(configured)
        if subdir and p.parts[:1] == ("results",):
            p = Path("results", subdir, *p.parts[1:])
        return base / p

    e1_csv = out_path(e1_cfg["output"]["csv"])
    if not e1_csv.exists():
        raise SystemExit(f"{e1_csv} not found: run E1 first")
    e1_rows = common.read_csv(e1_csv)
    table = analysis.bd_rate_table(e1_rows, e1_cfg["measure"]["summaries"]["bd_rate"], bootstrap)
    bd_csv = common.write_csv(e1_csv.with_name("e1_bd_rate.csv"), table)
    print(f"wrote {bd_csv} ({len(table)} comparisons)")
    e2_csv = out_path(e2_cfg["output"]["csv"])
    if not e2_csv.exists():
        print(f"{e2_csv} not found: E2 summaries and figures skipped")
        return 0
    e2_rows = common.read_csv(e2_csv)
    # E2 must have been measured from this E1 CSV, or the join mixes two runs.
    e2_manifest = out_path(e2_cfg["output"]["manifest"])
    if e2_manifest.exists():
        import hashlib

        measured_from = json.loads(e2_manifest.read_text()).get("e1_csv_sha256")
        if measured_from and measured_from != hashlib.sha256(e1_csv.read_bytes()).hexdigest():
            raise SystemExit(f"{e2_csv} was not measured from {e1_csv}: re-run E2")
    summary = analysis.e2_analysis(e1_rows, e2_rows, e2_cfg)
    out = e2_csv.with_name("e2_analysis.json")
    out.write_text(json.dumps(summary, indent=2) + "\n")
    joined, _ = analysis.join(e1_rows, e2_rows)
    fig_a, fig_b = (out_path(f) for f in e2_cfg["output"]["figures"])
    figures.vmaf_vs_physics(joined, fig_a, note)
    contrast = summary["chroma_contrast"]
    interpolated = bool(contrast) and contrast[0].get("interpolated", False)
    figures.chroma_colour_error(
        joined, fig_b, bootstrap, note, contrast=contrast if interpolated else None
    )
    print(f"wrote {out}, {fig_a} and {fig_b}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cil", description="codec-in-the-loop benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("env", help="print the environment manifest")
    p_env.add_argument("--out", help="also write the manifest to this path")
    p_env.set_defaults(func=_cmd_env)

    p_sim = sub.add_parser("sim", help="roll out levels; export lossless frames and ground truth")
    p_sim.add_argument("--levels", default="configs/levels/hand_designed_74.txt")
    p_sim.add_argument("--limit-levels", type=int, default=None)
    p_sim.add_argument("--policies", nargs="+", default=["random"], choices=["random", "teacher"])
    p_sim.add_argument("--rollouts", type=int, default=1)
    p_sim.add_argument("--frames", type=int, default=256)
    p_sim.add_argument("--resolutions", type=int, nargs="+", default=[256, 512, 1024])
    p_sim.add_argument("--checkpoint", default="cache/checkpoints/sfl-1m-envs")
    p_sim.add_argument("--out", default="cache/sim")
    p_sim.add_argument("--force", action="store_true", help="re-roll clips that already exist")
    p_sim.set_defaults(func=_cmd_sim)

    p_run = sub.add_parser("run", help="run an experiment config")
    p_run.add_argument("config")
    p_run.add_argument(
        "--tiny", action="store_true", help="1 level, 1 codec, 2 bitrates; output under cache/tiny/"
    )
    p_run.add_argument(
        "--grid", default=None, help="grid name (E1: default grid_v01; E2: default from its config)"
    )
    p_run.add_argument(
        "--hw-backend",
        default="pynvvideocodec",
        choices=["pynvvideocodec", "ffmpeg"],
        help="hardware encode path",
    )
    p_run.add_argument("--out-dir", help="rebase the config's output paths under this directory")
    p_run.add_argument("--limit-levels", type=int, help="use only the first N levels")
    p_run.add_argument(
        "--limit-rollouts", type=int, default=None, help="use only the first N rollouts per level"
    )
    p_run.add_argument(
        "--workers", type=int, default=1, help="clips measured in parallel (E1, E2; E0 is serial)"
    )
    p_run.add_argument(
        "--gpu-mem-mb", type=int, help="cap each worker's CuPy memory pool (MiB), to fit more"
    )
    p_run.add_argument(
        "--fresh", action="store_true", help="ignore clips already measured by an earlier run"
    )
    p_run.add_argument(
        "--retry-failed", action="store_true", help="re-run clips that have a failed row"
    )
    p_run.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="policy experiments: run only these conditions (keys as in the CSV, e.g. none)",
    )
    p_run.set_defaults(func=_cmd_run)

    p_rep = sub.add_parser("report", help="BD-rate table, E2 analysis and figures from the CSVs")
    p_rep.add_argument("--tiny", action="store_true", help="read and write under cache/tiny/")
    p_rep.add_argument("--out-dir", help="directory the experiment outputs were rebased under")
    p_rep.add_argument("--grid", default="grid_v01", help="E1 grid the results belong to")
    p_rep.add_argument(
        "--experiment",
        choices=["e1e2", "r2", "p1", "p2", "overview", "t1", "b1"],
        default="e1e2",
        help="which results to report",
    )
    p_rep.set_defaults(func=_cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
