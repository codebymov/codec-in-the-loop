"""Command line entry point: ``cil <command>``."""

from __future__ import annotations

import argparse
import json
import sys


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
                    clip = ro.roll_and_save(roller, policy, k, args.frames,
                                            tuple(args.resolutions), out)
                except Exception as exc:  # recorded in the manifest, never hidden
                    failures.append({"clip_id": cid, "error": f"{type(exc).__name__}: {exc}"[:500]})
                    print(f"FAILED {cid}: {exc}", file=sys.stderr)
                    continue
                clips.append(clip)
                print(f"{cid}: {clip['n_episodes']} episodes, {clip['n_goal_contacts']} goal "
                      f"contacts, {time.perf_counter() - t0:.1f} s", flush=True)
    run_args = {k: v for k, v in vars(args).items() if k != "func"}
    m = manifest.collect(extra={"clips": clips, "failures": failures, "args": run_args})
    manifest.write(out / "manifest.json", m)
    print(f"{len(clips)} clips in {out}, {len(failures)} failures")
    return 1 if failures else 0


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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
