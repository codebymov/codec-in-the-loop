"""P1: task success of a frozen policy with a hardware codec in front of it.

Each condition is one run of ``cil.policy.lerobot_eval`` in the LeRobot
environment, a process of its own. This module only starts those runs, reads
what they wrote and assembles the tables; it imports nothing from LeRobot.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from cil.metrics import signal
from cil.runner import common
from cil.tools import REPO_ROOT

TINY_EPISODES = 8


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion, as fractions."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def conditions(cfg: dict) -> list[dict]:
    """The conditions of the config, controls first, as ``Condition`` keyword arguments.

    ``controls`` are kinds or mappings; ``grid`` crosses codecs with QP steps;
    ``conditions`` lists further codec conditions as mappings (CBR, loss, delay).
    """
    codec, workload = cfg["codec"], cfg["workload"]
    shared = {"chroma": codec["chroma"], "fps": float(workload["fps"])}
    if codec.get("resize"):
        shared["resize"] = int(codec["resize"])
    out = []
    for control in cfg.get("controls", []):
        spec = {"kind": control} if isinstance(control, str) else dict(control)
        out.append({**shared, **spec})
    embed = codec.get("embed") or {"mode": "none", "value": None}
    coded = {
        "kind": "codec",
        "preset": codec["preset"],
        "tune": codec["tune"],
        "embed": embed["mode"],
        "embed_value": embed["value"],
        "decoder": codec["decoder"],
        **(
            {"keyframe_interval": codec["keyframe_interval"]}
            if "keyframe_interval" in codec
            else {}
        ),
        **shared,
    }
    grid = cfg.get("grid")
    if grid:
        for step in grid["qp_step"]:
            for name in grid["codec"]:
                out.append({**coded, "codec": name, "qp": grid["qp"][name][step]})
    for extra in cfg.get("conditions", []):
        out.append({**coded, **extra})
    return out


def condition_key(cond: dict) -> str:
    """Same naming as ``cil.policy.codec_env.Condition.key``."""
    from cil.policy.codec_env import condition_key as key

    return key(cond)


def _python(cfg: dict) -> Path:
    p = Path(cfg["workload"]["python"])
    return p if p.is_absolute() else REPO_ROOT / p


def _env(cfg: dict) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)  # a sourced ROS breaks imports in the LeRobot environment
    home = Path(cfg["workload"]["hf_home"])
    env["HF_HOME"] = str(home if home.is_absolute() else REPO_ROOT / home)
    env.update({k: str(v) for k, v in cfg["workload"].get("env", {}).items()})
    return env


def workload_packages(cfg: dict) -> dict:
    """Versions inside the LeRobot environment, for the manifest."""
    names = ["lerobot", "torch", "av", "gymnasium", "gym-pusht", "numpy", "mujoco", "robosuite"]
    code = (
        "import json, sys\nfrom importlib import metadata as m\nout = {}\n"
        f"for n in {names!r}:\n"
        "    try: out[n] = m.version(n)\n"
        "    except m.PackageNotFoundError: out[n] = None\n"
        "out['python'] = sys.version.split()[0]\nprint(json.dumps(out))"
    )
    try:
        proc = subprocess.run(
            [str(_python(cfg)), "-c", code],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
            env=_env(cfg),
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:  # recorded, not hidden
        return {"error": f"{type(exc).__name__}: {exc}"[:500]}


def run_condition(cfg: dict, cond: dict, run_dir: Path, episodes: int) -> float:
    """Run one condition to completion; returns its wall time. Raises on failure."""
    workload = cfg["workload"]
    out = run_dir / "eval"
    if out.exists():
        shutil.rmtree(out)  # an unfinished run of this condition
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "condition.json").write_text(json.dumps(cond, indent=2) + "\n")
    cmd = [
        str(_python(cfg)),
        "-m",
        "cil.policy.lerobot_eval",
        f"--cil-condition={run_dir / 'condition.json'}",
        *workload["lerobot_args"],
        f"--seed={workload['seed']}",
        f"--eval.n_episodes={episodes}",
        f"--eval.batch_size={workload['batch_size']}",
        f"--output_dir={out}",
    ]
    t0 = time.perf_counter()
    with open(run_dir / "eval.log", "w") as log:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=_env(cfg), stdout=log, stderr=log)
    if proc.returncode != 0:
        tail = (run_dir / "eval.log").read_text(errors="replace").strip().splitlines()[-3:]
        raise RuntimeError(f"exit {proc.returncode}: {' | '.join(tail)}")
    for name in ("eval_info.json", "codec_stats.json"):
        if not (out / name).exists():
            raise RuntimeError(f"{name} was not written")
    seconds = time.perf_counter() - t0
    (run_dir / "done.json").write_text(json.dumps({"seconds": seconds, "episodes": episodes}))
    return seconds


def read_condition(run_dir: Path, episodes: int, fps: float = 0.0) -> tuple[dict, list[dict]]:
    """Summary row and per-episode rows of a finished condition.

    ``episodes`` is per task; a batch completed with extra episodes is cut to that number.
    """
    info = json.loads((run_dir / "eval" / "eval_info.json").read_text())
    stats = json.loads((run_dir / "eval" / "codec_stats.json").read_text())
    outcome = {}
    for task in info["per_task"]:
        name = f"{task['task_group']}_{task['task_id']}"
        for ep in task["metrics"]["per_episode"][:episodes]:
            outcome[name, ep["seed"]] = ep
    only = next(iter(outcome))[0] if len(info["per_task"]) == 1 else ""
    streams: dict[tuple[str, int], list[dict]] = {}
    for s in stats["episodes"]:
        streams.setdefault((s.get("task") or only, s["seed"]), []).append(s)
    wanted = episodes * len(info["per_task"])
    if len(outcome) < wanted:
        raise RuntimeError(f"{len(outcome)} episodes recorded, {wanted} expected")
    rows = []
    total = {"frames": 0, "bytes": 0, "se": 0.0, "samples": 0, "px": 0, "coded": 0, "enc": 0.0}
    total["dec"] = 0.0
    for (task, seed), ep in outcome.items():
        cams = streams.get((task, seed))
        if not cams:
            raise RuntimeError(f"no stream statistics for {task} seed {seed}")
        frames = sum(c["frames"] for c in cams)
        nbytes = sum(c["bytes"] for c in cams)
        px = sum(c["frames"] * c["source_px"] ** 2 for c in cams)
        se = sum(c["squared_error"] for c in cams)
        total["frames"] += frames
        total["bytes"] += nbytes
        total["se"] += se
        total["px"] += px
        total["coded"] += sum(c["frames"] * c["coded_px"] ** 2 for c in cams)
        total["enc"] += sum(c["encode_s"] for c in cams)
        total["dec"] += sum(c["decode_s"] for c in cams)
        total["lost"] = total.get("lost", 0) + sum(c.get("lost", 0) for c in cams)
        total["errors"] = total.get("errors", 0) + sum(c.get("errors", 0) for c in cams)
        rows.append(
            {
                "task": task,
                "seed": seed,
                "success": int(bool(ep["success"])),
                "sum_reward": ep["sum_reward"],
                "max_reward": ep["max_reward"],
                "frames": frames,
                "bytes": nbytes,
                "bpp_source": nbytes * 8 / px,
                "psnr_rgb": signal.psnr_from_mse(se / (px * 3)),
            }
        )
    n, k = len(rows), sum(r["success"] for r in rows)
    low, high = wilson(k, n)
    summary = {
        "episodes": n,
        "successes": k,
        "success_rate": k / n,
        "success_ci_low": low,
        "success_ci_high": high,
        "avg_sum_reward": sum(r["sum_reward"] for r in rows) / n,
        "avg_max_reward": sum(r["max_reward"] for r in rows) / n,
        "frames": total["frames"],
        "bpp_source": total["bytes"] * 8 / total["px"],
        "bpp_coded": total["bytes"] * 8 / total["coded"],
        "psnr_rgb": signal.psnr_from_mse(total["se"] / (total["px"] * 3)),
        "encode_ms_per_frame": total["enc"] / total["frames"] * 1e3,
        "decode_ms_per_frame": total["dec"] / total["frames"] * 1e3,
        # one camera stream, at the configured frame rate
        "kbps_per_camera": total["bytes"] * 8 / total["frames"] * fps / 1000,
        "lost_share": total.get("lost", 0) / total["frames"],
        "decode_errors": total.get("errors", 0),
    }
    return summary, rows


def run(ctx: common.RunContext) -> int:
    cfg = ctx.cfg
    episodes = cfg["workload"]["episodes"]  # per task
    conds = conditions(cfg)
    if ctx.tiny:
        coded = [c for c in conds if c["kind"] == "codec"]
        conds = [c for c in conds if c["kind"] == "none"] + coded[len(coded) // 2 :][:1]
        episodes = TINY_EPISODES
    if ctx.conditions:
        unknown = set(ctx.conditions) - {condition_key(c) for c in conds}
        if unknown:
            raise SystemExit(f"unknown conditions: {sorted(unknown)}")
        conds = [c for c in conds if condition_key(c) in ctx.conditions]
        ctx.notes.append("run restricted to the conditions named on the command line")
    runs = ctx.path(cfg["output"]["runs"])
    rows, episode_rows = [], []
    for n, cond in enumerate(conds):
        key = condition_key(cond)
        run_dir = runs / key
        base = {
            "experiment": cfg["id"],
            "condition": key,
            **{k: cond.get(k, "") for k in ("kind", "codec", "qp", "chroma", "embed")},
            "embed_value": cond.get("embed_value") or "",
            "resize": cond.get("resize") or "",
            "rate_control": cond.get("rate_control", "constqp" if cond["kind"] == "codec" else ""),
            "kbps": cond.get("kbps") or "",
            "loss": cond.get("loss") or "",
            "delay": cond.get("delay") or "",
            "keyframe_interval": cond.get("keyframe_interval") or "",
            "batch_size": cfg["workload"]["batch_size"],
        }
        try:
            done = run_dir / "done.json"
            if (
                ctx.fresh
                or not done.exists()
                or json.loads(done.read_text())["episodes"] != episodes
            ):
                done.unlink(missing_ok=True)
                seconds = run_condition(cfg, cond, run_dir, episodes)
            else:
                seconds = json.loads(done.read_text())["seconds"]
            summary, eps = read_condition(run_dir, episodes, float(cfg["workload"]["fps"]))
        except Exception as exc:
            ctx.fail(f"condition {key}", exc)
            rows.append({**base, "status": "failed", "error": " ".join(str(exc).split())[:300]})
            continue
        rows.append({**base, **summary, "run_s": seconds, "status": "ok"})
        episode_rows += [{"experiment": cfg["id"], "condition": key, **e} for e in eps]
        ctx.log(
            f"condition {n + 1}/{len(conds)} {key}: {summary['successes']}/{summary['episodes']} "
            f"({100 * summary['success_rate']:.1f} %), {summary['bpp_source']:.4f} bpp, "
            f"PSNR {summary['psnr_rgb']:.2f} dB, {seconds / 60:.1f} min"
        )
        # Written after every condition, so a long sweep can be read while it runs.
        common.write_csv(ctx.path(cfg["output"]["csv"]), rows)
        common.write_csv(ctx.path(cfg["output"]["episodes_csv"]), episode_rows)
    csv_path = common.write_csv(ctx.path(cfg["output"]["csv"]), rows)
    common.write_csv(ctx.path(cfg["output"]["episodes_csv"]), episode_rows)
    ctx.notes += [
        "every condition replays the same episode seeds; rollouts still differ between "
        "conditions because the policy samples its actions",
        "bpp_source counts the bits of all frames up to the end of each episode over the "
        "source pixels; bpp_coded counts them over the padded picture NVENC was given",
        "psnr_rgb is pooled over all frames: source frame against the frame the policy received",
        "encode and decode times are per frame inside a loop that also runs the simulator and "
        "the policy; they are not a throughput measurement",
        "the batch is completed with extra episodes when the episode count is not a multiple "
        "of the batch size; only the first `episodes` seeds are reported",
    ]
    ctx.write_manifest(
        cfg["output"]["manifest"],
        conditions=[condition_key(c) for c in conds],
        episodes_per_condition=episodes,
        workload_packages=workload_packages(cfg),
        rows=len(rows),
    )
    ctx.log(f"wrote {csv_path} ({len(rows)} rows, {len(ctx.failures)} failures)")
    return 0
