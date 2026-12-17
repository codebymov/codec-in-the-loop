"""T1: fine-tune a LeRobot policy on coded frames, then evaluate it like P1.

    python -m cil.policy.finetune build <config>        # the datasets of every arm
    python -m cil.policy.finetune train <config> <arm>  # LeRobot's stock lerobot-train

Runs under the LeRobot environment (``envs/lerobot``), like ``lerobot_eval``.

A dataset of an arm is a copy of the source dataset (LeRobot v3, images stored
as PNG in the parquet) in which every episode's camera frames have gone through
one condition, as one stream started with a keyframe, exactly as the evaluation
harness codes a camera (``codec_env``). Episodes are assigned to the arm's
levels in a fixed, stratified random order, so every level gets the same number
of episodes (to within one). Everything except the images is left as it was.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from cil.policy.codec_env import Condition
from cil.policy.stream import Embed, FrameStream, chroma_roundtrip

REPO_ROOT = Path(__file__).resolve().parents[2]


def code_episode(frames: np.ndarray, cond: Condition) -> tuple[np.ndarray, int]:
    """Frames [T, H, W, 3] uint8 as the policy would receive them, and the bytes sent.

    The same steps as ``CodecVectorEnv._code`` for one camera of one environment.
    """
    if cond.kind == "none":
        return frames.copy(), 0
    if cond.kind == "chroma":
        return np.stack([chroma_roundtrip(f, cond.chroma) for f in frames]), 0
    if cond.resize or cond.loss or cond.delay:
        raise ValueError("resize, loss and delay are not implemented for training data")
    embed = Embed.make(cond.embed, frames.shape[1], cond.embed_value)
    stream = FrameStream(cond.spec(embed.coded), cond.decoder)
    try:
        out = np.stack([embed.inverse(stream.push(embed.forward(f))) for f in frames])
        return out, stream.n_bytes
    finally:
        stream.close()


def assign_levels(n_episodes: int, n_levels: int, seed: int) -> list[int]:
    """Level of each episode: a random order of the episodes, dealt out in turn."""
    order = np.random.default_rng(seed).permutation(n_episodes)
    level = [0] * n_episodes
    for rank, episode in enumerate(order):
        level[int(episode)] = rank % n_levels
    return level


def conditions(cfg: dict, levels: list) -> list[Condition]:
    """Conditions from the config's level list, with the codec block as defaults."""
    codec = cfg["codec"]
    shared = {
        "preset": codec["preset"],
        "tune": codec["tune"],
        "chroma": codec["chroma"],
        "decoder": codec["decoder"],
        "fps": cfg["workload"]["fps"],
    }
    out = []
    for level in levels:
        if level == "none":
            out.append(Condition(kind="none"))
        elif isinstance(level, dict) and level.get("kind") == "chroma":
            out.append(Condition(kind="chroma", chroma=level["chroma"]))
        else:
            embed = codec.get("embed", {"mode": "none"})
            out.append(
                Condition(
                    kind="codec",
                    embed=embed["mode"],
                    embed_value=embed.get("value"),
                    **{**shared, **level},
                )
            )
    return out


def _png(rgb: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _rgb(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def source_root(cfg: dict) -> Path:
    """The local snapshot of the source dataset in the Hugging Face cache."""
    home = Path(cfg["workload"]["hf_home"])
    home = home if home.is_absolute() else REPO_ROOT / home
    repo = cfg["dataset"]["repo_id"].replace("/", "--")
    snapshots = sorted((home / "hub" / f"datasets--{repo}" / "snapshots").glob("*"))
    if len(snapshots) != 1:
        raise SystemExit(f"expected one cached snapshot of {repo}, found {len(snapshots)}")
    return snapshots[0]


def build_dataset(src: Path, dst: Path, conds: list[Condition], seed: int, key: str) -> dict:
    """Copy ``src`` to ``dst`` with the frames of each episode coded; returns a summary."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src / "meta", dst / "meta")
    files = sorted((src / "data").rglob("*.parquet"))
    summary: dict = {"levels": [c.key for c in conds], "seed": seed, "episodes": []}
    n_episodes = json.loads((src / "meta" / "info.json").read_text())["total_episodes"]
    level = assign_levels(n_episodes, len(conds), seed)
    for path in files:
        table = pq.read_table(path)
        episodes = np.asarray(table.column("episode_index").to_numpy())
        images = table.column(key).to_pylist()
        out = list(images)
        for ep in np.unique(episodes):
            rows = np.flatnonzero(episodes == ep)
            if np.any(np.diff(rows) != 1):
                raise ValueError(f"episode {ep} is not contiguous in {path}")
            cond = conds[level[int(ep)]]
            frames = np.stack([_rgb(images[i]["bytes"]) for i in rows])
            coded, nbytes = code_episode(frames, cond)
            diff = frames.astype(np.int32) - coded
            mse = float((diff * diff).mean())
            for i, frame in zip(rows, coded, strict=True):
                out[i] = {"bytes": _png(frame), "path": images[i]["path"]}
            summary["episodes"].append(
                {
                    "episode": int(ep),
                    "condition": cond.key,
                    "frames": len(rows),
                    "bytes": nbytes,
                    "psnr_rgb": 10 * np.log10(255**2 / mse) if mse else None,
                }
            )
        column = table.schema.get_field_index(key)
        table = table.set_column(
            column, table.schema.field(column), pa.array(out, type=table.schema.field(key).type)
        )
        target = dst / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target)
    (dst / "cil_levels.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def _load(path: str) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text())


def _path(p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else REPO_ROOT / p


def cmd_build(cfg: dict) -> int:
    src = source_root(cfg)
    for name, arm in cfg["arms"].items():
        conds = conditions(cfg, arm["levels"])
        t = time.perf_counter()
        summary = build_dataset(
            src,
            _path(cfg["output"]["datasets"]) / name,
            conds,
            cfg["dataset"]["level_seed"],
            cfg["dataset"]["image_key"],
        )
        by_level: dict = {}
        for e in summary["episodes"]:
            by_level.setdefault(e["condition"], []).append(e)
        print(f"{name}: {len(summary['episodes'])} episodes in {time.perf_counter() - t:.0f} s")
        for key, eps in by_level.items():
            psnr = [e["psnr_rgb"] for e in eps if e["psnr_rgb"] is not None]
            frames = sum(e["frames"] for e in eps)
            bpp = 8 * sum(e["bytes"] for e in eps) / (frames * 96 * 96)
            mean = f"{np.mean(psnr):.2f} dB" if psnr else "lossless"
            print(f"  {key}: {len(eps)} episodes, {frames} frames, {bpp:.4f} bpp, {mean}")
    return 0


def cmd_train(cfg: dict, arm: str, extra: list[str]) -> int:
    train = cfg["train"]
    out = _path(cfg["output"]["checkpoints"]) / arm
    if out.exists() and not extra:
        raise SystemExit(f"{out} exists; remove it to train again")
    args = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_train",
        f"--dataset.repo_id=cil/{cfg['id']}_{arm}",
        f"--dataset.root={_path(cfg['output']['datasets']) / arm}",
        f"--policy.path={train['from']}",
        "--policy.push_to_hub=false",
        "--policy.device=cuda",
        f"--output_dir={out}",
        f"--job_name={cfg['id']}_{arm}",
        f"--steps={train['steps']}",
        f"--batch_size={train['batch_size']}",
        f"--seed={train['seed']}",
        f"--save_freq={train['steps']}",
        f"--log_freq={train['log_freq']}",
        f"--num_workers={train['num_workers']}",
        "--trackio.enable=false",
        *extra,
    ]
    env = {**os.environ, "HF_HOME": str(_path(cfg["workload"]["hf_home"]))}
    print(" ".join(args), flush=True)
    return subprocess.call(args, env=env, cwd=REPO_ROOT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("config")
    t = sub.add_parser("train")
    t.add_argument("config")
    t.add_argument("arm")
    own, extra = parser.parse_known_args(argv)
    cfg = _load(own.config)
    if own.cmd == "build":
        return cmd_build(cfg)
    return cmd_train(cfg, own.arm, extra)


if __name__ == "__main__":
    sys.exit(main())
