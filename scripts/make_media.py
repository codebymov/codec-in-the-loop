"""README media from finished B1 runs: a rollout GIF and a still of what the policy sees.

Uses the frames each condition saved (eval/example_frames.npz: the first two
episodes of the first task, as the camera produced them and as the policy got
them). Task libero_object_0, seed 1001: untouched it succeeds, at 96 px with
HEVC QP 34 it runs out of time.

Run with the LeRobot venv: cache/envs/lerobot/bin/python scripts/make_media.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
B1 = ROOT / "cache/b1/object"
OUT = ROOT / "docs/media"
FFMPEG = ROOT / "cache/tools/ffmpeg/bin/ffmpeg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
EPISODE = 1  # env1 in example_frames.npz: seed 1001
PANEL = 210
GREEN, RED, GREY = (46, 160, 67), (207, 34, 46), (40, 40, 40)


def frames(condition: str, camera: str) -> np.ndarray:
    data = np.load(B1 / condition / "eval/example_frames.npz")
    return data[f"observation.images.{camera}_env{EPISODE}_delivered"]


def panel(img: np.ndarray) -> Image.Image:
    return Image.fromarray(img).resize((PANEL, PANEL), Image.LANCZOS)


def label(draw: ImageDraw.ImageDraw, xy, text, size=15, fill=(255, 255, 255)):
    draw.text(xy, text, font=ImageFont.truetype(FONT, size), fill=fill)


def rollout_gif() -> Path:
    conds = {
        "none": "untouched, 360 px",
        "hevc_qp34_yuv420p_pad160_r96": "96 px, HEVC QP 34",
    }
    cams = {c: (frames(c, "image"), frames(c, "image2")) for c in conds}
    n = max(len(v[0]) for v in cams.values())
    head = 52
    with tempfile.TemporaryDirectory() as tmp:
        for t in range(0, n, 3):
            canvas = Image.new("RGB", (2 * PANEL, head + 2 * PANEL), GREY)
            draw = ImageDraw.Draw(canvas)
            for col, (cond, name) in enumerate(conds.items()):
                scene, wrist = cams[cond]
                done = t >= len(scene) - 1
                k = min(t, len(scene) - 1)
                canvas.paste(panel(scene[k]), (col * PANEL, head))
                canvas.paste(panel(wrist[k]), (col * PANEL, head + PANEL))
                label(draw, (col * PANEL + 8, 4), name)
                if done:
                    ok = len(scene) < n
                    colour = GREEN if ok else RED
                    text = f"success, {len(scene) / 20:.1f} s" if ok else "out of time, 14 s"
                    draw.rectangle([col * PANEL, 26, (col + 1) * PANEL - 1, head - 2], fill=colour)
                    label(draw, (col * PANEL + 8, 28), text, 14)
                else:
                    label(draw, (col * PANEL + 8, 28), f"{t / 20:4.1f} s", 14, (200, 200, 200))
            canvas.save(f"{tmp}/{t // 3:04d}.png")
        last = (n - 1) // 3
        for extra in range(1, 14):  # hold the end for 2 s
            Image.open(f"{tmp}/{last:04d}.png").save(f"{tmp}/{last + extra:04d}.png")
        out = OUT / "rollout_libero_object.gif"
        subprocess.run(
            [str(FFMPEG), "-y", "-loglevel", "error", "-framerate", "6.67", "-i", f"{tmp}/%04d.png",
             "-vf", "split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
             "[b][p]paletteuse=dither=none:diff_mode=rectangle",
             str(out)],
            check=True,
        )
    return out


def frames_still() -> Path:
    conds = [
        ("none", "untouched, 360 px", "90 % success"),
        ("hevc_qp46_yuv420p", "HEVC QP 46, 360 px", "92 %"),
        ("none_r96", "untouched, 96 px", "85 %"),
        ("hevc_qp34_yuv420p_pad160_r96", "HEVC QP 34, 96 px", "56 %"),
    ]
    crop = (100, 120, 340, 300)  # the objects on the floor, scaled up
    w = 300
    h = int(w * (crop[3] - crop[1]) / (crop[2] - crop[0]))
    head = 46
    canvas = Image.new("RGB", (w * len(conds), head + h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (cond, name, rate) in enumerate(conds):
        img = Image.fromarray(frames(cond, "image")[0]).crop(crop).resize((w, h), Image.LANCZOS)
        canvas.paste(img, (i * w, head))
        label(draw, (i * w + 8, 2), name, 15, (20, 20, 20))
        label(draw, (i * w + 8, 22), rate, 14, (90, 90, 90))
    out = OUT / "frames_policy_sees.png"
    canvas.save(out, optimize=True)
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (rollout_gif(), frames_still()):
        print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
