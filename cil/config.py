"""Load experiment and codec configs and expand grids."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import yaml

from cil.tools import REPO_ROOT


def load(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def load_codec(name: str) -> dict[str, Any]:
    return load(REPO_ROOT / "configs" / "codecs" / f"{name}.yaml")


def load_levels(path: str | Path) -> list[str]:
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    lines = (ln.strip() for ln in p.read_text().splitlines())
    return [ln for ln in lines if ln and not ln.startswith("#")]


def expand(grid: dict[str, list]) -> list[dict[str, Any]]:
    """Cartesian product of a grid mapping, in key order."""
    keys = list(grid)
    combos = itertools.product(*(grid[k] for k in keys))
    return [dict(zip(keys, combo, strict=True)) for combo in combos]


def bitrate(bpp: float, width: int, height: int, fps: float) -> int:
    """Target bitrate in bits per second (HYPOTHESES.md, conventions)."""
    return round(bpp * width * height * fps)
