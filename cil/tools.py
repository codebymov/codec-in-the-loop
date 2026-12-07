"""Locate external tools and run them."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class ToolError(RuntimeError):
    """An external tool is missing or failed."""


def _find(name: str) -> str:
    env = os.environ.get(f"CIL_{name.upper()}")
    if env:
        return env
    local = REPO_ROOT / "cache" / "tools" / "ffmpeg" / "bin" / name
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    raise ToolError(f"{name} not found; run scripts/fetch_ffmpeg.sh or set CIL_{name.upper()}")


def ffmpeg() -> str:
    return _find("ffmpeg")


def ffprobe() -> str:
    return _find("ffprobe")


def run(cmd: list[str], *, input: bytes | None = None, timeout: float | None = None) -> bytes:
    """Run a command and return stdout. Raises ToolError with stderr on failure."""
    proc = subprocess.run(cmd, input=input, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace").strip()[-2000:]
        raise ToolError(f"{Path(cmd[0]).name} exited {proc.returncode}: {tail}")
    return proc.stdout
