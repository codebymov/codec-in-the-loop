"""Run manifest: everything needed to say which system produced a result.

Fields that cannot be determined are recorded as ``{"error": "..."}`` and are
never guessed.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from cil import __version__, tools

PACKAGES = [
    "numpy",
    "scipy",
    "jax",
    "jaxlib",
    "kinetix-env",
    "jax2d",
    "PyNvVideoCodec",
    "cupy-cuda12x",
    "matplotlib",
    "pyyaml",
]


def _try(fn) -> Any:
    try:
        return fn()
    except Exception as exc:  # recorded, not hidden
        return {"error": f"{type(exc).__name__}: {exc}"[:500]}


def _out(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
    return proc.stdout.strip()


def _gpu() -> list[dict[str, str]]:
    fields = ["name", "driver_version", "memory.total", "vbios_version", "uuid"]
    out = _out(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"])
    return [
        dict(zip(fields, [v.strip() for v in line.split(",")], strict=True))
        for line in out.splitlines()
    ]


def _git() -> dict[str, Any]:
    root = str(tools.REPO_ROOT)
    return {
        "commit": _out(["git", "-C", root, "rev-parse", "HEAD"]),
        "branch": _out(["git", "-C", root, "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_out(["git", "-C", root, "status", "--porcelain"])),
    }


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ffmpeg() -> dict[str, Any]:
    path = tools.ffmpeg()
    text = _out([path, "-hide_banner", "-version"])
    lines = text.splitlines()
    return {
        "path": path,
        "sha256": _sha256(path),
        "version": lines[0],
        "configuration": next((ln for ln in lines if ln.startswith("configuration:")), ""),
        "libraries": [ln.strip() for ln in lines if ln.startswith("lib")],
    }


def _packages() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _cpu() -> dict[str, Any]:
    info: dict[str, Any] = {"machine": platform.machine()}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            info["model"] = line.split(":", 1)[1].strip()
        elif line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            info["simd"] = sorted(flags & {"sse4_2", "avx", "avx2", "fma", "avx512f"})
            break
    import os

    info["logical_cpus"] = os.cpu_count()
    return info


def collect(config_path: str | Path | None = None, extra: dict[str, Any] | None = None) -> dict:
    """Collect the environment manifest. Safe to call when tools are missing."""
    manifest: dict[str, Any] = {
        "schema": 1,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "cil_version": __version__,
        "git": _try(_git),
        "gpu": _try(_gpu),
        "cuda_driver_api": _try(lambda: _out(["nvidia-smi"]).split("CUDA Version:")[1].split()[0]),
        "ffmpeg": _try(_ffmpeg),
        # The Video Codec SDK version is that of the headers FFmpeg and
        # PyNvVideoCodec were built against; see ffmpeg.configuration and packages.
        "packages": _try(_packages),
        "python": sys.version.split()[0],
        "os": _try(lambda: platform.freedesktop_os_release().get("PRETTY_NAME")),
        "kernel": platform.release(),
        "cpu": _try(_cpu),
    }
    if config_path is not None:
        p = Path(config_path)
        manifest["config"] = {"path": str(p), "sha256": _sha256(str(p))}
    if extra:
        manifest.update(extra)
    return manifest


def write(path: str | Path, manifest: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path
