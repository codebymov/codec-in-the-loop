"""The two E2 figures. They plot rows of the result CSVs and nothing else."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from cil.report import analysis  # noqa: E402

# Categorical slots 1 and 2 of the validated default palette, each with its own marker.
SERIES = [("#257de0", "o"), ("#f47230", "s")]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, color=INK, loc="left", fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", colors=INK2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _empty(ax, message: str) -> None:
    ax.text(
        0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center", color=INK2, fontsize=9
    )
    ax.set_xticks([])
    ax.set_yticks([])


def vmaf_vs_physics(joined: list[dict], path: Path, note: str = "") -> Path:
    """Position error against VMAF and against PSNR-Y, one point per cell and clip."""
    resolutions = sorted({r["width"] for r in joined})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    counts: dict = {}
    for ax, (metric, label) in zip(
        axes, [("vmaf", "VMAF"), ("psnr_y", "PSNR-Y (dB)")], strict=True
    ):
        _style(ax, label, "position error / frame width", f"Position error against {label}")
        drawn = 0
        for (colour, marker), res in zip(SERIES, resolutions, strict=False):
            pts = [
                (r[metric], r["position_error_rel"])
                for r in joined
                if r["width"] == res
                and math.isfinite(r[metric])
                and math.isfinite(r["position_error_rel"])
                and r["position_error_rel"] > 0
            ]
            if pts:
                x, y = zip(*pts, strict=True)
                # Many thousands of points: small and translucent, so density stays readable
                # and one resolution does not paint over the other.
                dense = len(pts) > 2000
                ax.scatter(
                    x,
                    y,
                    s=5 if dense else 22,
                    c=colour,
                    marker=marker,
                    alpha=0.25 if dense else 1.0,
                    edgecolors="none" if dense else "white",
                    linewidths=0 if dense else 0.6,
                    rasterized=True,
                )
                counts[res] = len(pts)
                drawn += len(pts)
        if drawn:
            ax.set_yscale("log")
        else:
            _empty(ax, f"no {label} values in this run")
    fig.suptitle(
        "E2: signal quality against physical fidelity" + (f" ({note})" if note else ""),
        color=INK,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    # One legend for both panels, outside the plot area so it cannot cover points.
    handles = [
        Line2D([], [], color=c, marker=m, linestyle="", markersize=6, label=f"{res} px")
        for (c, m), res in zip(SERIES, resolutions, strict=False)
        if res in counts
    ]
    if handles:
        n = sum(counts.values())
        fig.legend(
            handles=handles,
            title=f"one point per cell and clip (n = {n:,})",
            title_fontsize=8,
            loc="upper right",
            bbox_to_anchor=(0.995, 1.0),
            ncols=len(handles),
            frameon=False,
            fontsize=8,
            labelcolor=INK2,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def chroma_colour_error(
    joined: list[dict],
    path: Path,
    bootstrap: dict,
    note: str = "",
    contrast: list[dict] | None = None,
) -> Path:
    """Colour-class error against bpp for 4:2:0 and 4:4:4, one panel per resolution.

    The x axis is the target bpp. With ``contrast`` (the interpolated H4 table
    of a constant-QP grid) it is the measured bpp the formats were compared at.
    """
    resolutions = sorted({r["width"] for r in joined}) or [0]
    xlabel = "target bits per pixel" if contrast is None else "measured bits per pixel"
    fig, axes = plt.subplots(
        1, len(resolutions), figsize=(5 * len(resolutions), 4.2), sharey=True, squeeze=False
    )
    for ax, res in zip(axes[0], resolutions, strict=True):
        _style(ax, xlabel, "colour-class error (share of entity pixels)", f"{res} px")
        drawn = False
        for (colour, marker), chroma in zip(SERIES, ["yuv420p", "yuv444p"], strict=True):
            per_bpp: dict[float, dict[str, list]] = defaultdict(lambda: defaultdict(list))
            for r in joined:
                if r["width"] == res and r["chroma"] == chroma:
                    per_bpp[r["bpp"]][r["clip_id"]].append(r["colour_class_error"])
            xs, means, lo, hi = [], [], [], []
            if contrast is None:
                points = [
                    (
                        bpp,
                        analysis.bootstrap_ci(
                            [float(np.mean(v)) for v in per_bpp[bpp].values()], **bootstrap
                        ),
                    )
                    for bpp in sorted(per_bpp)
                ]
            else:
                points = [(c["bpp"], c[chroma]) for c in contrast if c["resolution"] == res]
            for bpp, ci in points:
                if ci["mean"] is None:
                    continue
                xs.append(bpp)
                means.append(ci["mean"])
                lo.append(ci["mean"] - (ci["lo"] if ci["lo"] is not None else ci["mean"]))
                hi.append((ci["hi"] if ci["hi"] is not None else ci["mean"]) - ci["mean"])
            if xs:
                n = (
                    max(len(v) for v in per_bpp.values())
                    if contrast is None
                    else max(ci["n"] for _, ci in points)
                )
                ax.errorbar(
                    xs,
                    means,
                    yerr=[lo, hi],
                    color=colour,
                    marker=marker,
                    markersize=6,
                    linewidth=2,
                    capsize=3,
                    label=f"{chroma[3:6]} (clips = {n})",
                )
                drawn = True
        if drawn:
            ax.set_xscale("log")
            ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
        else:
            _empty(ax, "no rows at this resolution")
    fig.suptitle(
        "E2: chroma subsampling and colour-coded roles, mean with 95 % bootstrap interval"
        + (f" ({note})" if note else ""),
        color=INK,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
