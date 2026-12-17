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
from matplotlib.ticker import NullFormatter  # noqa: E402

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


R2_PATTERNS = [
    ("single", "Single random frames"),
    ("clip16", "Random 16-frame clips"),
    ("sequential", "Sequential read"),
]
R2_BACKENDS = [("sw_seek", "software seek (CPU decode)"), ("hw_seek", "hardware seek (NVDEC)")]
R2_LABELLED = (1, 2, 8, 250)  # the other intervals sit too close to label
R2_CODECS = [("h264", "H.264", "o", "-"), ("hevc", "HEVC", "s", "--"), ("av1", "AV1", "^", ":")]


def r2_curves(rows: list[dict], b_frames: int = 0) -> dict:
    """Median over repeats: (resolution, pattern, backend, codec) -> [(interval, bpp, frames/s)]."""
    cells: dict = defaultdict(list)
    for r in rows:
        if r.get("status") != "ok" or int(float(r["b_frames"])) != b_frames:
            continue
        key = (int(float(r["resolution"])), r["pattern"], r["backend"], r["codec"])
        interval = int(float(r["keyframe_interval"]))
        cells[(key, interval)].append((float(r["stored_bpp"]), float(r["frames_per_second"])))
    curves: dict = defaultdict(list)
    for (key, interval), values in cells.items():
        bpp = float(np.median([v[0] for v in values]))
        fps = float(np.median([v[1] for v in values]))
        curves[key].append((interval, bpp, fps))
    return {key: sorted(points) for key, points in curves.items()}


def r2_storage_throughput(rows: list[dict], path: Path, note: str = "") -> Path:
    """Decoded frames per second against stored bits per pixel, one line per codec and backend.

    Each line joins the keyframe intervals of one codec (no B-frames); the interval is
    written beside the points of the H.264 hardware line.
    """
    curves = r2_curves(rows)
    resolutions = sorted({key[0] for key in curves})
    n_rows = max(len(resolutions), 1)
    fig, axes = plt.subplots(
        n_rows, len(R2_PATTERNS), figsize=(12.5, 3.9 * n_rows), sharex="row", squeeze=False
    )
    if not curves:
        for ax in axes.flat:
            _empty(ax, "no successful rows")
    for row, res in enumerate(resolutions):
        for ax, (pattern, title) in zip(axes[row], R2_PATTERNS, strict=True):
            _style(
                ax,
                "stored bits per pixel",
                "decoded frames per second" if ax is axes[row][0] else "",
                f"{title}, {res} px",
            )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            for (colour, _), (backend, _label) in zip(SERIES, R2_BACKENDS, strict=True):
                for codec, _name, marker, dash in R2_CODECS:
                    points = curves.get((res, pattern, backend, codec))
                    if not points:
                        continue
                    ax.plot(
                        [p[1] for p in points],
                        [p[2] for p in points],
                        color=colour,
                        marker=marker,
                        linestyle=dash,
                        linewidth=1.4,
                        markersize=5,
                        markeredgecolor="white",
                        markeredgewidth=0.6,
                    )
                    if backend == "hw_seek" and codec == "h264":
                        for interval, bpp, fps in points:
                            if interval not in R2_LABELLED:
                                continue
                            ax.annotate(
                                str(interval),
                                (bpp, fps),
                                textcoords="offset points",
                                xytext=(0, 7),
                                ha="center",
                                fontsize=7,
                                color=INK2,
                            )
    handles = [
        Line2D([], [], color=colour, linewidth=2, label=label)
        for (colour, _), (_, label) in zip(SERIES, R2_BACKENDS, strict=True)
    ] + [
        Line2D([], [], color=INK2, marker=marker, linestyle=dash, markersize=5, label=name)
        for _, name, marker, dash in R2_CODECS
    ]
    title = (
        "numbers beside the H.264 hardware line: keyframe interval "
        "(points are 1, 2, 8, 30, 60, 250 from right to left); no B-frames"
    )
    if note:
        title = f"{note}; {title}"
    fig.legend(
        handles=handles,
        title=title,
        title_fontsize=8,
        loc="upper right",
        bbox_to_anchor=(0.995, 1.0),
        ncols=len(handles),
        frameon=False,
        fontsize=8,
        labelcolor=INK2,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.22 / n_rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# Slots 1 and 2 as above; the third colour is chosen here, with its own marker and dash.
POLICY_CODECS = [
    ("h264", "H.264", "#257de0", "o", "-"),
    ("hevc", "HEVC", "#f47230", "s", "--"),
    ("av1", "AV1", "#0f8a6b", "^", ":"),
]


def policy_success(rows: list[dict], path: Path, title: str, note: str = "") -> Path:
    """Success rate with its 95 % Wilson interval against rate and against PSNR.

    The grey band is the interval of the ``none`` condition (frames untouched);
    the diamond is the 4:2:0 round trip without a codec, which has a PSNR but no rate.
    """
    ok = [r for r in rows if r.get("status") == "ok"]
    ref = next((r for r in ok if r["kind"] == "none"), None)
    chroma = next((r for r in ok if r["kind"] == "chroma"), None)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    panels = [
        ("bpp_source", "bits per source pixel", "Success against rate"),
        ("psnr_rgb", "RGB PSNR of the frames the policy saw (dB)", "Success against PSNR"),
    ]
    for ax, (metric, label, heading) in zip(axes, panels, strict=True):
        _style(ax, label, "task success (%)" if ax is axes[0] else "", heading)
        xs: list[float] = []
        if metric == "bpp_source":
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
        if ref is not None:
            lo, hi = (100 * float(ref[k]) for k in ("success_ci_low", "success_ci_high"))
            ax.axhspan(lo, hi, color=GRID, zorder=0)
            ax.axhline(100 * float(ref["success_rate"]), color=INK2, linewidth=0.9, zorder=1)
        drawn = False
        for codec, _name, colour, marker, dash in POLICY_CODECS:
            pts = sorted(
                (
                    float(r[metric]),
                    100 * float(r["success_rate"]),
                    100 * float(r["success_ci_low"]),
                    100 * float(r["success_ci_high"]),
                )
                for r in ok
                if r["kind"] == "codec" and r["codec"] == codec
            )
            if not pts:
                continue
            drawn = True
            x, y, lo, hi = (np.array(v) for v in zip(*pts, strict=True))
            xs += x.tolist()
            ax.errorbar(
                x,
                y,
                yerr=[y - lo, hi - y],
                color=colour,
                marker=marker,
                linestyle=dash,
                linewidth=1.4,
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=0.6,
                elinewidth=0.9,
                capsize=2,
            )
        if metric == "psnr_rgb" and chroma is not None:
            y = 100 * float(chroma["success_rate"])
            lo, hi = (100 * float(chroma[k]) for k in ("success_ci_low", "success_ci_high"))
            ax.errorbar(
                [float(chroma["psnr_rgb"])],
                [y],
                yerr=[[y - lo], [hi - y]],
                color=INK,
                marker="D",
                markersize=5,
                linestyle="none",
                elinewidth=0.9,
                capsize=2,
            )
        if not drawn and ref is None:
            _empty(ax, "no successful rows")
        if metric == "bpp_source" and xs:  # the band alone would set the limits of a log axis
            lo, hi = min(xs) / 1.4, max(xs) * 1.4
            ax.set_xlim(lo, hi)
            ticks = [t for t in (0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0) if lo <= t <= hi]
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_ylim(0, 100)
    handles = [
        Line2D([], [], color=colour, marker=marker, linestyle=dash, markersize=5, label=name)
        for _, name, colour, marker, dash in POLICY_CODECS
    ] + [
        Line2D([], [], color=INK2, linewidth=0.9, label="frames untouched (band: 95 % interval)"),
        Line2D([], [], color=INK, marker="D", linestyle="none", markersize=5, label="4:2:0 only"),
    ]
    fig.legend(
        handles=handles,
        title=f"{note}; {title}" if note else title,
        title_fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=min(len(handles), 4),
        frameon=False,
        fontsize=8,
        labelcolor=INK2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86 if len(handles) > 4 else 0.9))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def policy_overview(series: list[dict], path: Path, title: str) -> Path:
    """Success relative to each benchmark's untouched run, against rate and against PSNR.

    ``series`` holds dicts with ``label``, ``colour``, ``rows`` (coded conditions of
    one benchmark and chroma format) and ``reference`` (untouched success rate).
    Each coded condition is a point; the line joins the means at each QP step.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    panels = [
        ("bpp_source", "bits per source pixel", "Success against rate"),
        ("psnr_rgb", "RGB PSNR of the frames the policy saw (dB)", "Success against PSNR"),
    ]
    marker = {codec: m for codec, _n, _c, m, _d in POLICY_CODECS}
    for ax, (metric, label, heading) in zip(axes, panels, strict=True):
        _style(
            ax,
            label,
            "success, % of the untouched run" if ax is axes[0] else "",
            heading,
        )
        ax.axhline(100, color=INK2, linewidth=0.9, zorder=1)
        xs: list[float] = []
        for s in series:
            ref = s["reference"]
            steps: dict = defaultdict(list)
            for r in s["rows"]:
                x, y = float(r[metric]), 100 * float(r["success_rate"]) / ref
                xs.append(x)
                ax.scatter(
                    [x],
                    [y],
                    color=s["colour"],
                    marker=marker.get(r["codec"], "o"),
                    s=22,
                    edgecolors="white",
                    linewidths=0.5,
                    zorder=3,
                )
                steps[(r["codec"], int(r["qp"]))].append((x, y))
            by_step: dict = defaultdict(list)
            for codec in {c for c, _ in steps}:
                qps = sorted(q for c, q in steps if c == codec)
                for i, q in enumerate(qps):
                    by_step[i] += steps[(codec, q)]
            line = sorted(
                (float(np.mean([p[0] for p in v])), float(np.mean([p[1] for p in v])))
                for v in by_step.values()
            )
            ax.plot(*zip(*line, strict=True), color=s["colour"], linewidth=1.4, zorder=2)
        if metric == "bpp_source" and xs:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            lo, hi = min(xs) / 1.3, max(xs) * 1.3
            ax.set_xlim(lo, hi)
            ticks = [t for t in (0.003, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3) if lo <= t <= hi]
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_ylim(0, 120)
    handles = [
        Line2D([], [], color=s["colour"], linewidth=1.4, label=s["label"]) for s in series
    ] + [
        Line2D([], [], color=INK2, marker=m, linestyle="none", markersize=5, label=name)
        for _c, name, _col, m, _d in POLICY_CODECS
    ]
    fig.legend(
        handles=handles,
        title=title,
        title_fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=min(len(handles), 4),
        frameon=False,
        fontsize=8,
        labelcolor=INK2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86 if len(handles) > 4 else 0.9))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


T1_CONDITIONS = [
    ("none", "untouched"),
    ("chroma_yuv420p", "4:2:0 only"),
    ("hevc_qp28_yuv420p_pad160", "HEVC QP 28\n(unseen)"),
    ("hevc_qp34_yuv420p_pad160", "HEVC QP 34\n(in training)"),
    ("hevc_qp40_yuv420p_pad160", "HEVC QP 40\n(unseen)"),
]


def t1_success(series: list[dict], path: Path, title: str) -> Path:
    """Success of each policy at each T1 condition, with 95 % Wilson intervals.

    ``series`` holds dicts with ``label``, ``colour`` and ``rows`` (result rows by
    condition key); a condition a series lacks is left out.
    """
    from cil.runner.policy import wilson

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    _style(ax, "", "task success (%)", title)
    width = 0.8 / len(series)
    for j, s in enumerate(series):
        by_key = {r["condition"]: r for r in s["rows"] if r.get("status") == "ok"}
        xs, ys, lo, hi = [], [], [], []
        for i, (key, _name) in enumerate(T1_CONDITIONS):
            r = by_key.get(key)
            if r is None:
                continue
            k, n = int(r["successes"]), int(r["episodes"])
            low, high = wilson(k, n)
            y = 100 * k / n
            xs.append(i + (j - (len(series) - 1) / 2) * width)
            ys.append(y)
            lo.append(y - 100 * low)
            hi.append(100 * high - y)
        ax.bar(xs, ys, width * 0.9, color=s["colour"], label=s["label"], zorder=2)
        ax.errorbar(
            xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3
        )
    ax.set_xticks(range(len(T1_CONDITIONS)), [n for _k, n in T1_CONDITIONS])
    ax.set_ylim(0, 80)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


B1_BARS = [
    ("none", "untouched, 360 px", "#9cc3f0"),
    ("hevc_qp46_yuv420p", "HEVC QP 46, 360 px", "#257de0"),
    ("none_r96", "untouched, 96 px", "#f8b98f"),
    ("hevc_qp34_yuv420p_pad160_r96", "HEVC QP 34, 96 px", "#f47230"),
]


def b1_success(groups: list[dict], path: Path, title: str) -> Path:
    """Success of the four B1 conditions per LIBERO suite, with 95 % Wilson intervals.

    ``groups`` holds dicts with ``label`` (the suite) and ``rows`` (result rows by
    condition key); a condition a suite lacks is left out.
    """
    from cil.runner.policy import wilson

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    _style(ax, "", "task success (%)", title)
    width = 0.8 / len(B1_BARS)
    for j, (key, label, colour) in enumerate(B1_BARS):
        xs, ys, lo, hi = [], [], [], []
        for i, g in enumerate(groups):
            ok = [r for r in g["rows"] if r["condition"] == key and r.get("status") == "ok"]
            if not ok:
                continue
            r = ok[0]
            k, n = int(r["successes"]), int(r["episodes"])
            low, high = wilson(k, n)
            y = 100 * k / n
            xs.append(i + (j - (len(B1_BARS) - 1) / 2) * width)
            ys.append(y)
            lo.append(y - 100 * low)
            hi.append(100 * high - y)
        ax.bar(xs, ys, width * 0.9, color=colour, label=label, zorder=2)
        if xs:
            ax.errorbar(
                xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3
            )
    ax.set_xticks(range(len(groups)), [g["label"] for g in groups])
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper center", ncol=4)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
