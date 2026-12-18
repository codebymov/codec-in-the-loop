"""Per-stage time per frame from the Nsight Systems traces of scripts/trace_decode.sh.

Reads cache/trace/<codec>_<size>_<backend>.sqlite (nsys export), drops warm-up
frames, and writes results/e0_trace.csv and results/fig_e0_trace.png:

- left: wall time per frame split by stage (NVTX ranges of scripts/trace_decode.py),
- right: a timeline of a few consecutive frames on the round-trip path at the
  largest size, with the GPU's own work (NVDEC colour kernels, copies) below the
  host-side stages.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["decode", "read_decoded", "nv12_to_rgb", "to_tensor", "copy_d2h", "copy_h2d"]
LABEL = {
    "decode": "NVDEC decode (incl. demux)",
    "read_decoded": "waiting for software decode (FFmpeg)",
    "nv12_to_rgb": "NV12 to RGB on the CPU (AVX2)",
    "to_tensor": "wrap as tensor (DLPack)",
    "copy_d2h": "copy device to host",
    "copy_h2d": "copy host to device",
    "other": "other (Python, waits)",
}
COLOUR = {
    "decode": "#257de0",
    "read_decoded": "#7b4fb0",
    "nv12_to_rgb": "#b79be0",
    "to_tensor": "#9cc3f0",
    "copy_d2h": "#f47230",
    "copy_h2d": "#f8b98f",
    "other": "#d9d9d9",
}
BACKENDS = ["nvdec_zero_copy", "nvdec_roundtrip", "nvdec_roundtrip_pinned", "sw_to_gpu"]
NAMES = {
    "nvdec_zero_copy": "NVDEC, zero copy",
    "nvdec_roundtrip": "NVDEC, round trip via host",
    "nvdec_roundtrip_pinned": "round trip, pinned buffers",
    "sw_to_gpu": "software decode, then upload",
}


def ranges(db: sqlite3.Connection) -> list[tuple[str, int, int]]:
    q = (
        "select coalesce(text, (select value from StringIds where id = textId)), start, end "
        "from NVTX_EVENTS where end is not null"
    )
    return [(n, s, e) for n, s, e in db.execute(q) if n]


def stage_times(path: Path) -> dict:
    db = sqlite3.connect(path)
    rs = ranges(db)
    frames = [r for r in rs if r[0] == "frame"]
    measured = [r for r in rs if r[0] in STAGES or r[0] == "frame"]
    t0 = min(s for _n, s, _e in measured)
    t1 = max(e for _n, _s, e in measured)
    n = len(frames)
    out = {"frames": n, "wall_ms": (t1 - t0) / 1e6 / n}
    for stage in STAGES:
        out[stage] = sum(e - s for name, s, e in rs if name == stage) / 1e6 / n
    out["other"] = max(0.0, out["wall_ms"] - sum(out[s] for s in STAGES))
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}

    def total(table: str, where: str = "", args: tuple = ()) -> float:
        if table not in tables:
            return 0.0
        q = f"select sum(end - start) from {table} where start >= ? {where}"
        return (db.execute(q, (t0, *args)).fetchone()[0] or 0) / 1e6 / n

    gpu = {
        "gpu_h2d_ms": total("CUPTI_ACTIVITY_KIND_MEMCPY", "and copyKind = ?", (1,)),
        "gpu_d2h_ms": total("CUPTI_ACTIVITY_KIND_MEMCPY", "and copyKind = ?", (2,)),
        "gpu_kernel_ms": total("CUPTI_ACTIVITY_KIND_KERNEL"),
    }
    out.update(gpu)
    return out


def timeline(path: Path, ax, frames: int = 4) -> None:
    db = sqlite3.connect(path)
    rs = sorted(ranges(db), key=lambda r: r[1])
    fr = [r for r in rs if r[0] == "frame"]
    mid = len(fr) // 2
    t0, t1 = fr[mid][1], fr[mid + frames - 1][2]
    # include the decode call that precedes the first frame
    dec = [r for r in rs if r[0] == "decode" and r[2] <= t0]
    if dec:
        t0 = dec[-1][1]
    rows = [("host", [r for r in rs if r[0] in STAGES and r[1] >= t0 and r[2] <= t1])]
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
    k = (
        []
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables
        else db.execute(
            "select 'kernel', start, end from CUPTI_ACTIVITY_KIND_KERNEL "
            "where start >= ? and end <= ?",
            (t0, t1),
        ).fetchall()
    )
    m = db.execute(
        "select case copyKind when 1 then 'copy_h2d' when 2 then 'copy_d2h' else 'copy' end, "
        "start, end from CUPTI_ACTIVITY_KIND_MEMCPY where start >= ? and end <= ?",
        (t0, t1),
    ).fetchall()
    rows.append(("GPU", list(k) + list(m)))
    for y, (_label, items) in enumerate(rows):
        for name, s, e in items:
            colour = COLOUR.get(name, "#257de0" if name == "kernel" else "#888888")
            ax.broken_barh([((s - t0) / 1e6, (e - s) / 1e6)], (1 - y - 0.35, 0.7), color=colour)
    ax.set_yticks([1, 0], [r[0] for r in rows])
    ax.set_xlim(0, (t1 - t0) / 1e6)
    ax.set_ylim(-0.6, 1.6)


def verdict(holds: bool, falsified: bool) -> str:
    return "falsified" if falsified else ("supported" if holds else "inconclusive")


def analysis(rows: list[dict]) -> dict:
    """N1a to N1c (HYPOTHESES.md) at the largest size."""
    big = max(r["size"] for r in rows)
    sel = {r["backend"]: r for r in rows if r["size"] == big and r["codec"] == "hevc"}
    need = ("nvdec_zero_copy", "nvdec_roundtrip", "nvdec_roundtrip_pinned")
    if not all(b in sel for b in need):
        return {"size": big, "verdicts": {k: "incomplete" for k in ("N1a", "N1b", "N1c")}}
    zc, rt, pin = (sel[b] for b in need)
    copies = rt["copy_d2h"] + rt["copy_h2d"]
    pin_copies = pin["copy_d2h"] + pin["copy_h2d"]
    share = copies / rt["wall_ms"]
    cut = 1 - pin_copies / copies
    ratio = zc["wall_ms"] / pin["wall_ms"]  # frames per second, pinned over zero copy
    return {
        "size": big,
        "copy_share_roundtrip": share,
        "copy_cut_pinned": cut,
        "pinned_over_zero_copy_fps": ratio,
        "verdicts": {
            "N1a": verdict(share >= 0.5, share < 0.3),
            "N1b": verdict(cut >= 0.5, cut < 0.2),
            "N1c": verdict(ratio >= 0.6, ratio < 0.4),
        },
    }


def markdown(rows: list[dict], result: dict) -> str:
    lines = [
        "| Size | Path | ms per frame | Frames per second | Decode | Copy D2H | Copy H2D "
        "| CPU colour conversion | Other | GPU time in copies |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: (r["size"], BACKENDS.index(r["backend"]))):
        dec = r["decode"] + r["read_decoded"] + r["to_tensor"]
        lines.append(
            f"| {r['size']} px | {NAMES[r['backend']]} | {r['wall_ms']:.3f} "
            f"| {1000 / r['wall_ms']:,.0f} | {dec:.3f} | {r['copy_d2h']:.3f} "
            f"| {r['copy_h2d']:.3f} | {r['nv12_to_rgb']:.3f} | {r['other']:.3f} "
            f"| {r['gpu_h2d_ms'] + r['gpu_d2h_ms']:.3f} |"
        )
    v = result["verdicts"]
    if "copy_share_roundtrip" in result:
        a = f"{100 * result['copy_share_roundtrip']:.0f} %"
        b = f"{100 * result['copy_cut_pinned']:.0f} % less"
        c = f"{100 * result['pinned_over_zero_copy_fps']:.0f} %"
    else:
        a = b = c = "n/a"
    size = result["size"]
    lines += [
        "",
        "| | Prediction | Measured | Status |",
        "|---|---|---|---|",
        f"| N1a | Copies take at least 50 % of the pageable round trip at {size} px "
        f"(falsified below 30 %) | {a} | {v['N1a']} |",
        f"| N1b | Pinned buffers cut the copy time by at least half (falsified below 20 %) "
        f"| {b} | {v['N1b']} |",
        f"| N1c | Pinned round trip reaches at least 60 % of zero-copy frames per second "
        f"(falsified below 40 %) | {c} | {v['N1c']} |",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    import matplotlib.pyplot as plt

    from cil.report.figures import INK2, _style

    trace_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "cache" / "trace"
    res_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"
    rows = []
    for path in sorted(trace_dir.glob("*.sqlite")):
        codec, size, backend = path.stem.split("_", 2)
        rows.append({"codec": codec, "size": int(size), "backend": backend, **stage_times(path)})
    if not rows:
        print(f"no traces in {trace_dir}", file=sys.stderr)
        return 1
    out = res_dir / "e0_trace.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    for r in rows:
        print(
            f"{r['codec']} {r['size']:>4} {r['backend']:<16} {r['wall_ms']:.3f} ms/frame  "
            + "  ".join(f"{s} {r[s]:.3f}" for s in STAGES + ["other"] if r[s] > 0.0005)
        )

    result = analysis(rows)
    (res_dir / "e0_trace_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(markdown(rows, result))
    sizes = sorted({r["size"] for r in rows})
    fig, axes = plt.subplots(
        1,
        len(sizes) + 1,
        figsize=(4.2 * (len(sizes) + 1), 3.6),
        gridspec_kw={"width_ratios": [1] * len(sizes) + [1.3]},
    )
    for ax, size in zip(axes, sizes, strict=False):
        _style(ax, "ms per frame", "", f"HEVC, {size} px")
        sel = {r["backend"]: r for r in rows if r["size"] == size and r["codec"] == "hevc"}
        order = [b for b in BACKENDS if b in sel]
        for i, b in enumerate(order):
            left = 0.0
            for stage in STAGES + ["other"]:
                v = sel[b][stage]
                if v > 0:
                    ax.barh(i, v, left=left, color=COLOUR[stage], height=0.6, label=LABEL[stage])
                    left += v
        ax.set_yticks(range(len(order)), [NAMES[b] for b in order], fontsize=8)
        ax.invert_yaxis()
    handles = {}
    for ax in axes[:-1]:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(lab, h)
    big = max(sizes)
    ax = axes[-1]
    _style(ax, "ms", "", f"Round trip via host, {big} px: four frames")
    rt = trace_dir / f"hevc_{big}_nvdec_roundtrip.sqlite"
    if rt.exists():
        timeline(rt, ax)
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
        labelcolor=INK2,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig_path = res_dir / "fig_e0_trace.png"
    fig.savefig(fig_path, dpi=150)
    print(f"wrote {out}\nwrote {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
