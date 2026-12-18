"""R1 report: the coding round trip per frame on the host path and the GPU path.

Reads results/r1_stream.jsonl (scripts/bench_stream.py); writes
results/r1_stream_analysis.json and results/fig_r1_stream.png, prints tables.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATHS = ["host", "gpu_from_host", "gpu_resident"]
NAMES = {
    "host": "host loop (NumPy colour, FFmpeg NVENC)",
    "gpu_from_host": "GPU loop, host frames in and out",
    "gpu_resident": "GPU loop, frames stay on the GPU",
}
COLOUR = {"host": "#d9d9d9", "gpu_from_host": "#9cc3f0", "gpu_resident": "#257de0"}


def verdict(holds: bool, falsified: bool) -> str:
    return "falsified" if falsified else ("supported" if holds else "inconclusive")


def analysis(rows: dict) -> dict:
    sizes = sorted({s for s, _p in rows})
    r360 = rows[(360, "gpu_from_host")]["ms_median"] / rows[(360, "host")]["ms_median"]
    r1024 = rows[(1024, "gpu_from_host")]["ms_median"] / rows[(1024, "gpu_resident")]["ms_median"]
    dpsnr = {s: rows[(s, "gpu_from_host")]["psnr_db"] - rows[(s, "host")]["psnr_db"]
             for s in sizes}
    dbytes = {s: rows[(s, "gpu_from_host")]["bytes_per_frame"]
              / rows[(s, "host")]["bytes_per_frame"] - 1 for s in sizes}
    worst_db = max(abs(v) for v in dpsnr.values())
    worst_b = max(abs(v) for v in dbytes.values())
    return {
        "gpu_over_host_time_360": r360,
        "resident_speedup_1024": r1024,
        "psnr_difference_db": dpsnr,
        "bytes_difference": dbytes,
        "verdicts": {
            "R1a": verdict(r360 <= 1 / 3, r360 > 2 / 3),
            "R1b": verdict(r1024 >= 1.5, r1024 < 1.1),
            "R1c": verdict(worst_db <= 0.3 and worst_b <= 0.10, worst_db > 1.0 or worst_b > 0.25),
        },
    }


def markdown(rows: dict, a: dict) -> str:
    lines = ["| Size | Path | ms per frame (median) | Against host | Bytes per frame | PSNR |",
             "|---|---|---|---|---|---|"]
    for s in sorted({s for s, _p in rows}):
        host = rows[(s, "host")]["ms_median"]
        for p in PATHS:
            r = rows[(s, p)]
            lines.append(f"| {s} px | {NAMES[p]} | {r['ms_median']:.3f} | "
                         f"{host / r['ms_median']:.1f} times faster | "
                         f"{r['bytes_per_frame']:.0f} | {r['psnr_db']:.2f} dB |"
                         if p != "host" else
                         f"| {s} px | {NAMES[p]} | {r['ms_median']:.3f} | | "
                         f"{r['bytes_per_frame']:.0f} | {r['psnr_db']:.2f} dB |")
    v = a["verdicts"]
    dp = ", ".join(f"{s} px {d:+.2f} dB" for s, d in a["psnr_difference_db"].items())
    db = ", ".join(f"{100 * d:+.1f} %" for d in a["bytes_difference"].values())
    lines += [
        "", "| | Prediction | Measured | Status |", "|---|---|---|---|",
        f"| R1a | At 360 px the drop-in GPU loop takes at most a third of the host loop's time "
        f"(falsified above two thirds) | {100 * a['gpu_over_host_time_360']:.0f} % | {v['R1a']} |",
        f"| R1b | At 1024 px staying on the GPU is at least 1.5 times faster than the drop-in "
        f"(falsified below 1.1) | {a['resident_speedup_1024']:.2f} times | {v['R1b']} |",
        f"| R1c | PSNR within 0.3 dB and bytes within 10 % of the host loop at every size "
        f"(falsified above 1.0 dB or 25 %) | PSNR {dp}; bytes {db} | {v['R1c']} |",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    import matplotlib.pyplot as plt

    from cil.report.figures import INK2, _style

    res = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    rows = {}
    for line in (res / "r1_stream.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[(r["size"], r["path"])] = r
    a = analysis(rows)
    (res / "r1_stream_analysis.json").write_text(json.dumps(a, indent=2) + "\n")
    print(markdown(rows, a))

    sizes = sorted({s for s, _p in rows})
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    _style(ax, "", "ms per frame (log scale)", "Encode and decode one frame, HEVC QP 34")
    width = 0.27
    for j, p in enumerate(PATHS):
        xs = [i + (j - 1) * width for i in range(len(sizes))]
        ys = [rows[(s, p)]["ms_median"] for s in sizes]
        ax.bar(xs, ys, width, color=COLOUR[p], label=NAMES[p])
        for x, y, s in zip(xs, ys, sizes, strict=True):
            text = f"{y:.2f}" if p == "host" else f"{rows[(s, 'host')]['ms_median'] / y:.0f}x"
            ax.text(x, y * 1.08, text, ha="center", fontsize=8, color=INK2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(sizes)), [f"{s} px" for s in sizes])
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    ax.set_ylim(0.1, max(r["ms_median"] for r in rows.values()) * 3)
    fig.tight_layout()
    fig.savefig(res / "fig_r1_stream.png", dpi=150)
    print(f"wrote {res / 'fig_r1_stream.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
