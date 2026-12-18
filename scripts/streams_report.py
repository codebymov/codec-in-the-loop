"""N2 report: aggregate decode throughput against stream count, threads against processes.

Reads results/n2_streams.jsonl (scripts/trace_streams.sh) and the two 4-stream
traces in cache/trace/streams_4_{threads,processes}.sqlite. Writes
results/n2_streams_analysis.json and results/fig_n2_streams.png, prints tables.
"""

from __future__ import annotations

import json
import sqlite3
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ["threads", "processes"]
COLOUR = {"threads": "#257de0", "processes": "#f47230"}
LABEL = {"threads": "threads, one process", "processes": "one process per stream"}


def verdict(holds: bool, falsified: bool) -> str:
    return "falsified" if falsified else ("supported" if holds else "inconclusive")


def summarise(lines: list[dict]) -> dict:
    out: dict = {}
    for r in lines:
        out.setdefault((r["mode"], r["streams"]), []).append(r)
    return {
        k: {
            "fps": statistics.median(x["fps"] for x in v),
            "fps_min": min(x["fps"] for x in v),
            "fps_max": max(x["fps"] for x in v),
            "util": statistics.median(x["decoder_util_mean"] for x in v
                                      if x["decoder_util_mean"] is not None),
            "repeats": len(v),
        }
        for k, v in out.items()
    }


def analysis(s: dict) -> dict:
    one = max(s[(m, 1)]["fps"] for m in MODES)
    counts = sorted({n for _m, n in s if n > 1})
    best = {n: max(s[(m, n)]["fps"] for m in MODES) / one for n in counts}
    util1 = min(s[(m, 1)]["util"] for m in MODES)
    ratio_tp = {n: s[("threads", n)]["fps"] / s[("processes", n)]["fps"] for n in (4, 8)}
    p8 = s[("processes", 8)]["fps"] / one
    return {
        "one_stream_fps": one,
        "best_over_one": best,
        "decoder_util_one_stream": util1,
        "threads_over_processes": ratio_tp,
        "processes8_over_one": p8,
        "verdicts": {
            "N2a": verdict(max(best.values()) <= 1.3 and util1 >= 80,
                           max(best.values()) >= 1.6 or util1 < 50),
            "N2b": verdict(min(ratio_tp.values()) >= 0.95, min(ratio_tp.values()) < 0.8),
            "N2c": verdict(p8 <= 0.9, p8 >= 1.0),
        },
    }


def markdown(s: dict, a: dict) -> str:
    lines = ["| Streams | Mode | Frames per second, all streams (min to max of 3) "
             "| Per stream | Decoder busy |", "|---|---|---|---|---|"]
    for n in sorted({n for _m, n in s}):
        for m in MODES:
            r = s[(m, n)]
            lines.append(f"| {n} | {LABEL[m]} | {r['fps']:,.0f} ({r['fps_min']:,.0f} to "
                         f"{r['fps_max']:,.0f}) | {r['fps'] / n:,.0f} | {r['util']:.0f} % |")
    v = a["verdicts"]
    best = ", ".join(f"{n}: {x:.2f}" for n, x in a["best_over_one"].items())
    tp = ", ".join(f"{n}: {100 * x:.0f} %" for n, x in a["threads_over_processes"].items())
    lines += [
        "", "| | Prediction | Measured | Status |", "|---|---|---|---|",
        f"| N2a | More streams give at most 1.3 times one stream, and one stream keeps the "
        f"decoder at least 80 % busy (falsified at 1.6 times or below 50 %) | {best} times; "
        f"{a['decoder_util_one_stream']:.0f} % busy | {v['N2a']} |",
        f"| N2b | Threads reach at least 95 % of processes at 4 and 8 streams (falsified below "
        f"80 %) | {tp} | {v['N2b']} |",
        f"| N2c | 8 processes reach at most 90 % of one stream (falsified at 100 %) "
        f"| {100 * a['processes8_over_one']:.0f} % | {v['N2c']} |",
    ]
    return "\n".join(lines) + "\n"


def decode_ranges(path: Path) -> list[tuple[str, int, int]]:
    db = sqlite3.connect(path)
    q = ("select coalesce(text, (select value from StringIds where id = textId)), start, end "
         "from NVTX_EVENTS where end is not null")
    return sorted([(n, s, e) for n, s, e in db.execute(q) if n and n.startswith("decode_s")],
                  key=lambda r: r[1])


def main() -> int:
    import matplotlib.pyplot as plt

    from cil.report.figures import INK2, _style

    res = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    trace = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "cache" / "trace"
    lines = [json.loads(x) for x in (res / "n2_streams.jsonl").read_text().splitlines() if x]
    s = summarise(lines)
    a = analysis(s)
    (res / "n2_streams_analysis.json").write_text(json.dumps(
        {**a, "summary": {f"{m}_{n}": v for (m, n), v in s.items()}}, indent=2) + "\n")
    print(markdown(s, a))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    ax = axes[0]
    _style(ax, "streams", "frames per second, all streams", "HEVC 1024 px, NVDEC to NV12")
    counts = sorted({n for _m, n in s})
    for m in MODES:
        ys = [s[(m, n)]["fps"] for n in counts]
        lo = [s[(m, n)]["fps"] - s[(m, n)]["fps_min"] for n in counts]
        hi = [s[(m, n)]["fps_max"] - s[(m, n)]["fps"] for n in counts]
        ax.errorbar(counts, ys, yerr=[lo, hi], marker="o", color=COLOUR[m], label=LABEL[m],
                    capsize=3)
        for n, y, u in zip(counts, ys, [s[(m, n)]["util"] for n in counts], strict=True):
            ax.annotate(f"{u:.0f} %", (n, y), textcoords="offset points",
                        xytext=(0, 7 if m == "threads" else -13), ha="center", fontsize=7,
                        color=COLOUR[m])
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts, [str(n) for n in counts])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    for ax, m in zip(axes[1:], MODES, strict=True):
        _style(ax, "ms", "", f"4 streams, {LABEL[m]}: decode calls")
        path = trace / f"streams_4_{m}.sqlite"
        if not path.exists():
            continue
        rs = decode_ranges(path)
        mid = rs[len(rs) // 2][1]
        t0, t1 = mid, mid + 5_000_000  # 5 ms
        for name, st, en in rs:
            if en < t0 or st > t1:
                continue
            k = int(name.removeprefix("decode_s"))
            ax.broken_barh([((max(st, t0) - t0) / 1e6, (min(en, t1) - max(st, t0)) / 1e6)],
                           (k - 0.35, 0.7), color=COLOUR[m])
        ax.set_yticks(range(4), [f"stream {k}" for k in range(4)], fontsize=8)
        ax.set_xlim(0, 5)
        ax.invert_yaxis()
    fig.text(0.01, 0.01, "Labels: decoder utilisation from nvidia-smi. One-stream runs last "
             "1.3 s, too short for its averaging; a 7 s run reads 95 to 100 %.", fontsize=7,
             color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(res / "fig_n2_streams.png", dpi=150)
    print(f"wrote {res / 'fig_n2_streams.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
