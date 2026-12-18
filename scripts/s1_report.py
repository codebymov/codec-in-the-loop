"""S1 report: the headline policy results on three episode-seed sets.

Reads the originals (P1 to P3, seeds from 1000) and results/s1_*_seed{2000,3000}.csv;
writes results/s1_seeds_analysis.json and results/fig_s1_seeds.png, prints tables.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# (label, reference condition label or None, {seed set: (file, condition)})
CONDITIONS = [
    ("LIBERO untouched, 360 px", None, "p3_policy_libero_96", "none", "libero"),
    ("LIBERO HEVC QP 46, 360 px", "LIBERO untouched, 360 px", "p2_policy_libero",
     "hevc_qp46_yuv420p", "libero"),
    ("LIBERO untouched, 96 px", None, "p3_policy_libero_96", "none_r96", "libero"),
    ("LIBERO HEVC QP 34, 96 px", "LIBERO untouched, 96 px", "p3_policy_libero_96",
     "hevc_qp34_yuv420p_pad160_r96", "libero"),
    ("PushT untouched", None, "p1_policy_pusht", "none", "pusht"),
    ("PushT HEVC QP 34", "PushT untouched", "p1_policy_pusht", "hevc_qp34_yuv420p_pad160",
     "pusht"),
]
SEEDS = ["1000", "2000", "3000"]


def load(res: Path) -> dict:
    out = {}
    for label, _ref, orig, cond, env in CONDITIONS:
        for seed in SEEDS:
            name = orig if seed == "1000" else f"s1_{env}_seed{seed}"
            rows = {r["condition"]: r for r in csv.DictReader((res / f"{name}.csv").open())}
            r = rows[cond]
            out[(label, seed)] = (int(r["successes"]), int(r["episodes"]))
    return out


def rate(k: int, n: int) -> float:
    return 100 * k / n


def drop_ci(ref: tuple, cond: tuple) -> tuple[float, float, float]:
    p1, n1 = ref[0] / ref[1], ref[1]
    p2, n2 = cond[0] / cond[1], cond[1]
    d = p1 - p2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return 100 * d, 100 * (d - 1.96 * se), 100 * (d + 1.96 * se)


def verdict(holds: bool, falsified: bool) -> str:
    return "falsified" if falsified else ("supported" if holds else "inconclusive")


def analysis(data: dict) -> dict:
    drops = {}
    for label, ref, *_ in CONDITIONS:
        if ref:
            drops[label] = {s: drop_ci(data[(ref, s)], data[(label, s)]) for s in SEEDS}
    spans = {}
    for label, *_ in CONDITIONS:
        rs = [rate(*data[(label, s)]) for s in SEEDS]
        spans[label] = max(rs) - min(rs)
    new = ["2000", "3000"]
    a = [drops["LIBERO HEVC QP 46, 360 px"][s][0] for s in new]
    b = [drops["LIBERO HEVC QP 34, 96 px"][s][0] for s in new]
    c = [drops["PushT HEVC QP 34"][s][0] for s in new]
    m = max(spans.values())
    return {
        "success": {f"{k[0]} | {k[1]}": rate(*v) for k, v in data.items()},
        "drops": {k: {s: list(v) for s, v in d.items()} for k, d in drops.items()},
        "spans": spans,
        "verdicts": {
            "S1a": verdict(all(x < 5 for x in a), any(x >= 10 for x in a)),
            "S1b": verdict(all(x >= 10 for x in b), any(x < 5 for x in b)),
            "S1c": verdict(all(x >= 20 for x in c), any(x < 10 for x in c)),
            "S1d": verdict(m <= 8, m > 15),
        },
    }


def markdown(data: dict, a: dict) -> str:
    lines = ["| Condition | Seeds from 1000 | from 2000 | from 3000 | Span |",
             "|---|---|---|---|---|"]
    for label, *_ in CONDITIONS:
        cells = " | ".join(f"{rate(*data[(label, s)]):.1f} %" for s in SEEDS)
        lines.append(f"| {label} | {cells} | {a['spans'][label]:.1f} |")
    lines += ["", "| Cost against its untouched reference | Seeds from 1000 | from 2000 | "
              "from 3000 |", "|---|---|---|---|"]
    for label, d in a["drops"].items():
        cells = " | ".join(f"{v[0]:.1f} ({v[1]:.1f} to {v[2]:.1f})" for v in d.values())
        lines.append(f"| {label} | {cells} |")
    v = a["verdicts"]
    lines += [
        "", "| | Prediction | Measured | Status |", "|---|---|---|---|",
        f"| S1a | LIBERO QP 46 at 360 px costs under 5 points in each new seed set "
        f"(falsified at 10) | {', '.join(f'{x[0]:.1f}' for x in list(a['drops']['LIBERO HEVC QP 46, 360 px'].values())[1:])} | {v['S1a']} |",  # noqa: E501
        f"| S1b | LIBERO QP 34 at 96 px costs at least 10 (falsified under 5) | "
        f"{', '.join(f'{x[0]:.1f}' for x in list(a['drops']['LIBERO HEVC QP 34, 96 px'].values())[1:])} | {v['S1b']} |",  # noqa: E501
        f"| S1c | PushT QP 34 costs at least 20 (falsified under 10) | "
        f"{', '.join(f'{x[0]:.1f}' for x in list(a['drops']['PushT HEVC QP 34'].values())[1:])} | {v['S1c']} |",  # noqa: E501
        f"| S1d | Every condition spans at most 8 points over three seed sets "
        f"(falsified above 15) | largest {max(a['spans'].values()):.1f} | {v['S1d']} |",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    import matplotlib.pyplot as plt

    from cil.report.figures import INK2, _style

    res = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    data = load(res)
    a = analysis(data)
    (res / "s1_seeds_analysis.json").write_text(json.dumps(a, indent=2) + "\n")
    print(markdown(data, a))

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    _style(ax, "", "success (%)", "The same conditions on three episode-seed sets")
    colours = {"1000": "#d9d9d9", "2000": "#9cc3f0", "3000": "#257de0"}
    width = 0.26
    for j, s in enumerate(SEEDS):
        xs = [i + (j - 1) * width for i in range(len(CONDITIONS))]
        ys = [rate(*data[(c[0], s)]) for c in CONDITIONS]
        errs = []
        for c in CONDITIONS:
            k, n = data[(c[0], s)]
            p = k / n
            errs.append(100 * 1.96 * math.sqrt(p * (1 - p) / n))
        ax.bar(xs, ys, width, color=colours[s], label=f"seeds from {s}",
               yerr=errs, error_kw={"lw": 0.8, "ecolor": INK2, "capsize": 1.5})
    ax.set_xticks(range(len(CONDITIONS)),
                  [c[0].replace(", ", "\n").replace("LIBERO ", "LIBERO\n").replace(
                      "PushT ", "PushT\n") for c in CONDITIONS], fontsize=7)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(res / "fig_s1_seeds.png", dpi=150)
    print(f"wrote {res / 'fig_s1_seeds.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
