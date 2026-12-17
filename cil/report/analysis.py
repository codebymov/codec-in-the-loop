"""Summaries of the E1 and E2 CSVs.

Conventions from HYPOTHESES.md: 95 % bootstrap confidence intervals over clips
(1000 resamples); two quantities "differ" when their intervals do not overlap;
physics metrics are reported relative to the same estimator on uncompressed
frames. Anything that cannot be computed is reported as ``None`` with a reason.
This module reports numbers; it does not set hypothesis statuses.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import spearmanr

from cil.metrics import bdrate

PHYSICS = [
    "position_error_px",
    "position_error_rel",
    "velocity_error_rel",
    "contact_timing_error_frames",
    "colour_class_error",
    "entity_miss_rate",
]


def num(value) -> float:
    """CSV field -> float; empty or missing is NaN."""
    if value is None or value == "":
        return float("nan")
    return float(value)


def bootstrap_ci(values, resamples: int = 1000, confidence: float = 0.95, seed: int = 0) -> dict:
    """Mean and percentile-bootstrap interval of per-clip values (NaN dropped)."""
    v = np.asarray([x for x in values if not math.isnan(x)], float)
    if v.size == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    if v.size == 1:
        return {"n": 1, "mean": float(v[0]), "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (resamples, v.size))].mean(axis=1)
    a = (1 - confidence) / 2
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "lo": float(np.quantile(means, a)),
        "hi": float(np.quantile(means, 1 - a)),
    }


def intervals_differ(a: dict, b: dict) -> bool | None:
    if None in (a["lo"], a["hi"], b["lo"], b["hi"]):
        return None
    return a["hi"] < b["lo"] or b["hi"] < a["lo"]


# ---------------------------------------------------------------- E1: BD-rate

_GROUP = ["preset", "tune", "rate_control", "chroma", "width"]


def _curves(rows: list[dict], metric: str, role_key, group_keys: list[str]) -> dict:
    """{group: {clip: {role: [(rate, quality), ...]}}} from ok rows."""
    out: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if r["status"] != "ok":
            continue
        role = role_key(r)
        if role is None:
            continue
        group = tuple((k, r[k]) for k in group_keys)
        out[group][r["clip_id"]][role].append((num(r["actual_bpp"]), num(r[metric])))
    return out


def _bd_summary(curves: dict, anchor: str, test: str, label: dict, bootstrap: dict) -> list[dict]:
    summary = []
    for group, clips in sorted(curves.items()):
        values, reasons = [], Counter()
        for roles in clips.values():
            if anchor not in roles or test not in roles:
                reasons["anchor or test curve missing"] += 1
                continue
            try:
                ra, qa = zip(*roles[anchor], strict=True)
                rt, qt = zip(*roles[test], strict=True)
                values.append(bdrate.bd_rate(ra, qa, rt, qt))
            except bdrate.BDRateError as exc:
                reasons[str(exc)] += 1
        ci = bootstrap_ci(values, **bootstrap)
        summary.append(
            {
                **label,
                **dict(group),
                "anchor": anchor,
                "test": test,
                "clips": len(clips),
                "clips_defined": ci["n"],
                "bd_rate_percent_mean": ci["mean"],
                "ci_lo": ci["lo"],
                "ci_hi": ci["hi"],
                "undefined": "; ".join(f"{n} x {why}" for why, n in reasons.items()),
            }
        )
    return summary


def bd_rate_table(
    rows: list[dict], summaries: list[dict], bootstrap: dict | None = None
) -> list[dict]:
    """One row per comparison and matched configuration, BD-rate averaged over clips."""
    bootstrap = bootstrap or {}
    table = []
    for s in summaries:
        metric = s["metric"]
        if s.get("per_codec"):  # GOP comparison within each codec
            curves = _curves(rows, metric, lambda r: r["gop_type"], ["codec", *_GROUP])
        else:  # codec comparison at equal GOP
            curves = _curves(rows, metric, lambda r: r["codec"], ["gop_type", "b_frames", *_GROUP])
        table += _bd_summary(
            curves,
            s["anchor"],
            s["test"],
            {"comparison": f"{s['test']}_vs_{s['anchor']}", "metric": metric},
            bootstrap,
        )
    return table


# ---------------------------------------------------------------- E2


def join(e1_rows: list[dict], e2_rows: list[dict]) -> tuple[list[dict], dict]:
    """E2 rows with E1 signal metrics and floor ratios attached; and the floor rows."""
    signal = {(r["cell"], r["clip_id"]): r for r in e1_rows if r["status"] == "ok"}
    floor = {
        (r["clip_id"], int(r["width"])): r
        for r in e2_rows
        if r["codec"] == "lossless" and r["status"] == "ok"
    }
    joined = []
    for r in e2_rows:
        if r["codec"] == "lossless" or r["status"] != "ok":
            continue
        row = dict(r)
        s = signal.get((r["cell"], r["clip_id"]), {})
        for k in ["psnr_y", "psnr_rgb", "ssim", "vmaf"]:
            row[k] = num(s.get(k))
        f = floor.get((r["clip_id"], int(r["width"])))
        for k in PHYSICS:
            row[k] = num(r.get(k))
            base = num(f.get(k)) if f else float("nan")
            # A ratio to a zero or missing floor is undefined, not infinite.
            row[f"{k}_ratio"] = row[k] / base if base > 0 else float("nan")
        row["bpp"], row["qp"], row["width"] = num(r["bpp"]), num(r.get("qp")), int(r["width"])
        row["actual_bpp"] = num(r.get("actual_bpp"))
        joined.append(row)
    return joined, floor


def correlations(joined: list[dict], pairs: list[list[str]]) -> list[dict]:
    out = []
    for a, b in pairs:
        xy = [(r[a], r[b]) for r in joined if math.isfinite(r[a]) and math.isfinite(r[b])]
        entry = {"x": a, "y": b, "n": len(xy), "spearman": None, "reason": None}
        if len(xy) < 3:
            entry["reason"] = "fewer than 3 rows with both values"
        elif len({x for x, _ in xy}) < 2 or len({y for _, y in xy}) < 2:
            entry["reason"] = "one of the variables is constant"
        else:
            entry["spearman"] = float(spearmanr(*zip(*xy, strict=True)).statistic)
        out.append(entry)
    return out


def _cell_means(joined: list[dict], keys: list[str]) -> dict[str, dict]:
    cells: dict[str, dict] = {}
    for r in joined:
        c = cells.setdefault(r["cell"], {"width": r["width"], "rows": []})
        c["rows"].append(r)
    for c in cells.values():
        for k in keys:
            v = [r[k] for r in c["rows"] if math.isfinite(r[k])]
            c[k] = float(np.mean(v)) if v else float("nan")
    return cells


def mismatch_cells(joined: list[dict], spec: dict, resolution: int = 256) -> dict:
    """H3: share of cells with VMAF at or above the bar while a physics metric is broken."""
    keys = ["vmaf"] + [c["metric"] for c in spec["any_of"]]
    cells = {k: c for k, c in _cell_means(joined, keys).items() if c["width"] == resolution}
    with_vmaf = {k: c for k, c in cells.items() if math.isfinite(c["vmaf"])}
    hits = sorted(
        k
        for k, c in with_vmaf.items()
        if c["vmaf"] >= spec["vmaf_min"]
        and any(c[t["metric"]] > t["above"] for t in spec["any_of"])
    )
    return {
        "resolution": resolution,
        "cells": len(cells),
        "cells_with_vmaf": len(with_vmaf),
        "mismatch_cells": hits,
        "share": len(hits) / len(with_vmaf) if with_vmaf else None,
        "reason": None if with_vmaf else "no VMAF values in this run",
    }


def chroma_contrast(joined: list[dict], spec: dict, bootstrap: dict) -> list[dict]:
    """H4: colour-class error of two chroma formats at each resolution and bpp.

    On a bitrate grid the formats are compared at each target bpp. On a
    constant-QP grid they are compared at equal measured bpp by interpolation.
    """
    if any(math.isfinite(r["qp"]) for r in joined):
        return _chroma_contrast_interpolated(joined, spec, bootstrap)
    metric, (a, b) = spec["metric"], spec["compare"]
    out = []
    for res in spec["at_resolution"]:
        for bpp in sorted({r["bpp"] for r in joined if r["width"] == res}):
            per_clip = {c: defaultdict(list) for c in (a, b)}
            for r in joined:
                if r["width"] == res and r["bpp"] == bpp and r["chroma"] in per_clip:
                    per_clip[r["chroma"]][r["clip_id"]].append(r[metric])
            ci = {
                c: bootstrap_ci([float(np.mean(v)) for v in per_clip[c].values()], **bootstrap)
                for c in (a, b)
            }
            out.append(
                {
                    "resolution": res,
                    "bpp": bpp,
                    a: ci[a],
                    b: ci[b],
                    "differ": intervals_differ(ci[a], ci[b]),
                }
            )
    return out


def interpolate_at(points: list[tuple[float, float]], bpp: float) -> float | None:
    """Value at ``bpp`` on a (measured bpp, value) curve, linear in log bpp.

    None when the curve has fewer than two distinct rates or ``bpp`` lies
    outside its range: nothing is extrapolated.
    """
    by_rate: dict[float, list[float]] = defaultdict(list)
    for x, y in points:
        if math.isfinite(x) and math.isfinite(y) and x > 0:
            by_rate[x].append(y)
    xs = sorted(by_rate)
    if len(xs) < 2 or not xs[0] <= bpp <= xs[-1]:
        return None
    ys = [float(np.mean(by_rate[x])) for x in xs]
    return float(np.interp(math.log(bpp), np.log(xs), ys))


def _chroma_contrast_interpolated(joined: list[dict], spec: dict, bootstrap: dict) -> list[dict]:
    metric, (a, b) = spec["metric"], spec["compare"]
    out = []
    for res in spec["at_resolution"]:
        # One curve per clip, codec, GOP and chroma format, over the QP steps.
        curves: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for r in joined:
            if r["width"] == res and r["chroma"] in (a, b):
                key = (r["clip_id"], r["codec"], r["gop_type"], r.get("b_frames"))
                curves[key][r["chroma"]].append((r["actual_bpp"], r[metric]))
        for bpp in spec["at_bpp"]:
            per_clip = {c: defaultdict(list) for c in (a, b)}
            pairs = 0
            for key, by_chroma in curves.items():
                va = interpolate_at(by_chroma.get(a, []), bpp)
                vb = interpolate_at(by_chroma.get(b, []), bpp)
                if va is None or vb is None:  # both formats must cover this rate
                    continue
                pairs += 1
                per_clip[a][key[0]].append(va)
                per_clip[b][key[0]].append(vb)
            ci = {
                c: bootstrap_ci([float(np.mean(v)) for v in per_clip[c].values()], **bootstrap)
                for c in (a, b)
            }
            out.append(
                {
                    "resolution": res,
                    "bpp": bpp,
                    "interpolated": True,
                    "curve_pairs": pairs,
                    "curve_pairs_total": len(curves),
                    a: ci[a],
                    b: ci[b],
                    "differ": intervals_differ(ci[a], ci[b]),
                }
            )
    return out


def degradation_order(joined: list[dict], spec: dict, threshold: float) -> list[dict]:
    """H5: the highest-rate grid step at which each metric reaches ``threshold`` x its floor.

    The steps are the target bpp, highest first, or on a constant-QP grid the QP, lowest first.
    """
    by_qp = any(math.isfinite(r["qp"]) for r in joined)
    axis = "qp" if by_qp else "bpp"
    series: dict[tuple, dict[float, dict[str, list]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for r in joined:
        key = (r["codec"], r["gop_type"], r["chroma"], r["width"])
        for m in spec["metrics"]:
            series[key][r[axis]][m].append(r[f"{m}_ratio"])
        series[key][r[axis]]["entity_miss_rate"].append(r["entity_miss_rate"])
    out = []
    for key, by_bpp in sorted(series.items()):
        steps = sorted(by_bpp, reverse=not by_qp)
        entry = dict(zip(["codec", "gop_type", "chroma", "resolution"], key, strict=True))
        entry[f"{axis}_steps"] = steps
        # Errors are averaged over the entities that were found, so a ratio is
        # only comparable across steps while the miss rate stays the same.
        entry["rows"] = [len(by_bpp[s]["entity_miss_rate"]) for s in steps]
        entry["entity_miss_rate"] = [
            float(
                np.mean(
                    [x for x in by_bpp[s]["entity_miss_rate"] if math.isfinite(x)] or [math.nan]
                )
            )
            for s in steps
        ]
        for m in spec["metrics"]:
            ratios = []
            for bpp in steps:
                v = [x for x in by_bpp[bpp][m] if math.isfinite(x)]
                ratios.append(float(np.mean(v)) if v else None)
            crossed = [i for i, x in enumerate(ratios) if x is not None and x >= threshold]
            entry[m] = {
                "ratio_to_floor": ratios,
                "first_degraded_step": crossed[0] if crossed else None,
                f"first_degraded_{axis}": steps[crossed[0]] if crossed else None,
            }
        out.append(entry)
    return out


def e2_analysis(e1_rows: list[dict], e2_rows: list[dict], cfg: dict) -> dict:
    a = cfg["analysis"]
    bootstrap = {
        "resamples": a["bootstrap"]["resamples"],
        "confidence": a["bootstrap"]["confidence"],
    }
    joined, floor = join(e1_rows, e2_rows)
    return {
        "rows": len(joined),
        "floor_rows": len(floor),
        "clips": len({r["clip_id"] for r in joined}),
        "floor": {
            k: bootstrap_ci([num(f.get(k)) for f in floor.values()], **bootstrap) for k in PHYSICS
        },
        "correlations": correlations(joined, a["correlations"]["pairs"]),
        "mismatch_cells": mismatch_cells(joined, a["mismatch_cells"]),
        "chroma_contrast": chroma_contrast(joined, a["chroma_contrast"], bootstrap),
        "degradation_order": degradation_order(
            joined, a["degradation_order"], cfg["measure"]["thresholds"]["degraded_at"]
        ),
    }


# ------------------------------------------------------- P1, P2: policy success


def _drop(ref: dict, successes: int, n: int) -> dict:
    """Reference success rate minus this one, in percentage points, with a 95 % interval."""
    p0, p = ref["successes"] / ref["episodes"], successes / n
    se = math.sqrt(p0 * (1 - p0) / ref["episodes"] + p * (1 - p) / n)
    drop = 100 * (p0 - p)
    return {
        "episodes": n,
        "successes": successes,
        "success_rate": p,
        "drop_points": drop,
        "drop_lo": drop - 196 * se,
        "drop_hi": drop + 196 * se,
    }


def _verdict(holds: bool, falsified: bool) -> str:
    return "falsified" if falsified else ("supported" if holds else "inconclusive")


def policy_analysis(rows: list[dict], cfg: dict) -> dict:
    """Drops against the ``none`` condition and the three registered predictions.

    Thresholds are those of HYPOTHESES.md (P1 and P2): pooled drop below 5 points
    at QP steps 0 to 2 (falsified at 10), at least 15 points at step 5 for every
    codec (falsified below 5), chroma round trip below 5 points (falsified at 10).
    """
    ok = {r["condition"]: r for r in rows if r.get("status") == "ok"}
    if "none" not in ok:
        return {"error": "the reference condition `none` has no result"}
    ref = {"successes": int(ok["none"]["successes"]), "episodes": int(ok["none"]["episodes"])}
    grid = cfg["grid"]
    cells, by_step = [], defaultdict(list)
    for r in ok.values():
        if r["kind"] != "codec":
            continue
        step = grid["qp"][r["codec"]].index(int(float(r["qp"])))
        cell = {
            "condition": r["condition"],
            "codec": r["codec"],
            "qp": int(float(r["qp"])),
            "qp_step": step,
            "bpp_source": num(r["bpp_source"]),
            "psnr_rgb": num(r["psnr_rgb"]),
            **_drop(ref, int(r["successes"]), int(r["episodes"])),
        }
        cells.append(cell)
        by_step[step].append(cell)
    pooled = [
        {
            "qp_step": step,
            "codecs": sorted(c["codec"] for c in group),
            **_drop(ref, sum(c["successes"] for c in group), sum(c["episodes"] for c in group)),
        }
        for step, group in sorted(by_step.items())
    ]
    a, b, c = cfg["hypotheses"]
    moderate = [p for p in pooled if p["qp_step"] <= 2 and len(p["codecs"]) == len(grid["codec"])]
    harsh = [x for x in cells if x["qp_step"] == len(grid["qp_step"]) - 1]
    verdicts = {}
    if len(moderate) == 3:
        verdicts[a] = _verdict(
            all(p["drop_points"] < 5 for p in moderate),
            any(p["drop_points"] >= 10 for p in moderate),
        )
    if len(harsh) == len(grid["codec"]):
        verdicts[b] = _verdict(
            all(x["drop_points"] >= 15 for x in harsh), any(x["drop_points"] < 5 for x in harsh)
        )
    chroma = next((r for r in ok.values() if r["kind"] == "chroma"), None)
    chroma_cell = None
    if chroma is not None:
        chroma_cell = {
            "condition": chroma["condition"],
            "psnr_rgb": num(chroma["psnr_rgb"]),
            **_drop(ref, int(chroma["successes"]), int(chroma["episodes"])),
        }
        verdicts[c] = _verdict(chroma_cell["drop_points"] < 5, chroma_cell["drop_points"] >= 10)
    return {
        "experiment": cfg["id"],
        "reference": {**ref, "success_rate": ref["successes"] / ref["episodes"]},
        "chroma": chroma_cell,
        "cells": sorted(cells, key=lambda x: (x["codec"], x["qp_step"])),
        "pooled_by_qp_step": pooled,
        "verdicts": verdicts,
        "conditions_missing": sorted(r["condition"] for r in rows if r.get("status") != "ok"),
    }


T1_CODED_QPS = (28, 34, 40)  # QP 34 was in the coded training data; 28 and 40 were not


def _arm(rows: list[dict]) -> dict:
    """Untouched reference and drops of one fine-tuned policy (T1)."""
    ok = [r for r in rows if r.get("status") == "ok"]
    none = next(r for r in ok if r["kind"] == "none")
    ref = {"successes": int(none["successes"]), "episodes": int(none["episodes"])}
    out = {"none": {**ref, "success_rate": ref["successes"] / ref["episodes"]}}
    for r in ok:
        if r["kind"] == "chroma":
            out["chroma"] = _drop(ref, int(r["successes"]), int(r["episodes"]))
        elif r["kind"] == "codec":
            d = _drop(ref, int(r["successes"]), int(r["episodes"]))
            out[f"qp{int(r['qp'])}"] = {**d, "bpp_source": num(r["bpp_source"])}
    return out


def _rate_var(successes: int, n: int) -> float:
    p = successes / n
    return p * (1 - p) / n


def t1_analysis(clean_rows: list[dict], coded_rows: list[dict]) -> dict:
    """T1: the two fine-tuned policies, their drops, the differences and T1a to T1d.

    A drop is against the same policy's untouched run. ``gain`` is the clean
    policy's drop minus the coded policy's (positive: the coded policy loses
    less); policies are independent samples. The mean over QP 28, 34 and 40
    accounts for the reference each policy's three drops share.
    """
    arms = {"clean": _arm(clean_rows), "coded": _arm(coded_rows)}

    def interval(value: float, var: float) -> dict:
        se = 100 * math.sqrt(var)
        return {"points": value, "lo": value - 1.96 * se, "hi": value + 1.96 * se}

    def drop_var(arm: dict, key: str) -> float:
        a, d = arm["none"], arm[key]
        return _rate_var(a["successes"], a["episodes"]) + _rate_var(d["successes"], d["episodes"])

    gain = {}
    for key in [f"qp{q}" for q in T1_CODED_QPS] + ["chroma"]:
        value = arms["clean"][key]["drop_points"] - arms["coded"][key]["drop_points"]
        gain[key] = interval(value, drop_var(arms["clean"], key) + drop_var(arms["coded"], key))

    def mean_drop(arm: dict) -> tuple[float, float]:
        keys = [f"qp{q}" for q in T1_CODED_QPS]
        value = float(np.mean([arm[k]["drop_points"] for k in keys]))
        var = (
            _rate_var(arm["none"]["successes"], arm["none"]["episodes"])
            + sum(_rate_var(arm[k]["successes"], arm[k]["episodes"]) for k in keys) / len(keys) ** 2
        )
        return value, var

    (mc, vc), (md, vd) = mean_drop(arms["clean"]), mean_drop(arms["coded"])
    gain["mean_qp"] = interval(mc - md, vc + vd)
    clean_none = arms["clean"]["none"]
    coded_none = arms["coded"]["none"]
    cost = interval(
        100 * (clean_none["success_rate"] - coded_none["success_rate"]),
        _rate_var(clean_none["successes"], clean_none["episodes"])
        + _rate_var(coded_none["successes"], coded_none["episodes"]),
    )
    chroma = arms["coded"]["chroma"]["drop_points"]
    g = {k: v["points"] for k, v in gain.items()}
    verdicts = {
        "T1a": _verdict(g["mean_qp"] >= 10, g["mean_qp"] < 3),
        "T1b": _verdict(g["qp28"] >= 5 and g["qp40"] >= 5, g["qp28"] <= 0 and g["qp40"] <= 0),
        "T1c": _verdict(chroma < 3, chroma >= 7),
        "T1d": _verdict(cost["points"] <= 5, cost["points"] >= 10),
    }
    return {
        "arms": arms,
        "gain": gain,
        "mean_drop": {"clean": mc, "coded": md},
        "clean_cost": cost,
        "verdicts": verdicts,
    }


def t1_markdown(result: dict) -> str:
    """The two tables of the T1 section of docs/RESULTS.md."""

    def ci(d: dict, a: str = "drop_points", lo: str = "drop_lo", hi: str = "drop_hi") -> str:
        return f"{d[a]:.1f} ({d[lo]:.1f} to {d[hi]:.1f})"

    def gi(d: dict) -> str:
        return f"{d['points']:.1f} ({d['lo']:.1f} to {d['hi']:.1f})"

    arms, gain = result["arms"], result["gain"]
    names = {
        "none": "Untouched",
        "chroma": "4:2:0 round trip",
        "qp28": "HEVC QP 28 (not in training)",
        "qp34": "HEVC QP 34 (in training)",
        "qp40": "HEVC QP 40 (not in training)",
    }
    lines = [
        "| Condition | Clean fine-tune: success, drop | Coded fine-tune: success, drop "
        "| Coded loses less by, points |",
        "|---|---|---|---|",
    ]
    for key, name in names.items():
        c, d = arms["clean"][key], arms["coded"][key]
        if key == "none":
            cells = [f"{100 * c['success_rate']:.1f} %", f"{100 * d['success_rate']:.1f} %"]
            lines.append(f"| {name} | {cells[0]} | {cells[1]} | |")
            continue
        lines.append(
            f"| {name} | {100 * c['success_rate']:.1f} %, {ci(c)} "
            f"| {100 * d['success_rate']:.1f} %, {ci(d)} | {gi(gain[key])} |"
        )
    v = result["verdicts"]
    lines += [
        "",
        "| | Prediction | Measured | Status |",
        "|---|---|---|---|",
        "| T1a | Mean drop over QP 28, 34, 40 at least 10 points smaller for the coded "
        "policy (falsified below 3) "
        f"| {result['mean_drop']['clean']:.1f} against {result['mean_drop']['coded']:.1f}; "
        f"difference {gi(gain['mean_qp'])} | {v['T1a']} |",
        "| T1b | At QP 28 and at QP 40, at least 5 points smaller (falsified if smaller at "
        f"neither) | {gi(gain['qp28'])} and {gi(gain['qp40'])} | {v['T1b']} |",
        "| T1c | Coded policy's 4:2:0 drop below 3 points (falsified at 7 or more) "
        f"| {ci(arms['coded']['chroma'])} | {v['T1c']} |",
        "| T1d | Coded policy's untouched success at most 5 points below the clean policy's "
        f"(falsified at 10 or more) | {gi(result['clean_cost'])} below | {v['T1d']} |",
    ]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------- B1: breadth

B1_SUITES = ("object", "goal", "10")
B1_KEYS = {
    "none": "none",
    "none_r96": "none_r96",
    "qp46": "hevc_qp46_yuv420p",
    "qp34_r96": "hevc_qp34_yuv420p_pad160_r96",
}


def _b1_suite(rows: list[dict]) -> dict:
    """Success of the four B1 conditions and the three registered drops for one suite."""
    by_key = {r["condition"]: r for r in rows if r.get("status") == "ok"}
    out: dict = {"conditions": {}}
    for name, key in B1_KEYS.items():
        r = by_key.get(key)
        if r is None:
            continue
        k, n = int(r["successes"]), int(r["episodes"])
        out["conditions"][name] = {
            "successes": k,
            "episodes": n,
            "success_rate": k / n,
            "bpp_source": num(r.get("bpp_source", 0)),
            "psnr_rgb": num(r.get("psnr_rgb", "nan")),
        }
    c = out["conditions"]

    def drop(ref: str, test: str) -> dict | None:
        if ref not in c or test not in c:
            return None
        return _drop(c[ref], c[test]["successes"], c[test]["episodes"])

    out["drops"] = {
        "qp46": drop("none", "qp46"),  # B1a
        "qp34_r96": drop("none_r96", "qp34_r96"),  # B1b
        "r96": drop("none", "none_r96"),  # B1c
    }
    return out


def b1_analysis(suite_rows: dict[str, list[dict]], spatial: dict | None = None) -> dict:
    """B1: drops per suite and verdicts B1a to B1c.

    ``suite_rows`` maps a suite name to its result rows. Verdicts use the B1
    suites only; ``spatial`` (rows from P2 and P3, keyed like ``B1_KEYS``) is
    reported alongside for comparison and does not enter them. A verdict needs
    every registered suite; with one missing it is ``incomplete``.
    """
    suites = {s: _b1_suite(rows) for s, rows in suite_rows.items()}
    suites_ctx = {"spatial": _b1_suite(spatial)} if spatial is not None else {}

    def points(key: str) -> list[float] | None:
        vals = [suites.get(s, {}).get("drops", {}).get(key) for s in B1_SUITES]
        if any(v is None for v in vals):
            return None
        return [v["drop_points"] for v in vals]

    a, b, c = points("qp46"), points("qp34_r96"), points("r96")
    verdicts = {
        "B1a": "incomplete" if a is None else _verdict(max(a) < 5, max(a) >= 10),
        "B1b": "incomplete" if b is None else _verdict(min(b) >= 10, max(b) < 5),
        "B1c": "incomplete" if c is None else _verdict(max(abs(x) for x in c) <= 5, max(c) >= 10),
    }
    return {"suites": suites, "context": suites_ctx, "verdicts": verdicts}


def b1_markdown(result: dict) -> str:
    """The two tables of the B1 section of docs/RESULTS.md."""

    def rate(d: dict | None) -> str:
        if d is None:
            return "n/a"
        from cil.runner.policy import wilson

        lo, hi = wilson(d["successes"], d["episodes"])
        return f"{100 * d['success_rate']:.1f} % ({100 * lo:.1f} to {100 * hi:.1f})"

    def drop(d: dict | None) -> str:
        if d is None:
            return "n/a"
        return f"{d['drop_points']:.1f} ({d['drop_lo']:.1f} to {d['drop_hi']:.1f})"

    lines = [
        "| Suite | Untouched, 360 px | HEVC QP 46, 360 px | Untouched, 96 px | HEVC QP 34, 96 px |",
        "|---|---|---|---|---|",
    ]
    names = {"object": "`libero_object`", "goal": "`libero_goal`", "10": "`libero_10`"}
    rows = [(names.get(s, s), r) for s, r in result["suites"].items()]
    rows += [("`libero_spatial` (P2, P3; 500 episodes)", r) for r in result["context"].values()]
    for name, r in rows:
        c = r["conditions"]
        lines.append(
            f"| {name} | {rate(c.get('none'))} | {rate(c.get('qp46'))} "
            f"| {rate(c.get('none_r96'))} | {rate(c.get('qp34_r96'))} |"
        )
    lines += [
        "",
        "| Suite | QP 46 at 360 px vs untouched 360 px (B1a) | QP 34 at 96 px vs untouched "
        "96 px (B1b) | 96 px vs 360 px, both untouched (B1c) |",
        "|---|---|---|---|",
    ]
    for name, r in rows:
        d = r["drops"]
        lines.append(f"| {name} | {drop(d['qp46'])} | {drop(d['qp34_r96'])} | {drop(d['r96'])} |")

    def measured(key: str) -> str:
        parts = []
        for s in B1_SUITES:
            d = result["suites"].get(s, {}).get("drops", {}).get(key)
            parts.append(f"{s} {d['drop_points']:.1f}" if d else f"{s} n/a")
        return ", ".join(parts)

    v = result["verdicts"]
    lines += [
        "",
        "| | Prediction | Measured drops, points | Status |",
        "|---|---|---|---|",
        "| B1a | HEVC QP 46 at 360 px costs less than 5 points in each suite (falsified at "
        f"10 or more in any) | {measured('qp46')} | {v['B1a']} |",
        "| B1b | HEVC QP 34 at 96 px costs at least 10 points in each suite (falsified below "
        f"5 in every suite) | {measured('qp34_r96')} | {v['B1b']} |",
        "| B1c | Untouched 96 px within 5 points of untouched 360 px in each suite (falsified "
        f"at 10 or more below in any) | {measured('r96')} | {v['B1c']} |",
    ]
    return "\n".join(lines) + "\n"
