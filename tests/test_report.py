import math

import numpy as np
import pytest

from cil.report import analysis, figures


def test_bootstrap_ci_brackets_the_mean_and_handles_small_samples():
    rng = np.random.default_rng(0)
    ci = analysis.bootstrap_ci(rng.normal(10, 1, 200).tolist())
    assert ci["lo"] < ci["mean"] < ci["hi"] and ci["hi"] - ci["lo"] < 0.5
    assert analysis.bootstrap_ci([]) == {"n": 0, "mean": None, "lo": None, "hi": None}
    assert analysis.bootstrap_ci([3.0, float("nan")])["lo"] is None
    a, b = analysis.bootstrap_ci([1.0, 1.1, 0.9, 1.0]), analysis.bootstrap_ci([5.0, 5.1, 4.9, 5.0])
    assert analysis.intervals_differ(a, b) is True and analysis.intervals_differ(a, a) is False


def e1_row(codec, gop, bpp, rate, psnr, clip="c0", chroma="yuv420p", width=256, status="ok"):
    return {
        "status": status,
        "clip_id": clip,
        "codec": codec,
        "gop_type": gop,
        "b_frames": "3" if gop == "b_frames" else "0",
        "preset": "p4",
        "tune": "hq",
        "rate_control": "vbr",
        "chroma": chroma,
        "width": str(width),
        "bpp": str(bpp),
        "actual_bpp": str(rate),
        "psnr_y": str(psnr),
        "psnr_rgb": "40",
        "ssim": "0.99",
        "vmaf": "",
        "cell": f"{codec}_{gop}_{bpp}_{chroma}_{width}",
    }


def test_bd_rate_table_recovers_a_known_saving():
    bpps, q = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4], [30, 33, 36, 39, 41, 43]
    rows = []
    for clip in ["c0", "c1", "c2"]:
        for b, psnr in zip(bpps, q, strict=True):
            rows.append(e1_row("hevc", "ippp", b, b, psnr, clip))
            rows.append(e1_row("av1", "ippp", b, 0.9 * b, psnr, clip))  # 10 % fewer bits
            rows.append(e1_row("hevc", "b_frames", b, 0.8 * b, psnr, clip))  # 20 % fewer bits
    summaries = [
        {"anchor": "hevc", "test": "av1", "metric": "psnr_y"},
        {"anchor": "ippp", "test": "b_frames", "metric": "psnr_y", "per_codec": True},
    ]
    table = analysis.bd_rate_table(rows, summaries)
    by = {(t["comparison"], t.get("codec", ""), t.get("gop_type", "")): t for t in table}
    assert by[("av1_vs_hevc", "", "ippp")]["bd_rate_percent_mean"] == pytest.approx(-10, abs=1e-6)
    assert by[("av1_vs_hevc", "", "ippp")]["clips_defined"] == 3
    assert by[("b_frames_vs_ippp", "hevc", "")]["bd_rate_percent_mean"] == pytest.approx(
        -20, abs=1e-6
    )
    # AV1 has no B-frame rows here: reported as undefined, never as a number.
    missing = by[("av1_vs_hevc", "", "b_frames")]
    assert missing["bd_rate_percent_mean"] is None and "missing" in missing["undefined"]


def e2_row(cell, clip, width, bpp, chroma, pos, vel, colour, codec="hevc"):
    return {
        "status": "ok",
        "cell": cell,
        "clip_id": clip,
        "codec": codec,
        "width": str(width),
        "bpp": str(bpp),
        "chroma": chroma,
        "gop_type": "ippp",
        "position_error_px": str(pos * width),
        "position_error_rel": str(pos),
        "velocity_error_rel": str(vel),
        "contact_timing_error_frames": "",
        "colour_class_error": str(colour),
        "entity_miss_rate": "0",
    }


CFG = {
    "analysis": {
        "correlations": {
            "pairs": [["vmaf", "position_error_rel"], ["psnr_y", "position_error_rel"]]
        },
        "mismatch_cells": {
            "vmaf_min": 80,
            "any_of": [
                {"metric": "colour_class_error", "above": 0.01},
                {"metric": "contact_timing_error_frames", "above": 1.0},
            ],
        },
        "chroma_contrast": {
            "compare": ["yuv420p", "yuv444p"],
            "at_resolution": [256],
            "metric": "colour_class_error",
        },
        "degradation_order": {
            "metrics": ["position_error_rel", "velocity_error_rel"],
            "axis": "bpp",
        },
        "bootstrap": {"resamples": 200, "unit": "clip", "confidence": 0.95},
    },
    "measure": {"thresholds": {"degraded_at": 2.0}},
}


def synthetic():
    e1, e2 = [], []
    clips = [f"c{i}" for i in range(6)]
    for clip in clips:
        e2.append(e2_row("floor_256", clip, 256, 0, "", 0.001, 0.001, 0.0, codec="lossless"))
    # Position degrades at 0.02 bpp, velocity already at 0.05: velocity first.
    table = {0.2: (1.0, 1.0, 50.0), 0.05: (1.2, 2.5, 44.0), 0.02: (2.4, 5.0, 38.0)}
    for bpp, (pos, vel, psnr) in table.items():
        for chroma, colour in [("yuv420p", 0.05), ("yuv444p", 0.002)]:
            cell = f"hevc_{bpp}_{chroma}"
            for j, clip in enumerate(clips):
                wobble = 1 + 0.01 * j
                e1.append(
                    {
                        **e1_row("hevc", "ippp", bpp, bpp, psnr, clip, chroma),
                        "cell": cell,
                        "vmaf": "95",
                    }
                )
                e2.append(
                    e2_row(
                        cell,
                        clip,
                        256,
                        bpp,
                        chroma,
                        0.001 * pos * wobble,
                        0.001 * vel * wobble,
                        colour * wobble,
                    )
                )
    return e1, e2


def test_e2_analysis_on_synthetic_rows():
    e1, e2 = synthetic()
    a = analysis.e2_analysis(e1, e2, CFG)
    assert a["rows"] == 36 and a["floor_rows"] == 6 and a["clips"] == 6
    corr = {c["x"]: c for c in a["correlations"]}
    assert corr["vmaf"]["spearman"] is None and "constant" in corr["vmaf"]["reason"]
    assert corr["psnr_y"]["spearman"] < -0.8  # lower PSNR, larger error
    # VMAF 95 everywhere, 4:2:0 colour error 5 % > 1 %: the three 4:2:0 cells are mismatches.
    assert a["mismatch_cells"]["share"] == pytest.approx(0.5)
    assert all(
        c["differ"] and c["yuv420p"]["mean"] > c["yuv444p"]["mean"] for c in a["chroma_contrast"]
    )
    order = a["degradation_order"][0]
    assert order["bpp_steps"] == [0.2, 0.05, 0.02]
    assert order["velocity_error_rel"]["first_degraded_bpp"] == 0.05
    assert order["position_error_rel"]["first_degraded_bpp"] == 0.02
    assert a["floor"]["colour_class_error"]["mean"] == 0.0


def test_zero_floor_gives_an_undefined_ratio_not_infinity():
    e1, e2 = synthetic()
    joined, _ = analysis.join(e1, e2)
    assert all(math.isnan(r["colour_class_error_ratio"]) for r in joined)
    assert all(math.isfinite(r["position_error_rel_ratio"]) for r in joined)


def test_figures_render(tmp_path):
    e1, e2 = synthetic()
    joined, _ = analysis.join(e1, e2)
    a = figures.vmaf_vs_physics(joined, tmp_path / "a.png", "synthetic test data")
    b = figures.chroma_colour_error(joined, tmp_path / "b.png", {"resamples": 100}, "synthetic")
    assert a.stat().st_size > 10_000 and b.stat().st_size > 10_000
    figures.vmaf_vs_physics([], tmp_path / "empty.png")  # no rows: says so instead of failing


def test_interpolate_at_is_linear_in_log_rate_and_never_extrapolates():
    curve = [(0.01, 4.0), (0.04, 2.0), (0.16, 0.0)]
    assert analysis.interpolate_at(curve, 0.02) == pytest.approx(3.0)
    assert analysis.interpolate_at(curve, 0.04) == pytest.approx(2.0)
    assert analysis.interpolate_at(curve[::-1], 0.08) == pytest.approx(1.0)  # order-free
    assert analysis.interpolate_at(curve, 0.005) is None
    assert analysis.interpolate_at(curve, 0.2) is None
    assert analysis.interpolate_at(curve[:1], 0.01) is None
    assert analysis.interpolate_at([(0.01, 1.0), (0.01, 3.0)], 0.01) is None  # one distinct rate
    assert analysis.interpolate_at([(0.01, float("nan")), (0.02, 1.0)], 0.015) is None


def qp_synthetic():
    """Constant-QP rows: 4:4:4 costs twice the bits of 4:2:0 at the same QP."""
    e1, e2 = [], []
    clips = [f"c{i}" for i in range(6)]
    for clip in clips:
        e2.append(e2_row("floor_256", clip, 256, "", "", 0.001, 0.001, 0.0, codec="lossless"))
    # qp: (rate of 4:2:0, position ratio, velocity ratio)
    table = {20: (0.04, 1.0, 1.0), 30: (0.02, 1.2, 2.5), 40: (0.01, 2.4, 5.0)}
    for qp, (rate, pos, vel) in table.items():
        for chroma, factor in [("yuv420p", 1.0), ("yuv444p", 2.0)]:
            cell = f"hevc_qp{qp}_{chroma}"
            actual = rate * factor
            # Colour error depends on rate only for 4:4:4; 4:2:0 adds a constant 0.03.
            colour = 0.0004 / actual + (0.03 if chroma == "yuv420p" else 0.0)
            for j, clip in enumerate(clips):
                wobble = 1 + 0.01 * j
                e1.append(
                    {
                        **e1_row("hevc", "ippp", "", actual, 40, clip, chroma),
                        "cell": cell,
                        "vmaf": "95",
                    }
                )
                e2.append(
                    {
                        **e2_row(
                            cell,
                            clip,
                            256,
                            "",
                            chroma,
                            0.001 * pos * wobble,
                            0.001 * vel * wobble,
                            colour * wobble,
                        ),
                        "qp": str(qp),
                        "actual_bpp": str(actual),
                        "b_frames": "0",
                    }
                )
    return e1, e2


def test_e2_analysis_on_a_constant_qp_grid():
    e1, e2 = qp_synthetic()
    cfg = {**CFG, "analysis": {**CFG["analysis"]}}
    cfg["analysis"]["chroma_contrast"] = {
        **CFG["analysis"]["chroma_contrast"],
        "at_bpp": [0.005, 0.02, 0.04, 0.08],
    }
    a = analysis.e2_analysis(e1, e2, cfg)
    by_bpp = {c["bpp"]: c for c in a["chroma_contrast"]}
    # 4:2:0 covers 0.01-0.04 bpp and 4:4:4 covers 0.02-0.08: only 0.02 and 0.04 are shared.
    assert by_bpp[0.005]["curve_pairs"] == 0 and by_bpp[0.005]["differ"] is None
    assert by_bpp[0.08]["curve_pairs"] == 0
    for bpp in (0.02, 0.04):
        c = by_bpp[bpp]
        assert c["interpolated"] and c["curve_pairs"] == 6 and c["differ"]
        # At equal rate the formats differ by the constant 0.03 (times the mean wobble).
        gap = c["yuv420p"]["mean"] - c["yuv444p"]["mean"]
        assert gap == pytest.approx(0.03 * 1.025, rel=1e-6)
    order = a["degradation_order"][0]
    assert order["qp_steps"] == [20.0, 30.0, 40.0]  # highest rate first
    assert order["velocity_error_rel"]["first_degraded_qp"] == 30.0
    assert order["position_error_rel"]["first_degraded_qp"] == 40.0


def test_chroma_figure_renders_from_the_interpolated_table(tmp_path):
    e1, e2 = qp_synthetic()
    cfg = {**CFG, "analysis": {**CFG["analysis"]}}
    cfg["analysis"]["chroma_contrast"] = {
        **CFG["analysis"]["chroma_contrast"],
        "at_bpp": [0.02, 0.04],
    }
    a = analysis.e2_analysis(e1, e2, cfg)
    joined, _ = analysis.join(e1, e2)
    out = figures.chroma_colour_error(
        joined, tmp_path / "f.png", {"resamples": 50}, contrast=a["chroma_contrast"]
    )
    assert out.stat().st_size > 5000


def test_r2_figure_uses_the_median_of_successful_rows(tmp_path):
    base = {"codec": "h264", "b_frames": "0", "resolution": "256", "backend": "hw_seek"}
    rows = [
        {
            **base,
            "pattern": "single",
            "keyframe_interval": k,
            "status": "ok",
            "stored_bpp": bpp,
            "frames_per_second": fps,
        }
        for k, bpp in (("8", "0.04"), ("60", "0.02"))
        for fps in ("100", "300", "200")
    ]
    rows.append({**base, "keyframe_interval": "2", "b_frames": "3", "status": "failed"})
    curves = figures.r2_curves(rows)
    assert curves == {(256, "single", "hw_seek", "h264"): [(8, 0.04, 200.0), (60, 0.02, 200.0)]}
    out = figures.r2_storage_throughput(rows, tmp_path / "r2.png", "synthetic")
    assert out.stat().st_size > 10_000
    figures.r2_storage_throughput([], tmp_path / "empty.png")
