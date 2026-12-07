import math

import numpy as np
import pytest

from cil.metrics import bdrate, colour, signal


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    # Smooth-ish structured image so SSIM windows have variance.
    base = rng.integers(0, 256, (16, 16)).astype(np.float64)
    return np.kron(base, np.ones((8, 8))).astype(np.uint8)  # 128 x 128


def test_identical_frames(frame):
    assert signal.mse(frame, frame) == 0
    assert math.isinf(signal.psnr(frame, frame))
    assert signal.ssim(frame, frame) == pytest.approx(1.0, abs=1e-12)


def test_psnr_known_offset(frame):
    a = np.full((64, 64), 100, np.uint8)
    b = np.full((64, 64), 110, np.uint8)  # MSE = 100 -> 10*log10(65025/100)
    assert signal.psnr(a, b) == pytest.approx(28.1308, abs=1e-3)


def test_known_shift_lowers_both_metrics_monotonically(frame):
    s1 = np.roll(frame, 1, axis=1)
    s4 = np.roll(frame, 4, axis=1)
    assert signal.psnr(frame, s4) < signal.psnr(frame, s1) < math.inf
    assert signal.ssim(frame, s4) < signal.ssim(frame, s1) < 1.0


def test_colour_swap_is_invisible_to_luma_only_if_luma_matches():
    # Two colours with the same BT.601 luma: swapping them leaves Y untouched,
    # so PSNR-Y is infinite while PSNR-RGB is finite. This is the blind spot H4 is about.
    a = np.zeros((32, 32, 3), np.uint8)
    a[:, :16] = (200, 0, 0)
    g = round(colour.KR * 200 / colour.KG)
    a[:, 16:] = (0, g, 0)
    b = a[:, ::-1].copy()
    ya, yb = colour.rgb_to_yuv444(a)[..., 0], colour.rgb_to_yuv444(b)[..., 0]
    assert np.abs(ya.astype(int) - yb.astype(int)).max() <= 1
    assert signal.psnr(ya, yb) > 45
    assert signal.psnr(a, b) < 15


def test_ssim_matches_closed_form_for_constant_offset():
    # For x and y = x + d with zero-mean-free structure, SSIM has no simple
    # closed form, but for two constant planes it reduces to the luminance term.
    a = np.full((40, 40), 100.0)
    b = np.full((40, 40), 120.0)
    c1 = (0.01 * 255) ** 2
    expected = (2 * 100 * 120 + c1) / (100**2 + 120**2 + c1)
    assert signal.ssim(a, b) == pytest.approx(expected, rel=1e-9)


def test_yuv444_round_trip_within_one_level():
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    back = colour.yuv444_to_rgb(colour.rgb_to_yuv444(rgb))
    assert np.abs(back.astype(int) - rgb.astype(int)).max() <= 3  # limited-range quantisation


def test_reference_yuv_values():
    px = np.array([[[255, 255, 255], [0, 0, 0], [255, 0, 0]]], np.uint8)
    yuv = colour.rgb_to_yuv444(px)[0]
    assert yuv[0].tolist() == [235, 128, 128]
    assert yuv[1].tolist() == [16, 128, 128]
    assert yuv[2].tolist() == [81, 90, 240]  # BT.601 limited-range red


@pytest.mark.parametrize("chroma", ["yuv420p", "yuv422p", "yuv444p"])
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_flat_colour_survives_subsampling(chroma, mode):
    rgb = np.empty((16, 16, 3), np.uint8)
    rgb[:] = (0, 102, 204)
    y, u, v = colour.rgb_to_planes(rgb, chroma)
    assert y.shape == (16, 16) and u.shape == colour.plane_shapes(16, 16, chroma)[1]
    back = colour.planes_to_rgb(y, u, v, chroma, mode)
    assert np.abs(back.astype(int) - rgb.astype(int)).max() <= 2


def test_420_blurs_a_one_pixel_colour_edge_but_444_does_not():
    rgb = np.empty((16, 16, 3), np.uint8)
    rgb[:, :7] = (0, 204, 0)
    rgb[:, 7:] = (255, 102, 102)  # edge at an odd column: straddles a chroma sample
    err = {}
    for chroma in ["yuv420p", "yuv444p"]:
        back = colour.planes_to_rgb(*colour.rgb_to_planes(rgb, chroma), chroma)
        err[chroma] = np.abs(back.astype(int) - rgb.astype(int)).max()
    assert err["yuv444p"] <= 2 and err["yuv420p"] > 20


def test_bd_rate_known_scaling():
    q = np.array([30.0, 33.0, 36.0, 39.0, 41.0, 43.0])
    r = np.array([0.01, 0.02, 0.05, 0.10, 0.20, 0.40])
    for method in ["pchip", "cubic"]:
        assert bdrate.bd_rate(r, q, r, q, method) == pytest.approx(0.0, abs=1e-9)
        assert bdrate.bd_rate(r, q, 0.8 * r, q, method) == pytest.approx(-20.0, abs=1e-6)
        assert bdrate.bd_rate(r, q, 1.5 * r, q, method) == pytest.approx(50.0, abs=1e-6)


def test_bd_rate_refuses_bad_curves():
    r = np.array([0.01, 0.02, 0.05, 0.10])
    with pytest.raises(bdrate.BDRateError):
        bdrate.bd_rate(r, [30, 33, math.inf, 40], r, [30, 33, 36, 40])
    with pytest.raises(bdrate.BDRateError):
        bdrate.bd_rate(r, [30, 33, 32, 40], r, [30, 33, 36, 40])  # non-monotonic
    with pytest.raises(bdrate.BDRateError):
        bdrate.bd_rate(r, [30, 31, 32, 33], r, [40, 41, 42, 43])  # no overlap
