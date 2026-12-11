import numpy as np
import pytest

from cil import config
from cil.codec import ffmpeg, probe
from cil.codec.spec import EncodeSpec, Planes
from cil.metrics import signal


def spec(**kw):
    base = dict(codec="hevc", width=256, height=256, fps=30.0, bpp=0.1)
    return EncodeSpec(**{**base, **kw})


def test_spec_bitrate_and_key():
    s = spec()
    assert s.bitrate == 196608
    assert s.key == "hevc_p4_hq_vbr_bpp0.1_ippp60_yuv420p_256"
    b = spec(gop_type="b_frames", b_frames=3, chroma="yuv444p")
    assert b.key == "hevc_p4_hq_vbr_bpp0.1_b3g60_yuv444p_256"


def test_every_grid_v01_cell_maps_to_a_distinct_spec():
    e1 = config.load(config.REPO_ROOT / "configs/experiments/e1_rate_quality.yaml")
    specs = [EncodeSpec.from_cell(c, 30.0) for c in config.expand(e1["grid_v01"])]
    assert len({s.key for s in specs}) == 144


def test_probe_drops_and_logs_once_per_configuration():
    calls = []

    def fake(s):
        calls.append(s.key)
        return "no 4:4:4" if (s.codec, s.chroma) == ("av1", "yuv444p") else None

    specs = [
        spec(codec=c, chroma=ch, bpp=b)
        for c in ["hevc", "av1"]
        for ch in ["yuv420p", "yuv444p"]
        for b in [0.1, 0.2, 0.4]
    ]
    kept, dropped = probe.probe_specs(specs, fake)
    assert len(calls) == 4 and len(kept) == 9 and len(dropped) == 3
    assert all(d["reason"] == "no 4:4:4" and d["cell"].startswith("av1") for d in dropped)


def test_ffmpeg_argument_mapping():
    args = ffmpeg.hardware_args(spec(gop_type="b_frames", b_frames=3, chroma="yuv444p"))
    assert args[:2] == ["-c:v", "hevc_nvenc"]
    pairs = dict(zip(args[::2], args[1::2], strict=True))
    assert pairs["-preset"] == "p4" and pairs["-tune"] == "hq" and pairs["-rc"] == "vbr"
    assert pairs["-b:v"] == "196608" and pairs["-g"] == "60" and pairs["-bf"] == "3"
    assert pairs["-profile:v"] == "rext"
    ippp = dict(zip(*[iter(ffmpeg.hardware_args(spec(codec="av1")))] * 2, strict=True))
    assert ippp["-c:v"] == "av1_nvenc" and ippp["-bf"] == "0" and "-profile:v" not in ippp
    assert ffmpeg.software_args(spec(codec="h264"))[:2] == ["-c:v", "libx264"]


def test_raw_plane_round_trip():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (3, 16, 16, 3), dtype=np.uint8)
    for chroma in ["yuv420p", "yuv444p"]:
        s = spec(width=16, height=16, chroma=chroma)
        p = Planes.from_rgb(rgb, chroma)
        q = ffmpeg.planes_from_raw(ffmpeg._raw_bytes(p), s)
        assert all(np.array_equal(a, b) for a, b in [(p.y, q.y), (p.u, q.u), (p.v, q.v)])


@pytest.mark.gpu
@pytest.mark.parametrize("codec", ["h264", "hevc", "av1"])
def test_nvenc_nvdec_round_trip(codec, tmp_path):
    nv = pytest.importorskip("PyNvVideoCodec") and __import__("cil.codec.nvcodec", fromlist=["x"])
    # A moving flat square on white: easy content, so luma PSNR must be high.
    # 256 px: NVENC rejects frames as small as 128 x 128 on this hardware.
    rgb = np.full((32, 256, 256, 3), 255, np.uint8)
    for i in range(32):
        rgb[i, 40:72, 10 + 2 * i : 42 + 2 * i] = (0, 102, 204)
    s = spec(codec=codec, bpp=0.2)
    src = Planes.from_rgb(rgb, "yuv420p")
    result = nv.encode(s, src)
    path = tmp_path / f"clip{nv.EXTENSION[codec]}"
    path.write_bytes(result.bitstream)
    out = nv.decode(path, s)
    assert len(out) == 32 and result.n_packets == 32 and 0 < result.actual_bpp(s) < 1.0
    assert signal.psnr(src.y, out.y) > 35


@pytest.mark.gpu
def test_nvenc_probe_reports_av1_444_as_unsupported():
    nv = pytest.importorskip("PyNvVideoCodec") and __import__("cil.codec.nvcodec", fromlist=["x"])
    assert nv.probe(spec(codec="hevc", chroma="yuv444p")) is None
    assert nv.probe(spec(codec="hevc", gop_type="b_frames", b_frames=3)) is None
    reason = nv.probe(spec(codec="av1", chroma="yuv444p"))
    assert reason is not None and "YUV444" in reason


def _ffmpeg_ready():
    from cil import tools

    try:
        tools.run([tools.ffmpeg(), "-hide_banner", "-version"])
        return True
    except Exception:
        return False


def _moving_square():
    rgb = np.full((32, 256, 256, 3), 255, np.uint8)
    for i in range(32):
        rgb[i, 80:144, 20 + 4 * i : 84 + 4 * i] = (0, 102, 204)
    return rgb


@pytest.mark.gpu
@pytest.mark.parametrize("codec", ["h264", "hevc", "av1"])
@pytest.mark.parametrize("hardware", [True, False])
def test_ffmpeg_round_trip_and_vmaf(codec, hardware, tmp_path):
    if not _ffmpeg_ready():
        pytest.skip("FFmpeg build not available")
    rgb = _moving_square()
    s = spec(codec=codec, bpp=0.2)
    src = Planes.from_rgb(rgb, "yuv420p")
    result = ffmpeg.encode(s, src, hardware=hardware)
    path = tmp_path / f"clip{ffmpeg.EXTENSION[codec]}"
    path.write_bytes(result.bitstream)
    out = ffmpeg.decode(path, s)
    assert len(out) == 32 and 0 < result.actual_bpp(s) < 1.0
    assert signal.psnr(src.y, out.y) > 35
    assert ffmpeg.vmaf(src, out, s) > 80
    # VMAF is not exactly monotonic near its ceiling: an identical clip scores about
    # 98.98 here, and a near-lossless encode can exceed that by a hair.
    assert ffmpeg.vmaf(src, src, s) >= ffmpeg.vmaf(src, out, s) - 0.01


@pytest.mark.gpu
def test_vmaf_known_cases():
    if not _ffmpeg_ready():
        pytest.skip("FFmpeg build not available")
    s = spec()
    src = Planes.from_rgb(_moving_square(), "yuv420p")
    shifted = Planes(np.roll(src.y, 8, axis=2), src.u, src.v, "yuv420p")
    rng = np.random.default_rng(0)
    noise = rng.integers(-40, 41, src.y.shape)
    noisy = Planes(
        np.clip(src.y.astype(int) + noise, 0, 255).astype(np.uint8), src.u, src.v, "yuv420p"
    )
    identical = ffmpeg.vmaf(src, src, s)
    assert identical > 95
    assert ffmpeg.vmaf(src, shifted, s) < identical - 1
    assert ffmpeg.vmaf(src, noisy, s) < identical - 10


@pytest.mark.gpu
def test_nvdec_and_software_decode_agree_bit_exactly(tmp_path):
    if not _ffmpeg_ready():
        pytest.skip("FFmpeg build not available")
    nv = pytest.importorskip("cil.codec.nvcodec")
    s = spec(codec="hevc", bpp=0.2)
    src = Planes.from_rgb(_moving_square(), "yuv420p")
    path = tmp_path / "clip.hevc"
    path.write_bytes(nv.encode(s, src).bitstream)
    a, b = nv.decode(path, s), ffmpeg.decode(path, s)
    assert all(np.array_equal(x, y) for x, y in [(a.y, b.y), (a.u, b.u), (a.v, b.v)])


def test_ffmpeg_probe_and_guards():
    from cil.codec.spec import CodecError

    with pytest.raises(CodecError):
        ffmpeg.software_args(spec(codec="av1", chroma="yuv444p"))
    if _ffmpeg_ready():
        assert ffmpeg.probe(spec(codec="hevc", chroma="yuv444p")) is None
        assert ffmpeg.probe(spec(codec="av1", chroma="yuv444p")) is not None


def test_constant_qp_spec_and_grid():
    s = spec(bpp=None, rate_control="constqp", qp=28)
    assert s.key == "hevc_p4_hq_constqp_qp28_ippp60_yuv420p_256"
    assert "-qp" in ffmpeg.hardware_args(s) and "-b:v" not in ffmpeg.hardware_args(s)
    with pytest.raises(ValueError):
        spec(rate_control="constqp")  # no QP given
    with pytest.raises(ValueError):
        spec(qp=28)  # a QP under VBR
    with pytest.raises(ValueError):
        spec(bpp=None)  # no rate at all

    from cil.runner import common, e1

    cfg = config.load(config.REPO_ROOT / "configs/experiments/e1_rate_quality.yaml")
    ctx = common.RunContext(config_path=None, cfg=cfg)
    specs = e1.grid_specs(ctx, "grid_v01_qp")
    assert len({s.key for s in specs}) == 144
    assert all(s.rate_control == "constqp" and s.bpp is None for s in specs)
    assert sorted({s.qp for s in specs if s.codec == "av1"}) == [64, 96, 128, 160, 192, 224]
    assert sorted({s.qp for s in specs if s.codec == "hevc"}) == [16, 22, 28, 34, 40, 46]
    # The VBR grid is unchanged, so earlier results stay addressable by the same keys.
    vbr = e1.grid_specs(ctx, "grid_v01")
    assert len(vbr) == 144 and all(s.qp is None and "_vbr_bpp" in s.key for s in vbr)
    ctx.results_subdir = "constqp"
    assert ctx.path("results/a.csv").parts[-3:] == ("results", "constqp", "a.csv")
    assert ctx.path("cache/e1/").parts[-2:] == ("cache", "e1")


@pytest.mark.gpu
@pytest.mark.parametrize("codec,low,high", [("h264", 20, 40), ("hevc", 20, 40), ("av1", 80, 200)])
def test_nvenc_constant_qp_orders_rate_and_quality(codec, low, high, tmp_path):
    nv = pytest.importorskip("PyNvVideoCodec") and __import__("cil.codec.nvcodec", fromlist=["x"])
    rng = np.random.default_rng(0)
    rgb = np.full((32, 256, 256, 3), 255, np.uint8)
    for i in range(32):  # a textured moving square, so the QP has something to remove
        rgb[i, 40:104, 10 + 2 * i : 74 + 2 * i] = rng.integers(0, 256, (64, 64, 3))
    src = Planes.from_rgb(rgb, "yuv420p")
    sizes, psnrs = [], []
    for qp in (low, high):
        s = spec(codec=codec, bpp=None, rate_control="constqp", qp=qp)
        result = nv.encode(s, src)
        path = tmp_path / f"qp{qp}{nv.EXTENSION[codec]}"
        path.write_bytes(result.bitstream)
        sizes.append(len(result.bitstream))
        psnrs.append(signal.psnr(src.y, nv.decode(path, s).y))
    assert sizes[0] > sizes[1] and psnrs[0] > psnrs[1]
