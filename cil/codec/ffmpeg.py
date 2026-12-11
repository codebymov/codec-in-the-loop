"""Encode, decode and VMAF through an FFmpeg subprocess.

Covers the hardware encoders named in configs/codecs (h264_nvenc, hevc_nvenc,
av1_nvenc), the software references (libx264, libx265, libsvtav1), software
decode, and libvmaf. Raw planar YUV is piped in and out, so no scaler or
colour conversion of FFmpeg's is involved.

NVENC options follow FFmpeg 8.1's libavcodec/nvenc_*.c: -preset p1..p7,
-tune hq|uhq|ll|ull|lossless, -rc vbr|cbr|constqp, -bf N (0 gives I/P only),
-g N, -b_ref_mode, -strict_gop.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from cil import config, tools
from cil.codec.spec import CodecError, EncodeResult, EncodeSpec, Planes
from cil.metrics import colour

BACKEND = "ffmpeg"
EXTENSION = {"h264": ".h264", "hevc": ".hevc", "av1": ".obu"}
_MUXER = {"h264": "h264", "hevc": "hevc", "av1": "obu"}
_PROFILE_444 = {"h264": "high444p", "hevc": "rext"}


def _raw_bytes(planes: Planes) -> bytes:
    t = len(planes)
    return np.concatenate(
        [planes.y.reshape(t, -1), planes.u.reshape(t, -1), planes.v.reshape(t, -1)], axis=1
    ).tobytes()


def _raw_input(spec: EncodeSpec) -> list[str]:
    return [
        "-f",
        "rawvideo",
        "-pix_fmt",
        spec.chroma,
        "-s",
        f"{spec.width}x{spec.height}",
        "-r",
        f"{spec.fps:g}",
        "-i",
        "pipe:0",
    ]


def _gop_args(spec: EncodeSpec) -> tuple[int, int]:
    if spec.gop_type == "intra_only":
        return 1, 0
    if spec.gop_type == "ippp":
        return spec.gop_length, 0
    if spec.gop_type == "b_frames":
        return spec.gop_length, spec.b_frames
    raise CodecError(f"unknown GOP type {spec.gop_type}")


def hardware_args(spec: EncodeSpec) -> list[str]:
    encoder = config.load_codec(spec.codec)["hardware"]["encoder"]
    gop, bf = _gop_args(spec)
    args = [
        "-c:v",
        encoder,
        "-preset",
        spec.preset,
        "-tune",
        spec.tune,
        "-rc",
        spec.rate_control,
        *(["-qp", str(spec.qp)] if spec.rate_control == "constqp" else ["-b:v", str(spec.bitrate)]),
        "-g",
        str(gop),
        "-bf",
        str(bf),
        "-strict_gop",
        "1",
    ]
    if spec.chroma == "yuv444p" and spec.codec in _PROFILE_444:
        args += ["-profile:v", _PROFILE_444[spec.codec]]
    return args


def software_args(spec: EncodeSpec, preset: str = "medium") -> list[str]:
    """Software reference at preset "medium" (E1 config), same rate and GOP."""
    encoder = config.load_codec(spec.codec)["software"]["encoder"]
    if encoder == "libsvtav1" and spec.chroma != "yuv420p":
        # FFmpeg would silently convert the input to 4:2:0 instead of failing.
        raise CodecError(f"libsvtav1 {spec.key}: only 4:2:0 is supported")
    gop, bf = _gop_args(spec)
    args = ["-c:v", encoder, "-b:v", str(spec.bitrate), "-g", str(gop)]
    if encoder == "libsvtav1":
        # SVT-AV1 has numeric presets; 5 is its documented counterpart of "medium".
        args += ["-preset", "5" if preset == "medium" else preset]
    else:
        args += ["-preset", preset, "-bf", str(bf)]
    return args


def encode(spec: EncodeSpec, planes: Planes, hardware: bool = True) -> EncodeResult:
    if planes.chroma != spec.chroma:
        raise ValueError("planes do not match the encode spec")
    codec_args = hardware_args(spec) if hardware else software_args(spec)
    cmd = [
        tools.ffmpeg(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        *_raw_input(spec),
        *codec_args,
        "-an",
        "-f",
        _MUXER[spec.codec],
        "pipe:1",
    ]
    raw = _raw_bytes(planes)
    t0 = time.perf_counter()
    try:
        bitstream = tools.run(cmd, input=raw)
    except tools.ToolError as exc:
        raise CodecError(f"{codec_args[1]} {spec.key}: {exc}") from exc
    seconds = time.perf_counter() - t0  # includes process start-up; no per-frame latency here
    return EncodeResult(
        bitstream=bitstream,
        n_frames=len(planes),
        n_packets=-1,
        picture_types=[],
        seconds=seconds,
        latencies_ms=[],
        backend=BACKEND,
        encoder=codec_args[1],
    )


def probe(spec: EncodeSpec, hardware: bool = True) -> str | None:
    """None if the encoder accepts ``spec``, else the reason."""
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (8, spec.height, spec.width, 3), dtype=np.uint8)
    try:
        encode(spec, Planes.from_rgb(rgb, spec.chroma), hardware)
    except (CodecError, tools.ToolError) as exc:
        return str(exc)
    return None


def decode(path: str | Path, spec: EncodeSpec) -> Planes:
    """Software decode to planar YUV in the stream's own pixel format."""
    decoder = config.load_codec(spec.codec)["software"]["decoder"]
    cmd = [
        tools.ffmpeg(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-c:v",
        decoder,
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        spec.chroma,
        "pipe:1",
    ]
    try:
        raw = tools.run(cmd)
    except tools.ToolError as exc:
        raise CodecError(f"{decoder} {Path(path).name}: {exc}") from exc
    return planes_from_raw(raw, spec)


def planes_from_raw(raw: bytes, spec: EncodeSpec) -> Planes:
    (h, w), (ch, cw) = colour.plane_shapes(spec.width, spec.height, spec.chroma)
    size = colour.frame_bytes(spec.width, spec.height, spec.chroma)
    if len(raw) == 0 or len(raw) % size:
        raise CodecError(f"decoded {len(raw)} bytes, not a multiple of the frame size {size}")
    a = np.frombuffer(raw, np.uint8).reshape(-1, size)
    y = a[:, : h * w].reshape(-1, h, w)
    u = a[:, h * w : h * w + ch * cw].reshape(-1, ch, cw)
    v = a[:, h * w + ch * cw :].reshape(-1, ch, cw)
    return Planes(y, u, v, spec.chroma)


def vmaf(reference: Planes, distorted: Planes, spec: EncodeSpec, threads: int = 4) -> float:
    """Pooled mean VMAF (default model) from libvmaf, on the planes given."""
    if len(reference) != len(distorted):
        raise CodecError("VMAF needs clips of equal length")
    with tempfile.TemporaryDirectory(prefix="cil_vmaf_") as tmp:
        ref, dist, log = Path(tmp) / "ref.yuv", Path(tmp) / "dist.yuv", Path(tmp) / "vmaf.json"
        ref.write_bytes(_raw_bytes(reference))
        dist.write_bytes(_raw_bytes(distorted))
        raw = [
            "-f",
            "rawvideo",
            "-pix_fmt",
            spec.chroma,
            "-s",
            f"{spec.width}x{spec.height}",
            "-r",
            f"{spec.fps:g}",
        ]
        cmd = [
            tools.ffmpeg(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            *raw,
            "-i",
            str(dist),
            *raw,
            "-i",
            str(ref),
            "-lavfi",
            f"[0:v][1:v]libvmaf=log_fmt=json:log_path={log}:n_threads={threads}",
            "-f",
            "null",
            "-",
        ]
        try:
            tools.run(cmd)
            return float(json.loads(log.read_text())["pooled_metrics"]["vmaf"]["mean"])
        except (tools.ToolError, KeyError, ValueError, OSError) as exc:
            raise CodecError(f"libvmaf: {exc}") from exc


def capabilities() -> dict:
    """Which encoders, decoders and filters this FFmpeg build has."""

    def names(kind: str) -> set[str]:
        out = tools.run([tools.ffmpeg(), "-hide_banner", f"-{kind}"]).decode(errors="replace")
        return set(re.findall(r"^\s*[A-Z.]{2,}\s+(\S+)", out, re.M))

    enc, dec, filt = names("encoders"), names("decoders"), names("filters")
    wanted_enc = ["h264_nvenc", "hevc_nvenc", "av1_nvenc", "libx264", "libx265", "libsvtav1"]
    wanted_dec = ["h264", "hevc", "libdav1d", "h264_cuvid", "hevc_cuvid", "av1_cuvid"]
    return {
        "encoders": {n: n in enc for n in wanted_enc},
        "decoders": {n: n in dec for n in wanted_dec},
        "filters": {n: n in filt for n in ["libvmaf", "libvmaf_cuda"]},
    }
