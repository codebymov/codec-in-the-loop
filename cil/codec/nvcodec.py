"""Hardware encode and decode through NVIDIA's PyNvVideoCodec package.

Encode: NVENC with host input buffers (NV12 for 4:2:0, planar YUV444 for
4:4:4). Output is an elementary stream (Annex B for H.264/HEVC, OBU for AV1).

Decode: NVDEC through the package's demuxer and decoder. A decoded frame is
only valid until the next ``Decode`` call, so every consumer here copies or
converts it immediately.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from cil.codec.spec import CodecError, EncodeResult, EncodeSpec, Planes

BACKEND = "pynvvideocodec"
EXTENSION = {"h264": ".h264", "hevc": ".hevc", "av1": ".obu"}
_PRESET = {f"p{i}": f"P{i}" for i in range(1, 8)}
_TUNE = {
    "hq": "high_quality",
    "ll": "low_latency",
    "ull": "ultra_low_latency",
    "lossless": "lossless",
}
_INPUT_FORMAT = {"yuv420p": "NV12", "yuv444p": "YUV444"}


def _nvc():
    try:
        import PyNvVideoCodec as nvc
    except ImportError as exc:
        raise CodecError(f"PyNvVideoCodec is not installed: {exc}") from exc
    return nvc


def _msg(exc: Exception) -> str:
    return " ".join(str(exc).split())[:400]


def encoder_caps(codec: str, gpu_id: int = 0) -> dict[str, int]:
    return dict(_nvc().GetEncoderCaps(gpu_id, codec))


def _encoder_args(spec: EncodeSpec) -> tuple[str, dict]:
    if spec.chroma not in _INPUT_FORMAT:
        raise CodecError(f"{spec.chroma} input is not implemented for the NVENC path")
    if spec.preset not in _PRESET or spec.tune not in _TUNE:
        raise CodecError(f"unsupported preset/tune {spec.preset}/{spec.tune}")
    if spec.gop_type == "intra_only":
        gop, bf = 1, 0
    elif spec.gop_type == "ippp":
        gop, bf = spec.gop_length, 0
    elif spec.gop_type == "b_frames":
        gop, bf = spec.gop_length, spec.b_frames
    else:
        raise CodecError(f"unknown GOP type {spec.gop_type}")
    kwargs = {
        "codec": spec.codec,
        "preset": _PRESET[spec.preset],
        "tuning_info": _TUNE[spec.tune],
        "rc": spec.rate_control,
        "fps": round(spec.fps),
        "gop": gop,
        "idrperiod": gop,
        "bf": bf,
    }
    if spec.rate_control == "constqp":
        kwargs["constqp"] = spec.qp  # one value: the same QP for I, P and B frames
    else:
        kwargs["bitrate"] = spec.bitrate
    return _INPUT_FORMAT[spec.chroma], kwargs


def _input_frames(planes: Planes) -> Iterator[np.ndarray]:
    if planes.chroma == "yuv420p":
        uv = np.empty(planes.u.shape[:2] + (planes.u.shape[2] * 2,), np.uint8)
        uv[..., 0::2], uv[..., 1::2] = planes.u, planes.v
        for i in range(len(planes)):
            yield np.concatenate([planes.y[i], uv[i]])
    else:
        for i in range(len(planes)):
            yield np.concatenate([planes.y[i], planes.u[i], planes.v[i]])


def encode(spec: EncodeSpec, planes: Planes) -> EncodeResult:
    """Encode a clip. Raises CodecError when the encoder rejects the configuration."""
    nvc = _nvc()
    if planes.chroma != spec.chroma or planes.y.shape[1:] != (spec.height, spec.width):
        raise ValueError("planes do not match the encode spec")
    fmt, kwargs = _encoder_args(spec)
    frames = list(_input_frames(planes))  # input layout prepared outside the timed region
    try:
        enc = nvc.CreateEncoder(spec.width, spec.height, fmt, True, **kwargs)
        chunks, types, latencies = [], [], []
        t0 = time.perf_counter()
        for frame in frames:
            t = time.perf_counter()
            packets = enc.Encode(frame)
            latencies.append((time.perf_counter() - t) * 1e3)
            for p in packets:
                chunks.append(p["data"])
                types.append(int(p["picture_type"]))
        for p in enc.EndEncode():
            chunks.append(p["data"])
            types.append(int(p["picture_type"]))
        seconds = time.perf_counter() - t0
    except Exception as exc:
        raise CodecError(f"NVENC {spec.key}: {_msg(exc)}") from exc
    if len(types) != len(frames):
        raise CodecError(f"NVENC {spec.key}: {len(types)} packets for {len(frames)} frames")
    return EncodeResult(
        bitstream=b"".join(chunks),
        n_frames=len(frames),
        n_packets=len(types),
        picture_types=types,
        seconds=seconds,
        latencies_ms=latencies,
        backend=BACKEND,
        encoder=f"{spec.codec}_nvenc",
    )


def probe(spec: EncodeSpec) -> str | None:
    """None if NVENC accepts ``spec`` and produces the requested B-frames, else the reason."""
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (8, spec.height, spec.width, 3), dtype=np.uint8)
    try:
        result = encode(spec, Planes.from_rgb(rgb, spec.chroma))
    except CodecError as exc:
        return str(exc)
    if spec.gop_type == "b_frames" and 1 not in result.picture_types:
        return f"NVENC {spec.key}: B-frames requested but none were produced"
    return None


def frames_on_host(path: str | Path) -> Iterator[np.ndarray]:
    """Decode with NVDEC and yield each frame as a host array in its native layout."""
    nvc = _nvc()
    try:
        demuxer = nvc.CreateDemuxer(filename=str(path))
        decoder = nvc.CreateDecoder(gpuid=0, codec=demuxer.GetNvCodecId(), usedevicememory=False)
        for packet in demuxer:
            for frame in decoder.Decode(packet):
                yield np.from_dlpack(frame).copy()
    except Exception as exc:
        raise CodecError(f"NVDEC {Path(path).name}: {_msg(exc)}") from exc


def decode(path: str | Path, spec: EncodeSpec) -> Planes:
    """Decode a bitstream to planar YUV on the host."""
    h, w = spec.height, spec.width
    frames = list(frames_on_host(path))
    if not frames:
        raise CodecError(f"NVDEC {Path(path).name}: no frames decoded")
    a = np.stack(frames)
    if spec.chroma == "yuv420p":
        if a.shape[1:] != (h * 3 // 2, w):
            raise CodecError(f"NVDEC {Path(path).name}: unexpected frame layout {a.shape}")
        uv = a[:, h:].reshape(len(a), h // 2, w // 2, 2)
        return Planes(a[:, :h], uv[..., 0], uv[..., 1], "yuv420p")
    if spec.chroma == "yuv444p":
        if a.shape[1:] != (h * 3, w):
            raise CodecError(f"NVDEC {Path(path).name}: unexpected frame layout {a.shape}")
        return Planes(a[:, :h], a[:, h : 2 * h], a[:, 2 * h :], "yuv444p")
    raise CodecError(f"decode of {spec.chroma} is not implemented for the NVDEC path")
