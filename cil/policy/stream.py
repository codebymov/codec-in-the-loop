"""One video stream coded frame by frame: NVENC in, decoded RGB out, no delay.

A policy in a closed loop needs frame t back before it can act, so every frame
is encoded and decoded at once. The encoder options are those of
``cil.codec.ffmpeg.hardware_args``, so a stream uses the same NVENC settings as
E1 and R2; ``delay 0`` makes the encoder return each packet immediately.

The frame is embedded in a larger coded picture when the source is smaller
than NVENC accepts (160 px for H.264, 144 px for HEVC and AV1 on this GPU):

- ``pad``: the source sits top-left and its last row and column are repeated,
  as a codec pads to its block size; the decoded picture is cropped.
- ``upscale``: every source pixel becomes k x k pixels; the decoded picture is
  box-averaged back. With 4:2:0 this keeps one chroma sample per source pixel.

Colour conversion is ``cil.metrics.colour`` (BT.601 limited range), as
everywhere else in the benchmark. PyAV is imported lazily: it is only needed
where a stream is opened.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from cil.codec import ffmpeg as ff
from cil.codec.spec import CodecError, EncodeSpec
from cil.metrics import colour

DECODERS = ("nvdec", "software")
_SOFTWARE_DECODER = {"h264": "h264", "hevc": "hevc", "av1": "libdav1d"}
_HW_DECODER = {"h264": "h264", "hevc": "hevc", "av1": "av1"}  # native decoder + CUDA hwaccel


@dataclass(frozen=True)
class Embed:
    """How a source frame of ``source`` px is placed in the coded picture."""

    mode: str  # none | pad | upscale
    source: int
    coded: int

    @classmethod
    def make(cls, mode: str, source: int, value: int | None = None) -> Embed:
        if mode == "none":
            return cls("none", source, source)
        if mode == "pad":
            if value is None or value < source:
                raise ValueError("pad needs a coded size of at least the source size")
            return cls("pad", source, value)
        if mode == "upscale":
            if value is None or value < 1:
                raise ValueError("upscale needs an integer factor")
            return cls("upscale", source, source * value)
        raise ValueError(f"unknown embed mode {mode!r}")

    def forward(self, rgb: np.ndarray) -> np.ndarray:
        """[..., S, S, 3] -> [..., C, C, 3]."""
        if self.mode == "none":
            return rgb
        if self.mode == "pad":
            extra = self.coded - self.source
            width = [(0, 0)] * (rgb.ndim - 3) + [(0, extra), (0, extra), (0, 0)]
            return np.pad(rgb, width, mode="edge")
        k = self.coded // self.source
        return rgb.repeat(k, axis=-3).repeat(k, axis=-2)

    def inverse(self, rgb: np.ndarray) -> np.ndarray:
        """[..., C, C, 3] -> [..., S, S, 3]; exact inverse of ``forward`` on its output."""
        if self.mode == "none":
            return rgb
        if self.mode == "pad":
            return rgb[..., : self.source, : self.source, :]
        k = self.coded // self.source
        lead = rgb.shape[:-3]
        blocks = rgb.reshape(*lead, self.source, k, self.source, k, 3).astype(np.uint32)
        return ((blocks.sum(axis=(-4, -2)) + k * k // 2) // (k * k)).astype(np.uint8)


def resample(rgb: np.ndarray, size: int) -> np.ndarray:
    """Square [S, S, 3] uint8 -> [size, size, 3]: box filter down, bilinear up (PIL)."""
    from PIL import Image

    if rgb.shape[0] == size:
        return rgb
    method = Image.Resampling.BOX if size < rgb.shape[0] else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(rgb).resize((size, size), method))


def chroma_roundtrip(rgb: np.ndarray, chroma: str) -> np.ndarray:
    """RGB -> planar YUV -> RGB without a codec: the colour-conversion control."""
    return colour.planes_to_rgb(*colour.rgb_to_planes(rgb, chroma), chroma)


def _encoder_options(spec: EncodeSpec) -> tuple[str, dict[str, str]]:
    args = ff.hardware_args(spec)
    pairs = dict(zip(args[0::2], args[1::2], strict=True))
    encoder = pairs.pop("-c:v")
    options = {k.lstrip("-").removesuffix(":v"): v for k, v in pairs.items()}
    options["delay"] = "0"  # hand every packet back at once
    if spec.rate_control == "cbr":
        # Low-delay streaming: a buffer of one frame's worth of bits.
        options["bufsize"] = str(round(spec.bitrate / spec.fps))
    return encoder, options


class FrameStream:
    """Encode and decode one stream a frame at a time. Holds one NVENC session.

    With ``loss`` > 0 each P-frame packet is dropped with that probability
    (keyframes always arrive). A dropped packet is never decoded: the receiver
    shows its last picture again, and later P-frames decode against a missing
    reference, as the decoder conceals it. A packet the decoder rejects is
    treated the same way.
    """

    def __init__(
        self, spec: EncodeSpec, decoder: str = "nvdec", loss: float = 0.0, seed: int = 0
    ) -> None:
        import av

        if decoder not in DECODERS:
            raise ValueError(f"decoder must be one of {DECODERS}")
        if spec.chroma not in ("yuv420p", "yuv444p"):
            raise CodecError(f"{spec.chroma} is not implemented for frame streams")
        if spec.gop_type != "ippp":
            raise CodecError("a frame stream cannot wait for B-frames")
        self.spec = spec
        self.decoder = decoder
        self.n_frames = 0
        self.n_bytes = 0
        self.encode_s = 0.0
        self.decode_s = 0.0
        self.loss = loss
        self.n_lost = 0  # packets dropped on purpose
        self.n_errors = 0  # packets the decoder could not turn into a picture
        self._rng = np.random.default_rng(seed)
        self._last: np.ndarray | None = None
        encoder, options = _encoder_options(spec)
        try:
            enc = av.CodecContext.create(encoder, "w")
            enc.width, enc.height, enc.pix_fmt = spec.width, spec.height, spec.chroma
            enc.time_base = Fraction(1, round(spec.fps))
            enc.framerate = Fraction(round(spec.fps), 1)
            enc.options = options
            enc.open()
            if decoder == "nvdec":
                from av.codec.hwaccel import HWAccel

                hw = HWAccel(device_type="cuda", allow_software_fallback=False)
                dec = av.CodecContext.create(_HW_DECODER[spec.codec], "r", hwaccel=hw)
                # The AV1 hardware path cannot set itself up from the first packet alone.
                dec.width, dec.height, dec.pix_fmt = spec.width, spec.height, spec.chroma
            else:
                dec = av.CodecContext.create(_SOFTWARE_DECODER[spec.codec], "r")
            dec.thread_count = 1  # frame threads would add a frame of delay
            dec.open()
        except Exception as exc:
            raise CodecError(f"{encoder} {spec.key}: {' '.join(str(exc).split())[:300]}") from exc
        self._av, self._enc, self._dec = av, enc, dec

    def _frame(self, rgb: np.ndarray):
        y, u, v = colour.rgb_to_planes(rgb, self.spec.chroma)
        if self.spec.chroma == "yuv420p":
            h, w = y.shape
            stacked = np.concatenate([y, u.reshape(h // 4, w), v.reshape(h // 4, w)])
        else:
            stacked = np.stack([y, u, v])
        frame = self._av.VideoFrame.from_ndarray(stacked, format=self.spec.chroma)
        frame.pts = self.n_frames
        return frame

    def _rgb(self, frame) -> np.ndarray:
        h, w = self.spec.height, self.spec.width
        a = frame.to_ndarray()
        name = frame.format.name
        if name == "nv12":
            uv = a[h:].reshape(h // 2, w // 2, 2)
            y, u, v = a[:h], uv[..., 0], uv[..., 1]
        elif name == "yuv420p":
            y = a[:h]
            u = a[h : h + h // 4].reshape(h // 2, w // 2)
            v = a[h + h // 4 :].reshape(h // 2, w // 2)
        elif name == "yuv444p":
            y, u, v = a
        else:
            raise CodecError(f"{self.spec.key}: decoder returned {name}")
        if (
            name == "yuv444p"
            and self.spec.chroma != "yuv444p"
            or (name != "yuv444p" and self.spec.chroma != "yuv420p")
        ):
            raise CodecError(f"{self.spec.key}: decoder returned {name}")
        return colour.planes_to_rgb(y, u, v, self.spec.chroma)

    def push(self, rgb: np.ndarray) -> np.ndarray:
        """Code one RGB frame [H, W, 3] of the coded size; returns what the decoder shows."""
        if rgb.shape != (self.spec.height, self.spec.width, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"expected uint8 {self.spec.height}x{self.spec.width} RGB")
        frame = self._frame(rgb)
        t0 = time.perf_counter()
        try:
            packets = self._enc.encode(frame)
        except Exception as exc:
            raise CodecError(f"encode {self.spec.key}: {exc}") from exc
        t1 = time.perf_counter()
        if len(packets) != 1:
            raise CodecError(f"{self.spec.key}: {len(packets)} packets for one frame")
        packet = packets[0]
        self.encode_s += t1 - t0
        self.n_frames += 1
        self.n_bytes += packet.size
        if self.loss and not packet.is_keyframe and self._rng.random() < self.loss:
            self.n_lost += 1
            return self._held()
        try:
            frames = self._dec.decode(packet)
        except Exception as exc:
            if not self.loss:
                raise CodecError(f"decode {self.spec.key}: {exc}") from exc
            frames = []
        if len(frames) != 1:
            if not self.loss:
                raise CodecError(f"{self.spec.key}: decoder returned {len(frames)} frames for one")
            self.n_errors += 1
            self.decode_s += time.perf_counter() - t1
            return self._held()
        self._last = self._rgb(frames[0])
        self.decode_s += time.perf_counter() - t1
        return self._last

    def _held(self) -> np.ndarray:
        if self._last is None:
            raise CodecError(f"{self.spec.key}: no picture to hold before the first keyframe")
        return self._last

    def close(self) -> None:
        """Release the NVENC session (the GPU allows only a few at once)."""
        self._enc = self._dec = None
