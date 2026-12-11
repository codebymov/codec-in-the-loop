"""What to encode, independent of the backend that does it."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from cil import config


@dataclass(frozen=True)
class EncodeSpec:
    codec: str  # h264 | hevc | av1
    width: int
    height: int
    fps: float
    bpp: float | None  # target rate; None when the rate is set by a constant QP
    preset: str = "p4"
    tune: str = "hq"
    rate_control: str = "vbr"
    gop_type: str = "ippp"  # intra_only | ippp | b_frames
    gop_length: int = 60
    b_frames: int = 0
    chroma: str = "yuv420p"
    qp: int | None = None  # constant QP for I, P and B frames (rate_control "constqp")

    def __post_init__(self) -> None:
        if (self.rate_control == "constqp") != (self.qp is not None):
            raise ValueError("qp is required with constqp and not allowed otherwise")
        if self.qp is None and self.bpp is None:
            raise ValueError("a target bpp is required unless the rate control is constqp")

    @property
    def bitrate(self) -> int:
        if self.bpp is None:
            raise CodecError(f"{self.key}: no target bitrate under constant QP")
        return config.bitrate(self.bpp, self.width, self.height, self.fps)

    @property
    def key(self) -> str:
        gop = {
            "ippp": f"ippp{self.gop_length}",
            "intra_only": "intra",
            "b_frames": f"b{self.b_frames}g{self.gop_length}",
        }[self.gop_type]
        rate = f"qp{self.qp}" if self.qp is not None else f"bpp{self.bpp:g}"
        return (
            f"{self.codec}_{self.preset}_{self.tune}_{self.rate_control}_{rate}_"
            f"{gop}_{self.chroma}_{self.width}"
        )

    def as_row(self) -> dict:
        return asdict(self)

    @classmethod
    def from_cell(cls, cell: dict, fps: float, rate_control: str = "vbr") -> EncodeSpec:
        """Build from a grid cell: codec, preset, tune, bpp or qp, gop, chroma, resolution."""
        gop = cell["gop"]
        return cls(
            codec=cell["codec"],
            width=cell["resolution"],
            height=cell["resolution"],
            fps=fps,
            bpp=cell.get("bpp"),
            qp=cell.get("qp"),
            preset=cell.get("preset", "p4"),
            tune=cell.get("tune", "hq"),
            rate_control=cell.get("rate_control", rate_control),
            gop_type=gop["type"],
            gop_length=gop.get("length", 1),
            b_frames=gop.get("b", 0),
            chroma=cell.get("chroma", "yuv420p"),
        )


@dataclass
class EncodeResult:
    bitstream: bytes
    n_frames: int
    n_packets: int
    picture_types: list[int]
    seconds: float  # wall time for the whole clip, input conversion excluded
    latencies_ms: list[float]  # per submitted frame: time spent in the encode call
    backend: str
    encoder: str

    def actual_bpp(self, spec: EncodeSpec) -> float:
        return len(self.bitstream) * 8 / (self.n_frames * spec.width * spec.height)


@dataclass
class Planes:
    """Planar YUV for a clip: y [T, H, W], u and v [T, h, w]."""

    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    chroma: str

    @classmethod
    def from_rgb(cls, rgb: np.ndarray, chroma: str) -> Planes:
        from cil.metrics import accel

        return cls(*accel.rgb_to_planes(rgb, chroma), chroma)

    def to_rgb(self, mode: str = "bilinear") -> np.ndarray:
        from cil.metrics import accel

        return accel.planes_to_rgb(self.y, self.u, self.v, self.chroma, mode)

    def __len__(self) -> int:
        return self.y.shape[0]


class CodecError(RuntimeError):
    """Encode or decode failed, or is unsupported; the message says why."""
