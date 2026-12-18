"""A coding loop that stays on the GPU: the R1 counterpart of cil.policy.stream.FrameStream.

FrameStream converts colour with NumPy on the CPU and passes host frames to NVENC
and from NVDEC through PyAV. GpuFrameStream does the same steps on the GPU:

    RGB (device) -> rgb_to_nv12 kernel -> NVENC (device input, PyNvVideoCodec)
    -> one packet -> NVDEC (PyNvVideoCodec) -> nv12_to_rgb_bilinear kernel -> RGB (device)

The colour kernels are bit-exact with cil.metrics.colour, so the only difference
from FrameStream is the encoder front end (PyNvVideoCodec instead of FFmpeg, same
preset, tuning, QP and GOP). ``push`` takes a CuPy array and returns one, or takes
a NumPy array and returns one (uploading and downloading around the loop).

Zero delay, as a closed loop needs: PyNvVideoCodec's encoder keeps a few frames in
flight, so each frame is followed by EndEncode, which hands its packet back at once;
the decoder is told each packet is a whole picture (CUVID_PKT_ENDOFPICTURE), so it
returns the frame without waiting for the next one.
"""

from __future__ import annotations

import time

import numpy as np

from cil import cuda_kernels
from cil.codec import nvcodec
from cil.codec.spec import CodecError, EncodeSpec

_CUVID_PKT_ENDOFPICTURE = 0x08
_CODEC = {"h264": "H264", "hevc": "HEVC", "av1": "AV1"}


class _Planes:
    """NV12 in device memory, in the form PyNvVideoCodec's encoder takes."""

    def __init__(self, nv12, height: int, width: int) -> None:
        self._planes = [nv12[:height].reshape(height, width, 1),
                        nv12[height:].reshape(height // 2, width // 2, 2)]

    def cuda(self):
        return self._planes


class GpuFrameStream:
    def __init__(self, spec: EncodeSpec) -> None:
        import cupy as cp
        import PyNvVideoCodec as nvc

        if spec.chroma != "yuv420p" or spec.gop_type != "ippp":
            raise CodecError("the GPU stream implements 4:2:0 IPPP only")
        self.spec = spec
        self.n_frames = self.n_bytes = 0
        self.encode_s = self.decode_s = 0.0
        h, w = spec.height, spec.width
        fmt, kwargs = nvcodec._encoder_args(spec)
        try:
            self._enc = nvc.CreateEncoder(w, h, fmt, False, **kwargs)
            self._dec = nvc.CreateDecoder(
                gpuid=0, codec=getattr(nvc.cudaVideoCodec, _CODEC[spec.codec]),
                usedevicememory=True, outputColorType=nvc.OutputColorType.NATIVE,
                latency=nvc.DisplayDecodeLatencyType.LOW)
        except Exception as exc:
            raise CodecError(f"GPU stream {spec.key}: {nvcodec._msg(exc)}") from exc
        self._nvc, self._cp = nvc, cp
        self._nv12 = cp.empty((h * 3 // 2, w), cp.uint8)
        self._frame = _Planes(self._nv12, h, w)
        self._rgb = cp.empty((h, w, 3), cp.uint8)

    def push(self, rgb):
        """Code one RGB frame [H, W, 3] uint8; returns what the decoder shows, on the
        same side (host or device) as the input."""
        cp = self._cp
        on_host = isinstance(rgb, np.ndarray)
        if rgb.shape != (self.spec.height, self.spec.width, 3):
            raise ValueError(f"expected {self.spec.height}x{self.spec.width} RGB")
        src = cp.asarray(rgb) if on_host else rgb
        t0 = time.perf_counter()
        cuda_kernels.rgb_to_nv12(src, out=self._nv12)
        # NVENC reads the input on its own stream: without this it can encode a
        # half-written frame (R1 found this as run-to-run differences in the bitstream)
        cp.cuda.get_current_stream().synchronize()
        try:
            packets = self._enc.Encode(self._frame) + self._enc.EndEncode()
        except Exception as exc:
            raise CodecError(f"encode {self.spec.key}: {nvcodec._msg(exc)}") from exc
        t1 = time.perf_counter()
        if len(packets) != 1:
            raise CodecError(f"{self.spec.key}: {len(packets)} packets for one frame")
        data = np.frombuffer(packets[0]["data"], np.uint8)
        packet = self._nvc.PacketData()
        packet.bsl_data, packet.bsl = data.ctypes.data, data.size
        packet.decode_flag = _CUVID_PKT_ENDOFPICTURE
        frames = self._dec.Decode(packet)
        if len(frames) != 1:
            raise CodecError(f"{self.spec.key}: decoder returned {len(frames)} frames for one")
        cuda_kernels.nv12_to_rgb_bilinear(cp.from_dlpack(frames[0]), out=self._rgb)
        out = self._rgb.get() if on_host else self._rgb.copy()
        if not on_host:
            cp.cuda.get_current_stream().synchronize()
        self.encode_s += t1 - t0
        self.decode_s += time.perf_counter() - t1
        self.n_frames += 1
        self.n_bytes += data.size
        return out

    def close(self) -> None:
        self._enc = self._dec = None
