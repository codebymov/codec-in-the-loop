"""Put a video codec between a batch of simulators and the policy.

``CodecVectorEnv`` wraps a Gymnasium vector environment. Every camera image an
environment returns is replaced by what the policy would see after NVENC and a
decoder: one stream per camera and environment, started with a keyframe at
``reset`` and continued frame by frame. Nothing else of the observation is
touched, and the simulator itself never sees a decoded frame.

An environment that has finished its episode is no longer coded: the caller
discards those steps, and they would add a scene cut to the bit count.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from cil.codec.spec import EncodeSpec
from cil.policy.stream import Embed, FrameStream, chroma_roundtrip, resample

KINDS = ("none", "chroma", "codec")


def condition_key(c: dict) -> str:
    """The name of a condition, as in the result CSVs and run directories."""
    suffix = f"_r{c['resize']}" if c.get("resize") else ""
    if c.get("keyframe_interval") and c["keyframe_interval"] != 100000:
        suffix += f"_g{c['keyframe_interval']}"
    if c.get("loss"):
        suffix += f"_loss{c['loss']:g}"
    if c.get("delay"):
        suffix += f"_d{c['delay']}"
    if c["kind"] == "none":
        return f"none{suffix}"
    if c["kind"] == "chroma":
        return f"chroma_{c['chroma']}{suffix}"
    embed = "" if c.get("embed", "none") == "none" else f"_{c['embed']}{c['embed_value']}"
    rate = f"cbr{c['kbps']:g}k" if c.get("rate_control") == "cbr" else f"qp{c['qp']}"
    return f"{c['codec']}_{rate}_{c['chroma']}{embed}{suffix}"


@dataclass(frozen=True)
class Condition:
    """What happens to a frame on its way to the policy."""

    kind: str  # none: untouched | chroma: YUV round trip only | codec: NVENC + decode
    codec: str | None = None
    qp: int | None = None
    chroma: str = "yuv420p"
    preset: str = "p4"
    tune: str = "hq"
    embed: str = "none"  # none | pad | upscale
    embed_value: int | None = None  # coded size for pad, factor for upscale
    decoder: str = "nvdec"
    fps: float = 10.0
    keyframe_interval: int = 100000  # longer than any episode: one keyframe per episode
    # Frames are box-filtered to ``resize`` px, go through the condition at that size,
    # and are scaled back (bilinear) to the size the policy expects: a smaller camera.
    resize: int | None = None
    rate_control: str = "constqp"  # constqp | cbr
    kbps: float | None = None  # target rate of one camera stream under cbr
    loss: float = 0.0  # probability that a P-frame packet is dropped
    delay: int = 0  # the policy sees the frame of ``delay`` steps ago (latency)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.kind == "codec" and self.codec is None:
            raise ValueError("a codec condition needs a codec")
        if self.kind == "codec" and (self.qp is None) == (self.rate_control == "constqp"):
            raise ValueError("a QP is needed with constqp and not allowed otherwise")
        if self.rate_control == "cbr" and not self.kbps:
            raise ValueError("cbr needs a target rate (kbps)")

    @property
    def key(self) -> str:
        return condition_key(asdict(self))

    def spec(self, coded: int) -> EncodeSpec:
        cbr = self.rate_control == "cbr"
        return EncodeSpec(
            codec=self.codec,
            width=coded,
            height=coded,
            fps=self.fps,
            bpp=self.kbps * 1000 / (self.fps * coded * coded) if cbr else None,
            preset=self.preset,
            tune=self.tune,
            rate_control=self.rate_control,
            qp=self.qp,
            gop_type="ippp",
            gop_length=self.keyframe_interval,
            chroma=self.chroma,
        )

    @classmethod
    def load(cls, path: str | Path) -> Condition:
        return cls(**json.loads(Path(path).read_text()))


@dataclass
class EpisodeStats:
    """One camera of one environment over one episode."""

    reset_index: int  # which reset of the vector environment (the batch)
    env_index: int
    camera: str
    seed: int | None
    source_px: int
    coded_px: int
    frames: int = 0
    bytes: int = 0
    squared_error: float = 0.0  # RGB, source against delivered frame, summed over samples
    encode_s: float = 0.0
    decode_s: float = 0.0
    task: str = ""  # "<group>_<task id>" as in LeRobot's eval_info.json
    lost: int = 0  # packets dropped on purpose
    errors: int = 0  # packets the decoder could not turn into a picture


@dataclass
class Recorder:
    """Collects the statistics of every stream and a few example frames."""

    condition: Condition
    out_dir: Path
    keep_frames_of: int = 2  # environments of the first batch whose frames are stored
    episodes: list[EpisodeStats] = field(default_factory=list)
    _frames: dict[str, list[np.ndarray]] = field(default_factory=dict)

    def keep(self, stats: EpisodeStats, source: np.ndarray, delivered: np.ndarray) -> None:
        first_task = stats.task == self.episodes[0].task
        if first_task and stats.reset_index == 0 and stats.env_index < self.keep_frames_of:
            tag = f"{stats.camera}_env{stats.env_index}"
            self._frames.setdefault(f"{tag}_source", []).append(source.copy())
            self._frames.setdefault(f"{tag}_delivered", []).append(delivered.copy())

    def write(self) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / "codec_stats.json"
        body = {
            "condition": asdict(self.condition),
            "key": self.condition.key,
            "episodes": [asdict(e) for e in self.episodes],
        }
        path.write_text(json.dumps(body) + "\n")
        if self._frames:
            np.savez_compressed(
                self.out_dir / "example_frames.npz",
                **{k: np.stack(v) for k, v in self._frames.items()},
            )
        return path


def _is_image_batch(value) -> bool:
    return (
        isinstance(value, np.ndarray)
        and value.dtype == np.uint8
        and value.ndim == 4
        and value.shape[-1] == 3
    )


def _cameras(observation: dict) -> dict[str, np.ndarray]:
    """Every uint8 [B, H, W, 3] entry, at the top level or one level down (``pixels``)."""
    found = {}
    for key, value in observation.items():
        if _is_image_batch(value):
            found[key] = value
        elif isinstance(value, dict):
            found.update({f"{key}/{k}": v for k, v in value.items() if _is_image_batch(v)})
    if not found:
        raise KeyError(f"no camera image among the observation keys {sorted(observation)}")
    return found


def _with_cameras(observation: dict, cameras: dict[str, np.ndarray]) -> dict:
    out = dict(observation)
    for name, batch in cameras.items():
        outer, _, inner = name.partition("/")
        if inner:
            out[outer] = {**out[outer], inner: batch}
        else:
            out[outer] = batch
    return out


class CodecVectorEnv:
    """Forwards everything to the wrapped vector environment except ``reset``, ``step``, ``close``.

    A plain proxy and not a ``gym.vector.VectorWrapper``: LeRobot's vector
    environments add methods of their own (``call``) that the wrapper base
    class does not forward.
    """

    _holder: CodecVectorEnv | None = None  # the wrapper whose streams hold the NVENC sessions

    def __init__(self, env, condition: Condition, recorder: Recorder, task: str = ""):
        self.env = env
        self.task = task
        self.condition = condition
        self.recorder = recorder
        self._resets = 0
        self._done = np.ones(self.num_envs, dtype=bool)
        self._streams: dict[tuple[str, int], FrameStream] = {}
        self._stats: dict[tuple[str, int], EpisodeStats] = {}
        self._embed: dict[str, Embed] = {}
        self._history: dict[tuple[str, int], list[np.ndarray]] = {}

    def __getattr__(self, name: str):
        return getattr(self.env, name)

    def _release(self) -> None:
        for stream in self._streams.values():
            stream.close()
        self._streams.clear()

    def _begin(self, cameras: dict[str, np.ndarray], seed) -> None:
        holder = CodecVectorEnv._holder
        if holder is not None and holder is not self:
            holder._release()  # the GPU allows only a few encoder sessions at once
        CodecVectorEnv._holder = self
        self._release()
        self._stats.clear()
        self._history.clear()
        seeds = list(seed) if isinstance(seed, (list, tuple, np.ndarray)) else None
        cond = self.condition
        for camera, batch in cameras.items():
            if batch.ndim != 4 or batch.shape[-1] != 3 or batch.dtype != np.uint8:
                raise ValueError(f"camera {camera!r}: not uint8 [B, H, W, 3] but {batch.shape}")
            if batch.shape[1] != batch.shape[2]:
                raise ValueError(f"camera {camera!r}: only square frames are implemented")
            source = batch.shape[1]
            mode = cond.embed if cond.kind == "codec" else "none"
            embed = Embed.make(mode, cond.resize or source, cond.embed_value)
            self._embed[camera] = embed
            for i in range(self.num_envs):
                stats = EpisodeStats(
                    reset_index=self._resets,
                    env_index=i,
                    camera=camera,
                    seed=None if seeds is None else int(seeds[i]),
                    source_px=source,
                    coded_px=embed.coded,
                    task=self.task,
                )
                self._stats[camera, i] = stats
                self.recorder.episodes.append(stats)
                if cond.kind == "codec":
                    self._streams[camera, i] = FrameStream(
                        cond.spec(embed.coded),
                        cond.decoder,
                        loss=cond.loss,
                        seed=(stats.seed or 0) * 1000 + i,  # the same losses in every run
                    )
        self._resets += 1
        self._done[:] = False

    def _code(self, observation: dict, active: np.ndarray) -> dict:
        cond = self.condition
        cameras = _cameras(observation)
        out = {}
        for camera, batch in cameras.items():
            delivered = batch.copy()
            embed = self._embed[camera]
            for i in np.flatnonzero(active):
                stats = self._stats[camera, i]
                source = batch[i]
                frame = resample(source, cond.resize) if cond.resize else source
                if cond.kind == "codec":
                    stream = self._streams[camera, i]
                    frame = embed.inverse(stream.push(embed.forward(frame)))
                    stats.bytes = stream.n_bytes
                    stats.encode_s, stats.decode_s = stream.encode_s, stream.decode_s
                    stats.lost, stats.errors = stream.n_lost, stream.n_errors
                elif cond.kind == "chroma":
                    frame = chroma_roundtrip(frame, cond.chroma)
                delivered[i] = resample(frame, source.shape[0]) if cond.resize else frame
                stats.frames += 1
                diff = source.astype(np.int32) - delivered[i]
                stats.squared_error += float((diff * diff).sum())
                self.recorder.keep(stats, source, delivered[i])
                if cond.delay:  # the error and examples above are of the coded frame
                    seen = self._history.setdefault((camera, i), [])
                    seen.append(delivered[i].copy())
                    del seen[: -cond.delay - 1]
                    delivered[i] = seen[0]
            out[camera] = delivered
        return _with_cameras(observation, out)

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        self._begin(_cameras(observation), seed)
        return self._code(observation, ~self._done), info

    def step(self, actions):
        observation, reward, terminated, truncated, info = self.env.step(actions)
        # The frame returned with the end of an episode is never acted on.
        self._done |= np.asarray(terminated) | np.asarray(truncated)
        return self._code(observation, ~self._done), reward, terminated, truncated, info

    def close(self, **kwargs):
        self._release()
        return self.env.close(**kwargs)
