"""Roll out Kinetix levels and export lossless RGB frames with ground truth.

Uses only the public ``kinetix-env`` package and its public checkpoints.

Timing: every hand-designed level has ``dt = 1/60 s`` and ``frame_skip = 2``,
and one frame is exported per environment step, so the clip frame rate is
``1 / (dt * frame_skip) = 30`` frames per second. `clip_fps` computes this from
the level's own parameters.

Episodes: the environment is stepped without Kinetix's auto-reset so that the
terminal state (for example the frame in which the green shape touches the blue
one) is rendered. The following frame is the level's initial state again, with
``reset`` set and ``episode`` incremented.

Rendering: Kinetix's renderer with a 1024 px screen at 204 px per world unit
and its own ``downscale`` of 4, 2 or 1, giving 256, 512 and 1024 px frames with
identical framing (5.02 world units; stock Kinetix shows 5.00).
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCREEN_PX = 1024
PIXELS_PER_UNIT = 204
DOWNSCALE = {256: 4, 512: 2, 1024: 1}
# Kinetix draws outlines 0, 1 and 2 px thick at downscale 4, 2 and 1.
EDGE_PX = {256: 0, 512: 1, 1024: 2}
RENDER_CHUNK = 32


def clip_fps(env_params, static_env_params) -> float:
    return 1.0 / (float(env_params.dt) * int(static_env_params.frame_skip))


def clip_seed(level: str, policy: str, rollout: int) -> int:
    """Deterministic 31-bit seed for one clip."""
    return zlib.crc32(f"{level}|{policy}|{rollout}".encode()) & 0x7FFFFFFF


def clip_id(level: str, policy: str, rollout: int) -> str:
    return f"{level.replace('/', '__')}__{policy}__r{rollout}"


def world_to_pixel(pos_world: np.ndarray, resolution: int) -> np.ndarray:
    """World (x, y) -> image (x, y) in pixels, y down, for the exported orientation."""
    ppud = PIXELS_PER_UNIT // DOWNSCALE[resolution]
    out = np.empty_like(pos_world, dtype=np.float64)
    out[..., 0] = pos_world[..., 0] * ppud
    out[..., 1] = (resolution - 1) - pos_world[..., 1] * ppud
    return out


def world_velocity_to_pixel(vel_world: np.ndarray, resolution: int, fps: float) -> np.ndarray:
    """World velocity (units/s) -> image velocity in pixels per frame, y down."""
    ppud = PIXELS_PER_UNIT // DOWNSCALE[resolution]
    out = vel_world.astype(np.float64) * ppud / fps
    out[..., 1] *= -1
    return out


@dataclass
class Clip:
    meta: dict
    truth: dict[str, np.ndarray]
    frames: dict[int, np.ndarray]  # resolution -> uint8 [T, H, W, 3]


class Roller:
    """Rollout and render functions for one level.

    Compiled functions take the level as an argument and are shared between
    levels with equal parameters (see `get_roller`).
    """

    def __init__(self, level: str, checkpoint_dir: str | Path | None = None):
        _jax_env()
        import jax
        from kinetix.environment import ActionType, ObservationType, make_kinetix_env
        from kinetix.render import make_render_pixels
        from kinetix.util import load_from_json_file

        self._jax = jax
        self.level_name = level
        self.level, self.static_env_params, self.env_params = load_from_json_file(f"{level}.json")
        self.fps = clip_fps(self.env_params, self.static_env_params)
        self.env = make_kinetix_env(
            action_type=ActionType.MULTI_DISCRETE,
            observation_type=ObservationType.SYMBOLIC_ENTITY,
            reset_fn=None,
            env_params=self.env_params,
            static_env_params=self.static_env_params,
            auto_reset=False,
        )
        self._renderers = {}
        for res, down in DOWNSCALE.items():
            fn = make_render_pixels(
                self.env_params.replace(pixels_per_unit=PIXELS_PER_UNIT),
                self.static_env_params.replace(screen_dim=(SCREEN_PX, SCREEN_PX), downscale=down),
            )
            self._renderers[res] = jax.jit(jax.vmap(fn))
        self._teacher = None
        self.checkpoint = None
        if checkpoint_dir is not None:
            self._load_teacher(Path(checkpoint_dir))
        self._rollouts = {}

    def _load_teacher(self, checkpoint_dir: Path) -> None:
        from flax.serialization import to_state_dict
        from kinetix.environment import ActionType, ObservationType
        from kinetix.models import make_network_from_config
        from kinetix.util import load_pretrained_checkpoint

        params, pretrained = load_pretrained_checkpoint(str(checkpoint_dir))
        if pretrained["env"] != {
            "observation_type": "symbolic_entity",
            "action_type": "multi_discrete",
        }:
            raise ValueError(f"unsupported checkpoint interface: {pretrained['env']}")
        config = dict(pretrained["model"])
        # Defaults of Kinetix's configs/model/model-transformer.yaml that the
        # checkpoint config does not repeat.
        config.setdefault("joint_thruster_block_num_layers", 2)
        config.setdefault("joint_thruster_block_hidden_dim_multiplication", 4)
        config.setdefault("dropout_prob", 0.0)
        config["action_type"] = ActionType.MULTI_DISCRETE
        config["observation_type"] = ObservationType.SYMBOLIC_ENTITY
        config["static_env_params"] = to_state_dict(self.static_env_params)
        network = make_network_from_config(self.env, self.env_params, config, network_kws={})
        self._teacher = (network, params)
        self.checkpoint = {"dir": checkpoint_dir.name, "name": pretrained["name"]}

    def _build_rollout(self, policy: str, n_frames: int):
        jax = self._jax
        import jax.numpy as jnp

        env, env_params = self.env, self.env_params

        if policy == "random":

            def act(rng, obs):
                return env.action_space(env_params).sample(rng)
        elif policy == "teacher":
            if self._teacher is None:
                raise ValueError("teacher policy needs a checkpoint directory")
            from kinetix.models.actor_critic import GeneralActorCriticRNN

            network, params = self._teacher
            hstate = GeneralActorCriticRNN.initialize_carry(1)

            def act(rng, obs):
                x = (jax.tree.map(lambda a: a[None, None], obs), jnp.zeros((1, 1), dtype=bool))
                _, pi, _ = network.apply(params, hstate, x)
                return pi.sample(seed=rng)[0, 0]
        else:
            raise ValueError(f"unknown policy {policy!r}")

        def step(carry, _, level):
            state, obs, rng, pending_reset, episode = carry
            rng, rng_act, rng_step = jax.random.split(rng, 3)
            action = act(rng_act, obs)
            obs_s, state_s, reward, done, info = env.step(rng_step, state, action, env_params)
            obs_r, state_r = env.reset(rng_step, env_params, level)

            def pick(a, b):
                return jax.tree.map(lambda x, y: jax.lax.select(pending_reset, x, y), a, b)

            state_n, obs_n = pick(state_r, state_s), pick(obs_r, obs_s)
            zero = jnp.zeros((), bool)
            out = {
                "state": state_n,
                "reset": pending_reset,
                "terminal": jnp.where(pending_reset, zero, done),
                "contact": jnp.where(pending_reset, zero, info["GoalR"]),
                "reward": jnp.where(pending_reset, 0.0, reward),
                "action": action,
                "episode": episode + pending_reset,
            }
            carry = (state_n, obs_n, rng, out["terminal"], out["episode"])
            return carry, out

        def rollout(rng, level):
            rng, rng_reset = jax.random.split(rng)
            obs, state = env.reset(rng_reset, env_params, level)
            init = (state, obs, rng, jnp.zeros((), bool), jnp.zeros((), jnp.int32))
            _, outs = jax.lax.scan(lambda c, x: step(c, x, level), init, None, length=n_frames - 1)
            first = jax.tree.map(lambda x: x[None], state)
            outs["state"] = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), first, outs["state"])
            return outs

        return jax.jit(rollout)

    def roll(
        self,
        policy: str,
        rollout: int,
        n_frames: int,
        resolutions: tuple[int, ...] = (256, 512, 1024),
    ) -> Clip:
        jax = self._jax
        key = (policy, n_frames)
        if key not in self._rollouts:
            self._rollouts[key] = self._build_rollout(policy, n_frames)
        seed = clip_seed(self.level_name, policy, rollout)
        outs = self._rollouts[key](jax.random.PRNGKey(seed), self.level)
        states = outs["state"]

        def pad0(x, fill=0):  # per-step outputs have no entry for frame 0
            x = np.asarray(x)
            return np.concatenate([np.full((1,) + x.shape[1:], fill, x.dtype), x])

        def both(field):  # polygons first, then circles
            return np.concatenate(
                [
                    np.asarray(getattr(states.polygon, field)),
                    np.asarray(getattr(states.circle, field)),
                ],
                axis=1,
            )

        n_poly = self.static_env_params.num_polygons
        n_circ = self.static_env_params.num_circles
        truth = {
            "position": both("position").astype(np.float32),  # [T, N, 2] world units
            "velocity": both("velocity").astype(np.float32),  # [T, N, 2] world units / s
            "rotation": both("rotation").astype(np.float32),
            "angular_velocity": both("angular_velocity").astype(np.float32),
            "active": both("active").astype(bool),
            "fixed": both("inverse_mass") == 0,
            "role": np.concatenate(
                [np.asarray(states.polygon_shape_roles), np.asarray(states.circle_shape_roles)],
                axis=1,
            ).astype(np.int8),
            "radius": np.asarray(states.circle.radius).astype(np.float32),  # [T, n_circ]
            "vertices": np.asarray(states.polygon.vertices).astype(np.float32),
            "n_vertices": np.asarray(states.polygon.n_vertices).astype(np.int8),
            "is_circle": np.arange(n_poly + n_circ) >= n_poly,
            "episode": pad0(outs["episode"]),
            "reset": pad0(outs["reset"]),
            "terminal": pad0(outs["terminal"]),
            "contact": pad0(outs["contact"]),  # simulator reports green-blue contact
            "reward": pad0(outs["reward"]),
            "action": pad0(outs["action"]),  # action that led to this frame
        }

        frames = {}
        for res in resolutions:
            chunks = []
            for start in range(0, n_frames, RENDER_CHUNK):
                part = jax.tree.map(lambda x, s=start: x[s : s + RENDER_CHUNK], states)
                px = np.asarray(self._renderers[res](part))
                # Kinetix images are [x, y] with y up; uint8 by truncation as in its examples.
                chunks.append(px.astype(np.uint8).transpose(0, 2, 1, 3)[:, ::-1])
            frames[res] = np.ascontiguousarray(np.concatenate(chunks))

        meta = {
            "clip_id": clip_id(self.level_name, policy, rollout),
            "level": self.level_name,
            "policy": policy,
            "rollout": rollout,
            "seed": seed,
            "n_frames": n_frames,
            "fps": self.fps,
            "dt": float(self.env_params.dt),
            "frame_skip": int(self.static_env_params.frame_skip),
            "pixels_per_unit": PIXELS_PER_UNIT,
            "screen_px": SCREEN_PX,
            "checkpoint": self.checkpoint if policy == "teacher" else None,
            "n_episodes": int(truth["episode"].max()) + 1,
            "n_goal_contacts": int(truth["contact"].sum()),
        }
        return Clip(meta=meta, truth=truth, frames=frames)


_ROLLERS: dict = {}


def _jax_env() -> None:
    """Call before the first JAX import: stop JAX reserving most of the GPU up front."""
    import os

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def get_roller(level: str, checkpoint_dir: str | Path | None = None) -> Roller:
    """A Roller for ``level`` that reuses compiled functions of same-sized levels."""
    _jax_env()
    from kinetix.util import load_from_json_file

    state, static_env_params, env_params = load_from_json_file(f"{level}.json")
    key = (static_env_params, env_params, str(checkpoint_dir))
    if key not in _ROLLERS:
        _ROLLERS[key] = Roller(level, checkpoint_dir)
    roller = _ROLLERS[key]
    roller.level_name, roller.level = level, state
    return roller


def save_clip(clip: Clip, root: str | Path) -> Path:
    """Write one clip: meta.json, truth.npz and frames_<res>.npz (lossless, deflate)."""
    out = Path(root) / clip.meta["clip_id"]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "truth.npz", **clip.truth)
    sizes = {}
    for res, frames in clip.frames.items():
        path = out / f"frames_{res}.npz"
        np.savez_compressed(path, frames=frames)
        sizes[str(res)] = {
            "bytes": path.stat().st_size,
            "raw_bytes": int(frames.nbytes),
            "crc32": zlib.crc32(frames.tobytes()),
        }
    (out / "meta.json").write_text(json.dumps({**clip.meta, "frames": sizes}, indent=2) + "\n")
    return out


def roll_and_save(
    roller: Roller,
    policy: str,
    rollout: int,
    n_frames: int,
    resolutions: tuple[int, ...],
    root: str | Path,
) -> dict:
    """Roll one clip, write it, and return its metadata (as stored in meta.json)."""
    return load_meta(save_clip(roller.roll(policy, rollout, n_frames, resolutions), root))


def load_frames(clip_dir: str | Path, resolution: int) -> np.ndarray:
    return np.load(Path(clip_dir) / f"frames_{resolution}.npz")["frames"]


def load_truth(clip_dir: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(clip_dir) / "truth.npz") as z:
        return {k: z[k] for k in z.files}


def load_meta(clip_dir: str | Path) -> dict:
    return json.loads((Path(clip_dir) / "meta.json").read_text())
