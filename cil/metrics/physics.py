"""Training-free physics estimator (configs/experiments/e2_rate_physics.yaml).

Steps, all deterministic:

1. classify each RGB pixel to the nearest palette colour and from there to a
   class (background, neutral, target, goal, hazard, decoration);
2. connected components per role class;
3. centroid and area per component;
4. Hungarian assignment of components to simulator entities on centroid
   distance, per role.

Every existing entity takes part in the assignment, but only entities that lie
entirely inside the frame are scored: the centroid of a partly visible shape
(a floor, a wall) is not its simulator position, whatever the codec does.

Velocity is a central difference of the estimated positions. Contact is the
first frame of an episode in which the target and goal masks are adjacent.

Coordinates are image pixels: x to the right, y down, pixel centres at
integers. Ground-truth positions are passed in already projected to pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

BACKGROUND, NEUTRAL, TARGET, GOAL, HAZARD, DECORATION = range(6)
CLASS_NAMES = ["background", "neutral", "target", "goal", "hazard", "decoration"]
ROLE_CLASSES = (TARGET, GOAL, HAZARD)  # entities that are tracked
ENTITY_CLASSES = (NEUTRAL, TARGET, GOAL, HAZARD)  # pixels counted in colour_class_error

# Kinetix shape role id -> class. In Kinetix the green shape must touch the
# blue one and avoid the red ones.
KINETIX_ROLE_TO_CLASS = {0: NEUTRAL, 1: TARGET, 2: GOAL, 3: HAZARD}

_STRUCT8 = np.ones((3, 3), bool)


@dataclass(frozen=True)
class Palette:
    """Palette colours [K, 3] and the class of each."""

    colours: np.ndarray
    classes: np.ndarray

    def lut(self) -> np.ndarray:
        """Exact nearest-colour table over all 2^24 RGB values -> class (uint8).

        Ties go to the first palette entry.
        """
        cols = self.colours.astype(np.int32)
        axis = np.arange(256, dtype=np.int32)
        gb = (axis[:, None, None] - cols[None, None, :, 1]) ** 2 + (
            axis[None, :, None] - cols[None, None, :, 2]
        ) ** 2  # [G, B, K]
        out = np.empty((256, 256, 256), np.uint8)
        for r in range(256):
            d = gb + (r - cols[:, 0]) ** 2
            out[r] = self.classes[np.argmin(d, axis=-1)]
        return out.reshape(-1)


def classify(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """uint8 RGB [..., H, W, 3] -> class map [..., H, W] using a table from Palette.lut()."""
    idx = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    return lut[idx]


def components(labels: np.ndarray, cls: int) -> tuple[np.ndarray, np.ndarray]:
    """Centroids [M, 2] as (x, y) and areas [M] of the 8-connected components of one class."""
    mask = labels == cls
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return np.zeros((0, 2)), np.zeros(0, np.int64)
    cols = np.flatnonzero(mask.any(axis=0))
    r0, c0 = rows[0], cols[0]
    # Label only the bounding box of the class: the masks are small on most frames.
    comp, n = ndimage.label(mask[r0 : rows[-1] + 1, c0 : cols[-1] + 1], structure=_STRUCT8)
    flat = comp.ravel()
    areas = np.bincount(flat, minlength=n + 1)[1:].astype(np.int64)
    rr, cc = np.divmod(np.arange(flat.size), comp.shape[1])
    cy = np.bincount(flat, weights=rr, minlength=n + 1)[1:] / areas + r0
    cx = np.bincount(flat, weights=cc, minlength=n + 1)[1:] / areas + c0
    return np.stack([cx, cy], axis=1), areas


def match_frame(
    labels: np.ndarray, gt_pos: np.ndarray, gt_class: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Estimated position [N, 2] of every entity in one frame; NaN where unmatched.

    Only entities with ``valid`` set and a class in ROLE_CLASSES are matched.
    """
    est = np.full(gt_pos.shape, np.nan)
    for cls in ROLE_CLASSES:
        ent = np.flatnonzero(valid & (gt_class == cls))
        if ent.size == 0:
            continue
        cent, _ = components(labels, cls)
        if cent.shape[0] == 0:
            continue
        cost = np.linalg.norm(gt_pos[ent][:, None, :] - cent[None, :, :], axis=-1)
        rows, cols = linear_sum_assignment(cost)
        est[ent[rows]] = cent[cols]
    return est


def masks_adjacent(labels: np.ndarray, gap_px: int = 1) -> bool:
    """True if a target pixel lies within ``gap_px`` (Chebyshev) of a goal pixel."""
    target = labels == TARGET
    if not target.any():
        return False
    goal = labels == GOAL
    if not goal.any():
        return False
    return bool((ndimage.binary_dilation(target, _STRUCT8, iterations=gap_px) & goal).any())


@dataclass
class GroundTruth:
    """Per-frame simulator state for one clip, projected to image pixels."""

    pos: np.ndarray  # [T, N, 2] (x, y) in pixels
    vel: np.ndarray  # [T, N, 2] pixels per frame
    cls: np.ndarray  # [N] class of each entity
    valid: np.ndarray  # [T, N] entity exists in this frame (takes part in matching)
    scored: np.ndarray  # [T, N] entity is entirely inside the frame (counts in the metrics)
    episode: np.ndarray  # [T] episode index within the clip
    contact: np.ndarray  # [T] simulator reports target-goal contact in this frame


@dataclass
class Estimate:
    pos: np.ndarray  # [T, N, 2], NaN where missed
    adjacent: np.ndarray  # [T] target and goal masks adjacent


def estimate_clip(labels: np.ndarray, gt: GroundTruth, gap_px: int = 1) -> Estimate:
    """Run the estimator over class maps [T, H, W]."""
    t = labels.shape[0]
    pos = np.stack([match_frame(labels[i], gt.pos[i], gt.cls, gt.valid[i]) for i in range(t)])
    adjacent = np.array([masks_adjacent(labels[i], gap_px) for i in range(t)])
    return Estimate(pos=pos, adjacent=adjacent)


def central_difference(pos: np.ndarray, episode: np.ndarray) -> np.ndarray:
    """Velocity [T, N, 2] in pixels per frame; NaN at episode boundaries and next to misses."""
    vel = np.full(pos.shape, np.nan)
    same = (episode[2:] == episode[:-2]) & (episode[2:] == episode[1:-1])
    v = (pos[2:] - pos[:-2]) / 2.0
    v[~same] = np.nan
    vel[1:-1] = v
    return vel


def _first_per_episode(flag: np.ndarray, episode: np.ndarray) -> dict[int, int | None]:
    out: dict[int, int | None] = {}
    for ep in np.unique(episode):
        idx = np.flatnonzero((episode == ep) & flag)
        start = int(np.flatnonzero(episode == ep)[0])
        out[int(ep)] = int(idx[0]) - start if idx.size else None
    return out


def clip_metrics(
    est: Estimate, gt: GroundTruth, labels: np.ndarray, ref_labels: np.ndarray, width: int
) -> dict[str, float]:
    """Metrics for one clip. Undefined quantities are NaN, never zero."""
    tracked = gt.valid & gt.scored & np.isin(gt.cls, ROLE_CLASSES)[None, :]
    matched = tracked & np.isfinite(est.pos[..., 0])
    n_tracked = int(tracked.sum())

    dist = np.linalg.norm(est.pos - gt.pos, axis=-1)
    pos_err = float(dist[matched].mean()) if matched.any() else float("nan")

    vel = central_difference(est.pos, gt.episode)
    vel_ok = tracked & np.isfinite(vel[..., 0])
    vdist = np.linalg.norm(vel - gt.vel, axis=-1)
    vel_err = float(vdist[vel_ok].mean()) if vel_ok.any() else float("nan")

    # Contact timing, per episode in which the simulator reports a contact.
    gt_first = _first_per_episode(gt.contact, gt.episode)
    est_first = _first_per_episode(est.adjacent, gt.episode)
    errors, missed, with_contact, false_alarm, without_contact = [], 0, 0, 0, 0
    for ep, g in gt_first.items():
        e = est_first[ep]
        if g is None:
            without_contact += 1
            false_alarm += e is not None
        else:
            with_contact += 1
            if e is None:
                missed += 1
            else:
                errors.append(abs(e - g))

    entity_px = np.isin(ref_labels, ENTITY_CLASSES)
    n_entity_px = int(entity_px.sum())
    wrong = int((labels[entity_px] != ref_labels[entity_px]).sum())

    nan = float("nan")
    return {
        "position_error_px": pos_err,
        "position_error_rel": pos_err / width,
        "velocity_error_rel": vel_err / width,
        "contact_timing_error_frames": float(np.mean(errors)) if errors else nan,
        "contact_miss_rate": missed / with_contact if with_contact else nan,
        "contact_false_rate": false_alarm / without_contact if without_contact else nan,
        "colour_class_error": wrong / n_entity_px if n_entity_px else nan,
        "entity_miss_rate": 1 - matched.sum() / n_tracked if n_tracked else nan,
        "n_entity_frames": n_tracked,
        "n_contact_episodes": with_contact,
    }
