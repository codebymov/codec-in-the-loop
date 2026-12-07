"""Project simulator ground truth to image space for the physics estimator."""

from __future__ import annotations

import numpy as np

from cil.metrics import physics as ph
from cil.sim import rollout as ro


def fully_visible(truth: dict[str, np.ndarray], resolution: int) -> np.ndarray:
    """[T, N]: the entity's bounding circle lies inside the rendered view."""
    n_poly = truth["vertices"].shape[1]
    corner = np.linalg.norm(truth["vertices"], axis=-1)                 # [T, n_poly, V]
    used = np.arange(corner.shape[-1])[None, None, :] < truth["n_vertices"][..., None]
    extent = np.concatenate([np.where(used, corner, 0).max(-1), truth["radius"]], axis=1)
    assert extent.shape[1] == truth["position"].shape[1] and n_poly <= extent.shape[1]
    view = resolution / (ro.PIXELS_PER_UNIT // ro.DOWNSCALE[resolution])  # world units
    pos = truth["position"]
    return np.all((pos - extent[..., None] >= 0) & (pos + extent[..., None] <= view), axis=-1)


def ground_truth(truth: dict[str, np.ndarray], meta: dict, resolution: int) -> ph.GroundTruth:
    role = truth["role"][0]
    cls = np.array([ph.KINETIX_ROLE_TO_CLASS[int(r)] for r in role])
    return ph.GroundTruth(
        pos=ro.world_to_pixel(truth["position"], resolution),
        vel=ro.world_velocity_to_pixel(truth["velocity"], resolution, meta["fps"]),
        cls=cls,
        valid=truth["active"],
        scored=fully_visible(truth, resolution),
        episode=truth["episode"],
        contact=truth["contact"],
    )


def contact_gap_px(resolution: int) -> int:
    """Mask distance that counts as touching: one pixel plus both outlines."""
    return 1 + 2 * ro.EDGE_PX[resolution]


def is_separable(labels0: np.ndarray, gt: ph.GroundTruth) -> bool:
    """Level filter ``separable_only``: at t = 0 on lossless frames, every tracked
    role must show at least as many components as it has entities."""
    for cls in ph.ROLE_CLASSES:
        n_entities = int((gt.valid[0] & (gt.cls == cls)).sum())
        if n_entities and ph.components(labels0, cls)[0].shape[0] < n_entities:
            return False
    return True
