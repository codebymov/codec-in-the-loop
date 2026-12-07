"""Simulator tests. Need Kinetix and JAX; a GPU makes them fast."""

import numpy as np
import pytest

pytest.importorskip("kinetix")
pytestmark = pytest.mark.sim

from cil import config  # noqa: E402
from cil.metrics import palette  # noqa: E402
from cil.metrics import physics as ph  # noqa: E402
from cil.sim import rollout as ro  # noqa: E402
from cil.sim import truth as tr  # noqa: E402

LEVELS = config.load_levels("configs/levels/hand_designed_74.txt")


def test_level_list_is_the_74_packaged_levels():
    assert len(LEVELS) == 74 and len(set(LEVELS)) == 74


def test_every_level_runs_at_the_configured_fps():
    from kinetix.util import load_from_json_file

    for name in ["e0_decode", "e1_rate_quality"]:
        cfg = config.load(config.REPO_ROOT / f"configs/experiments/{name}.yaml")
        for level in LEVELS:
            _, static_env_params, env_params = load_from_json_file(f"{level}.json")
            fps = ro.clip_fps(env_params, static_env_params)
            assert fps == pytest.approx(cfg["content"]["fps"])


@pytest.fixture(scope="module")
def clip():
    return ro.get_roller("s/h0_weak_thrust").roll("random", 0, 96)


def test_frames_and_truth_shapes(clip):
    for res in (256, 512, 1024):
        assert clip.frames[res].shape == (96, res, res, 3) and clip.frames[res].dtype == np.uint8
    assert clip.truth["position"].shape[0] == 96 and clip.meta["fps"] == 30.0


def test_frame_rate_matches_simulated_motion(clip):
    # Displacement per exported frame must equal velocity / fps, up to acceleration
    # within the step. A wrong rate would read 0.5 (60 fps) or 2.0 (15 fps).
    t = clip.truth
    same_episode = (t["episode"][2:] == t["episode"][:-2])[:, None]
    inside = same_episode & t["active"][1:-1] & ~t["fixed"][1:-1]
    step = (t["position"][2:] - t["position"][:-2]) / 2
    speed = np.linalg.norm(t["velocity"][1:-1], axis=-1)
    moving = inside & (speed > 0.5)
    ratio = np.linalg.norm(step, axis=-1)[moving] * clip.meta["fps"] / speed[moving]
    assert moving.sum() > 20 and np.median(ratio) == pytest.approx(1.0, abs=0.05)


def test_rollout_is_deterministic(clip):
    again = ro.get_roller("s/h0_weak_thrust").roll("random", 0, 96, (256,))
    assert np.array_equal(again.frames[256], clip.frames[256])
    assert all(np.array_equal(again.truth[k], clip.truth[k]) for k in clip.truth)


def test_reset_follows_terminal_and_restores_the_level(clip):
    t = clip.truth
    terminal, reset = np.flatnonzero(t["terminal"]), np.flatnonzero(t["reset"])
    assert terminal.size > 0, "this level terminates quickly under a random policy"
    assert np.array_equal(reset, terminal[terminal + 1 < 96] + 1)
    for i in reset:
        assert np.array_equal(clip.frames[256][i], clip.frames[256][0])
        assert t["episode"][i] == t["episode"][i - 1] + 1


def test_all_rendered_colours_are_in_the_palette(clip):
    known = {tuple(c) for c in palette.KINETIX.colours.tolist()}
    for res in (256, 1024):
        seen = np.unique(clip.frames[res][::8].reshape(-1, 3), axis=0)
        assert {tuple(c) for c in seen.tolist()} <= known


def test_estimator_floor_on_lossless_frames_is_sub_pixel(clip):
    lut = palette.kinetix_lut()
    for res in (256, 1024):
        gt = tr.ground_truth(clip.truth, clip.meta, res)
        labels = ph.classify(clip.frames[res], lut)
        m = ph.clip_metrics(ph.estimate_clip(labels, gt, tr.contact_gap_px(res)), gt, labels,
                            labels, res)
        assert tr.is_separable(labels[0], gt)
        assert m["position_error_rel"] < 0.002 and m["entity_miss_rate"] == 0
        assert m["colour_class_error"] == 0


def test_save_and_load_round_trip(clip, tmp_path):
    d = ro.save_clip(clip, tmp_path)
    assert np.array_equal(ro.load_frames(d, 512), clip.frames[512])
    assert np.array_equal(ro.load_truth(d)["position"], clip.truth["position"])
    assert ro.load_meta(d)["frames"]["512"]["raw_bytes"] == 96 * 512 * 512 * 3
