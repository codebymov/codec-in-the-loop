import numpy as np
import pytest

from cil.metrics import physics as ph

WHITE, GREY, GREEN = (255, 255, 255), (160, 160, 160), (0, 204, 0)
BLUE, RED = (0, 102, 204), (255, 102, 102)
C = ph
PALETTE = ph.Palette(
    colours=np.array([WHITE, GREY, GREEN, BLUE, RED, (0, 0, 0)]),
    classes=np.array([C.BACKGROUND, C.NEUTRAL, C.TARGET, C.GOAL, C.HAZARD, C.DECORATION], np.uint8),
)


@pytest.fixture(scope="module")
def lut():
    return PALETTE.lut()


def scene(green_xy, blue_xy=(50, 20), size=64, half=3):
    img = np.empty((size, size, 3), np.uint8)
    img[:] = WHITE
    img[56:] = GREY
    for (x, y), col in [(blue_xy, BLUE), (green_xy, GREEN)]:
        img[y - half : y + half + 1, x - half : x + half + 1] = col
    return img


def gt_for(green_track, blue_xy=(50, 20), episode=None, contact=None):
    t = len(green_track)
    pos = np.zeros((t, 2, 2))
    pos[:, 0] = green_track
    pos[:, 1] = blue_xy
    vel = np.zeros_like(pos)
    vel[1:-1, 0] = (pos[2:, 0] - pos[:-2, 0]) / 2
    return ph.GroundTruth(
        pos=pos,
        vel=vel,
        cls=np.array([ph.TARGET, ph.GOAL]),
        valid=np.ones((t, 2), bool),
        scored=np.ones((t, 2), bool),
        episode=np.zeros(t, int) if episode is None else episode,
        contact=np.zeros(t, bool) if contact is None else contact,
    )


def test_lut_is_exact_nearest_colour(lut):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (500, 3), dtype=np.uint8)
    d = ((rgb[:, None, :].astype(int) - PALETTE.colours[None]) ** 2).sum(-1)
    assert np.array_equal(ph.classify(rgb, lut), PALETTE.classes[d.argmin(1)])
    assert ph.classify(np.array(GREEN, np.uint8), lut) == ph.TARGET


def test_identical_frames_give_zero_error(lut):
    track = [(10 + 2 * i, 30) for i in range(10)]
    labels = ph.classify(np.stack([scene(p) for p in track]), lut)
    gt = gt_for(track)
    m = ph.clip_metrics(ph.estimate_clip(labels, gt), gt, labels, labels, width=64)
    assert m["position_error_px"] == pytest.approx(0, abs=1e-9)
    assert m["velocity_error_rel"] == pytest.approx(0, abs=1e-9)
    assert m["colour_class_error"] == 0 and m["entity_miss_rate"] == 0


def test_known_shift_is_measured_exactly(lut):
    track = [(10 + 2 * i, 30) for i in range(10)]
    ref = np.stack([scene(p) for p in track])
    shifted = np.stack([scene((x + 3, y)) for x, y in track])  # green drawn 3 px to the right
    gt = gt_for(track)
    ref_labels, labels = ph.classify(ref, lut), ph.classify(shifted, lut)
    m = ph.clip_metrics(ph.estimate_clip(labels, gt), gt, labels, ref_labels, width=64)
    # Green is off by 3 px, blue by 0: mean over the two entities is 1.5 px.
    assert m["position_error_px"] == pytest.approx(1.5)
    assert m["position_error_rel"] == pytest.approx(1.5 / 64)
    assert m["velocity_error_rel"] == pytest.approx(0, abs=1e-9)  # a constant shift keeps velocity


def test_synthetic_colour_swap(lut):
    track = [(20, 30)] * 4
    ref = np.stack([scene(p) for p in track])
    swapped = ref.copy()
    green = (ref == GREEN).all(-1)
    swapped[green] = RED  # every target pixel now reads as hazard
    gt = gt_for(track)
    ref_labels, labels = ph.classify(ref, lut), ph.classify(swapped, lut)
    m = ph.clip_metrics(ph.estimate_clip(labels, gt), gt, labels, ref_labels, width=64)
    n_green, n_blue, n_grey = 49, 49, 8 * 64
    assert m["colour_class_error"] == pytest.approx(n_green / (n_green + n_blue + n_grey))
    assert m["entity_miss_rate"] == pytest.approx(0.5)  # the target is gone, the goal is found


def test_velocity_noise_is_amplified_relative_to_position(lut):
    track = [(10 + 2 * i, 30) for i in range(12)]
    jitter = [(x + (1 if i % 2 else -1), y) for i, (x, y) in enumerate(track)]
    gt = gt_for(track)
    labels = ph.classify(np.stack([scene(p) for p in jitter]), lut)
    est = ph.estimate_clip(labels, gt)
    vel = ph.central_difference(est.pos, gt.episode)
    assert np.isnan(vel[0]).all() and np.isnan(vel[-1]).all()
    assert np.allclose(vel[1:-1, 0], (2.0, 0.0))  # +-1 px alternating cancels over 2 frames


def test_central_difference_does_not_cross_episodes():
    pos = np.arange(8, dtype=float)[:, None, None] * np.ones((1, 1, 2))
    episode = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    vel = ph.central_difference(pos, episode)
    assert np.isnan(vel[[0, 3, 4, 7]]).all() and np.allclose(vel[[1, 2, 5, 6]], 1.0)


def test_contact_timing(lut):
    # Green approaches blue (at x = 50, half-width 3) by 4 px per frame.
    track = [(22 + 4 * i, 20) for i in range(7)]  # x = 22 .. 46
    frames = np.stack([scene(p) for p in track])
    labels = ph.classify(frames, lut)
    adjacent = [ph.masks_adjacent(lab) for lab in labels]
    # Edges: green right = x + 3, blue left = 47. Adjacent when x + 4 >= 47 -> x >= 43 -> frame 6.
    assert adjacent == [False] * 6 + [True]
    contact = np.zeros(7, bool)
    contact[4] = True  # simulator said contact two frames earlier
    gt = gt_for(track, contact=contact)
    m = ph.clip_metrics(ph.estimate_clip(labels, gt), gt, labels, labels, width=64)
    assert m["contact_timing_error_frames"] == 2 and m["contact_miss_rate"] == 0
    assert ph.masks_adjacent(labels[5], gap_px=3)  # a wider gap tolerance fires one frame earlier


def test_hungarian_keeps_identities_with_two_same_role_entities(lut):
    img = scene((10, 30))
    img[40:47, 30:37] = GREEN  # second target, centre (33, 43)
    labels = ph.classify(img, lut)
    gt_pos = np.array([[33.0, 43.0], [10.0, 30.0], [50.0, 20.0]])
    cls = np.array([ph.TARGET, ph.TARGET, ph.GOAL])
    est = ph.match_frame(labels, gt_pos, cls, np.ones(3, bool))
    assert np.allclose(est, gt_pos)
