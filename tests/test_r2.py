import numpy as np
import pytest

from cil import config
from cil.runner import r2


def test_frames_before_target_counts_from_the_previous_keyframe():
    keys = [0, 60, 120]
    assert [r2.frames_before_target(keys, i) for i in (0, 1, 59, 60, 119, 200)] == [
        0,
        1,
        59,
        0,
        59,
        80,
    ]
    with pytest.raises(ValueError):
        r2.frames_before_target([8, 16], 3)


def test_sample_positions_are_seeded_and_stay_inside_the_video():
    a = r2.sample_positions("clip16", 4, 2048, 100, seed=0)
    assert a == r2.sample_positions("clip16", 4, 2048, 100, seed=0)
    assert all(0 <= v < 4 and 0 <= s <= 2048 - 16 for v, s in a)
    single = r2.sample_positions("single", 4, 2048, 200, seed=0)
    assert len(single) == 200 and max(s for _, s in single) <= 2047
    seq = r2.sample_positions("sequential", 2, 64, 0, seed=0)
    assert seq == [(v, s) for v in (0, 1) for s in (0, 16, 32, 48)]


def test_grid_and_specs_match_the_registered_config():
    cfg = config.load(config.REPO_ROOT / "configs/experiments/r2_random_access.yaml")
    cells = config.expand(cfg["grid"])
    kept = [c for c in cells if not (c["keyframe_interval"] == 1 and c["b_frames"])]
    assert len(cells) == 360 and len(kept) == 324
    intra = r2.video_spec(cfg, "hevc", 1, 0, 256)
    assert intra.gop_type == "intra_only" and intra.qp == 28 and intra.rate_control == "constqp"
    b = r2.video_spec(cfg, "av1", 250, 3, 1024)
    assert (b.gop_type, b.gop_length, b.b_frames, b.qp) == ("b_frames", 250, 3, 128)
    keys = {
        r2.video_spec(cfg, c["codec"], c["keyframe_interval"], c["b_frames"], c["resolution"]).key
        for c in kept
    }
    assert len(keys) == 54  # one set of videos per codec, interval, B-frame setting and size


@pytest.mark.gpu
@pytest.mark.parametrize(
    "codec,interval,b_frames", [("h264", 8, 0), ("hevc", 30, 3), ("av1", 30, 3)]
)
def test_both_backends_return_the_frame_that_was_asked_for(
    codec, interval, b_frames, tmp_path, monkeypatch
):
    pytest.importorskip("PyNvVideoCodec")
    pytest.importorskip("av")
    cfg = config.load(config.REPO_ROOT / "configs/experiments/r2_random_access.yaml")
    # 96 frames, each a different grey level with a moving square: every frame is distinct.
    rgb = np.zeros((96, 256, 256, 3), np.uint8)
    for i in range(96):
        rgb[i] = 40 + 2 * i
        rgb[i, 100:140, 2 * i : 2 * i + 40] = (0, 102, 204)
    monkeypatch.setattr(r2.ro, "load_frames", lambda d, res: rgb)
    spec = r2.video_spec(cfg, codec, interval, b_frames, 256)
    path = tmp_path / "v.mp4"
    r2.encode_video(spec, ["unused"], path)
    keys, n = r2.keyframe_indices(path)
    assert n == 96 and keys == list(range(0, 96, interval))
    reference = {i: rgb[i] for i in range(96)}
    for cls in r2.BACKENDS.values():
        backend = cls([path])
        assert r2.check_accuracy(backend, reference, [1, 7, 29, 30, 31, 59, 94]) == 0
        clip = backend.get(0, 40, 16)
        assert clip.shape == (16, 256, 256, 3)
        assert sum(len(b) for b in backend.read_all(0, 16)) == 96
        backend.close()
