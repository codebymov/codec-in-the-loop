import json

from cil import config, manifest


def test_manifest_is_json_and_never_raises(tmp_path):
    m = manifest.collect()
    for key in ["git", "gpu", "ffmpeg", "packages", "python", "cpu", "created_utc"]:
        assert key in m
    path = manifest.write(tmp_path / "m.json", m)
    assert json.loads(path.read_text())["schema"] == 1


def test_grid_expansion_and_bitrate():
    cells = config.expand({"codec": ["h264", "hevc"], "bpp": [0.1, 0.2, 0.4]})
    assert len(cells) == 6 and cells[0] == {"codec": "h264", "bpp": 0.1}
    assert config.bitrate(0.10, 256, 256, 30) == 196608


def test_e1_grid_v01_has_144_cells():
    e1 = config.load(config.REPO_ROOT / "configs/experiments/e1_rate_quality.yaml")
    assert len(config.expand(e1["grid_v01"])) == 144


def test_e0_grid_has_81_cells():
    e0 = config.load(config.REPO_ROOT / "configs/experiments/e0_decode.yaml")
    assert len(config.expand(e0["grid"])) == 81
