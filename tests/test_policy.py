"""Policy-in-the-loop pieces that need neither a GPU nor LeRobot."""

import numpy as np
import pytest

from cil import config
from cil.policy.stream import Embed, chroma_roundtrip
from cil.runner import policy
from cil.tools import REPO_ROOT

CFG = REPO_ROOT / "configs" / "experiments" / "p1_policy_pusht.yaml"


@pytest.mark.parametrize(("mode", "value", "coded"), [("pad", 160, 160), ("upscale", 2, 192)])
def test_embed_is_inverted_exactly(mode, value, coded):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (2, 96, 96, 3), dtype=np.uint8)
    embed = Embed.make(mode, 96, value)
    big = embed.forward(rgb)
    assert big.shape == (2, coded, coded, 3)
    assert np.array_equal(embed.inverse(big), rgb)


def test_pad_repeats_the_last_row_and_column():
    rgb = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    big = Embed.make("pad", 4, 6).forward(rgb)
    assert np.array_equal(big[5, :4], rgb[3]) and np.array_equal(big[:4, 5], rgb[:, 3])


def test_embed_rejects_a_coded_size_below_the_source():
    with pytest.raises(ValueError):
        Embed.make("pad", 96, 64)


def test_chroma_roundtrip_keeps_grey_and_changes_colour_edges():
    grey = np.full((8, 8, 3), 120, np.uint8)
    assert np.abs(chroma_roundtrip(grey, "yuv420p").astype(int) - 120).max() <= 1
    edge = np.zeros((8, 8, 3), np.uint8)
    edge[:, 3:] = (255, 0, 0)  # the edge falls inside a 2x2 chroma block
    assert not np.array_equal(chroma_roundtrip(edge, "yuv420p"), edge)


def test_wilson_interval():
    low, high = policy.wilson(294, 500)
    assert low == pytest.approx(0.5443, abs=5e-4) and high == pytest.approx(0.6303, abs=5e-4)
    assert policy.wilson(0, 0) == (0.0, 1.0)


def test_conditions_of_the_config():
    cfg = config.load(CFG)
    conds = policy.conditions(cfg)
    keys = [policy.condition_key(c) for c in conds]
    assert len(keys) == len(set(keys)) == 20
    assert keys[:2] == ["none", "chroma_yuv420p"]
    assert "hevc_qp28_yuv420p_pad160" in keys and "av1_qp224_yuv420p_pad160" in keys


def test_condition_keys_match_the_wrapper():
    pytest.importorskip("av")
    from cil.policy.codec_env import Condition

    for cond in policy.conditions(config.load(CFG)):
        assert Condition(**cond).key == policy.condition_key(cond)


def test_camera_detection():
    from cil.policy import codec_env

    image = np.zeros((2, 8, 8, 3), np.uint8)
    obs = {"observation.image": image, "observation.state": np.zeros((2, 2), np.float32)}
    assert list(codec_env._cameras(obs)) == ["observation.image"]
    nested = {"pixels": {"top": image, "wrist": image}, "agent_pos": np.zeros((2, 2))}
    cams = codec_env._cameras(nested)
    assert sorted(cams) == ["pixels/top", "pixels/wrist"]
    out = codec_env._with_cameras(nested, {k: v + 1 for k, v in cams.items()})
    assert out["pixels"]["top"].max() == 1 and nested["pixels"]["top"].max() == 0
    with pytest.raises(KeyError):
        codec_env._cameras({"state": np.zeros((2, 2))})


def test_libero_config_expands_like_pusht():
    cfg = config.load(REPO_ROOT / "configs" / "experiments" / "p2_policy_libero.yaml")
    keys = [policy.condition_key(c) for c in policy.conditions(cfg)]
    assert len(set(keys)) == 20 and "hevc_qp28_yuv420p" in keys  # no embedding at 360 px


def _rows(successes: dict[str, int]) -> list[dict]:
    cfg = config.load(CFG)
    rows = []
    for cond in policy.conditions(cfg):
        key = policy.condition_key(cond)
        k = successes.get(key, successes["*"])
        low, high = policy.wilson(k, 500)
        rows.append(
            {
                "condition": key,
                "kind": cond["kind"],
                "codec": cond.get("codec", ""),
                "qp": cond.get("qp", ""),
                "episodes": 500,
                "successes": k,
                "success_rate": k / 500,
                "success_ci_low": low,
                "success_ci_high": high,
                "bpp_source": "" if cond["kind"] != "codec" else 1 / cond["qp"],
                "psnr_rgb": 40.0,
                "status": "ok",
            }
        )
    return rows


def test_policy_analysis_verdicts(tmp_path):
    from cil.report import analysis, figures

    cfg = config.load(CFG)
    flat = {"*": 300, "h264_qp46_yuv420p_pad160": 100, "hevc_qp46_yuv420p_pad160": 100}
    flat["av1_qp224_yuv420p_pad160"] = 100
    out = analysis.policy_analysis(_rows(flat), cfg)
    assert out["verdicts"] == {"P1a": "supported", "P1b": "supported", "P1c": "supported"}
    assert out["pooled_by_qp_step"][0]["episodes"] == 1500
    broken = {"*": 150, "none": 300}
    out = analysis.policy_analysis(_rows(broken), cfg)
    assert out["verdicts"]["P1a"] == "falsified" and out["verdicts"]["P1c"] == "falsified"
    harsh = next(c for c in out["cells"] if c["condition"] == "hevc_qp46_yuv420p_pad160")
    assert harsh["drop_points"] == pytest.approx(30.0)
    partial = [r for r in _rows(flat) if r["kind"] != "codec"]
    assert set(analysis.policy_analysis(partial, cfg)["verdicts"]) == {"P1c"}
    fig = figures.policy_success(_rows(flat), tmp_path / "fig.png", "title")
    assert fig.stat().st_size > 10_000


def test_resize_condition_and_resample():
    from cil.policy.codec_env import Condition
    from cil.policy.stream import resample

    cfg = config.load(REPO_ROOT / "configs/experiments/p3_policy_libero_96.yaml")
    conds = policy.conditions(cfg)
    keys = [policy.condition_key(c) for c in conds]
    assert keys[:3] == ["none", "none_r96", "chroma_yuv420p_r96"]
    assert keys[-1] == "hevc_qp46_yuv420p_pad160_r96" and len(keys) == 9
    for cond in conds:
        assert Condition(**cond).key == policy.condition_key(cond)
    flat = np.full((360, 360, 3), 77, np.uint8)
    small = resample(flat, 96)
    assert small.shape == (96, 96, 3) and (small == 77).all()
    assert (resample(small, 360) == 77).all()


class _CountingEnv:
    """A vector env whose frame at step t is filled with the value t."""

    num_envs = 2

    def __init__(self):
        self.t = 0

    def _obs(self):
        return {"pixels": np.full((2, 8, 8, 3), self.t, np.uint8)}

    def reset(self, seed=None, options=None):
        self.t = 0
        return self._obs(), {}

    def step(self, actions):
        self.t += 1
        done = np.zeros(2, bool)
        return self._obs(), np.zeros(2), done, done, {}


def test_delay_shows_the_frame_of_d_steps_ago(tmp_path):
    from cil.policy.codec_env import CodecVectorEnv, Condition, Recorder

    cond = Condition(kind="none", delay=2)
    assert cond.key == "none_d2"
    env = CodecVectorEnv(_CountingEnv(), cond, Recorder(cond, tmp_path))
    seen = [int(env.reset(seed=[0, 1])[0]["pixels"][0, 0, 0, 0])]
    seen += [int(env.step(None)[0]["pixels"][1, 0, 0, 0]) for _ in range(4)]
    assert seen == [0, 0, 0, 1, 2]


def test_transport_condition_keys():
    from cil.policy.codec_env import Condition

    common = {"kind": "codec", "codec": "hevc", "embed": "pad", "embed_value": 160}
    cbr = Condition(**common, rate_control="cbr", kbps=6.5)
    assert cbr.key == "hevc_cbr6.5k_yuv420p_pad160"
    assert abs(cbr.spec(160).bitrate - 6500) <= 1
    lossy = Condition(**common, qp=22, keyframe_interval=10, loss=0.05)
    assert lossy.key == "hevc_qp22_yuv420p_pad160_g10_loss0.05"
    with pytest.raises(ValueError):
        Condition(**common, qp=22, rate_control="cbr", kbps=6.5)


def test_finetune_levels_are_stratified_and_fixed():
    from cil.policy.finetune import assign_levels

    level = assign_levels(206, 5, seed=0)
    counts = np.bincount(level, minlength=5)
    assert counts.min() == 41 and counts.max() == 42
    assert level == assign_levels(206, 5, seed=0)
    assert level != assign_levels(206, 5, seed=1)


def test_finetune_conditions_and_uncoded_levels():
    from cil.policy.finetune import code_episode, conditions

    cfg = config.load(REPO_ROOT / "configs/experiments/t1_finetune_pusht.yaml")
    conds = conditions(cfg, cfg["arms"]["coded"]["levels"])
    assert [c.key for c in conds] == [
        "none",
        "chroma_yuv420p",
        "hevc_qp22_yuv420p_pad160",
        "hevc_qp34_yuv420p_pad160",
        "hevc_qp46_yuv420p_pad160",
    ]
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (3, 96, 96, 3), dtype=np.uint8)
    same, n = code_episode(frames, conds[0])
    assert n == 0 and np.array_equal(same, frames)
    sub, n = code_episode(frames, conds[1])
    assert n == 0 and np.array_equal(sub[1], chroma_roundtrip(frames[1], "yuv420p"))


def _t1_rows(success: dict[str, int]) -> list[dict]:
    rows = []
    for key, s in success.items():
        kind = "none" if key == "none" else "chroma" if key == "chroma" else "codec"
        qp = key[2:] if kind == "codec" else ""
        rows.append(
            {
                "condition": key,
                "kind": kind,
                "qp": qp,
                "successes": str(s),
                "episodes": "500",
                "status": "ok",
                "bpp_source": "0.05",
            }
        )
    return rows


def test_t1_analysis_gains_and_verdicts():
    from cil.report.analysis import t1_analysis, t1_markdown

    clean = _t1_rows({"none": 300, "chroma": 260, "qp28": 220, "qp34": 140, "qp40": 70})
    coded = _t1_rows({"none": 295, "chroma": 290, "qp28": 280, "qp34": 260, "qp40": 200})
    r = t1_analysis(clean, coded)
    assert r["gain"]["qp28"]["points"] == pytest.approx(100 * (80 - 15) / 500)
    assert r["gain"]["mean_qp"]["lo"] < r["gain"]["mean_qp"]["points"] < r["gain"]["mean_qp"]["hi"]
    assert r["verdicts"] == {
        "T1a": "supported",
        "T1b": "supported",
        "T1c": "supported",
        "T1d": "supported",
    }
    assert "| T1a |" in t1_markdown(r)
    same = t1_analysis(clean, clean)
    assert same["verdicts"]["T1a"] == "falsified" and same["verdicts"]["T1b"] == "falsified"
    assert same["verdicts"]["T1c"] == "falsified"  # 8 points from 4:2:0, as the clean policy


def _b1_rows(success: dict[str, int], n: int = 320) -> list[dict]:
    from cil.report.analysis import B1_KEYS

    return [
        {
            "condition": B1_KEYS[k],
            "successes": str(s),
            "episodes": str(n),
            "status": "ok",
            "bpp_source": "0.01",
            "psnr_rgb": "30",
        }
        for k, s in success.items()
    ]


def test_b1_analysis_drops_and_verdicts():
    from cil.report.analysis import b1_analysis, b1_markdown

    good = {"none": 280, "qp46": 278, "none_r96": 282, "qp34_r96": 230}
    r = b1_analysis({s: _b1_rows(good) for s in ("object", "goal", "10")})
    assert r["suites"]["goal"]["drops"]["qp34_r96"]["drop_points"] == pytest.approx(100 * 52 / 320)
    assert r["verdicts"] == {"B1a": "supported", "B1b": "supported", "B1c": "supported"}
    assert "| B1a |" in b1_markdown(r)
    bad = {"none": 280, "qp46": 240, "none_r96": 240, "qp34_r96": 238}
    r = b1_analysis({"object": _b1_rows(good), "goal": _b1_rows(good), "10": _b1_rows(bad)})
    assert r["verdicts"]["B1a"] == "falsified" and r["verdicts"]["B1c"] == "falsified"
    assert r["verdicts"]["B1b"] == "inconclusive"  # below 5 in one suite, not in every
    assert b1_analysis({"object": _b1_rows(good)})["verdicts"]["B1a"] == "incomplete"
