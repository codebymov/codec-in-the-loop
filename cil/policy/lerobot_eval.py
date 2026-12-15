"""Run LeRobot's own evaluation with a codec between simulator and policy.

    python -m cil.policy.lerobot_eval --cil-condition condition.json <lerobot-eval arguments>

Runs under the LeRobot environment (``envs/lerobot``), not the main one.
Everything except the camera images the policy receives is LeRobot's stock
``lerobot-eval``: the only change is that the vector environments it builds
are wrapped in ``CodecVectorEnv``. Stream statistics go to
``<output_dir>/codec_stats.json`` next to LeRobot's ``eval_info.json``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cil-condition", required=True)
    own, rest = parser.parse_known_args(argv)
    output = [a.split("=", 1)[1] for a in rest if a.startswith("--output_dir=")]
    if len(output) != 1:
        raise SystemExit("pass exactly one --output_dir=<dir>")

    import lerobot.scripts.lerobot_eval as le

    from cil.policy.codec_env import CodecVectorEnv, Condition, Recorder

    condition = Condition.load(own.cil_condition)
    recorder = Recorder(condition, Path(output[0]))
    make_env = le.make_env

    def make_coded_env(*args, **kwargs):
        envs = make_env(*args, **kwargs)
        return {
            group: {
                task: CodecVectorEnv(env, condition, recorder, task=f"{group}_{task}")
                for task, env in tasks.items()
            }
            for group, tasks in envs.items()
        }

    le.make_env = make_coded_env
    sys.argv = [sys.argv[0], *rest]
    try:
        le.main()
    finally:
        if recorder.episodes:
            recorder.write()
    return 0


if __name__ == "__main__":
    sys.exit(main())
