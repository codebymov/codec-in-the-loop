"""Resumable, parallel per-clip execution: the CSV must not depend on how the run was executed."""

from pathlib import Path

import numpy as np
import pytest

from cil.runner import common


def work(ctx, task):
    """Stand-in for a clip measurement; fails on request and counts its calls on disk."""
    calls = Path(task["calls_dir"]) / task["clip_id"]
    calls.write_text(calls.read_text() + "x" if calls.exists() else "x")
    if task.get("die_once") and n_calls(Path(task["calls_dir"]), task["clip_id"]) == 1:
        import os

        os._exit(11)  # the process vanishes, as with a segfault in a driver library
    if task.get("die_always"):
        import os

        os._exit(11)
    if task.get("crash") and not Path(task["calls_dir"], "fixed").exists():
        raise RuntimeError("worker crashed")
    rows = [{"clip_id": task["clip_id"], "value": np.float32(task["n"]) * 2, "status": "ok"}]
    if task.get("bad_row") and not Path(task["calls_dir"], "fixed").exists():
        rows[0]["status"] = "failed"
        ctx.fail(task["clip_id"], "cell failed")
    return {"rows": rows}


def make(tmp_path, **kw):
    ctx = common.RunContext(config_path=Path("x.yaml"), cfg={"id": "t"}, **kw)
    calls = tmp_path / "calls"
    calls.mkdir(exist_ok=True)
    tasks = [{"clip_id": f"c{i}", "n": i, "calls_dir": str(calls)} for i in range(6)]
    return ctx, tasks, calls


def n_calls(calls, cid):
    return len((calls / cid).read_text())


@pytest.mark.parametrize("workers", [1, 3])
def test_rows_are_in_task_order_and_resume_skips_finished_clips(tmp_path, workers):
    ctx, tasks, calls = make(tmp_path, workers=workers)
    parts, summary = common.run_clips(ctx, tasks, work, tmp_path / "parts")
    assert [p["rows"][0]["clip_id"] for p in parts] == [f"c{i}" for i in range(6)]
    assert [p["rows"][0]["value"] for p in parts] == [0, 2, 4, 6, 8, 10]
    assert summary["clips_measured_this_run"] == 6 and not summary["clips_not_measured"]
    ctx2, _, _ = make(tmp_path, workers=workers)
    parts2, summary2 = common.run_clips(ctx2, tasks, work, tmp_path / "parts")
    assert summary2["clips_resumed_from_parts"] == 6 and summary2["clips_measured_this_run"] == 0
    assert [p["rows"] for p in parts2] == [p["rows"] for p in parts]
    assert all(n_calls(calls, f"c{i}") == 1 for i in range(6))


@pytest.mark.parametrize("workers", [1, 2])
def test_a_crashed_clip_is_recorded_and_retried_by_the_next_run(tmp_path, workers):
    ctx, tasks, calls = make(tmp_path, workers=workers)
    tasks[2]["crash"] = True
    parts, summary = common.run_clips(ctx, tasks, work, tmp_path / "parts")
    assert summary["clips_not_measured"] == ["c2"] and len(parts) == 5
    assert any("c2" in f["where"] and "crashed" in f["error"] for f in ctx.failures)
    (calls / "fixed").write_text("")
    ctx2, _, _ = make(tmp_path, workers=workers)
    parts2, summary2 = common.run_clips(ctx2, tasks, work, tmp_path / "parts")
    assert summary2["clips_resumed_from_parts"] == 5 and not summary2["clips_not_measured"]
    assert [p["clip_id"] for p in parts2] == [f"c{i}" for i in range(6)]
    assert n_calls(calls, "c2") == 2 and n_calls(calls, "c0") == 1


def test_failed_rows_are_kept_unless_retry_is_requested(tmp_path):
    ctx, tasks, calls = make(tmp_path)
    tasks[1]["bad_row"] = True
    parts, _ = common.run_clips(ctx, tasks, work, tmp_path / "parts")
    assert parts[1]["rows"][0]["status"] == "failed" and len(ctx.failures) == 1
    (calls / "fixed").write_text("")
    ctx2, _, _ = make(tmp_path)
    parts2, _ = common.run_clips(ctx2, tasks, work, tmp_path / "parts")
    assert parts2[1]["rows"][0]["status"] == "failed" and len(ctx2.failures) == 1  # still recorded
    ctx3, _, _ = make(tmp_path, retry_failed=True)
    parts3, summary3 = common.run_clips(ctx3, tasks, work, tmp_path / "parts")
    assert parts3[1]["rows"][0]["status"] == "ok" and not ctx3.failures
    assert summary3["clips_measured_this_run"] == 1


def test_fresh_ignores_parts_and_fingerprint_separates_run_definitions(tmp_path):
    ctx, tasks, calls = make(tmp_path)
    common.run_clips(ctx, tasks, work, tmp_path / "parts")
    ctx2, _, _ = make(tmp_path, fresh=True)
    _, summary = common.run_clips(ctx2, tasks, work, tmp_path / "parts")
    assert summary["clips_resumed_from_parts"] == 0 and n_calls(calls, "c0") == 2
    assert common.fingerprint("e1", ["a", "b"]) == common.fingerprint("e1", ["a", "b"])
    assert common.fingerprint("e1", ["a", "b"]) != common.fingerprint("e1", ["a"])


def test_a_dead_worker_costs_no_clips_when_the_crash_is_a_one_off(tmp_path):
    ctx, tasks, calls = make(tmp_path, workers=2)
    tasks[3]["die_once"] = True
    parts, summary = common.run_clips(ctx, tasks, work, tmp_path / "parts")
    assert [p["clip_id"] for p in parts] == [f"c{i}" for i in range(6)]
    assert not summary["clips_not_measured"] and not ctx.failures
    assert n_calls(calls, "c3") == 2 and any("worker process died" in n for n in ctx.notes)


def test_a_clip_that_always_kills_its_worker_ends_the_run_with_a_record(tmp_path):
    ctx, tasks, calls = make(tmp_path, workers=2)
    tasks[5]["die_always"] = True
    parts, summary = common.run_clips(ctx, tasks, work, tmp_path / "parts")
    assert summary["clips_not_measured"] == ["c5"] and len(parts) == 5
    assert any("c5" in f["where"] for f in ctx.failures)
