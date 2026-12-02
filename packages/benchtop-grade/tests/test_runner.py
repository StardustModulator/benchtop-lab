# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Suite runner: worker-count invariance, resume, checkpoints and progress."""

from __future__ import annotations

import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from rich.console import Console

import benchtop_grade.runner as runner_module
from benchtop_grade.adapters import CallableAdapter, ExpertAdapter, ReplayAdapter, hold_position
from benchtop_grade.checkpoint import Checkpoint, RunPlan
from benchtop_grade.episode import assemble_suite, run_episode, stage_funnel, suite_seeds
from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_grade.models import EpisodeMetrics, EpisodeRecord, PerturbationSpec, Suite, SuiteResult
from benchtop_grade.progress import (
    THEME,
    colour_settings,
    format_episode,
    format_stopped,
    format_summary,
    make_console,
)
from benchtop_grade.runner import SuiteRunner
from benchtop_lab.console import STATUS_GLYPHS as LAB_GLYPHS
from benchtop_lab.console import THEME as LAB_THEME
from benchtop_lab.console import colour_settings as lab_colour
from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.so101 import HOME
from benchtop_sim.splits import SeedSplits

if TYPE_CHECKING:
    from collections.abc import Mapping

SALT = "p3-2026"
_HOME = np.asarray(HOME, dtype=np.float32)


def _config(**overrides: object) -> EnvConfig:
    values: dict[str, object] = {"cameras": (), "episode_length": 2}
    values.update(overrides)
    return EnvConfig(**values)  # type: ignore[arg-type]


def _suite(n: int = 2, **overrides: object) -> Suite:
    values: dict[str, object] = {
        "id": "nominal",
        "task": "reach",
        "split": "train",
        "episodes": n,
    }
    values.update(overrides)
    return Suite(**values)  # type: ignore[arg-type]


def _hold() -> CallableAdapter:
    return CallableAdapter("benchtop_grade.adapters:hold_position")


def _runner(**overrides: object) -> SuiteRunner:
    if "env_config" not in overrides:
        overrides["env_config"] = _config()
    overrides.setdefault("workers", 1)
    overrides.setdefault("progress", False)
    return SuiteRunner(SALT, **overrides)  # type: ignore[arg-type]


def _plan() -> RunPlan:
    return RunPlan(
        suite_id="nominal",
        task="reach",
        split="train",
        region="in_distribution",
        exam_salt=SALT,
        seeds=[0, 1],
        stages=["reach", "hold"],
        policy_kind="callable",
        policy_ref="hold",
        fps=30,
        episode_length=2,
        cameras=[],
        image_height=128,
        image_width=128,
        environment_state=False,
        joint_noise=0.0,
        camera_jitter_m=0.0,
    )


def _failure(seed: int) -> EpisodeRecord:
    return EpisodeRecord(seed=seed, success=False, stage_reached=None, steps=2)


def _dump(result: SuiteResult | None) -> object:
    assert result is not None
    return result.model_dump(mode="json")


def test_seeds_follow_the_splits() -> None:
    assert suite_seeds("train", "reach", 3, SALT) == [0, 1, 2]
    assert suite_seeds("val", "reach", 2, SALT) == [1_000_000_000, 1_000_000_001]
    exam = suite_seeds("exam", "reach", 3, SALT)
    assert exam == SeedSplits().exam("reach", SALT, 3)
    assert suite_seeds("exam", "reach", 3, "other-salt") != exam
    assert suite_seeds("train", "reach", 3, "other-salt") == [0, 1, 2]
    with pytest.raises(SuiteRunnerError, match="200"):
        suite_seeds("train", "reach", 1, "x" * 201)
    with pytest.raises(SuiteRunnerError, match="at least one"):
        suite_seeds("train", "reach", True, SALT)
    with pytest.raises(SuiteRunnerError, match="Unknown split"):
        suite_seeds("nope", "reach", 1, SALT)  # type: ignore[arg-type]


def test_assemble_orders_episodes_by_the_plan() -> None:
    success = EpisodeRecord(
        seed=0,
        success=True,
        stage_reached="hold",
        steps=30,
        metrics=EpisodeMetrics(time_to_success=1.0),
    )
    failure = EpisodeRecord(seed=1, success=False, stage_reached="reach", steps=2)
    result = assemble_suite(_plan(), [failure, success])
    assert [episode.seed for episode in result.episodes] == [0, 1]
    assert result.successes == 1
    assert [row.entered for row in result.stage_funnel] == [2, 1]
    with pytest.raises(SuiteRunnerError, match="grasp"):
        stage_funnel(
            ("reach", "hold"),
            [EpisodeRecord(seed=0, success=False, stage_reached="grasp", steps=1)],
        )


def test_checkpoint_drops_a_torn_tail_and_refuses_a_different_plan(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    plan = _plan()
    Checkpoint(plan, path).append(_failure(0))
    path.write_text(path.read_text(encoding="utf-8") + '{"seed":', encoding="utf-8")
    reloaded = Checkpoint(plan, path)
    assert [episode.seed for episode in reloaded.ordered()] == [0]
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    # The finished episode is itself JSON starting with {"seed": . Only the torn fragment is a bad line.
    assert '{"seed":' not in text.splitlines()

    text = path.read_text(encoding="utf-8").rstrip("\n")
    path.write_text(text, encoding="utf-8")
    assert [episode.seed for episode in Checkpoint(plan, path).ordered()] == [0]
    assert path.read_text(encoding="utf-8").endswith("\n")

    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(lines[0] + "\n" + lines[1] + "\n" + lines[1] + "\n", encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match="more than once"):
        Checkpoint(plan, path)

    path.write_text(lines[0] + "\n" + lines[1] + "\n", encoding="utf-8")
    other = plan.model_copy(update={"exam_salt": "other-salt"})
    with pytest.raises(SuiteRunnerError, match="exam_salt"):
        Checkpoint(other, path)
    payload = json.loads(lines[0])
    payload["schema_version"] = 2
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match="schema_version"):
        Checkpoint(plan, path)
    with pytest.raises(SuiteRunnerError, match="directory"):
        Checkpoint(plan, tmp_path)


def test_runner_rejects_a_bad_call_before_it_writes(tmp_path: Path) -> None:
    suite = _suite(1)
    hold = _hold()
    with pytest.raises(SuiteRunnerError, match="positive integer"):
        SuiteRunner(SALT, workers=True, progress=False)
    with pytest.raises(SuiteRunnerError, match="positive integer"):
        SuiteRunner(SALT, workers=0, progress=False)
    with pytest.raises(SuiteRunnerError, match="max_episodes"):
        _runner().run(suite, hold, max_episodes=-1)
    with pytest.raises(SuiteRunnerError, match="max_episodes"):
        _runner().run(suite, hold, max_episodes=True)
    with pytest.raises(SuiteRunnerError, match="does not name"):
        _runner().run(Suite(id="nominal", episodes=1, split="train"), hold)
    with pytest.raises(SuiteRunnerError, match="nope"):
        _runner().run(Suite(id="nominal", episodes=1, split="train"), hold, task="nope")
    with pytest.raises(SuiteRunnerError, match="push"):
        _runner().run(suite, hold, task="push")
    path = tmp_path / "unused.jsonl"
    replay = ReplayAdapter({0: _HOME.reshape(1, 6)})
    with pytest.raises(SuiteRunnerError, match="seed"):
        _runner().run(_suite(2), replay, checkpoint=path)
    assert not path.exists()
    live = CallableAdapter.from_callable(hold_position, ref="hold")
    with pytest.raises(SuiteRunnerError, match="from_callable"):
        _runner(workers=4).run(_suite(2), live)


def test_one_worker_matches_a_spawn_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}
    real = ProcessPoolExecutor

    def spy(*args: object, **kwargs: object) -> ProcessPoolExecutor:
        seen["workers"] = kwargs.get("max_workers")
        context = kwargs.get("mp_context")
        get_method = getattr(context, "get_start_method", None)
        seen["method"] = get_method() if callable(get_method) else None
        return real(*args, **kwargs)  # type: ignore[call-overload, no-any-return]

    monkeypatch.setattr(runner_module, "ProcessPoolExecutor", spy)
    suite = _suite(4)
    alone = _runner(workers=1).run(suite, _hold())
    pooled = _runner(workers=2).run(suite, _hold())
    assert seen["method"] == "spawn"
    assert seen["workers"] == 2
    assert _dump(alone.result) == _dump(pooled.result)
    assert [episode.seed for episode in pooled.episodes] == [0, 1, 2, 3]


def test_replay_and_expert_match_across_workers() -> None:
    recording = np.stack([_HOME, _HOME])
    episodes = dict.fromkeys(range(2), recording)

    def replay() -> ReplayAdapter:
        return ReplayAdapter(episodes, ref="home", pad="hold")

    one = _runner(workers=1).run(_suite(2), replay())
    two = _runner(workers=2).run(_suite(2), replay())
    assert _dump(one.result) == _dump(two.result)

    short = {"episode_length": 2}
    expert_one = _runner(workers=1, env_config=_config(environment_state=False, **short)).run(
        _suite(2), ExpertAdapter("reach")
    )
    expert_two = _runner(workers=2, env_config=_config(environment_state=False, **short)).run(
        _suite(2), ExpertAdapter("reach")
    )
    assert _dump(expert_one.result) == _dump(expert_two.result)


def test_resume_matches_a_full_run_and_a_finished_file_stays_put(tmp_path: Path) -> None:
    path = tmp_path / "nominal.jsonl"
    suite = _suite(3)
    full = _runner().run(suite, _hold())
    partial = _runner().run(suite, _hold(), checkpoint=path, max_episodes=1)
    assert partial.result is None
    assert [episode.seed for episode in partial.episodes] == [0]
    assert partial.remaining == (1, 2)
    resumed = _runner().run(suite, _hold(), checkpoint=path)
    assert resumed.complete
    assert resumed.remaining == ()
    assert _dump(resumed.result) == _dump(full.result)
    text = path.read_text(encoding="utf-8")
    again = _runner().run(suite, _hold(), checkpoint=path)
    assert path.read_text(encoding="utf-8") == text
    assert _dump(again.result) == _dump(full.result)
    with pytest.raises(SuiteRunnerError, match="exam_salt"):
        SuiteRunner("other-salt", env_config=_config(), workers=1, progress=False).run(
            suite, _hold(), checkpoint=path
        )


def test_keyboard_interrupt_leaves_a_resumable_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "partial.jsonl"
    suite = _suite(3)

    class Interrupt:
        def __init__(self) -> None:
            self.calls = 0

        def act(
            self, obs: Mapping[str, object], info: Mapping[str, object]
        ) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
            self.calls += 1
            if self.calls >= 3:
                raise KeyboardInterrupt
            return hold_position(obs, info)

    with pytest.raises(KeyboardInterrupt):
        _runner().run(suite, CallableAdapter.from_callable(Interrupt(), ref="hold"), checkpoint=path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    resumed = _runner().run(suite, CallableAdapter.from_callable(hold_position, ref="hold"), checkpoint=path)
    full = _runner().run(suite, CallableAdapter.from_callable(hold_position, ref="hold"))
    assert resumed.complete
    assert _dump(resumed.result) == _dump(full.result)


def test_a_policy_failure_is_recorded_and_any_other_error_stops_the_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(
        obs: Mapping[str, object], info: Mapping[str, object]
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
        del obs, info
        raise PolicyActError("no action", cause="The test asked for a failure.", fix="Ignore this episode.")

    run = _runner().run(_suite(2), CallableAdapter.from_callable(refuse, ref="fail"))
    assert run.complete
    assert run.result is not None
    assert run.result.successes == 0
    assert not any(episode.success for episode in run.episodes)

    # A bug outside the policy (the runner, the environment) stops the suite. The finished episode stays.
    path = tmp_path / "stopped.jsonl"
    suite = _suite(2)
    original = run_episode
    calls = {"n": 0}

    def boom(env: object, adapter: object, seed: int, stages: object) -> object:
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("boom")
        return original(env, adapter, seed, stages)  # type: ignore[arg-type]

    monkeypatch.setattr(runner_module, "run_episode", boom)
    with pytest.raises(SuiteRunnerError, match="boom"):
        _runner().run(suite, _hold(), checkpoint=path)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    monkeypatch.setattr(runner_module, "run_episode", original)
    resumed = _runner().run(suite, _hold(), checkpoint=path)
    full = _runner().run(suite, _hold())
    assert _dump(resumed.result) == _dump(full.result)


def test_action_noise_changes_the_episode() -> None:
    nominal = _runner().run(_suite(1), _hold())
    noisy = _runner().run(
        _suite(1, perturbation=PerturbationSpec(family="action_noise", severity=3)),
        _hold(),
    )
    assert nominal.episodes[0].model_dump() != noisy.episodes[0].model_dump()


def test_from_callable_runs_in_process_when_one_episode_is_left() -> None:
    run = _runner(workers=8).run(_suite(1), CallableAdapter.from_callable(hold_position, ref="hold"))
    assert run.complete
    assert run.episodes[0].steps == 2


def test_plan_records_the_suite_region_and_an_expert_requests_state(tmp_path: Path) -> None:
    path = tmp_path / "plan.jsonl"
    suite = Suite(id="nominal", task="reach", split="train", episodes=2, region="extrapolation")
    runner = SuiteRunner(
        SALT,
        env_config=EnvConfig(cameras=(), environment_state=False, region="in_distribution"),
        workers=1,
        progress=False,
    )
    run = runner.run(suite, ExpertAdapter("reach"), checkpoint=path, max_episodes=0)
    assert run.result is None
    assert run.episodes == ()
    assert run.remaining == (0, 1)
    plan = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert plan["environment_state"] is True
    assert plan["region"] == "extrapolation"
    assert plan["episode_length"] == 150
    assert plan["policy_kind"] == "expert"
    assert plan["policy_ref"] == "reach"
    assert plan["cameras"] == []
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_reach_expert_succeeds_on_seed_zero() -> None:
    runner = SuiteRunner(SALT, env_config=EnvConfig(cameras=()), workers=1, progress=False)
    run = runner.run(_suite(1), ExpertAdapter("reach"))
    assert run.complete
    episode = run.episodes[0]
    assert episode.success
    assert episode.stage_reached == "hold"
    assert episode.metrics.time_to_success is not None
    assert episode.instruction


def test_progress_honours_no_color_and_stays_quiet_when_disabled() -> None:
    quiet = io.StringIO()
    _runner(console=make_console(quiet, env={"NO_COLOR": "1"}), progress=False).run(_suite(1), _hold())
    assert quiet.getvalue() == ""

    shown = io.StringIO()
    _runner(console=make_console(shown, env={"NO_COLOR": "1"}), progress=True).run(_suite(2), _hold())
    text = shown.getvalue()
    assert "\x1b" not in text
    assert "nominal" in text
    assert "reach" in text
    assert "interval" in text
    assert "✕" in text
    assert "failed" in text
    assert "\u00a0steps" in text
    assert "\u00a0Wilson" in text

    terminal = io.StringIO()
    console = Console(file=terminal, force_terminal=True, width=80, theme=THEME, highlight=False)
    _runner(console=console, progress=True).run(_suite(1), _hold())
    assert "nominal" in terminal.getvalue()
    assert "interval" in terminal.getvalue()


def test_recorded_metrics_match_the_schema_and_bad_numbers_are_refused() -> None:
    from benchtop_grade.episode import _metrics

    metrics = _metrics(
        {
            "path_length_m": 0.2,
            "joint_jerk": 1,
            "max_contact_force": 3.5,
            "final_object_error_m": 0.0,
            "collisions_with_obstacle": 2.0,
            "drops": 0,
            "wrong_object": 0.0,
            "route": 1.0,
            "min_distance_m": 0.01,
        },
        success=True,
        steps=30,
        fps=30.0,
    )
    assert metrics.time_to_success == 1.0
    assert metrics.path_length_m == 0.2
    assert metrics.drops == 0
    assert metrics.collisions_with_obstacle == 2
    assert metrics.wrong_object is False
    assert metrics.route == "left"
    other = _metrics({"route": -1.0, "wrong_object": 1, "drops": 1}, success=False, steps=2, fps=30)
    assert other.time_to_success is None
    assert other.route == "right"
    assert other.wrong_object is True
    refused = (
        ({"path_length_m": -0.1}, "negative"),
        ({"drops": 1.5}, "whole number"),
        ({"wrong_object": 2}, "0 or 1"),
        ({"route": 2.0}, "route"),
        ({"route": 0}, "none"),
        ({"drops": "many"}, "not a number"),
        ({"drops": True}, "not a number"),
        ({"path_length_m": float("nan")}, "not finite"),
    )
    for raw, match in refused:
        if match == "none":
            assert _metrics(raw, success=False, steps=1, fps=30.0).route == "none"
            continue
        with pytest.raises(SuiteRunnerError, match=match):
            _metrics(raw, success=False, steps=1, fps=30.0)


def test_progress_text_uses_glyphs_words_and_a_non_breaking_space() -> None:
    success = EpisodeRecord(
        seed=0,
        success=True,
        stage_reached="hold",
        steps=30,
        metrics=EpisodeMetrics(time_to_success=1.0),
    )
    line, style = format_episode(success)
    assert line.startswith("✓")
    assert "succeeded" in line
    assert "30\u00a0steps" in line
    assert style == "success"
    result = assemble_suite(_plan(), [success, _failure(1)])
    summary, summary_style = format_summary(result)
    assert summary.startswith("•")
    assert "1/2 succeeded" in summary
    assert "95%\u00a0Wilson interval" in summary
    assert summary_style == "accent"
    held = success.model_copy(update={"seed": 1})
    all_succeeded, all_style = format_summary(assemble_suite(_plan(), [success, held]))
    assert all_succeeded.startswith("✓")
    assert all_style == "success"
    none, none_style = format_summary(assemble_suite(_plan(), [_failure(0), _failure(1)]))
    assert none.startswith("✕")
    assert none_style == "error"
    stopped = format_stopped(Path("outputs/nominal.jsonl"), finished=1, remaining=2)
    assert stopped.startswith("▲")
    assert "outputs/nominal.jsonl" in stopped
    assert "skip finished seeds" in stopped
    assert "1\u00a0episodes" in stopped
    assert "Pass a checkpoint path" in format_stopped(None, finished=0, remaining=2)


def test_colour_settings_match_the_cli() -> None:
    from benchtop_grade.progress import STATUS_GLYPHS

    assert {name: str(style) for name, style in THEME.styles.items()} == {
        name: str(style) for name, style in LAB_THEME.styles.items()
    }
    assert dict(STATUS_GLYPHS) == dict(LAB_GLYPHS)
    environments: list[dict[str, str]] = [
        {},
        {"NO_COLOR": "1"},
        {"NO_COLOR": "1", "FORCE_COLOR": "1"},
        {"FORCE_COLOR": "1"},
        {"FORCE_COLOR": "0"},
        {"FORCE_COLOR": "false"},
        {"FORCE_COLOR": ""},
        {"FORCE_COLOR": "  "},
    ]
    for env in environments:
        grade = colour_settings(env)
        lab = lab_colour(env)
        assert (grade.no_color, grade.force_terminal) == (lab.no_color, lab.force_terminal)


def test_a_torn_tail_is_truncated_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "run.jsonl"
    Checkpoint(_plan(), path).append(_failure(0))
    original = path.read_bytes()
    assert original.endswith(b"\n")
    path.write_bytes(original + b'{"seed":')

    def refuse_rewrite(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("checkpoint repair rewrote the file")

    monkeypatch.setattr(Path, "write_text", refuse_rewrite)
    monkeypatch.setattr(Path, "write_bytes", refuse_rewrite)
    reloaded = Checkpoint(_plan(), path)
    assert [episode.seed for episode in reloaded.ordered()] == [0]
    assert path.read_bytes() == original


def test_a_checkpoint_repair_that_cannot_sync_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.jsonl"
    Checkpoint(_plan(), path).append(_failure(0))
    path.write_bytes(path.read_bytes() + b'{"seed":')

    def fail_sync(_fd: int) -> None:
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(SuiteRunnerError, match="Could not repair checkpoint"):
        Checkpoint(_plan(), path)


def test_a_task_bug_stops_the_suite_and_close_cannot_hide_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_env: object, _action: object) -> object:
        raise ValueError("Task 'reach': evaluate() reported stage 'nope', which is not in this task.")

    def close_boom(_adapter: object) -> None:
        raise RuntimeError("close failed")

    monkeypatch.setattr(BenchtopEnv, "step", boom)
    monkeypatch.setattr(CallableAdapter, "close", close_boom)
    path = tmp_path / "run.jsonl"
    with pytest.raises(SuiteRunnerError, match="stage 'nope'"):
        _runner().run(_suite(2), _hold(), checkpoint=path)
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert text.count("\n") == 1
    assert "nope" not in text


def _refuse(_obs: object, _info: object) -> np.ndarray:
    raise PolicyActError(
        "The policy refused to act.",
        cause="It was built to fail this episode.",
        fix="Use a policy that returns six joint targets.",
    )


def test_force_color_on_a_pipe_stays_one_line_per_episode() -> None:
    stream = io.StringIO()
    console = make_console(stream, env={"FORCE_COLOR": "1"})
    adapter = CallableAdapter.from_callable(_refuse, ref="refuse")
    _runner(console=console, progress=True).run(_suite(1), adapter)
    text = stream.getvalue()
    assert "\x1b[?25" not in text
    assert "\r" not in text
    assert "failed" in text
    assert "\u00a0steps" in text


class _Tty(io.StringIO):
    """A buffer that claims to be a terminal, so the suite runner draws a live bar."""

    def isatty(self) -> bool:
        return True


def test_a_finished_bar_uses_the_success_style() -> None:
    stream = _Tty()
    console = make_console(stream, env={})
    _runner(console=console, progress=True).run(_suite(1), _hold())
    text = stream.getvalue()
    assert "38;2;114;156;31" not in text
    assert "succeeded" in text
    assert "failed" in text
