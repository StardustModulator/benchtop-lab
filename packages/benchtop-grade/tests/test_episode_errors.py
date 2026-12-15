# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Error paths of `benchtop_grade.episode`: every refusal names the problem instead of crashing later."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

import benchtop_grade.episode as episode_module
from benchtop_grade.adapters import CallableAdapter
from benchtop_grade.checkpoint import RunPlan
from benchtop_grade.episode import (
    assemble_suite,
    build_env,
    resolved_config,
    run_episode,
    stage_funnel,
    suite_seeds,
)
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import EpisodeRecord, PerturbationSpec
from benchtop_sim.env import EnvConfig
from benchtop_sim.splits import SeedSplits
from benchtop_sim.tasks.sort import SortTask

if TYPE_CHECKING:
    from collections.abc import Mapping

SALT = "p3-2026"


def _config(**overrides: object) -> EnvConfig:
    values: dict[str, object] = {"cameras": (), "episode_length": 2}
    values.update(overrides)
    return EnvConfig(**values)  # type: ignore[arg-type]


def _plan(seeds: list[int]) -> RunPlan:
    return RunPlan(
        suite_id="nominal",
        task="reach",
        split="train",
        region="in_distribution",
        exam_salt=SALT,
        seeds=seeds,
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


def _fake_env(**overrides: object) -> Any:
    values: dict[str, object] = {"stage": "hold", "task_description": "", "elapsed_steps": 3, "fps": 30.0}
    values.update(overrides)
    return SimpleNamespace(**values)


class _SpyCapture:
    """Records which `EpisodeCapture` hooks the runner called."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def start(self, env: object, seed: int) -> None:
        self.calls.append("start")

    def frame(self, env: object) -> None:
        self.calls.append("frame")

    def finish(self, *, success: bool) -> str | None:
        self.calls.append("finish")
        return None

    def abort(self) -> None:
        self.calls.append("abort")


# --- suite_seeds -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, -3, 2.0, "3", None])
def test_suite_seeds_refuses_a_count_that_is_not_a_positive_int(n: object) -> None:
    with pytest.raises(SuiteRunnerError, match="at least one episode"):
        suite_seeds("train", "reach", n, SALT)  # type: ignore[arg-type]


def test_suite_seeds_refuses_more_seeds_than_the_split_ships() -> None:
    size = len(SeedSplits().train("reach"))
    assert suite_seeds("train", "reach", size, SALT)[-1] == size - 1
    with pytest.raises(SuiteRunnerError, match=f"has {size} seeds and the suite asks for {size + 1}") as info:
        suite_seeds("train", "reach", size + 1, SALT)
    assert f"{size} or fewer" in str(info.value.fix)


def test_suite_seeds_wraps_an_empty_task_name() -> None:
    with pytest.raises(SuiteRunnerError, match="Could not draw val seeds for task ''"):
        suite_seeds("val", "", 1, SALT)
    with pytest.raises(SuiteRunnerError, match=r"Could not draw exam seeds for task .reach.: .*1_000_000"):
        suite_seeds("exam", "reach", 10_000_000, SALT)


@pytest.mark.parametrize("salt", ["", "   ", " p3", "p3 ", 7, None])
def test_suite_seeds_refuses_an_unusable_salt(salt: object) -> None:
    with pytest.raises(SuiteRunnerError, match="exam_salt must be a non-empty string"):
        suite_seeds("train", "reach", 1, salt)  # type: ignore[arg-type]


def test_a_salt_of_exactly_200_characters_is_accepted() -> None:
    assert suite_seeds("train", "reach", 1, "s" * 200) == [0]


# --- resolved_config ---------------------------------------------------------------------------------------


def test_resolved_config_fills_the_task_length_and_keeps_an_explicit_one() -> None:
    filled = resolved_config(
        EnvConfig(cameras=()), region="extrapolation", task="reach", environment_state=False
    )
    assert filled.region == "extrapolation"
    assert isinstance(filled.episode_length, int)
    assert filled.episode_length > 0
    kept = resolved_config(
        _config(episode_length=7), region="in_distribution", task="reach", environment_state=False
    )
    assert kept.episode_length == 7
    assert kept.environment_state is False


def test_resolved_config_forces_state_on_but_never_off() -> None:
    on = resolved_config(_config(), region="in_distribution", task="reach", environment_state=True)
    assert on.environment_state is True
    kept = resolved_config(
        _config(environment_state=True), region="in_distribution", task="reach", environment_state=False
    )
    assert kept.environment_state is True


def test_resolved_config_refuses_a_base_that_is_not_an_env_config() -> None:
    with pytest.raises(SuiteRunnerError, match="env_config must be an EnvConfig, got dict"):
        resolved_config({"cameras": ()}, region="in_distribution", task="reach", environment_state=False)  # type: ignore[arg-type]


def test_resolved_config_refuses_an_unknown_region() -> None:
    with pytest.raises(SuiteRunnerError, match="Unknown region 'moon'"):
        resolved_config(_config(), region="moon", task="reach", environment_state=False)


def test_resolved_config_lists_the_tasks_for_an_unknown_one() -> None:
    with pytest.raises(SuiteRunnerError) as info:
        resolved_config(
            EnvConfig(cameras=()), region="in_distribution", task="juggle", environment_state=False
        )
    assert "reach" in str(info.value.fix)


# --- build_env ---------------------------------------------------------------------------------------------


def test_build_env_words_sort_with_the_requested_instruction_set() -> None:
    env = build_env("sort", _config(), None, instructions="held_out")
    try:
        assert isinstance(env.task_def, SortTask)
        assert env.task_def.instructions == "held_out"
    finally:
        env.close()


@pytest.mark.parametrize(
    ("task", "instructions", "match"),
    [
        ("reach", "train", "only the sort task has instruction sets"),
        ("sort", "paraphrase", "unknown instruction set 'paraphrase'"),
    ],
)
def test_build_env_refuses_a_bad_instruction_set(task: str, instructions: str, match: str) -> None:
    with pytest.raises(SuiteRunnerError, match=match):
        build_env(task, _config(), None, instructions=instructions)


def test_build_env_wraps_an_unbuildable_perturbation(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken:
        def __init__(self, family: str, severity: int) -> None:
            raise ValueError(f"no {family} at {severity}")

    monkeypatch.setattr(episode_module, "SimPerturbationSpec", Broken)
    with pytest.raises(SuiteRunnerError, match=r"Could not build perturbation lighting:2: no lighting at 2"):
        build_env("reach", _config(), PerturbationSpec(family="lighting", severity=2))


def test_build_env_wraps_an_unknown_camera() -> None:
    with pytest.raises(SuiteRunnerError, match="Could not build the 'reach' environment") as info:
        build_env("reach", _config(cameras=("ceiling",)), None)
    assert "front and wrist" in str(info.value.fix)


# --- stage_funnel and assemble_suite -----------------------------------------------------------------------


def test_stage_funnel_refuses_a_stage_listed_twice() -> None:
    with pytest.raises(SuiteRunnerError, match="names a stage twice"):
        stage_funnel(("reach", "reach"), [])


def test_stage_funnel_counts_zero_rows_and_skips_episodes_with_no_stage() -> None:
    episodes = [
        EpisodeRecord(seed=0, success=False, stage_reached=None, steps=1),
        EpisodeRecord(seed=1, success=False, stage_reached="hold", steps=1),
    ]
    rows = stage_funnel(("reach", "hold", "place"), episodes)
    assert [(row.stage, row.entered) for row in rows] == [("reach", 1), ("hold", 1), ("place", 0)]


def test_assemble_suite_refuses_a_seed_recorded_twice() -> None:
    twice = [EpisodeRecord(seed=0, success=False, stage_reached=None, steps=2)] * 2
    with pytest.raises(SuiteRunnerError, match="Seed 0 was recorded twice"):
        assemble_suite(_plan([0]), twice)


def test_assemble_suite_names_missing_and_unexpected_seeds() -> None:
    records = [EpisodeRecord(seed=seed, success=False, stage_reached=None, steps=2) for seed in (0, 9)]
    with pytest.raises(SuiteRunnerError, match=r"missing seeds \[1\], unexpected \[9\]") as info:
        assemble_suite(_plan([0, 1]), records)
    assert "Resume the checkpoint" in str(info.value.fix)


# --- _record -----------------------------------------------------------------------------------------------


def _record(env: object, info: Mapping[str, object] | None = None, **kwargs: Any) -> EpisodeRecord:
    options: dict[str, Any] = {"seed": 4, "success": True, "stages": ("reach", "hold")}
    options.update(kwargs)
    return episode_module._record(env, info or {}, **options)  # type: ignore[arg-type]


def test_record_of_a_success_stores_time_to_success_and_the_last_stage() -> None:
    record = _record(_fake_env(task_description="  reach the target  "))
    assert record.stage_reached == "hold"
    assert record.instruction == "reach the target"
    assert record.metrics.time_to_success == pytest.approx(3 / 30)
    assert record.named_object is None


def test_record_refuses_a_success_with_no_stage() -> None:
    with pytest.raises(SuiteRunnerError, match="Episode 4 succeeded but reached no stage"):
        _record(_fake_env(stage=""))


def test_record_refuses_a_success_short_of_the_last_stage() -> None:
    with pytest.raises(SuiteRunnerError, match="succeeded at stage 'reach', not the last stage 'hold'"):
        _record(_fake_env(stage="reach"))


def test_record_of_a_failure_may_stop_at_any_stage() -> None:
    record = _record(_fake_env(stage="reach"), success=False)
    assert record.stage_reached == "reach"
    assert record.metrics.time_to_success is None


def test_record_refuses_metrics_that_are_not_a_mapping() -> None:
    with pytest.raises(SuiteRunnerError, match=r"info\['metrics'\] is a list, not a mapping"):
        _record(_fake_env(), {"metrics": [1.0]})


def test_record_refuses_a_metric_name_the_schema_rejects() -> None:
    with pytest.raises(SuiteRunnerError, match="metrics the results schema rejected"):
        _record(_fake_env(), {"metrics": {"Not An-Id_in_box": 1}}, success=False)


def test_record_refuses_an_instruction_over_500_characters() -> None:
    with pytest.raises(SuiteRunnerError, match="instruction is 501 characters"):
        _record(_fake_env(task_description="x" * 501))


def test_record_refuses_a_video_path_the_schema_rejects() -> None:
    with pytest.raises(SuiteRunnerError, match="record the results schema rejected"):
        _record(_fake_env(), video="/etc/passwd")


def test_record_names_the_colour_a_sort_instruction_asks_for() -> None:
    env = _fake_env(task_description="Put the red cube in the box.")
    record = _record(env, {"metrics": {"red_in_box": 1, "blue_in_box": 0}})
    assert record.metrics.objects_in_box == ["red"]
    assert record.named_object == "red"


@pytest.mark.parametrize("text", ["", "Put the cube in the box.", "Put the red and blue cubes in the box."])
def test_record_refuses_box_contents_without_exactly_one_named_colour(text: str) -> None:
    with pytest.raises(SuiteRunnerError, match="does not name exactly one cube"):
        _record(_fake_env(task_description=text), {"metrics": {"red_in_box": 0}}, success=False)


# --- run_episode -------------------------------------------------------------------------------------------


def _hold(env: object) -> CallableAdapter:
    adapter = CallableAdapter("benchtop_grade.adapters:hold_position")
    adapter.bind(env)  # type: ignore[arg-type]
    return adapter


def test_run_episode_wraps_a_seed_the_environment_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    env = build_env("reach", _config(), None)

    def reject(*, seed: int) -> object:
        raise ValueError("seed out of range")

    monkeypatch.setattr(env, "reset", reject)
    try:
        with pytest.raises(SuiteRunnerError, match="Could not reset seed 5: seed out of range"):
            run_episode(env, _hold(env), 5, ("reach", "hold"))
    finally:
        env.close()


def test_run_episode_aborts_the_capture_when_the_policy_crashes() -> None:
    env = build_env("reach", _config(), None)
    capture = _SpyCapture()

    class Crash:
        def reset(self, obs: object, info: object) -> None:
            pass

        def act(self, obs: object, info: object) -> object:
            raise RuntimeError("bug in the policy")

    try:
        with pytest.raises(RuntimeError, match="bug in the policy"):
            run_episode(env, Crash(), 0, ("reach", "hold"), capture=capture)  # type: ignore[arg-type]
    finally:
        env.close()
    assert capture.calls == ["start", "abort"]


def test_run_episode_wraps_a_classifier_error_and_aborts_the_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(trace: object) -> object:
        raise ValueError("no failure profile")

    monkeypatch.setattr(episode_module, "classify", broken)
    env = build_env("reach", _config(), None)
    capture = _SpyCapture()
    try:
        with pytest.raises(SuiteRunnerError, match="Could not classify episode 0: no failure profile"):
            run_episode(env, _hold(env), 0, ("reach", "hold"), capture=capture)  # type: ignore[arg-type]
    finally:
        env.close()
    assert capture.calls[0] == "start"
    assert capture.calls[-1] == "abort"
    assert "finish" not in capture.calls


def test_run_episode_aborts_the_capture_on_an_unexpected_finish_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(trace: object) -> object:
        raise KeyError("profile")

    monkeypatch.setattr(episode_module, "classify", broken)
    env = build_env("reach", _config(), None)
    capture = _SpyCapture()
    try:
        with pytest.raises(KeyError, match="profile"):
            run_episode(env, _hold(env), 0, ("reach", "hold"), capture=capture)  # type: ignore[arg-type]
    finally:
        env.close()
    assert capture.calls[-1] == "abort"


def test_run_episode_films_every_step_and_finishes_the_capture() -> None:
    env = build_env("reach", _config(), None)
    capture = _SpyCapture()
    try:
        record = run_episode(env, _hold(env), 0, ("reach", "hold"), capture=capture)  # type: ignore[arg-type]
    finally:
        env.close()
    assert record.steps == 2
    assert capture.calls == ["start", "frame", "frame", "finish"]
