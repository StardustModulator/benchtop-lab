# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay and expert adapters refuse bad recordings and wrong environments before an episode runs."""

from __future__ import annotations

import pickle
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from benchtop_grade.adapters import ExpertAdapter, ReplayAdapter
from benchtop_grade.episode import build_env
from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_sim.env import EnvConfig

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_sim.env import BenchtopEnv

ROW = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0], dtype=np.float32)


# --- ReplayAdapter: construction ---------------------------------------------------------------------------


def test_replay_refuses_an_unknown_pad() -> None:
    with pytest.raises(SuiteRunnerError, match="pad must be 'hold' or 'error', got 'loop'"):
        ReplayAdapter({0: [ROW]}, pad="loop")  # type: ignore[arg-type]


def test_replay_refuses_no_recordings() -> None:
    with pytest.raises(SuiteRunnerError, match="needs at least one recording"):
        ReplayAdapter({})


@pytest.mark.parametrize("seed", [-1, True, "0", 1.0])
def test_replay_refuses_a_seed_that_is_not_a_natural_number(seed: object) -> None:
    with pytest.raises(SuiteRunnerError, match="Replay seeds must be integers >= 0"):
        ReplayAdapter({seed: [ROW]})  # type: ignore[dict-item]


def test_replay_accepts_numpy_integer_seeds() -> None:
    adapter = ReplayAdapter({np.int64(3): [ROW]})  # type: ignore[dict-item]
    assert adapter.missing_seeds([3, 4]) == [4]


def test_replay_refuses_a_recording_that_is_not_numeric() -> None:
    with pytest.raises(SuiteRunnerError, match="Recording for seed 0 is not a numeric array"):
        ReplayAdapter({0: [["a", "b", "c", "d", "e", "f"]]})


@pytest.mark.parametrize("actions", [np.zeros((0, 6)), np.zeros((3, 5)), np.zeros(6), np.zeros((2, 6, 1))])
def test_replay_refuses_a_recording_of_the_wrong_shape(actions: np.ndarray[Any, Any]) -> None:
    with pytest.raises(SuiteRunnerError, match=r"expected \(steps, 6\)"):
        ReplayAdapter({0: actions})


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_replay_refuses_a_non_finite_target(bad: float) -> None:
    actions = np.tile(ROW, (3, 1))
    actions[1, 2] = bad
    with pytest.raises(SuiteRunnerError, match="contains NaN or infinity"):
        ReplayAdapter({0: actions})


def test_replay_copies_the_recording() -> None:
    actions = np.tile(ROW, (2, 1))
    adapter = ReplayAdapter({0: actions})
    actions[:] = 0
    adapter.reset({}, {"seed": 0})
    assert np.array_equal(adapter.act({}, {}), ROW)


# --- ReplayAdapter: playing --------------------------------------------------------------------------------


def test_replay_act_before_reset_is_a_policy_failure() -> None:
    with pytest.raises(PolicyActError, match=r"act\(\) was called before reset\(\)"):
        ReplayAdapter({0: [ROW]}).act({}, {})


@pytest.mark.parametrize("seed", [None, "0", True])
def test_replay_reset_needs_an_integer_seed(seed: object) -> None:
    with pytest.raises(PolicyActError, match=r"needs info\['seed'\] to be an integer"):
        ReplayAdapter({0: [ROW]}).reset({}, {"seed": seed})


def test_replay_reset_of_an_unrecorded_seed_is_a_policy_failure() -> None:
    with pytest.raises(PolicyActError, match="No recording for seed 1"):
        ReplayAdapter({0: [ROW]}).reset({}, {"seed": 1})


def test_replay_restarts_its_recording_on_every_reset() -> None:
    second = ROW + 1
    adapter = ReplayAdapter({0: [ROW, second]}, pad="error")
    for _ in range(2):
        adapter.reset({}, {"seed": 0})
        assert np.array_equal(adapter.act({}, {}), ROW)
        assert np.array_equal(adapter.act({}, {}), second)
    with pytest.raises(PolicyActError):
        adapter.act({}, {})


# --- ReplayAdapter.from_path -------------------------------------------------------------------------------


def test_from_path_refuses_a_file_that_is_not_npz(tmp_path: Path) -> None:
    path = tmp_path / "episodes.csv"
    path.write_text("0,0,0,0,0,0\n", encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match=r"is not a \.npz file or a directory"):
        ReplayAdapter.from_path(path)


def test_from_path_refuses_a_corrupt_archive(tmp_path: Path) -> None:
    path = tmp_path / "episodes.npz"
    path.write_bytes(b"not a zip archive")
    with pytest.raises(SuiteRunnerError, match="Could not read replay archive"):
        ReplayAdapter.from_path(path)


def test_from_path_refuses_a_pickled_archive_member(tmp_path: Path) -> None:
    path = tmp_path / "episodes.npz"
    np.savez(path, **{"0": np.array([{"joint": 1}], dtype=object)})  # type: ignore[arg-type]
    with pytest.raises(SuiteRunnerError, match="Could not read replay archive"):
        ReplayAdapter.from_path(path)


@pytest.mark.parametrize("key", ["00", "-1", "seed0", "٣"])
def test_from_path_refuses_an_archive_key_that_is_not_a_seed(tmp_path: Path, key: str) -> None:
    path = tmp_path / "episodes.npz"
    np.savez(path, **{key: np.tile(ROW, (2, 1))})  # type: ignore[arg-type]
    with pytest.raises(SuiteRunnerError, match=f"Replay name {key!r}"):
        ReplayAdapter.from_path(path)


def test_from_path_refuses_a_corrupt_npy_in_a_directory(tmp_path: Path) -> None:
    (tmp_path / "0.npy").write_bytes(b"garbage")
    with pytest.raises(SuiteRunnerError, match=r"Could not read .*0\.npy"):
        ReplayAdapter.from_path(tmp_path)


def test_from_path_ignores_dotfiles_in_a_directory(tmp_path: Path) -> None:
    np.save(tmp_path / "2.npy", np.tile(ROW, (2, 1)))
    (tmp_path / ".DS_Store").write_bytes(b"")
    assert ReplayAdapter.from_path(tmp_path, ref="recs").missing_seeds([2]) == []


def test_from_path_records_a_relative_ref_and_hides_parent_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "work" / "recs"
    folder.mkdir(parents=True)
    np.savez(folder / "episodes.npz", **{"0": np.tile(ROW, (2, 1))})  # type: ignore[arg-type]
    monkeypatch.chdir(tmp_path / "work")
    assert ReplayAdapter.from_path("recs/episodes.npz").ref == "recs/episodes.npz"
    assert ReplayAdapter.from_path(folder / "episodes.npz").ref == "episodes.npz"
    monkeypatch.chdir(tmp_path / "work" / "recs")
    (tmp_path / "work" / "recs" / "inner").mkdir()
    monkeypatch.chdir(tmp_path / "work" / "recs" / "inner")
    assert ReplayAdapter.from_path("../episodes.npz").ref == "episodes.npz"


# --- ExpertAdapter -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ["", "  ", " reach", "reach\n"])
def test_expert_refuses_a_task_name_with_spaces_or_none_at_all(task: str) -> None:
    with pytest.raises(SuiteRunnerError, match="must be a task name such as 'reach'"):
        ExpertAdapter(task)


def test_expert_describe_refuses_another_task_and_follows_the_suite_without_one() -> None:
    with pytest.raises(SuiteRunnerError, match="built for task 'reach' but the suite runs 'push'"):
        ExpertAdapter("reach").describe("push")
    adapter = ExpertAdapter()
    assert adapter.ref == "expert"
    assert adapter.describe("push") == ("expert", "push")
    assert adapter.ref == "push"
    assert adapter.needs_environment_state is True


def test_expert_bind_refuses_an_environment_of_another_task() -> None:
    env = cast("BenchtopEnv", SimpleNamespace(task="push"))
    with pytest.raises(SuiteRunnerError, match=r"ExpertAdapter\('reach'\) was given a 'push' environment"):
        ExpertAdapter("reach").bind(env)


def test_expert_bind_explains_a_missing_environment_state() -> None:
    env = build_env("reach", EnvConfig(cameras=(), episode_length=2, environment_state=False), None)
    try:
        with pytest.raises(SuiteRunnerError) as info:
            ExpertAdapter("reach").bind(env)
    finally:
        env.close()
    assert "environment_state=True" in str(info.value.fix)


def test_expert_act_before_bind_is_refused() -> None:
    with pytest.raises(SuiteRunnerError, match="called before bind"):
        ExpertAdapter("reach").act({}, {})
    with pytest.raises(SuiteRunnerError, match="called before bind"):
        ExpertAdapter("reach").reset({}, {})


class _Broken:
    """An expert whose every call raises `error`."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def reset(self, obs: object, info: object) -> None:
        raise self.error

    def act(self, obs: object, info: object) -> object:
        raise self.error


def _with_expert(expert: object) -> ExpertAdapter:
    adapter = ExpertAdapter("reach")
    adapter._expert = expert  # type: ignore[assignment]
    return adapter


def test_expert_errors_become_policy_failures() -> None:
    adapter = _with_expert(_Broken(RuntimeError("waypoint out of reach")))
    with pytest.raises(PolicyActError, match="RuntimeError: waypoint out of reach"):
        adapter.reset({}, {})
    with pytest.raises(PolicyActError, match="RuntimeError: waypoint out of reach"):
        adapter.act({}, {})


@pytest.mark.parametrize(
    "error",
    [PolicyActError("p", cause="c", fix="f"), SuiteRunnerError("s", cause="c", fix="f")],
)
def test_expert_passes_grader_errors_through_unchanged(error: Exception) -> None:
    adapter = _with_expert(_Broken(error))
    with pytest.raises(type(error)) as reset_info:
        adapter.reset({}, {})
    assert reset_info.value is error
    with pytest.raises(type(error)) as act_info:
        adapter.act({}, {})
    assert act_info.value is error


def test_expert_act_refuses_a_non_finite_target() -> None:
    class NaN:
        def act(self, obs: object, info: object) -> object:
            return np.full(6, np.nan)

    with pytest.raises(PolicyActError):
        _with_expert(NaN()).act({}, {})


def test_expert_pickles_without_its_expert_and_close_drops_it() -> None:
    adapter = _with_expert(_Broken(RuntimeError()))
    restored = pickle.loads(pickle.dumps(adapter))  # noqa: S301  (round trip of our own object)
    assert (restored.task, restored.ref) == ("reach", "reach")
    with pytest.raises(SuiteRunnerError, match="called before bind"):
        restored.act({}, {})
    adapter.close()
    with pytest.raises(SuiteRunnerError, match="called before bind"):
        adapter.act({}, {})


def test_expert_setstate_falls_back_for_values_that_are_not_strings() -> None:
    adapter = ExpertAdapter.__new__(ExpertAdapter)
    adapter.__setstate__({"task": 3, "ref": None})
    assert adapter.task is None
    assert adapter.ref == "expert"
