# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Policy adapters: import path, expert, replay, and the errors they raise."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from benchtop_grade.adapters import (
    CallableAdapter,
    ExpertAdapter,
    ReplayAdapter,
    hold_position,
)
from benchtop_grade.errors import PolicyActError, SuiteRunnerError

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from benchtop_sim.env import BenchtopEnv

HOME = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0], dtype=np.float32)


def _bind(adapter: CallableAdapter | ReplayAdapter) -> None:
    """Bind without an environment. These adapters do not read it."""
    adapter.bind(cast("BenchtopEnv", object()))


def test_hold_position_copies_the_measured_joints() -> None:
    action = hold_position({"agent_pos": HOME}, {"seed": 0})
    assert action.shape == (6,)
    assert action.dtype == np.float32
    assert np.array_equal(action, HOME)
    action[0] = 1.0
    again = hold_position({"agent_pos": HOME}, {"seed": 0})
    assert again[0] == 0.0
    with pytest.raises(PolicyActError, match="agent_pos"):
        hold_position({}, {"seed": 0})


def test_callable_import_and_signatures() -> None:
    imported = CallableAdapter("benchtop_grade.adapters:hold_position")
    _bind(imported)
    action = imported.act({"agent_pos": HOME.tolist()}, {"seed": 1})
    assert np.array_equal(action, HOME)

    def obs_only(obs: Mapping[str, object]) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
        return np.asarray(obs["agent_pos"], dtype=np.float32)

    def star(*args: object) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
        assert len(args) == 2
        return HOME.copy()

    for fn in (obs_only, star):
        adapter = CallableAdapter.from_callable(fn, ref="local")
        _bind(adapter)
        assert adapter.act({"agent_pos": HOME}, {"seed": 0}).shape == (6,)


def test_callable_class_reset_and_one_argument_act() -> None:
    class Policy:
        def __init__(self) -> None:
            self.seed: int | None = None

        def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
            seed = info["seed"]
            assert isinstance(seed, int)
            self.seed = seed

        def act(self, obs: Mapping[str, object]) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
            del obs
            assert self.seed == 4
            return HOME.copy()

    adapter = CallableAdapter.from_callable(Policy(), ref="policy")
    _bind(adapter)
    adapter.reset({}, {"seed": 4})
    assert np.array_equal(adapter.act({}, {"seed": 4}), HOME)


def test_callable_rejects_a_bad_action_and_a_live_callable_pool() -> None:
    adapter = CallableAdapter.from_callable(lambda obs, info: np.zeros(3), ref="short")
    _bind(adapter)
    with pytest.raises(PolicyActError, match="six finite"):
        adapter.act({}, {})
    nan = CallableAdapter.from_callable(lambda obs, info: np.full(6, np.nan), ref="nan")
    _bind(nan)
    with pytest.raises(PolicyActError, match="finite"):
        nan.act({}, {})
    live = CallableAdapter.from_callable(hold_position, ref="hold")
    live.ensure_workers(1)
    with pytest.raises(SuiteRunnerError, match="from_callable"):
        live.ensure_workers(2)
    with pytest.raises(SuiteRunnerError, match="function"):
        CallableAdapter.from_callable(object(), ref="nope")


def test_callable_target_must_import_and_construct() -> None:
    with pytest.raises(SuiteRunnerError, match="module:object"):
        CallableAdapter("not a path")
    missing = CallableAdapter("no.such.module:function")
    with pytest.raises(SuiteRunnerError, match="import"):
        _bind(missing)
    needs_args = CallableAdapter("benchtop_grade.errors:SuiteRunnerError")
    with pytest.raises(SuiteRunnerError, match="no arguments"):
        _bind(needs_args)
    no_act = CallableAdapter("pathlib:Path")
    with pytest.raises(SuiteRunnerError, match="act"):
        _bind(no_act)


def test_expert_names_its_task_and_refuses_a_different_one() -> None:
    with pytest.raises(SuiteRunnerError, match="reach"):
        ExpertAdapter(" ")
    free = ExpertAdapter()
    assert free.describe("reach") == ("expert", "reach")
    assert free.ref == "reach"
    assert free.needs_environment_state is True
    with pytest.raises(SuiteRunnerError, match="push"):
        ExpertAdapter("push").describe("reach")


def test_replay_holds_or_fails_when_the_recording_ends() -> None:
    row = HOME.reshape(1, 6)
    hold = ReplayAdapter({0: row}, ref="replay", pad="hold")
    _bind(hold)
    hold.reset({}, {"seed": 0})
    assert np.array_equal(hold.act({}, {}), HOME)
    assert np.array_equal(hold.act({}, {}), HOME)
    failed = ReplayAdapter({0: row}, pad="error")
    _bind(failed)
    failed.reset({}, {"seed": 0})
    failed.act({}, {})
    with pytest.raises(PolicyActError, match="recording"):
        failed.act({}, {})
    assert failed.missing_seeds([0, 2, 1]) == [2, 1]
    with pytest.raises(PolicyActError, match="seed"):
        failed.reset({}, {})
    with pytest.raises(PolicyActError, match="seed 3"):
        failed.reset({}, {"seed": 3})


def test_replay_from_path_reads_npz_and_npy_without_pickle(tmp_path: Path) -> None:
    archive = tmp_path / "episodes.npz"
    np.savez(archive, **{"0": np.stack([HOME, HOME])})  # type: ignore[arg-type]
    loaded = ReplayAdapter.from_path(archive)
    assert loaded.ref == "episodes.npz"
    assert loaded.missing_seeds([0]) == []
    _bind(loaded)
    loaded.reset({}, {"seed": 0})
    assert np.array_equal(loaded.act({}, {}), HOME)

    directory = tmp_path / "recs"
    directory.mkdir()
    np.save(directory / "1.npy", np.stack([HOME]))
    (directory / ".hidden").write_text("ignored", encoding="utf-8")
    from_dir = ReplayAdapter.from_path(directory, ref="recs")
    assert from_dir.missing_seeds([0, 1]) == [0]
    (directory / "notes.txt").write_text("no", encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match=r"notes\.txt"):
        ReplayAdapter.from_path(directory)
    bare = tmp_path / "only"
    bare.mkdir()
    np.save(bare / "00.npy", np.stack([HOME]))
    with pytest.raises(SuiteRunnerError, match="00"):
        ReplayAdapter.from_path(bare)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SuiteRunnerError, match=r"no \.npy"):
        ReplayAdapter.from_path(empty)
    with pytest.raises(SuiteRunnerError, match="does not exist"):
        ReplayAdapter.from_path(tmp_path / "missing.npz")
    text = tmp_path / "episodes.txt"
    text.write_text("no", encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match=r"\.npz"):
        ReplayAdapter.from_path(text)


def test_replay_refuses_an_absolute_ref_and_roundtrips_through_pickle() -> None:
    with pytest.raises(SuiteRunnerError, match="absolute"):
        ReplayAdapter({0: HOME.reshape(1, 6)}, ref="/episodes.npz")
    with pytest.raises(SuiteRunnerError, match="absolute"):
        ReplayAdapter({0: HOME.reshape(1, 6)}, ref="C:/episodes.npz")
    original = ReplayAdapter({0: np.stack([HOME, HOME])}, ref="episodes.npz", pad="hold")
    restored = pickle.loads(pickle.dumps(original))  # noqa: S301 (our own adapter)
    assert isinstance(restored, ReplayAdapter)
    _bind(restored)
    restored.reset({}, {"seed": 0})
    assert np.array_equal(restored.act({}, {}), HOME)
    assert np.array_equal(restored.act({}, {}), HOME)
    state = original.__getstate__()
    state["pad"] = "clip"
    with pytest.raises(SuiteRunnerError, match="restore"):
        restored.__setstate__(state)
    state["pad"] = "hold"
    state["episodes"] = [HOME]
    with pytest.raises(SuiteRunnerError, match="restore"):
        restored.__setstate__(state)


def test_errors_survive_pickle() -> None:
    error = SuiteRunnerError("The suite stopped.", cause="A worker died.", fix="Rerun with workers=1.")
    restored = pickle.loads(pickle.dumps(error))  # noqa: S301 (our own error)
    assert isinstance(restored, SuiteRunnerError)
    assert restored.what == error.what
    assert restored.cause == error.cause
    assert restored.fix == error.fix
    assert str(restored) == str(error)
    policy = PolicyActError("No action.", cause="The policy raised.", fix="Fix the policy.")
    again = pickle.loads(pickle.dumps(policy))  # noqa: S301 (our own error)
    assert isinstance(again, PolicyActError)
    assert again.what == policy.what
