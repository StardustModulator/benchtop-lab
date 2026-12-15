# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Behaviour of `fix_case.py`: each TODO undoes its fault on small made-up episodes (nothing is simulated).

These tests check the reference solution by default. To check your own work in the starter, run them from
the project folder with:

    P7_CHECK=starter uv run pytest tests/test_p7_fix.py -q

A TODO you have not done yet fails its tests with its hint. The tests check what each function does, not how
it is written, so any correct answer passes. Each fault is planted here the way `benchtop clinic generate`
plants it, and the fix must give the clean episode back.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
import pytest

if TYPE_CHECKING:
    from types import ModuleType

PROJECT: Final = Path(__file__).resolve().parents[1]
TARGET: Final = os.environ.get("P7_CHECK", "solution").strip() or "solution"
STATE, ACTION, ENV, SUCCESS = "observation.state", "action", "observation.environment_state", "next.success"
FRAMES: Final = 40


def _load() -> ModuleType:
    if TARGET not in {"solution", "starter"}:
        pytest.fail(f"P7_CHECK must be `starter` or `solution`, got {TARGET!r}.")
    spec = importlib.util.spec_from_file_location(f"p7_fix_{TARGET}", PROJECT / TARGET / "fix_case.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fix = _load()


def _clean() -> dict[str, npt.NDArray[np.float64]]:
    """A made-up episode: every joint moves smoothly, the gripper closes, success on the last frame."""
    t = np.linspace(0.0, 1.0, FRAMES)[:, None]
    state = np.hstack([10 * np.sin(3 * t + k) for k in range(5)] + [100 - 80 * t])
    action = np.hstack([10 * np.sin(3 * (t + 0.02) + k) for k in range(5)] + [100 - 80 * (t + 0.02)])
    env = np.hstack([np.full((FRAMES, 14), 0.1), np.tile([0.2, 0.0, 0.3], (FRAMES, 1)) + 0.05 * t])
    success = np.zeros((FRAMES, 1))
    success[-1] = 1.0
    return {STATE: state, ACTION: action, ENV: env, SUCCESS: success}


def _same(a: dict[str, npt.NDArray[np.float64]], b: dict[str, npt.NDArray[np.float64]]) -> None:
    assert a.keys() == b.keys()
    for name, values in a.items():
        np.testing.assert_allclose(values, b[name], atol=1e-9, err_msg=name)


def test_todo_1_undoes_a_calibration_offset_on_one_joint() -> None:
    clean = _clean()
    broken = {**clean, STATE: clean[STATE].copy(), ACTION: clean[ACTION].copy()}
    broken[STATE][:, 2] -= 15.0  # elbow_flex reads 15° low (D17: shifted by −15°)
    broken[ACTION][:, 2] -= 15.0
    fixed = fix.undo_calibration_offset(broken, "elbow_flex", -15.0)
    _same(fixed, clean)
    assert broken[STATE][0, 2] == pytest.approx(clean[STATE][0, 2] - 15.0)  # the input is left alone


def test_todo_2_pairs_each_state_with_its_own_action() -> None:
    clean = _clean()
    lag = 6
    late = np.concatenate([np.repeat(clean[ACTION][:1], lag, axis=0), clean[ACTION][:-lag]])
    fixed = fix.realign_actions({**clean, ACTION: late}, lag)
    expected = {name: values[: FRAMES - lag] for name, values in clean.items()}
    for name in (STATE, ACTION, ENV):
        np.testing.assert_allclose(fixed[name], expected[name], err_msg=name)
    assert {len(values) for values in fixed.values()} == {FRAMES - lag}


@pytest.mark.parametrize("wait", [0, 1, 45, 90])
def test_todo_3_trims_the_idle_start_and_keeps_one_still_frame(wait: int) -> None:
    clean = _clean()
    rows = np.concatenate([np.zeros(wait, np.intp), np.arange(FRAMES)])
    idle = {name: values[rows] for name, values in clean.items()}
    _same(fix.trim_idle_start(idle), clean)


def test_todo_3_leaves_an_episode_that_never_moves_alone() -> None:
    still = {name: np.repeat(values[:1], 5, axis=0) for name, values in _clean().items()}
    _same(fix.trim_idle_start(still), still)


def test_todo_4_doubles_the_frames_and_puts_the_kept_ones_back_in_place() -> None:
    clean = _clean()
    kept = {name: values[::2] for name, values in clean.items()}  # recorded at 15 fps
    fixed = fix.resample_to_30fps(kept)
    n = len(kept[STATE])
    assert {len(values) for values in fixed.values()} == {2 * n - 1}
    for name in (STATE, ACTION, ENV):
        np.testing.assert_allclose(fixed[name][::2], kept[name], err_msg=name)
        midpoint = (kept[name][:-1] + kept[name][1:]) / 2
        np.testing.assert_allclose(fixed[name][1::2], midpoint, err_msg=name)
        # close to the frames that were dropped: the motion is smooth
        np.testing.assert_allclose(fixed[name], clean[name][: 2 * n - 1], atol=0.2, err_msg=name)


def test_todo_5_puts_the_gripper_back_on_the_so101_convention() -> None:
    clean = _clean()
    flipped = {**clean}
    for name in (STATE, ACTION):
        values = clean[name].copy()
        values[:, 5] = 100.0 - values[:, 5]
        flipped[name] = values
    fixed = fix.unflip_gripper(flipped)
    _same(fixed, clean)
    assert fixed[STATE][-1, 5] < fixed[STATE][0, 5]  # the gripper falls as the jaws close


def test_todo_6_parks_the_tracker_and_touches_nothing_else() -> None:
    clean = _clean()
    parked = (0.25, -0.01, 0.12)
    fixed = fix.park_tracker(clean, slice(14, 17), parked)
    np.testing.assert_allclose(fixed[ENV][:, 14:17], np.tile(parked, (FRAMES, 1)))
    np.testing.assert_allclose(fixed[ENV][:, :14], clean[ENV][:, :14])
    for name in (STATE, ACTION, SUCCESS):
        np.testing.assert_allclose(fixed[name], clean[name])
    assert np.ptp(clean[ENV][:, 14]) > 0  # the input still follows the leader


@pytest.mark.parametrize("lag", [1, 6, FRAMES - 1])
def test_todo_2_works_for_any_lag_and_leaves_its_input_alone(lag: int) -> None:
    clean = _clean()
    late = np.concatenate([np.repeat(clean[ACTION][:1], lag, axis=0), clean[ACTION][:-lag]])
    broken = {**clean, ACTION: late}
    before = {name: values.copy() for name, values in broken.items()}
    fixed = fix.realign_actions(broken, lag)
    np.testing.assert_allclose(fixed[ACTION], clean[ACTION][: FRAMES - lag])
    np.testing.assert_allclose(fixed[STATE], clean[STATE][: FRAMES - lag])
    _same(broken, before)


def test_todos_5_and_6_leave_their_input_alone() -> None:
    clean = _clean()
    before = {name: values.copy() for name, values in clean.items()}
    fix.unflip_gripper(clean)
    fix.park_tracker(clean, slice(14, 17), (0.0, 0.0, 0.0))
    _same(clean, before)


def test_todo_4_keeps_a_single_frame() -> None:
    one = {name: values[:1] for name, values in _clean().items()}
    _same(fix.resample_to_30fps(one), one)


@pytest.mark.parametrize("fault", ["calibration-offset", "action-lag", "idle-start", "flipped-gripper"])
def test_each_fix_undoes_the_clinic_generators_own_planting(fault: str) -> None:
    """Faults planted by `benchtop clinic generate`'s own (private) planter, on a synthetic dataset."""
    from benchtop_data.synthetic import synthetic_dataset
    from benchtop_lab.clinic.build import _plant

    clean = synthetic_dataset(3, seed=5, success_labels=True)
    broken, planted = _plant(fault, clean, np.random.default_rng(7))
    fixes = {
        "calibration-offset": lambda c: fix.undo_calibration_offset(
            c, planted["joint"], planted["offset_deg"]
        ),
        "action-lag": lambda c: fix.realign_actions(c, int(planted["late_frames"])),
        "idle-start": fix.trim_idle_start,
        "flipped-gripper": fix.unflip_gripper,
    }
    for before, after in zip(clean.episodes, broken.episodes, strict=True):
        good = {name: np.asarray(v, np.float64) for name, v in before.values.items() if name != SUCCESS}
        bad = {name: np.asarray(v, np.float64) for name, v in after.values.items() if name != SUCCESS}
        fixed = fixes[fault](bad)
        if fault == "action-lag":
            lag = int(planted["late_frames"])
            good = {name: values[: len(values) - lag] for name, values in good.items()}
        if fault == "idle-start":
            good = fix.trim_idle_start(good)  # a demonstration may itself open with a still frame or two
        _same(fixed, good)


@pytest.mark.parametrize(("typed", "degrees"), [("-15", -15.0), ("\N{MINUS SIGN}15", -15.0), ("15°", 15.0)])
def test_the_offset_can_be_copied_from_the_doctor(typed: str, degrees: float) -> None:
    assert fix._degrees(typed) == degrees
