# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Hold windows and the ordered stage machine."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchtop_sim.stages import HoldWindow, StageMachine

STAGES = ("reach", "grasp", "transport", "place", "release")


def test_a_hold_window_needs_consecutive_updates() -> None:
    hold = HoldWindow(3)
    assert [hold.update(ok) for ok in (True, True, True, True)] == [False, False, True, True]
    assert (hold.count, hold.done) == (4, True)
    assert not hold.update(False)
    assert hold.count == 0
    hold.update(True)
    hold.reset()
    assert (hold.count, hold.done) == (0, False)


def test_a_one_step_window_is_the_condition_itself() -> None:
    hold = HoldWindow(1)
    assert [hold.update(ok) for ok in (False, True, False, True)] == [False, True, False, True]


@settings(derandomize=True, max_examples=100)
@given(st.lists(st.booleans(), max_size=40), st.integers(min_value=1, max_value=6))
def test_hold_window_matches_a_trailing_run_count(conditions: list[bool], steps: int) -> None:
    hold = HoldWindow(steps)
    for index, condition in enumerate(conditions):
        run = 0
        for earlier in reversed(conditions[: index + 1]):
            if not earlier:
                break
            run += 1
        assert hold.update(condition) is (run >= steps)
        assert hold.count == run


@pytest.mark.parametrize("steps", [0, -1, 2.0, True, None])
def test_hold_window_rejects_bad_lengths(steps: object) -> None:
    with pytest.raises(ValueError, match="positive whole number"):
        HoldWindow(steps)  # type: ignore[arg-type]


def test_stages_advance_in_order_only() -> None:
    machine = StageMachine(STAGES)
    assert (machine.stage, machine.index, machine.done) == (None, -1, False)
    # Everything after "grasp" holds, but "grasp" was never reached: e.g. a cube knocked into the bin.
    assert machine.update({"reach": True, "transport": True, "place": True, "release": True}) == "reach"
    assert machine.update({"place": True, "release": True}) == "reach"
    assert not machine.reached("place")


def test_several_stages_can_be_reached_in_one_step() -> None:
    machine = StageMachine(STAGES)
    assert machine.update(dict.fromkeys(STAGES, True)) == "release"
    assert machine.done
    assert dict(machine.reached_at) == dict.fromkeys(STAGES, 1)


def test_reached_stages_are_kept_when_their_condition_stops_holding() -> None:
    machine = StageMachine(STAGES)
    machine.update({"reach": True})
    machine.update({"reach": True, "grasp": True})
    assert machine.update({}) == "grasp"  # the cube was dropped: the stage stays, the task flags the drop
    assert machine.update({"transport": True}) == "transport"
    assert dict(machine.reached_at) == {"reach": 1, "grasp": 2, "transport": 4}
    assert machine.reached("grasp")
    assert machine.index == 2


def test_reset_forgets_progress_and_step_numbers() -> None:
    machine = StageMachine(STAGES)
    machine.update({"reach": True})
    machine.update({"grasp": True})
    machine.reset()
    assert (machine.stage, dict(machine.reached_at)) == (None, {})
    machine.update({})
    assert machine.update({"reach": True}) == "reach"
    assert machine.reached_at["reach"] == 2


def test_reached_at_cannot_be_changed_from_outside() -> None:
    machine = StageMachine(STAGES)
    machine.update({"reach": True})
    with pytest.raises(TypeError):
        machine.reached_at["grasp"] = 1  # type: ignore[index]


def test_unknown_stage_names_are_reported() -> None:
    machine = StageMachine(STAGES)
    with pytest.raises(ValueError, match=r"unknown stage\(s\) \['grasped'\]"):
        machine.update({"reach": True, "grasped": True})
    assert machine.stage is None  # the bad update changed nothing
    with pytest.raises(ValueError, match="unknown stage"):
        machine.reached("lift")


@pytest.mark.parametrize(
    ("stages", "message"),
    [
        ((), "non-empty"),
        (("reach", ""), "non-empty"),
        (("reach", 3), "non-empty"),
        (("reach", "grasp", "reach"), "twice"),
    ],
)
def test_stage_lists_are_validated(stages: tuple[object, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        StageMachine(stages)  # type: ignore[arg-type]


def test_stages_accept_any_iterable() -> None:
    assert StageMachine(iter(["a", "b"])).stages == ("a", "b")
