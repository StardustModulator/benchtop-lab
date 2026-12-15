# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`RehearsalOperator` forwards every question to the person and only moves the simulated arms on a yes."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from benchtop_real.calib import REFERENCE_POSES, PoseStep, RehearsalOperator, open_rehearsal
from benchtop_real.calib.rehearsal import REST_POSE, Rehearsal


@dataclass
class Person:
    answer: bool = True
    checklists: list[tuple[str, ...]] = field(default_factory=list)
    poses: list[PoseStep] = field(default_factory=list)
    supported: int = 0

    def checklist(self, items: Sequence[str]) -> bool:
        self.checklists.append(tuple(items))
        return self.answer

    def pose(self, step: PoseStep) -> bool:
        self.poses.append(step)
        return self.answer

    def support_arm(self) -> None:
        self.supported += 1


@pytest.fixture
def rehearsal(tmp_path: Path) -> Rehearsal:
    return open_rehearsal(tmp_path, allow_motion=False, seed=7)[2]


def _step(mode: str) -> PoseStep:
    target = next(pose for pose in REFERENCE_POSES if not np.allclose(pose.target, REST_POSE))
    return PoseStep(index=1, total=len(REFERENCE_POSES), pose=target, mode=mode)  # type: ignore[arg-type]


@pytest.mark.parametrize("answer", [True, False])
def test_checklist_and_support_are_the_persons_answers(rehearsal: Rehearsal, answer: bool) -> None:
    person = Person(answer=answer)
    operator = RehearsalOperator(person, rehearsal)
    assert operator.checklist(["a", "b"]) is answer
    operator.support_arm()
    assert person.checklists == [("a", "b")]
    assert person.supported == 1


@pytest.mark.parametrize("mode", ["passive", "active"])
def test_a_declined_pose_leaves_both_arms_where_they_were(rehearsal: Rehearsal, mode: str) -> None:
    before = (list(rehearsal.follower_bus.pose), list(rehearsal.leader_bus.pose))
    operator = RehearsalOperator(Person(answer=False), rehearsal)
    assert operator.pose(_step(mode)) is False
    assert (list(rehearsal.follower_bus.pose), list(rehearsal.leader_bus.pose)) == before


def test_a_passive_pose_puts_both_arms_near_the_target(rehearsal: Rehearsal) -> None:
    step = _step("passive")
    assert RehearsalOperator(Person(), rehearsal).pose(step) is True
    np.testing.assert_allclose(rehearsal.follower_bus.pose, step.pose.target, atol=2.0)
    np.testing.assert_allclose(rehearsal.leader_bus.pose, step.pose.target, atol=2.0)


def test_an_active_pose_matches_the_leader_to_the_follower_without_moving_it(rehearsal: Rehearsal) -> None:
    follower_before = list(rehearsal.follower_bus.pose)
    step = _step("active")
    assert RehearsalOperator(Person(), rehearsal).pose(step) is True
    assert list(rehearsal.follower_bus.pose) == follower_before
    np.testing.assert_allclose(rehearsal.leader_bus.pose, follower_before, atol=2.0)
    assert not np.allclose(rehearsal.leader_bus.pose, step.pose.target, atol=2.0)
