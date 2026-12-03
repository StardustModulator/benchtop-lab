# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The task contract value types, the `Task` defaults and the `ProbeTask` test task."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import pytest

from benchtop_sim.so101 import HOME
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.testing import PROBE_CUBE, ProbeTask
from benchtop_sim.units import lerobot_to_ctrl

if TYPE_CHECKING:
    from benchtop_sim.scene import SceneSpec


def test_object_pose_normalises_to_float_tuples() -> None:
    pose = ObjectPose([0, 0.1, 0.2], [1, 0, 0, 0])  # type: ignore[arg-type]
    assert pose.pos == (0.0, 0.1, 0.2)
    assert pose.quat == (1.0, 0.0, 0.0, 0.0)
    assert hash(pose) == hash(ObjectPose((0.0, 0.1, 0.2)))


@pytest.mark.parametrize(
    ("pos", "quat", "match"),
    [
        ((0.0, 0.0), (1.0, 0.0, 0.0, 0.0), "`pos`"),
        ((0.0, math.nan, 0.0), (1.0, 0.0, 0.0, 0.0), "`pos`"),
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), "`quat`"),
        ((0.0, 0.0, 0.0), (1.0, 0.0, math.inf, 0.0), "`quat`"),
        ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0), "unit quaternion"),
    ],
)
def test_object_pose_rejects_bad_values(pos: tuple[float, ...], quat: tuple[float, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ObjectPose(pos, quat)  # type: ignore[arg-type]


def test_init_state_defaults_to_home_and_is_immutable() -> None:
    init = InitState(objects={"cube": ObjectPose((0.2, 0.0, 0.015))})
    assert init.joints == HOME
    with pytest.raises(TypeError):
        init.objects["other"] = ObjectPose((0.0, 0.0, 0.0))  # type: ignore[index]
    assert hash(init) == hash(InitState(objects={"cube": ObjectPose((0.2, 0.0, 0.015))}))


@pytest.mark.parametrize("joints", [(0.0,) * 5, (0.0,) * 7, (0.0, 0.0, 0.0, 0.0, 0.0, math.nan)])
def test_init_state_needs_six_finite_joints(joints: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="6 finite numbers"):
        InitState(joints=joints)


def test_init_state_needs_object_poses() -> None:
    with pytest.raises(ValueError, match="must be an `ObjectPose`"):
        InitState(objects={"cube": (0.2, 0.0, 0.015)})  # type: ignore[dict-item]


def test_task_status_defaults() -> None:
    status = TaskStatus(success=False)
    assert status.stage is None
    assert status.failure_flags == frozenset()


class _Minimal(Task):
    name = "minimal"
    stages = ("only",)
    episode_length = 5

    def scene_spec(self) -> SceneSpec:
        return ProbeTask().scene_spec()

    def instruction(self, rng: np.random.Generator) -> str:
        return "Do nothing."

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        return TaskStatus(success=False)


def test_task_defaults_start_at_home_with_no_metrics() -> None:
    task = _Minimal()
    rng = np.random.default_rng(0)
    assert task.sample_init(rng, "in_distribution") == InitState()
    model = task.scene_spec().build()
    data = mujoco.MjData(model)
    task.begin_episode(model, data)
    assert dict(task.metrics(model, data)) == {}


def test_task_is_abstract() -> None:
    with pytest.raises(TypeError, match="abstract"):
        Task()  # type: ignore[abstract]


# ---------------------------------------------------------------- ProbeTask


def _probe_state(gripper: float) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = ProbeTask().scene_spec().build()
    data = mujoco.MjData(model)
    data.qpos[:6] = lerobot_to_ctrl((*HOME[:5], gripper))
    mujoco.mj_forward(model, data)
    return model, data


def test_probe_samples_the_cube_inside_its_square_and_on_the_table() -> None:
    task = ProbeTask()
    for seed in range(50):
        pose = task.sample_init(np.random.default_rng(seed), "in_distribution").objects[PROBE_CUBE.name]
        assert 0.20 <= pose.pos[0] <= 0.30
        assert -0.05 <= pose.pos[1] <= 0.05
        assert pose.pos[2] == PROBE_CUBE.pos[2]
        assert pose.quat[1] == pose.quat[2] == 0.0


def test_probe_instruction_follows_the_language_stream() -> None:
    task = ProbeTask()
    wordings = {task.instruction(np.random.default_rng(seed)) for seed in range(30)}
    assert len(wordings) == 3
    assert task.instruction(np.random.default_rng(3)) == task.instruction(np.random.default_rng(3))


def test_probe_needs_a_held_opening_not_a_pass_through() -> None:
    task = ProbeTask(open_at=90.0, hold_steps=3)
    model, open_data = _probe_state(100.0)
    _, closed_data = _probe_state(0.0)
    task.begin_episode(model, open_data)
    assert task.evaluate(model, open_data) == TaskStatus(success=False, stage="open")
    assert task.evaluate(model, open_data) == TaskStatus(success=False, stage="open")
    # Passing through the open state and closing again resets the hold.
    assert task.evaluate(model, closed_data) == TaskStatus(success=False)
    for _ in range(2):
        assert not task.evaluate(model, open_data).success
    assert task.evaluate(model, open_data) == TaskStatus(success=True, stage="held")
    task.begin_episode(model, open_data)
    assert not task.evaluate(model, open_data).success


def test_probe_reports_opening_halfway_and_the_gripper_metric() -> None:
    task = ProbeTask(open_at=90.0)
    model, data = _probe_state(50.0)
    assert task.evaluate(model, data) == TaskStatus(success=False, stage="opening")
    assert task.metrics(model, data)["gripper_opening"] == pytest.approx(50.0)


@pytest.mark.parametrize(("open_at", "hold_steps"), [(0.0, 1), (101.0, 1), (90.0, 0)])
def test_probe_rejects_bad_parameters(open_at: float, hold_steps: int) -> None:
    with pytest.raises(ValueError, match="ProbeTask"):
        ProbeTask(open_at=open_at, hold_steps=hold_steps)


def test_every_task_carries_a_positive_task_version() -> None:
    from benchtop_sim import TASKS
    from benchtop_sim.tasks import make_task

    for name in TASKS:
        version = make_task(name).task_version
        assert isinstance(version, int)
        assert version >= 1


@pytest.mark.parametrize("version", [0, -1, True, "1", None])
def test_validate_task_refuses_a_bad_task_version(version: object) -> None:
    from benchtop_sim.task import validate_task

    class Bumped(ProbeTask):
        task_version = version  # type: ignore[assignment]

    with pytest.raises(ValueError, match="task_version"):
        validate_task(Bumped())
