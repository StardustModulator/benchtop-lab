# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The helpers that build states by hand for tests."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from benchtop_sim.constructed import (
    CONTACT_SCENE,
    CONTROL_DT,
    Snapshot,
    control_steps,
    grasp_in_air,
    set_arm,
    set_object_pose,
)
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.so101 import HOME
from benchtop_sim.units import ctrl_to_lerobot


@pytest.fixture(scope="module")
def scene_model() -> mujoco.MjModel:
    return CONTACT_SCENE.build()


@pytest.fixture
def scene_data(scene_model: mujoco.MjModel) -> mujoco.MjData:
    """Arm at HOME; the cube and the ball rest on the table, sunk 0.1 mm into it."""
    data = mujoco.MjData(scene_model)
    set_arm(scene_model, data)
    return data


def test_set_object_pose_normalises_the_quaternion_and_sets_velocities(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    set_object_pose(
        scene_model,
        scene_data,
        "cube",
        (0.2, 0.1, 0.3),
        (2.0, 0.0, 0.0, 0.0),
        linvel=(1, 2, 3),
        angvel=(4, 5, 6),
    )
    adr = scene_model.joint("cube").qposadr[0]
    dof = scene_model.joint("cube").dofadr[0]
    np.testing.assert_allclose(scene_data.qpos[adr : adr + 7], (0.2, 0.1, 0.3, 1.0, 0.0, 0.0, 0.0))
    np.testing.assert_allclose(scene_data.qvel[dof : dof + 6], (1, 2, 3, 4, 5, 6))
    np.testing.assert_allclose(scene_data.xpos[scene_model.body("cube").id], (0.2, 0.1, 0.3))


def test_set_object_pose_rejects_fixed_objects_and_zero_rotations(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    with pytest.raises(ValueError, match="'goal' is not a movable object"):
        set_object_pose(scene_model, scene_data, "goal", (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="'shoulder_pan' is not a movable object"):
        set_object_pose(scene_model, scene_data, "shoulder_pan", (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="non-zero quaternion"):
        set_object_pose(scene_model, scene_data, "cube", (0.0, 0.0, 0.1), (0.0, 0.0, 0.0, 0.0))


def test_set_arm_poses_and_commands_the_arm(scene_model: mujoco.MjModel) -> None:
    data = mujoco.MjData(scene_model)
    pose = (10.0, -20.0, 30.0, 40.0, -50.0, 60.0)
    set_arm(scene_model, data, pose)
    np.testing.assert_allclose(ctrl_to_lerobot(data.qpos[:6]), pose, atol=1e-9)
    np.testing.assert_allclose(data.ctrl[:6], data.qpos[:6])
    control_steps(scene_model, data, 10)
    np.testing.assert_allclose(ctrl_to_lerobot(data.qpos[:6]), pose, atol=2.0)  # holds the pose


def test_control_steps_advance_whole_control_steps(scene_model: mujoco.MjModel) -> None:
    data = mujoco.MjData(scene_model)
    substeps = max(1, round(CONTROL_DT / scene_model.opt.timestep))
    control_steps(scene_model, data, 3)
    assert data.time == pytest.approx(3 * substeps * scene_model.opt.timestep)
    control_steps(scene_model, data, 0)
    assert data.time == pytest.approx(3 * substeps * scene_model.opt.timestep)


def test_grasp_in_air_restores_gravity_and_leaves_a_static_state(scene_model: mujoco.MjModel) -> None:
    gravity = scene_model.opt.gravity.copy()
    data = mujoco.MjData(scene_model)
    grasp_in_air(scene_model, data, "cube")
    np.testing.assert_array_equal(scene_model.opt.gravity, gravity)
    assert not data.qvel.any()
    assert ctrl_to_lerobot(data.ctrl[:6])[5] == pytest.approx(0.0, abs=1e-6)  # commanded closed
    np.testing.assert_allclose(ctrl_to_lerobot(data.qpos[:6])[:5], HOME[:5], atol=1.0)


def test_grasp_in_air_leaves_the_other_objects_where_they_were(scene_model: mujoco.MjModel) -> None:
    data = mujoco.MjData(scene_model)
    mujoco.mj_forward(scene_model, data)
    ball = scene_model.body("ball").id
    before = data.xpos[ball].copy()
    grasp_in_air(scene_model, data, "cube")
    np.testing.assert_array_equal(data.xpos[ball], before)


def test_grasp_in_air_can_hold_the_object_towards_the_fingertips(scene_model: mujoco.MjModel) -> None:
    centred, towards_tips = mujoco.MjData(scene_model), mujoco.MjData(scene_model)
    grasp_in_air(scene_model, centred, "cube")
    grasp_in_air(scene_model, towards_tips, "cube", offset=(0.008, 0.0, 0.0))
    site = scene_model.site("gripperframe").id
    axis = centred.site_xmat[site].reshape(3, 3)[:, 0]  # +x: out between the fingertips
    cube = scene_model.body("cube").id
    shift = float((towards_tips.xpos[cube] - centred.xpos[cube]) @ axis)
    assert shift == pytest.approx(0.008, abs=0.003)


def test_grasp_in_air_explains_an_object_the_jaws_cannot_hold() -> None:
    bead = ObjectSpec("bead", "sphere", (0.0005,), pos=(0.3, 0.2, 0.0005))  # slips between the fingertips
    model = SceneSpec(objects=(bead,)).build()
    gravity = model.opt.gravity.copy()
    with pytest.raises(RuntimeError, match="does not touch both jaws"):
        grasp_in_air(model, mujoco.MjData(model), "bead")
    np.testing.assert_array_equal(model.opt.gravity, gravity)


def test_a_snapshot_restores_the_whole_state(scene_model: mujoco.MjModel, scene_data: mujoco.MjData) -> None:
    set_object_pose(scene_model, scene_data, "cube", (0.2, 0.1, 0.3), linvel=(0.1, 0.0, 0.0))
    scene_data.mocap_pos[0] = (0.1, 0.2, 0.0)
    control_steps(scene_model, scene_data, 2)
    saved = Snapshot.of(scene_model, scene_data)
    control_steps(scene_model, scene_data, 5)
    restored = saved.restore(scene_model)
    assert restored.time == pytest.approx(
        2 * round(CONTROL_DT / scene_model.opt.timestep) * scene_model.opt.timestep
    )
    np.testing.assert_array_equal(Snapshot.of(scene_model, restored).state, saved.state)
    np.testing.assert_array_equal(restored.mocap_pos[0], (0.1, 0.2, 0.0))
    # Stepping the restored state reproduces the original trajectory exactly.
    control_steps(scene_model, restored, 5)
    np.testing.assert_array_equal(restored.qpos, scene_data.qpos)


def test_a_snapshot_refuses_a_model_of_another_layout(scene_model: mujoco.MjModel) -> None:
    saved = Snapshot.of(scene_model, mujoco.MjData(scene_model))
    with pytest.raises(ValueError, match="restore it into a model built from the same SceneSpec"):
        saved.restore(SceneSpec().build())
