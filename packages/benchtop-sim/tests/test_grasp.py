# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The contact-gated grasp and release checks on constructed states, positive and adversarial (PLAN §6.3)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim.builder import build_spec
from benchtop_sim.constructed import (
    CONTACT_SCENE,
    TOOL_SITE,
    Snapshot,
    control_steps,
    grasp_in_air,
    set_arm,
    set_object_pose,
)
from benchtop_sim.contacts import (
    FIXED_JAW,
    GRIPPER,
    MOVING_JAW,
    ROBOT,
    TABLE,
    contact_normals,
    resolve,
    touching,
)
from benchtop_sim.extent import lowest_point_z, surface_top_z
from benchtop_sim.grasp import GraspCheck, grasp_check, is_grasped, released
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.so101 import HOME
from benchtop_sim.units import lerobot_to_ctrl


@pytest.fixture(scope="module")
def scene_model() -> mujoco.MjModel:
    return CONTACT_SCENE.build()


@pytest.fixture
def scene_data(scene_model: mujoco.MjModel) -> mujoco.MjData:
    """Arm at HOME; the cube and the ball rest on the table, sunk 0.1 mm into it."""
    data = mujoco.MjData(scene_model)
    set_arm(scene_model, data)
    return data


@pytest.fixture(scope="module")
def grasp_snapshot(scene_model: mujoco.MjModel) -> Snapshot:
    """A real two-jaw grasp of the cube about 10 cm above the table, arm at HOME."""
    data = mujoco.MjData(scene_model)
    grasp_in_air(scene_model, data, "cube")
    return Snapshot.of(scene_model, data)


def _scene_with_table_top_at(top_z: float) -> mujoco.MjModel:
    # Recompiled, not edited in place: MuJoCo's collision bounds of static geoms are fixed at compile time.
    spec = build_spec(CONTACT_SCENE)
    table = spec.geom("table")
    table.pos = (table.pos[0], table.pos[1], top_z - table.size[2])
    return spec.compile()


def _tool_pose(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    site = model.site(TOOL_SITE).id
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site])
    return data.site_xpos[site].copy(), quat


# --- positive cases -------------------------------------------------------------------------------------


def test_a_cube_squeezed_by_both_jaws_in_the_air_is_grasped(
    scene_model: mujoco.MjModel, grasp_snapshot: Snapshot
) -> None:
    data = grasp_snapshot.restore(scene_model)
    check = grasp_check(scene_model, data, "cube")
    assert check == GraspCheck(True, True, True, False, check.clearance_m, grasped=True)
    assert check.both_jaws
    assert 0.08 < check.clearance_m < 0.12  # the grasp is about 10 cm above the table
    assert is_grasped(scene_model, data, "cube")


def test_the_grasp_survives_gravity_and_is_still_a_grasp_a_second_later(
    scene_model: mujoco.MjModel, grasp_snapshot: Snapshot
) -> None:
    data = grasp_snapshot.restore(scene_model)
    control_steps(scene_model, data, 30)
    assert is_grasped(scene_model, data, "cube")


def test_a_ball_can_be_grasped_too(scene_model: mujoco.MjModel) -> None:
    data = mujoco.MjData(scene_model)
    grasp_in_air(scene_model, data, "ball")
    assert is_grasped(scene_model, data, "ball")
    assert not is_grasped(scene_model, data, "cube")  # the cube is still on the table


def test_a_grasp_needs_the_requested_clearance(scene_model: mujoco.MjModel, grasp_snapshot: Snapshot) -> None:
    data = grasp_snapshot.restore(scene_model)
    clearance = grasp_check(scene_model, data, "cube").clearance_m
    assert is_grasped(scene_model, data, "cube", min_clearance_m=clearance - 0.01)
    assert not is_grasped(scene_model, data, "cube", min_clearance_m=clearance + 0.01)


# --- adversarial cases ----------------------------------------------------------------------------------


def test_a_cube_resting_on_the_table_is_not_grasped(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    check = grasp_check(scene_model, scene_data, "cube")
    assert check == GraspCheck(False, False, False, True, check.clearance_m, grasped=False)
    assert check.clearance_m < 0  # sunk 0.1 mm into the table


def test_touching_only_the_moving_jaw_is_not_a_grasp(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    joints = list(HOME)
    joints[5] = 20.0  # nearly closed: the moving jaw reaches the cube, the fixed jaw does not
    set_arm(scene_model, scene_data, joints)
    set_object_pose(scene_model, scene_data, "cube", *_tool_pose(scene_model, scene_data))
    check = grasp_check(scene_model, scene_data, "cube")
    assert (check.fixed_jaw, check.moving_jaw, check.on_table) == (False, True, False)
    assert not check.grasped


def test_balancing_on_the_fixed_jaw_after_opening_is_not_a_grasp(
    scene_model: mujoco.MjModel, grasp_snapshot: Snapshot
) -> None:
    data = grasp_snapshot.restore(scene_model)
    data.qpos[5] = lerobot_to_ctrl([*HOME[:5], 100.0])[5]  # swing the moving jaw wide open
    mujoco.mj_forward(scene_model, data)
    check = grasp_check(scene_model, data, "cube")
    assert (check.fixed_jaw, check.moving_jaw) == (True, False)
    assert not check.grasped
    assert not released(scene_model, data, "cube")


def test_squeezing_a_cube_that_still_touches_the_table_is_not_a_grasp(
    scene_model: mujoco.MjModel, grasp_snapshot: Snapshot
) -> None:
    bottom = lowest_point_z(scene_model, grasp_snapshot.restore(scene_model), "cube")
    model = _scene_with_table_top_at(bottom + 5e-4)  # the table top now cuts 0.5 mm into the held cube
    check = grasp_check(model, grasp_snapshot.restore(model), "cube")
    assert check.both_jaws
    assert check.on_table
    assert check.clearance_m == pytest.approx(-5e-4, abs=1e-9)
    assert not check.grasped


def test_a_cube_that_tunnelled_below_the_table_surface_is_not_grasped(
    scene_model: mujoco.MjModel, grasp_snapshot: Snapshot
) -> None:
    bottom = lowest_point_z(scene_model, grasp_snapshot.restore(scene_model), "cube")
    # The whole table slab (3 cm thick) now lies above the cube: the cube is under the table surface,
    # still between the jaws and touching neither the slab nor anything else of the table.
    model = _scene_with_table_top_at(bottom + 0.08)
    check = grasp_check(model, grasp_snapshot.restore(model), "cube")
    assert check.both_jaws
    assert not check.on_table
    assert check.clearance_m == pytest.approx(-0.08, abs=1e-9)
    assert not check.grasped


def test_an_object_near_the_open_jaws_but_not_touching_them_is_not_grasped(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    joints = list(HOME)
    joints[5] = 100.0
    set_arm(scene_model, scene_data, joints)
    set_object_pose(scene_model, scene_data, "cube", *_tool_pose(scene_model, scene_data))
    check = grasp_check(scene_model, scene_data, "cube")
    assert (check.fixed_jaw, check.moving_jaw, check.on_table) == (False, False, False)
    assert check.clearance_m > 0.05
    assert not check.grasped


def test_other_jaw_and_table_definitions_can_be_passed(
    scene_model: mujoco.MjModel, grasp_snapshot: Snapshot
) -> None:
    data = grasp_snapshot.restore(scene_model)
    jaws = resolve(scene_model, FIXED_JAW, MOVING_JAW)
    # Both "jaws" being both jaws: still a pinch, since each side has the opposing contacts.
    assert grasp_check(scene_model, data, "cube", fixed_jaw=jaws, moving_jaw=jaws).grasped
    # One jaw cannot pinch against itself: its contacts all push the cube the same way.
    same = grasp_check(scene_model, data, "cube", moving_jaw=FIXED_JAW)
    assert same.both_jaws
    assert not same.pinched
    assert not same.grasped


def test_clearance_is_measured_from_the_surface_passed_as_table(
    scene_model: mujoco.MjModel, grasp_snapshot: Snapshot
) -> None:
    data = grasp_snapshot.restore(scene_model)
    on_ball = grasp_check(scene_model, data, "cube", table="ball")
    assert on_ball.grasped
    expected = lowest_point_z(scene_model, data, "cube") - surface_top_z(scene_model, data, "ball")
    assert on_ball.clearance_m == pytest.approx(expected)
    assert on_ball.clearance_m == pytest.approx(grasp_check(scene_model, data, "cube").clearance_m - 0.0299)


def test_a_cube_perched_on_the_outside_of_the_open_gripper_is_not_grasped(
    scene_model: mujoco.MjModel,
) -> None:
    # Found by review: with the wrist tilted back and the gripper wide open, a cube dropped on the gripper
    # settles on the palm box and leans on the moving jaw's hinge. Both jaws touch it, far from the
    # fingertips, and push it the same way (upwards): it is carried, not held.
    data = mujoco.MjData(scene_model)
    set_arm(scene_model, data, (0.0, -60.0, 60.0, -60.0, 0.0, 100.0))
    set_object_pose(scene_model, data, "cube", (0.1383, -0.0015, 0.3166))
    control_steps(scene_model, data, 90)
    check = grasp_check(scene_model, data, "cube")
    assert check.both_jaws
    assert check.clearance_m > 0.25
    assert not check.pinched
    assert not check.grasped
    by_fixed = contact_normals(scene_model, data, "cube", FIXED_JAW)
    by_moving = contact_normals(scene_model, data, "cube", MOVING_JAW)
    assert (by_fixed @ by_moving.T).min() > 0.9


def test_a_rolled_ball_held_one_centimetre_up_is_grasped(
    scene_model: mujoco.MjModel,
) -> None:
    data = mujoco.MjData(scene_model)
    grasp_in_air(scene_model, data, "ball")
    rotation = data.xmat[scene_model.body("ball").id].reshape(3, 3)
    assert abs(rotation[2, 2]) < 0.99  # the ball sits rotated, with the tool's orientation
    bottom = lowest_point_z(scene_model, data, "ball")
    assert bottom == pytest.approx(data.xpos[scene_model.body("ball").id][2] - 0.015)
    model = _scene_with_table_top_at(bottom - 0.01)
    check = grasp_check(model, Snapshot.of(scene_model, data).restore(model), "ball")
    assert check.clearance_m == pytest.approx(0.01)
    assert check.grasped


def test_an_off_centre_ball_pinched_at_an_angle_still_counts_and_the_threshold_is_adjustable() -> None:
    # A ball closed on 5 mm towards the fingertips, then a second under gravity: the jaw normals are about
    # 142 degrees apart (a centred grasp measures about 180); it is still held, and slips out later.
    ball = ObjectSpec("ball", "sphere", (0.015,), pos=(0.3, 0.2, 0.05))
    model = SceneSpec(objects=(ball,)).build()
    data = mujoco.MjData(model)
    grasp_in_air(model, data, "ball", offset=(0.005, 0.0, 0.0))
    control_steps(model, data, 30)
    by_fixed = contact_normals(model, data, "ball", FIXED_JAW)
    by_moving = contact_normals(model, data, "ball", MOVING_JAW)
    angle = math.degrees(math.acos(float((by_fixed @ by_moving.T).min())))
    assert 138.0 < angle < 147.0
    assert grasp_check(model, data, "ball").grasped
    assert not grasp_check(model, data, "ball", min_pinch_angle_deg=150.0).grasped
    assert grasp_check(model, data, "ball", min_pinch_angle_deg=90.0).grasped


def test_grasp_check_validates_its_arguments(scene_model: mujoco.MjModel, scene_data: mujoco.MjData) -> None:
    with pytest.raises(ValueError, match="min_clearance_m"):
        grasp_check(scene_model, scene_data, "cube", min_clearance_m=-0.001)
    with pytest.raises(ValueError, match="min_clearance_m"):
        grasp_check(scene_model, scene_data, "cube", min_clearance_m=math.nan)
    with pytest.raises(ValueError, match="min_clearance_m"):
        is_grasped(scene_model, scene_data, "cube", min_clearance_m=math.inf)
    for angle in (89.0, 181.0, math.nan):
        with pytest.raises(ValueError, match="min_pinch_angle_deg"):
            grasp_check(scene_model, scene_data, "cube", min_pinch_angle_deg=angle)
    with pytest.raises(ValueError, match=r"No object \(body\) named 'cueb'"):
        grasp_check(scene_model, scene_data, "cueb")
    with pytest.raises(ValueError, match="no geom that can collide"):
        grasp_check(scene_model, scene_data, "goal")


# --- release ---------------------------------------------------------------------------------------------


def test_a_cube_on_the_table_with_the_arm_away_is_released(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    assert released(scene_model, scene_data, "cube")
    assert released(scene_model, scene_data, "cube", by=GRIPPER)


def test_a_held_cube_is_not_released(scene_model: mujoco.MjModel, grasp_snapshot: Snapshot) -> None:
    data = grasp_snapshot.restore(scene_model)
    assert not released(scene_model, data, "cube")
    assert not released(scene_model, data, "cube", by=GRIPPER)


def test_a_cube_pinned_by_the_forearm_is_not_released_although_the_jaws_are_clear(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    lower_arm = scene_model.body("lower_arm").id
    forearm_box = next(i for i in resolve(scene_model, ROBOT).ids if scene_model.geom_bodyid[i] == lower_arm)
    set_object_pose(scene_model, scene_data, "cube", scene_data.geom_xpos[forearm_box].copy())
    assert touching(scene_model, scene_data, "cube", ROBOT)
    assert not released(scene_model, scene_data, "cube")
    assert released(scene_model, scene_data, "cube", by=GRIPPER)
    assert not touching(scene_model, scene_data, "cube", TABLE)


def test_released_names_a_missing_object(scene_model: mujoco.MjModel, scene_data: mujoco.MjData) -> None:
    with pytest.raises(ValueError, match="'box'"):
        released(scene_model, scene_data, "box")
