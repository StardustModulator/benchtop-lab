# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Contact queries on constructed states: who touches whom, selectors, margins and forces."""

from __future__ import annotations

import copy

import mujoco
import numpy as np
import pytest

from benchtop_sim.constructed import (
    CONTACT_SCENE,
    CUBE_HALF_EDGE,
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
    GeomSet,
    Selector,
    body,
    contact_indices,
    contact_normals,
    geom,
    normal_force,
    resolve,
    subtree,
    touching,
    touching_geoms,
)
from benchtop_sim.scene import SceneSpec

HALF = CUBE_HALF_EDGE
CUBE = CONTACT_SCENE.objects[0]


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


@pytest.fixture
def own_model(scene_model: mujoco.MjModel) -> mujoco.MjModel:
    """A private copy of the model, for tests that change its options."""
    return copy.deepcopy(scene_model)


def _names(model: mujoco.MjModel, geoms: GeomSet) -> set[str]:
    return {model.geom(int(i)).name for i in geoms.ids}


def test_a_cube_resting_on_the_table_touches_the_table_and_nothing_of_the_arm(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    assert touching(scene_model, scene_data, "cube", TABLE)
    assert touching(scene_model, scene_data, TABLE, "cube")  # order does not matter
    assert not touching(scene_model, scene_data, "cube", ROBOT)
    assert not touching(scene_model, scene_data, "cube", "ball")


def test_a_cube_in_the_air_touches_nothing(scene_model: mujoco.MjModel, scene_data: mujoco.MjData) -> None:
    set_object_pose(scene_model, scene_data, "cube", (0.25, 0.0, 0.30))
    everything = resolve(scene_model, TABLE, ROBOT, "ball")
    assert contact_indices(scene_model, scene_data, "cube", everything).size == 0


def test_two_objects_pressed_together_touch_each_other(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    set_object_pose(scene_model, scene_data, "cube", (0.30, 0.12 - 2 * HALF + 1e-4, HALF - 1e-4))
    assert touching(scene_model, scene_data, "cube", "ball")
    assert touching(scene_model, scene_data, body("ball"), geom("cube"))


def test_selectors_pick_the_right_geoms(scene_model: mujoco.MjModel) -> None:
    fixed, moving, gripper, robot = (resolve(scene_model, s) for s in (FIXED_JAW, MOVING_JAW, GRIPPER, ROBOT))
    assert {"fixed_jaw_box1", "fixed_jaw_sph_tip1"} <= _names(scene_model, fixed)
    assert {"moving_jaw_box1", "moving_jaw_sph_tip1"} <= _names(scene_model, moving)
    assert not set(fixed.ids) & set(moving.ids)
    # The subtree adds the moving jaw and the camera mount to the fixed jaw's body.
    assert set(fixed.ids) | set(moving.ids) < set(gripper.ids)
    assert {"camera_box1", "camera_box2"} <= _names(scene_model, gripper)
    assert set(gripper.ids) < set(robot.ids)
    assert not _names(scene_model, robot) & {"table", "floor", "cube", "ball"}


def test_sets_hold_only_geoms_that_can_collide(scene_model: mujoco.MjModel) -> None:
    robot = resolve(scene_model, ROBOT)
    assert all(scene_model.geom_contype[i] or scene_model.geom_conaffinity[i] for i in robot.ids)
    # The arm's visual meshes are part of its bodies but cannot collide, so they are left out.
    arm_geoms = np.flatnonzero(np.isin(scene_model.geom_bodyid, scene_model.geom_bodyid[robot.ids]))
    assert len(robot) < arm_geoms.size


def test_a_body_name_string_means_that_body(scene_model: mujoco.MjModel) -> None:
    assert resolve(scene_model, "cube").ids.tolist() == resolve(scene_model, body("cube")).ids.tolist()
    assert resolve(scene_model, "cube").ids.tolist() == resolve(scene_model, geom("cube")).ids.tolist()


def test_set_algebra_and_membership(scene_model: mujoco.MjModel) -> None:
    jaws = resolve(scene_model, FIXED_JAW) | resolve(scene_model, MOVING_JAW)
    assert len(jaws) == len(resolve(scene_model, FIXED_JAW, MOVING_JAW))
    first = int(jaws.ids[0])
    assert first in jaws
    assert np.int64(first) in jaws
    assert -1 not in jaws
    assert scene_model.ngeom not in jaws
    assert "fixed_jaw_box1" not in jaws  # membership is by geom id
    assert "fixed_jaw" in repr(jaws) or "gripper" in repr(jaws)
    with pytest.raises(ValueError, match="read-only"):
        jaws.mask[0] = True


def test_unknown_names_say_which_name_and_what_to_check(scene_model: mujoco.MjModel) -> None:
    with pytest.raises(ValueError, match=r"No body named 'cub'.*SceneSpec"):
        resolve(scene_model, "cub")
    with pytest.raises(ValueError, match=r"No geom named 'tabel'"):
        resolve(scene_model, geom("tabel"))
    with pytest.raises(ValueError, match=r"No body named 'gripperr'"):
        touching(scene_model, mujoco.MjData(scene_model), "cube", subtree("gripperr"))


def test_a_marker_that_cannot_collide_is_rejected(scene_model: mujoco.MjModel) -> None:
    with pytest.raises(ValueError, match=r"body\('goal'\) has no geom that can collide"):
        resolve(scene_model, "goal")


def test_selector_and_resolve_validate_their_input(scene_model: mujoco.MjModel) -> None:
    with pytest.raises(ValueError, match="unknown kind"):
        Selector("mesh", "x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        body("")
    with pytest.raises(ValueError, match="at least one"):
        resolve(scene_model)
    assert str(subtree("gripper")) == "subtree('gripper')"


def test_a_set_from_another_model_is_rejected(scene_model: mujoco.MjModel) -> None:
    other = SceneSpec(objects=(CUBE,)).build()
    cube_elsewhere = resolve(other, "cube")
    with pytest.raises(ValueError, match="different model"):
        touching(scene_model, mujoco.MjData(scene_model), cube_elsewhere, TABLE)
    with pytest.raises(ValueError, match="different models"):
        _ = cube_elsewhere | resolve(scene_model, "cube")


def test_contacts_within_a_positive_margin_do_not_count_as_touching(own_model: mujoco.MjModel) -> None:
    cube = own_model.geom("cube").id
    own_model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_OVERRIDE  # every contact gets a 1 cm margin
    own_model.opt.o_margin = 0.01
    data = mujoco.MjData(own_model)
    set_object_pose(own_model, data, "cube", (0.25, 0.0, HALF + 0.005))  # hovering 5 mm above the table
    reported = [i for i in range(data.ncon) if cube in (data.contact.geom1[i], data.contact.geom2[i])]
    assert reported, "MuJoCo reports the margin contact"
    assert all(data.contact.dist[i] > 0 for i in reported)
    assert not touching(own_model, data, "cube", TABLE)
    set_object_pose(own_model, data, "cube", (0.25, 0.0, HALF - 1e-4))
    assert touching(own_model, data, "cube", TABLE)


def test_a_settled_cube_presses_on_the_table_with_its_weight(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    control_steps(scene_model, scene_data, 30)
    weight = CUBE.mass * float(np.linalg.norm(scene_model.opt.gravity))
    assert normal_force(scene_model, scene_data, "cube", TABLE) == pytest.approx(weight, rel=0.05)
    assert normal_force(scene_model, scene_data, "cube", ROBOT) == 0.0


def test_a_grasp_squeezes_the_cube_from_both_sides(
    scene_model: mujoco.MjModel, grasp_snapshot: Snapshot
) -> None:
    data = grasp_snapshot.restore(scene_model)
    fixed = normal_force(scene_model, data, "cube", FIXED_JAW)
    moving = normal_force(scene_model, data, "cube", MOVING_JAW)
    assert fixed > 0.0
    assert moving > 0.0
    both = contact_indices(scene_model, data, "cube", GRIPPER)
    assert set(contact_indices(scene_model, data, "cube", FIXED_JAW)) < set(both)
    assert contact_indices(scene_model, data, GRIPPER, "cube").tolist() == both.tolist()


def test_touching_contacts_outside_the_solver_carry_no_force(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    resting = contact_indices(scene_model, scene_data, "cube", TABLE)
    assert normal_force(scene_model, scene_data, "cube", TABLE) > 0.0
    # Mark the contacts as excluded from the constraint solver, as MuJoCo does for contacts in the gap.
    scene_data.contact.efc_address[resting] = -1
    assert touching(scene_model, scene_data, "cube", TABLE)
    assert normal_force(scene_model, scene_data, "cube", TABLE) == 0.0


def test_touching_geoms_lists_the_outside_geoms_in_contact(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    table = scene_model.geom("table").id
    cube, ball = scene_model.geom("cube").id, scene_model.geom("ball").id
    assert touching_geoms(scene_model, scene_data, "cube").tolist() == [table]
    set_object_pose(scene_model, scene_data, "cube", (0.30, 0.12 - 2 * HALF + 1e-4, HALF - 1e-4))
    assert touching_geoms(scene_model, scene_data, "cube").tolist() == sorted([table, ball])
    # Contacts inside the queried set (cube against ball) are not "outside" contacts.
    assert touching_geoms(scene_model, scene_data, resolve(scene_model, "cube", "ball")).tolist() == [table]
    set_object_pose(scene_model, scene_data, "cube", (0.25, 0.0, 0.3))
    assert cube not in touching_geoms(scene_model, scene_data, TABLE)
    empty = mujoco.MjData(scene_model)
    assert touching_geoms(scene_model, empty, "cube").size == 0  # no mj_forward yet: no contacts


def test_resolution_is_cached_and_follows_changed_collision_flags(own_model: mujoco.MjModel) -> None:
    first = resolve(own_model, GRIPPER)
    assert resolve(own_model, GRIPPER) is first
    tip = own_model.geom("moving_jaw_sph_tip1").id
    own_model.geom_contype[tip] = 0
    own_model.geom_conaffinity[tip] = 0
    again = resolve(own_model, GRIPPER)
    assert again is not first
    assert tip in first
    assert tip not in again
    cube = own_model.geom("cube").id
    own_model.geom_contype[cube] = own_model.geom_conaffinity[cube] = 0
    with pytest.raises(ValueError, match="no geom that can collide"):
        resolve(own_model, "cube")


def test_flex_contacts_and_contacts_excluded_by_the_gap_are_ignored(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    resting = contact_indices(scene_model, scene_data, "cube", TABLE)
    assert resting.size >= 2
    first, second = int(resting[0]), int(resting[1])
    # A flex contact has geom == -1; MuJoCo marks contacts inside the gap with exclude == 1.
    scene_data.contact.geom1[first] = -1
    scene_data.contact.exclude[second] = 1
    left = contact_indices(scene_model, scene_data, "cube", TABLE)
    assert first not in left
    assert second not in left
    assert left.size == resting.size - 2
    for index in resting[2:]:
        scene_data.contact.exclude[index] = 1
    assert not touching(scene_model, scene_data, "cube", TABLE)
    assert touching_geoms(scene_model, scene_data, "cube").size == 0


def test_contact_normals_point_from_the_pusher_into_the_pushed(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    up = contact_normals(scene_model, scene_data, "cube", TABLE)
    assert up.shape[1] == 3
    np.testing.assert_allclose(up, np.tile((0.0, 0.0, 1.0), (up.shape[0], 1)), atol=1e-9)
    np.testing.assert_allclose(contact_normals(scene_model, scene_data, TABLE, "cube"), -up)
    assert contact_normals(scene_model, scene_data, "cube", ROBOT).shape == (0, 3)
