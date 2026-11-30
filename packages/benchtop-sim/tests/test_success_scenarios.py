# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The primitives composed into the resting-placement check of PLAN §6.3, on physical scenarios.

A placement counts when the object is inside the region (whose ceiling is the height threshold), has been
still for 10 consecutive control steps and is released. These scenarios run real physics from constructed
states: a genuine pick and drop succeeds; holding the cube above the region, holding it still inside the
region, throwing it through the region, and pushing it in without a grasp do not (or not at the right stage).
"""

from __future__ import annotations

import math

import mujoco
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
from benchtop_sim.grasp import is_grasped, released
from benchtop_sim.placement import BoxRegion, RestingTracker, in_region, object_position
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.so101 import HOME
from benchtop_sim.stages import StageMachine
from benchtop_sim.units import lerobot_to_ctrl

BIN = BoxRegion(center=(0.27, 0.0, 0.0245), half_size=(0.05, 0.05, 0.0255))
"""A 10 cm square region on the table under the HOME grasp, 5 cm high.

Its floor is 1 mm below the table surface: a resting object sinks a fraction of a millimetre into the table
(soft contacts), which would put its lowest corners outside a region that starts exactly at the surface.
"""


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


class Placement:
    """The pick-and-place success check and stages, built only from the primitives."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.resting = RestingTracker("cube")
        self.resting.reset(model, data)
        self.stages = StageMachine(("grasp", "place", "release"))

    def step(self, data: mujoco.MjData) -> bool:
        inside = in_region(self.model, data, "cube", BIN, whole=True)
        resting = self.resting.update(self.model, data)
        free = released(self.model, data, "cube")
        success = inside and resting and free
        self.stages.update(
            {"grasp": is_grasped(self.model, data, "cube"), "place": inside, "release": success}
        )
        return success


def _open_gripper(data: mujoco.MjData) -> None:
    data.ctrl[:6] = lerobot_to_ctrl([*HOME[:5], 100.0])


def test_a_real_pick_and_drop_into_the_region_succeeds_only_once_the_cube_has_settled(
    scene_model: mujoco.MjModel, grasp_snapshot: Snapshot
) -> None:
    data = grasp_snapshot.restore(scene_model)
    check = Placement(scene_model, data)
    held = []
    for _ in range(15):
        control_steps(scene_model, data)
        held.append(check.step(data))
    assert not any(held)  # held above the region: outside it (too high) and not released
    assert check.stages.stage == "grasp"
    _open_gripper(data)
    results = []
    for _ in range(60):
        control_steps(scene_model, data)
        results.append(check.step(data))
    first = results.index(True)
    assert first >= 10  # it falls, lands and must then stay still for 10 steps
    assert all(results[first:])
    assert check.stages.done
    assert in_region(scene_model, data, "cube", BIN, whole=True)


def test_holding_the_cube_still_inside_the_region_is_not_a_placement(
    scene_model: mujoco.MjModel, grasp_snapshot: Snapshot
) -> None:
    # Lower the region's ceiling over the held cube: inside and motionless, but still in the jaws.
    data = grasp_snapshot.restore(scene_model)
    centre = object_position(scene_model, data, "cube")
    region = BoxRegion(center=tuple(centre), half_size=(0.04, 0.04, 0.04))
    tracker = RestingTracker("cube")
    tracker.reset(scene_model, data)
    for _ in range(20):
        control_steps(scene_model, data)
        tracker.update(scene_model, data)
    assert in_region(scene_model, data, "cube", region)
    assert tracker.resting
    assert is_grasped(scene_model, data, "cube")
    assert not released(scene_model, data, "cube")


def test_a_cube_thrown_through_the_region_is_never_placed_in_flight(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    # Thrown sideways low across the region from outside it, fast enough to leave it again.
    set_object_pose(scene_model, scene_data, "cube", (0.27, -0.10, 0.03), linvel=(0.0, 1.5, 0.6))
    check = Placement(scene_model, scene_data)
    seen_inside = False
    for _ in range(12):
        control_steps(scene_model, scene_data)
        inside = in_region(scene_model, scene_data, "cube", BIN)
        seen_inside |= inside
        assert not check.step(scene_data)
    assert seen_inside, "the throw passes through the region"
    assert object_position(scene_model, scene_data, "cube")[1] > BIN.center[1] + BIN.half_size[1]


def test_a_cube_pushed_in_without_a_grasp_never_reaches_the_grasp_stage(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    # The cube slides into the region along the table and stops there: a valid resting state, but the
    # stage machine shows it was never grasped, so the task can tell this apart from a pick and place.
    set_object_pose(scene_model, scene_data, "cube", (0.27, -0.09, 0.0149), linvel=(0.0, 1.2, 0.0))
    check = Placement(scene_model, scene_data)
    results = []
    for _ in range(60):
        control_steps(scene_model, scene_data)
        results.append(check.step(scene_data))
    assert in_region(scene_model, scene_data, "cube", BIN)
    assert results[-1], "the resting check itself is satisfied"
    assert check.stages.stage is None
    assert not check.stages.reached("grasp")


def test_a_cube_sunk_5_mm_into_the_table_fails_whole_containment(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    # Partly tunnelled: the centre is still inside the region, so placement checks use whole=True.
    set_object_pose(scene_model, scene_data, "cube", (0.27, 0.0, CUBE_HALF_EDGE - 0.005))
    assert in_region(scene_model, scene_data, "cube", BIN)
    assert not in_region(scene_model, scene_data, "cube", BIN, whole=True)
    set_object_pose(scene_model, scene_data, "cube", (0.27, 0.0, CUBE_HALF_EDGE - 1e-4))
    assert in_region(scene_model, scene_data, "cube", BIN, whole=True)


@pytest.mark.parametrize("depth", [0.02, 0.2])
def test_a_cube_that_fell_through_the_table_is_not_in_the_region(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData, depth: float
) -> None:
    set_object_pose(scene_model, scene_data, "cube", (0.27, 0.0, -depth))
    assert not in_region(scene_model, scene_data, "cube", BIN)
    assert released(scene_model, scene_data, "cube")
    assert not is_grasped(scene_model, scene_data, "cube")


def _puck_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    puck = ObjectSpec("puck", "cylinder", (0.02, 0.01), pos=(0.27, 0.0, 0.0099))
    model = SceneSpec(objects=(puck,)).build()
    data = mujoco.MjData(model)
    set_arm(model, data)
    return model, data


def test_an_upright_puck_settled_in_the_region_is_wholly_inside() -> None:
    model, data = _puck_scene()
    control_steps(model, data, 30)
    assert in_region(model, data, "puck", BIN, whole=True)
    # Moved so its rim pokes 1 cm out of the region's side: no longer wholly inside.
    set_object_pose(model, data, "puck", (0.27, BIN.half_size[1] - 0.01, 0.0099))
    assert in_region(model, data, "puck", BIN)
    assert not in_region(model, data, "puck", BIN, whole=True)


def test_a_puck_lying_on_its_side_fits_by_its_true_size() -> None:
    model, data = _puck_scene()
    side = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0)  # axis along world y
    set_object_pose(model, data, "puck", (0.27, 0.0, 0.0199), side)
    snug = BoxRegion(center=(0.27, 0.0, 0.02), half_size=(0.0201, 0.0101, 0.0202))
    assert in_region(model, data, "puck", snug, whole=True)
    assert not in_region(
        model,
        data,
        "puck",
        BoxRegion(center=(0.27, 0.0, 0.02), half_size=(0.0201, 0.0099, 0.0202)),
        whole=True,
    )
