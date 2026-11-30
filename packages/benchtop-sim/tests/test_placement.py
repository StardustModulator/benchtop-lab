# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Regions, containment, object extent and the resting window on constructed states (PLAN §6.3)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import pytest

from benchtop_sim.builder import build_spec, mocap_id
from benchtop_sim.constructed import (
    CONTACT_SCENE,
    CONTROL_DT,
    CUBE_HALF_EDGE,
    RESTING_SINK,
    control_steps,
    set_arm,
    set_object_pose,
)
from benchtop_sim.placement import (
    DEFAULT_RESTING_STEPS,
    RESTING_SPEED_MPS,
    BoxRegion,
    CylinderRegion,
    RestingTracker,
    in_region,
    lowest_point_z,
    object_points,
    object_position,
    object_speed,
    table_top_z,
)

HALF = CUBE_HALF_EDGE

if TYPE_CHECKING:
    from benchtop_sim.placement import PlacementRegion

YAW_45 = (math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8))
ROLL_45 = (math.cos(math.pi / 8), math.sin(math.pi / 8), 0.0, 0.0)
GOAL = BoxRegion(center=(0.25, 0.0, 0.025), half_size=(0.02, 0.02, 0.025))
"""A 4 cm square region on the table around the cube's start, up to 5 cm high."""


@pytest.fixture(scope="module")
def scene_model() -> mujoco.MjModel:
    return CONTACT_SCENE.build()


@pytest.fixture
def scene_data(scene_model: mujoco.MjModel) -> mujoco.MjData:
    """Arm at HOME; the cube and the ball rest on the table, sunk 0.1 mm into it."""
    data = mujoco.MjData(scene_model)
    set_arm(scene_model, data)
    return data


def _advance(model: mujoco.MjModel, data: mujoco.MjData, pos: tuple[float, float, float]) -> None:
    """Teleport the cube (zero velocity) and let one control step of time pass."""
    set_object_pose(model, data, "cube", pos)
    data.time += CONTROL_DT


# --- regions and containment ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("offset", "inside"),
    [
        ((0.0, 0.0, 0.0), True),
        ((0.0199, -0.0199, 0.02), True),
        ((0.0201, 0.0, 0.0), False),
        ((0.0, -0.0201, 0.0), False),
        ((0.0, 0.0, 0.0352), False),  # centre above the 5 cm ceiling: held above the region
        ((0.0, 0.0, -0.0152), False),  # centre below the table surface: tunnelled
    ],
)
def test_box_region_tests_the_centre_on_every_axis(
    scene_model: mujoco.MjModel,
    scene_data: mujoco.MjData,
    offset: tuple[float, float, float],
    inside: bool,
) -> None:
    pos = np.array((0.25, 0.0, HALF - RESTING_SINK)) + offset
    set_object_pose(scene_model, scene_data, "cube", pos)
    assert in_region(scene_model, scene_data, "cube", GOAL) is inside


def test_whole_containment_rejects_a_cube_straddling_the_edge(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    region = BoxRegion(center=(0.25, 0.0, 0.03), half_size=(0.02, 0.02, 0.03))
    set_object_pose(scene_model, scene_data, "cube", (0.25, 0.0, 0.016))
    assert in_region(scene_model, scene_data, "cube", region, whole=True)
    set_object_pose(scene_model, scene_data, "cube", (0.26, 0.0, 0.016))  # centre in, one face 5 mm out
    assert in_region(scene_model, scene_data, "cube", region)
    assert not in_region(scene_model, scene_data, "cube", region, whole=True)


def test_whole_containment_uses_the_rotated_corners_exactly(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    corner = HALF * math.sqrt(2)  # a cube yawed 45 degrees reaches this far along x and y
    snug = BoxRegion(center=(0.25, 0.0, 0.03), half_size=(corner + 1e-6, corner + 1e-6, 0.03))
    tight = BoxRegion(center=(0.25, 0.0, 0.03), half_size=(corner - 1e-4, corner - 1e-4, 0.03))
    set_object_pose(scene_model, scene_data, "cube", (0.25, 0.0, 0.016), YAW_45)
    assert in_region(scene_model, scene_data, "cube", snug, whole=True)
    assert not in_region(scene_model, scene_data, "cube", tight, whole=True)
    set_object_pose(scene_model, scene_data, "cube", (0.25, 0.0, 0.016))  # unrotated, it fits the tight one
    assert in_region(scene_model, scene_data, "cube", tight, whole=True)


def test_object_points_and_lowest_point_of_a_tilted_cube(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    set_object_pose(scene_model, scene_data, "cube", (0.25, 0.0, 0.10), ROLL_45)
    points = object_points(scene_model, scene_data, "cube")
    assert points.shape == (8, 3)
    np.testing.assert_allclose(points.mean(axis=0), (0.25, 0.0, 0.10), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(points - (0.25, 0.0, 0.10), axis=1), HALF * math.sqrt(3))
    assert lowest_point_z(scene_model, scene_data, "cube") == pytest.approx(0.10 - HALF * math.sqrt(2))


def test_a_framed_region_follows_its_body(scene_model: mujoco.MjModel, scene_data: mujoco.MjData) -> None:
    # The goal marker is yawed 90 degrees, so the region's +x (5 cm ahead of it) points along world +y.
    goal = mocap_id(scene_model, "goal")
    scene_data.mocap_pos[goal] = (0.30, -0.10, 0.0)
    scene_data.mocap_quat[goal] = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))
    region = BoxRegion(center=(0.05, 0.0, 0.02), half_size=(0.02, 0.02, 0.02), frame="goal")
    set_object_pose(scene_model, scene_data, "cube", (0.30, -0.05, HALF))
    assert in_region(scene_model, scene_data, "cube", region)
    set_object_pose(scene_model, scene_data, "cube", (0.35, -0.10, HALF))  # where an unrotated frame puts it
    assert not in_region(scene_model, scene_data, "cube", region)
    scene_data.mocap_pos[goal] = (0.35, 0.0, 0.0)  # move the marker: the region moves with it
    set_object_pose(scene_model, scene_data, "cube", (0.35, 0.05, HALF))
    assert in_region(scene_model, scene_data, "cube", region)


@pytest.mark.parametrize(
    ("pos", "inside"),
    [
        ((0.30, 0.10, 0.015), True),
        ((0.30 + 0.028, 0.10 + 0.028, 0.015), True),  # 3.96 cm out along the diagonal
        ((0.30 + 0.029, 0.10 + 0.029, 0.015), False),  # 4.10 cm: outside the circle, inside its square
        ((0.30, 0.10, 0.041), False),
        ((0.30, 0.10, -0.001), False),
    ],
)
def test_cylinder_region_is_round_and_bounded_in_height(
    scene_model: mujoco.MjModel,
    scene_data: mujoco.MjData,
    pos: tuple[float, float, float],
    inside: bool,
) -> None:
    patch = CylinderRegion(center=(0.30, 0.10, 0.02), radius=0.04, half_height=0.02)
    set_object_pose(scene_model, scene_data, "cube", pos)
    assert in_region(scene_model, scene_data, "cube", patch) is inside


def test_whole_containment_of_a_sphere_is_conservative(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    centre = object_position(scene_model, scene_data, "ball")
    fits = CylinderRegion(center=tuple(centre), radius=HALF * math.sqrt(2) + 1e-6, half_height=HALF + 1e-6)
    hugs = CylinderRegion(center=tuple(centre), radius=HALF + 1e-3, half_height=HALF + 1e-6)
    assert in_region(scene_model, scene_data, "ball", fits, whole=True)
    # The ball would fit, but the corners of its bounding box do not: whole=True errs on the strict side.
    assert not in_region(scene_model, scene_data, "ball", hugs, whole=True)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: BoxRegion(center=(0.0, 0.0), half_size=(0.1, 0.1, 0.1)), "center"),  # type: ignore[arg-type]
        (lambda: BoxRegion(center=(0.0, 0.0, math.nan), half_size=(0.1, 0.1, 0.1)), "center"),
        (lambda: BoxRegion(center=(0.0, 0.0, 0.0), half_size=(0.1, 0.0, 0.1)), "half_size"),
        (lambda: BoxRegion(center=(0.0, 0.0, 0.0), half_size=(0.1, 0.1, math.inf)), "half_size"),
        (lambda: CylinderRegion(center=(0.0, 0.0, 0.0), radius=-0.1, half_height=0.1), "radius"),
        (lambda: CylinderRegion(center=(0.0, 0.0, 0.0), radius=0.1, half_height=0.0), "half_height"),
        (lambda: CylinderRegion(center=(0.0, 0.0), radius=0.1, half_height=0.1), "center"),  # type: ignore[arg-type]
    ],
)
def test_regions_reject_bad_shapes(make: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make()  # type: ignore[operator]


def test_regions_normalise_to_tuples_of_floats() -> None:
    region = BoxRegion(center=[0, 0, 1], half_size=[1, 2, 3])  # type: ignore[arg-type]
    assert region.center == (0.0, 0.0, 1.0)
    assert region.half_size == (1.0, 2.0, 3.0)
    assert hash(region) == hash(BoxRegion(center=(0.0, 0.0, 1.0), half_size=(1.0, 2.0, 3.0)))


@pytest.mark.parametrize(
    "region",
    [
        BoxRegion(center=(0.0, 0.0, 0.0), half_size=(0.1, 0.1, 0.1), frame="bin"),
        CylinderRegion(center=(0.0, 0.0, 0.0), radius=0.1, half_height=0.1, frame="bin"),
    ],
)
def test_a_missing_frame_body_is_named(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData, region: PlacementRegion
) -> None:
    with pytest.raises(ValueError, match="no body named 'bin'"):
        in_region(scene_model, scene_data, "cube", region)


def test_missing_objects_and_objects_without_geoms_are_explained(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    with pytest.raises(ValueError, match=r"No object \(body\) named 'cubes'"):
        in_region(scene_model, scene_data, "cubes", GOAL)
    spec = build_spec(CONTACT_SCENE)
    spec.worldbody.add_body(name="anchor", pos=(0.1, 0.1, 0.1))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert in_region(model, data, "anchor", BoxRegion(center=(0.1, 0.1, 0.1), half_size=(0.01, 0.01, 0.01)))
    with pytest.raises(ValueError, match="'anchor' has no geoms"):
        in_region(model, data, "anchor", GOAL, whole=True)


def test_table_top_height(scene_model: mujoco.MjModel, scene_data: mujoco.MjData) -> None:
    assert table_top_z(scene_model, scene_data) == pytest.approx(0.0, abs=1e-12)
    spec = build_spec(CONTACT_SCENE)
    spec.geom("table").pos = (0.22, 0.0, 0.05)
    raised = spec.compile()
    data = mujoco.MjData(raised)
    mujoco.mj_forward(raised, data)
    assert table_top_z(raised, data) == pytest.approx(0.05 + 0.015)
    bare = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom size='1 1 0.1' type='box'/></worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="no table geom"):
        table_top_z(bare, mujoco.MjData(bare))


def test_object_speed_is_the_linear_speed_of_the_centre(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    set_object_pose(scene_model, scene_data, "cube", (0.25, 0.0, 0.2), linvel=(0.3, 0.0, -0.4))
    assert object_speed(scene_model, scene_data, "cube") == pytest.approx(0.5)
    set_object_pose(scene_model, scene_data, "cube", (0.25, 0.0, 0.2), YAW_45, angvel=(0.0, 0.0, 20.0))
    assert object_speed(scene_model, scene_data, "cube") == pytest.approx(
        0.0, abs=1e-12
    )  # spinning on the spot


# --- resting window ---------------------------------------------------------------------------------------


def test_a_settled_cube_rests_after_exactly_the_window(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    control_steps(scene_model, scene_data, 15)  # let the sunk cube settle onto the table
    tracker = RestingTracker("cube")
    assert (tracker.max_speed_mps, tracker.steps) == (RESTING_SPEED_MPS, DEFAULT_RESTING_STEPS)
    tracker.reset(scene_model, scene_data)
    results = []
    for _ in range(DEFAULT_RESTING_STEPS + 2):
        control_steps(scene_model, scene_data)
        results.append(tracker.update(scene_model, scene_data))
    assert results == [False] * (DEFAULT_RESTING_STEPS - 1) + [True] * 3
    assert tracker.resting
    assert tracker.count == DEFAULT_RESTING_STEPS + 2
    assert tracker.speed_mps < 1e-3


def test_a_thrown_cube_never_rests_in_flight_and_rests_once_it_has_landed(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    # Thrown up and sideways from a spot well clear of the arm.
    set_object_pose(scene_model, scene_data, "cube", (0.35, -0.15, 0.08), linvel=(0.0, 0.3, 1.0))
    tracker = RestingTracker("cube")
    tracker.reset(scene_model, scene_data)
    flight = []
    while object_position(scene_model, scene_data, "cube")[2] > 0.03:
        control_steps(scene_model, scene_data)
        flight.append(tracker.update(scene_model, scene_data))
    assert len(flight) > 5
    assert not any(flight)
    for _ in range(60):
        control_steps(scene_model, scene_data)
        tracker.update(scene_model, scene_data)
    assert tracker.resting


def test_the_apex_of_a_throw_is_caught_by_the_displacement_speed(
    scene_model: mujoco.MjModel, scene_data: mujoco.MjData
) -> None:
    # Each state has zero velocity, but the cube is 1 cm further on every step: 0.3 m/s on average.
    tracker = RestingTracker("cube", steps=1)
    set_object_pose(scene_model, scene_data, "cube", (0.25, 0.0, 0.10))
    tracker.reset(scene_model, scene_data)
    for step in range(1, 6):
        _advance(scene_model, scene_data, (0.25 + 0.01 * step, 0.0, 0.10))
        assert object_speed(scene_model, scene_data, "cube") == 0.0
        assert not tracker.update(scene_model, scene_data)
        assert tracker.speed_mps == pytest.approx(0.3)


def test_one_fast_step_restarts_the_window(scene_model: mujoco.MjModel, scene_data: mujoco.MjData) -> None:
    tracker = RestingTracker("cube", steps=3)
    tracker.reset(scene_model, scene_data)
    pos = tuple(object_position(scene_model, scene_data, "cube"))
    states = [pos, pos, (pos[0] + 0.01, pos[1], pos[2]), *[(pos[0] + 0.01, pos[1], pos[2])] * 3]
    results = []
    for state in states:
        _advance(scene_model, scene_data, state)
        results.append(tracker.update(scene_model, scene_data))
    assert results == [False, False, False, False, False, True]


def test_the_speed_limit_is_strict(scene_model: mujoco.MjModel, scene_data: mujoco.MjData) -> None:
    tracker = RestingTracker("cube", steps=1)
    tracker.reset(scene_model, scene_data)
    pos = (0.25, 0.0, 0.2)
    set_object_pose(scene_model, scene_data, "cube", pos, linvel=(RESTING_SPEED_MPS, 0.0, 0.0))
    tracker.reset(scene_model, scene_data)
    scene_data.time += CONTROL_DT
    assert not tracker.update(scene_model, scene_data)  # exactly 1 cm/s is not "below 1 cm/s"
    set_object_pose(scene_model, scene_data, "cube", pos, linvel=(0.99 * RESTING_SPEED_MPS, 0.0, 0.0))
    scene_data.time += CONTROL_DT
    assert tracker.update(scene_model, scene_data)


def test_reset_starts_a_new_window(scene_model: mujoco.MjModel, scene_data: mujoco.MjData) -> None:
    tracker = RestingTracker("cube", steps=2)
    tracker.reset(scene_model, scene_data)
    pos = tuple(object_position(scene_model, scene_data, "cube"))
    for _ in range(2):
        _advance(scene_model, scene_data, pos)
        tracker.update(scene_model, scene_data)
    assert tracker.resting
    tracker.reset(scene_model, scene_data)
    assert (tracker.count, tracker.resting) == (0, False)
    assert math.isnan(tracker.speed_mps)


def test_the_tracker_explains_misuse(scene_model: mujoco.MjModel, scene_data: mujoco.MjData) -> None:
    tracker = RestingTracker("cube")
    with pytest.raises(RuntimeError, match="call reset"):
        tracker.update(scene_model, scene_data)
    tracker.reset(scene_model, scene_data)
    with pytest.raises(ValueError, match="once per control step"):
        tracker.update(scene_model, scene_data)  # no time has passed
    with pytest.raises(ValueError, match="max_speed_mps"):
        RestingTracker("cube", max_speed_mps=0.0)
    with pytest.raises(ValueError, match="max_speed_mps"):
        RestingTracker("cube", max_speed_mps=math.nan)
    with pytest.raises(ValueError, match="steps"):
        RestingTracker("cube", steps=0)
    with pytest.raises(ValueError, match="'nothing'"):
        RestingTracker("nothing").reset(scene_model, scene_data)
