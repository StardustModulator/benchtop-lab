# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The open-top box: the `"bin"` object shape, what counts as in or entered, layouts and drop counting."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import pytest

from benchtop_sim.builder import mocap_id
from benchtop_sim.constructed import RESTING_SINK, set_object_pose
from benchtop_sim.describe import describe_task
from benchtop_sim.grasp import GraspCheck
from benchtop_sim.placement import in_region
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.tasks._box import (
    BOX,
    BOX_FLOOR_TOP,
    BOX_HALF_DIAGONAL,
    BOX_INNER_HALF,
    CUBE_HALF_DIAGONAL,
    DropCounter,
    box_region,
    entered_box,
    over_box,
    sample_layout,
    supported,
)
from benchtop_sim.tasks._shared import cube_spec, horizontal_distance, yaw_quat
from benchtop_sim.tasks.pick_place import PICK_PLACE_WORKSPACE
from benchtop_sim.tasks.sort import SORT_WORKSPACE

if TYPE_CHECKING:
    from collections.abc import Callable

    from benchtop_sim.regions import Region

BOX_AT = (0.22, 0.05, BOX.pos[2])
BOX_YAW = math.radians(30.0)
FLOOR_Z = BOX_AT[2] + BOX_FLOOR_TOP  # top of the box's floor in the world, 4 mm above the table
RIM_Z = BOX_AT[2] + BOX.size[2]


@pytest.fixture
def scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = SceneSpec(objects=(cube_spec("cube", (1.0, 0.0, 0.0, 1.0)), BOX)).build()
    data = mujoco.MjData(model)
    data.mocap_pos[mocap_id(model, BOX.name)] = BOX_AT
    data.mocap_quat[mocap_id(model, BOX.name)] = yaw_quat(BOX_YAW)
    mujoco.mj_forward(model, data)
    return model, data


def put(
    model: mujoco.MjModel, data: mujoco.MjData, offset: tuple[float, float, float], yaw: float = 0.0
) -> None:
    """Put the cube at an offset from the box centre, turned by `yaw`, both in the box's (yawed) frame."""
    rot = data.body(BOX.name).xmat.reshape(3, 3)
    pos = np.asarray(BOX_AT) + rot @ np.asarray(offset)
    set_object_pose(model, data, "cube", pos, yaw_quat(BOX_YAW + yaw))


# --- the bin shape -----------------------------------------------------------------------------------------


def test_bin_builds_a_floor_and_four_walls_around_an_open_top(
    scene: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    model, data = scene
    body = model.body(BOX.name).id
    names = sorted(model.geom(g).name for g in range(model.ngeom) if model.geom_bodyid[g] == body)
    assert names == ["box", "box_wall_nx", "box_wall_ny", "box_wall_px", "box_wall_py"]
    assert model.body_mocapid[body] >= 0
    assert model.body_jntnum[body] == 0  # a fixture: no joint, physics never moves it
    floor = data.geom("box")
    assert floor.xpos[2] + model.geom("box").size[2] == pytest.approx(FLOOR_Z)
    assert pytest.approx(0.004) == FLOOR_Z
    for wall in ("px", "nx", "py", "ny"):
        geom = data.geom(f"box_wall_{wall}")
        size = model.geom(f"box_wall_{wall}").size
        assert geom.xpos[2] + size[2] == pytest.approx(RIM_Z)  # walls reach the rim ...
        assert geom.xpos[2] - size[2] == pytest.approx(0.0, abs=1e-12)  # ... from the table top


def test_a_cube_dropped_in_the_box_lands_on_its_floor(scene: tuple[mujoco.MjModel, mujoco.MjData]) -> None:
    model, data = scene
    put(model, data, (0.01, -0.01, 0.04), yaw=0.4)
    for _ in range(600):
        mujoco.mj_step(model, data)
    lowest = data.body("cube").xpos[2] - 0.015
    assert lowest == pytest.approx(FLOOR_Z, abs=1e-3)
    assert in_region(model, data, "cube", box_region(0.04), whole=True)
    assert np.allclose(data.mocap_pos[0], BOX_AT)  # the cube did not move the box


@pytest.mark.parametrize(
    ("size", "match"),
    [
        ((0.04, 0.04, 0.015, 0.04), "leaves no room inside"),
        ((0.04, 0.02, 0.015, 0.03), "leaves no room inside"),
        ((0.04, 0.04, 0.002, 0.004), "leaves no room inside"),
        ((0.04, 0.04, 0.015), "needs `size` = .*wall thickness"),
    ],
)
def test_bin_sizes_must_leave_room_inside(size: tuple[float, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ObjectSpec("tray", "bin", size, pos=(0.2, 0.0, 0.015), movable=False, mocap=True)


def test_a_bin_cannot_be_movable() -> None:
    with pytest.raises(ValueError, match=r"cannot be movable.*drag it over an object"):
        ObjectSpec("tray", "bin", (0.04, 0.04, 0.015, 0.004), pos=(0.2, 0.0, 0.015))
    fixed = ObjectSpec("tray", "bin", (0.04, 0.04, 0.015, 0.004), pos=(0.2, 0.0, 0.015), movable=False)
    assert not fixed.placeable


def test_describe_calls_the_box_a_placed_fixture() -> None:
    roles = {entry.name: (entry.shape, entry.role) for entry in describe_task("pick_place").objects}
    assert roles == {"cube": ("box", "movable"), "box": ("bin", "placed fixture")}


# --- in the box, entered, over the box ---------------------------------------------------------------------


def test_region_spans_the_inside_from_below_the_floor_to_max_height() -> None:
    region = box_region(0.04)
    assert region.frame == BOX.name
    assert region.half_size[0] == pytest.approx(BOX_INNER_HALF)
    bottom = region.center[2] - region.half_size[2]
    top = region.center[2] + region.half_size[2]
    assert bottom == pytest.approx(BOX_FLOOR_TOP - 0.001)
    assert top == pytest.approx(BOX_FLOOR_TOP + 0.04)


@pytest.mark.parametrize("height", [0.03, 0.0, -0.01, math.nan, math.inf])
def test_region_must_fit_a_standing_cube(height: float) -> None:
    with pytest.raises(ValueError, match="must exceed the cube's edge"):
        box_region(height)


@pytest.mark.parametrize(
    ("offset", "yaw", "inside", "entered"),
    [
        ((0.0, 0.0, BOX_FLOOR_TOP + 0.015 - RESTING_SINK), 0.0, True, True),  # on the floor
        ((0.02, -0.02, BOX_FLOOR_TOP + 0.015 - RESTING_SINK), 0.0, True, True),  # in a corner, clear
        ((0.02, 0.0, BOX_FLOOR_TOP + 0.015 - RESTING_SINK), 0.785, False, True),  # turned into the wall
        ((0.0, 0.0, BOX_FLOOR_TOP + 0.045), 0.0, False, False),  # stacked: above the rim (see box_contents)
        ((0.0, 0.0, BOX_FLOOR_TOP + 0.024), 0.0, True, True),  # top 1 mm below the region's 4 cm ceiling
        ((0.0, 0.0, BOX_FLOOR_TOP + 0.026), 0.0, False, True),  # 1 mm too high
        ((0.0, 0.0, 0.08), 0.0, False, False),  # held above the box
        ((0.0, 0.0, BOX.size[2] + 0.0151), 0.0, False, False),  # just above the rim, over the inside
        ((0.0, 0.0, -0.01), 0.0, False, True),  # tunnelled through the floor
        ((0.038, 0.0, BOX.size[2] + 0.015), 0.0, False, False),  # balanced on the rim
        ((0.07, 0.0, 0.015 - BOX.pos[2]), 0.0, False, False),  # on the table beside the box
    ],
)
def test_inside_and_entered(
    scene: tuple[mujoco.MjModel, mujoco.MjData],
    offset: tuple[float, float, float],
    yaw: float,
    inside: bool,
    entered: bool,
) -> None:
    model, data = scene
    put(model, data, offset, yaw)
    assert in_region(model, data, "cube", box_region(0.04), whole=True) is inside
    assert entered_box(model, data, "cube") is entered


def test_over_box_follows_the_box_and_ignores_height(scene: tuple[mujoco.MjModel, mujoco.MjData]) -> None:
    model, data = scene
    put(model, data, (0.03, 0.03, 0.2))
    assert over_box(model, data, "cube")
    put(model, data, (0.0, BOX_INNER_HALF + 0.002, 0.2))
    assert not over_box(model, data, "cube")


# --- layouts -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_layouts_keep_every_gap_and_the_key_objects_in_the_region(region: Region) -> None:
    rng = np.random.default_rng(7)
    for _ in range(300):
        key = int(rng.integers(4))
        layout = sample_layout(
            SORT_WORKSPACE,
            region,
            rng,
            cubes=4,
            box_gap_m=0.015,
            cube_gap_m=0.02,
            key_cube=key,
        )
        box = (*layout.box, 0.015)
        assert SORT_WORKSPACE.region_of(box) == region
        assert -math.pi / 4 <= layout.box_yaw < math.pi / 4
        for index, (x, y, yaw) in enumerate(layout.cubes):
            assert -math.pi <= yaw <= math.pi
            where = SORT_WORKSPACE.region_of((x, y, 0.015))
            assert where == region if (index == key or region == "in_distribution") else where is not None
            assert horizontal_distance((x, y), box) >= BOX_HALF_DIAGONAL + CUBE_HALF_DIAGONAL + 0.015 - 1e-12
            for other in layout.cubes[index + 1 :]:
                assert horizontal_distance((x, y), other[:2]) >= 2 * CUBE_HALF_DIAGONAL + 0.02 - 1e-12


def test_extrapolation_layouts_put_other_cubes_inside_the_band_too() -> None:
    rng = np.random.default_rng(3)
    regions = set()
    for _ in range(100):
        layout = sample_layout(
            SORT_WORKSPACE, "extrapolation", rng, cubes=4, box_gap_m=0.015, cube_gap_m=0.02, key_cube=2
        )
        regions |= {SORT_WORKSPACE.region_of((x, y, 0.015)) for x, y, _ in layout.cubes[:2]}
    assert regions == {"in_distribution", "extrapolation"}


def test_an_in_distribution_layout_does_not_depend_on_the_key_cube() -> None:
    layouts = [
        sample_layout(
            SORT_WORKSPACE,
            "in_distribution",
            np.random.default_rng(11),
            cubes=4,
            box_gap_m=0.015,
            cube_gap_m=0.02,
            key_cube=key,
        )
        for key in range(4)
    ]
    assert all(layout == layouts[0] for layout in layouts)


def test_a_layout_that_cannot_fit_says_so() -> None:
    with pytest.raises(RuntimeError, match="too small for the objects and gaps"):
        sample_layout(
            PICK_PLACE_WORKSPACE,
            "in_distribution",
            np.random.default_rng(0),
            cubes=1,
            box_gap_m=0.5,
            cube_gap_m=0.0,
        )
    with pytest.raises(ValueError, match="key_cube"):
        sample_layout(
            PICK_PLACE_WORKSPACE,
            "in_distribution",
            np.random.default_rng(0),
            cubes=1,
            box_gap_m=0.01,
            cube_gap_m=0.0,
            key_cube=1,
        )


# --- drops -------------------------------------------------------------------------------------------------

HELD = GraspCheck(True, True, True, on_table=False, clearance_m=0.05, grasped=True)
FREE_IN_AIR = GraspCheck(False, False, False, on_table=False, clearance_m=0.05, grasped=False)
ONE_JAW = GraspCheck(True, False, False, on_table=False, clearance_m=0.05, grasped=False)
ON_TABLE = GraspCheck(False, False, False, on_table=True, clearance_m=0.0, grasped=False)


def free() -> bool:
    return False


def resting_on_something() -> bool:
    return True


def test_letting_go_in_the_air_away_from_the_box_is_one_drop() -> None:
    counter = DropCounter()
    assert not counter.update(HELD, over_inside=False, supported=free)
    assert not counter.update(ONE_JAW, over_inside=False, supported=free)  # still touching: not yet dropped
    assert counter.update(FREE_IN_AIR, over_inside=False, supported=free)
    assert not counter.update(FREE_IN_AIR, over_inside=False, supported=free)  # counted once
    assert counter.drops == 1
    counter.reset()
    assert counter.drops == 0
    assert not counter.update(FREE_IN_AIR, over_inside=False, supported=free)  # never grasped: no drop


@pytest.mark.parametrize(
    ("check", "above", "support"),
    [(FREE_IN_AIR, True, free), (ON_TABLE, False, free), (FREE_IN_AIR, False, resting_on_something)],
    ids=["over-the-box", "on-the-table", "set-down-on-a-rim-or-cube"],
)
def test_releasing_over_the_box_or_onto_a_support_is_not_a_drop(
    check: GraspCheck, above: bool, support: Callable[[], bool]
) -> None:
    counter = DropCounter()
    counter.update(HELD, over_inside=False, supported=free)
    assert not counter.update(check, over_inside=above, supported=support)
    assert counter.drops == 0


def test_the_support_scan_runs_only_when_the_jaws_let_go() -> None:
    calls: list[int] = []

    def counted() -> bool:
        calls.append(1)
        return False

    counter = DropCounter()
    for check in (FREE_IN_AIR, HELD, HELD, ONE_JAW, FREE_IN_AIR, FREE_IN_AIR):
        counter.update(check, over_inside=False, supported=counted)
    assert len(calls) == 1


def test_supported_sees_the_table_the_rim_and_other_cubes_but_not_the_arm(
    scene: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    model, data = scene
    put(model, data, (0.07, 0.0, 0.015 - BOX.pos[2] - RESTING_SINK))
    assert supported(model, data, "cube")  # on the table
    put(model, data, (0.0, BOX_INNER_HALF + 0.002, BOX.size[2] + 0.015 - RESTING_SINK))
    assert supported(model, data, "cube")  # on the rim
    put(model, data, (0.0, 0.0, 0.2))
    assert not supported(model, data, "cube")  # in the air
