# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`stack`: alignment edge cases and adversarial stacks on constructed states, stages, drops, sampling."""

from __future__ import annotations

import math
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from benchtop_sim import StackTask, make_task
from benchtop_sim.constructed import CONTROL_DT, RESTING_SINK, grasp_in_air, set_arm, set_object_pose
from benchtop_sim.contacts import ROBOT, touching
from benchtop_sim.ik import DampedLeastSquaresIK, IKTarget
from benchtop_sim.kinematics import so101_chain
from benchtop_sim.oracles import top_down_rotation
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.rng import RngStreams
from benchtop_sim.so101 import HOME
from benchtop_sim.tasks._box import CUBE_HALF_DIAGONAL
from benchtop_sim.tasks._shared import CUBE_HALF_EDGE, horizontal_distance
from benchtop_sim.tasks.stack import (
    BASE_CUBE,
    BASE_ON_TABLE_M,
    MAX_TILT_DEG,
    SEAT_TOLERANCE_M,
    STACK_WORKSPACE,
    TOP_CUBE,
    StackPose,
    flat_tilt_deg,
    stack_check,
    stack_pose,
)

TOP, BASE = TOP_CUBE.name, BASE_CUBE.name
H = CUBE_HALF_EDGE
BASE_AT = (0.24, 0.02, H - RESTING_SINK)
SEATED_Z = BASE_AT[2] + 2 * H - RESTING_SINK  # the red cube resting on the blue one, sunk as on the table
START = (0.18, -0.10, H - RESTING_SINK)
SETTLED = 11  # a teleported cube moved since the previous step: the 10-step window starts one step later


def tilt(axis: str, degrees: float) -> tuple[float, float, float, float]:
    half = math.radians(degrees) / 2.0
    return (math.cos(half), *(math.sin(half) * (c == axis) for c in "xyz"))  # type: ignore[return-value]


class Bench:
    """A `StackTask` evaluated on hand-built states: each `tick` advances time by one control step."""

    def __init__(self, task: StackTask | None = None) -> None:
        self.task = task or StackTask()
        self.model = self.task.scene_spec().build()
        self.data = mujoco.MjData(self.model)
        set_arm(self.model, self.data, HOME)
        set_object_pose(self.model, self.data, BASE, BASE_AT)
        set_object_pose(self.model, self.data, TOP, START)
        self.task.begin_episode(self.model, self.data)
        self.ik = DampedLeastSquaresIK(so101_chain(self.model))

    def on_base(
        self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, quat: tuple[float, ...] = (1, 0, 0, 0)
    ) -> None:
        pos = (BASE_AT[0] + dx, BASE_AT[1] + dy, SEATED_Z + dz)
        set_object_pose(self.model, self.data, TOP, pos, quat)

    def tick(self, steps: int = 1) -> list[tuple[bool, str | None, frozenset[str]]]:
        out = []
        for _ in range(steps):
            self.data.time += CONTROL_DT
            mujoco.mj_forward(self.model, self.data)
            status = self.task.evaluate(self.model, self.data)
            out.append((status.success, status.stage, status.failure_flags))
        return out

    def succeeds_after_settling(self) -> bool:
        results = self.tick(SETTLED)
        assert not any(success for success, _, _ in results[: SETTLED - 1]), "only after the resting window"
        return results[-1][0]

    def grasp_at(self, centre: tuple[float, float, float]) -> None:
        """Grasp the red cube in the air, pointing down, with its centre close to `centre`."""
        tcp = np.asarray(centre, dtype=np.float64)
        for _ in range(2):  # the jaws hold the cube a little off the tool-centre point: aim again once
            pose = self.ik.solve(IKTarget(tcp, rotation=top_down_rotation(math.pi / 2)))
            assert pose.converged
            time = self.data.time
            grasp_in_air(self.model, self.data, TOP, tuple(pose.lerobot(50.0)))
            self.data.time = time
            tcp = tcp + (np.asarray(centre) - self.data.body(TOP).xpos)

    def metrics(self) -> dict[str, float]:
        return dict(self.task.metrics(self.model, self.data))


@pytest.fixture
def bench() -> Bench:
    return Bench()


def test_check_needs_all_four_parts() -> None:
    assert stack_check(aligned=True, seated=True, resting=True, released=True).success
    for missing in ("aligned", "seated", "resting", "released"):
        parts = {"aligned": True, "seated": True, "resting": True, "released": True, missing: False}
        assert not stack_check(**parts).success, missing


def test_flat_tilt_treats_every_face_alike() -> None:
    assert flat_tilt_deg(np.eye(3)) == pytest.approx(0.0)
    on_its_side = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)  # rolled 90 degrees: still flat
    assert flat_tilt_deg(on_its_side) == pytest.approx(0.0, abs=1e-6)
    for degrees in (5.0, 30.0, 45.0):
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        assert flat_tilt_deg(np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])) == pytest.approx(degrees)


def test_a_red_cube_square_on_the_blue_one_succeeds_once_at_rest(bench: Bench) -> None:
    bench.on_base()
    assert bench.succeeds_after_settling()
    assert bench.metrics()["final_object_error_m"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("dx", "dy", "aligned"),
    [
        (0.0099, 0.0, True),  # just inside the 1 cm tolerance
        (0.0, -0.0100, True),  # exactly at it: the tolerance is inclusive
        (0.0101, 0.0, False),  # just outside
        (0.0072, 0.0072, False),  # 7.2 mm on each axis is 1.02 cm off: the tolerance is a distance, not a box
        (0.0070, -0.0070, True),  # 9.9 mm off diagonally
        (0.013, 0.0, False),  # still balanced on the blue cube, but too far off
    ],
)
def test_alignment_is_the_distance_between_the_centres(
    bench: Bench, dx: float, dy: float, aligned: bool
) -> None:
    bench.on_base(dx, dy)
    assert bench.succeeds_after_settling() is aligned
    assert bench.metrics()["final_object_error_m"] == pytest.approx(math.hypot(dx, dy), abs=1e-9)


def test_the_tolerance_is_an_option() -> None:
    loose = Bench(StackTask(align_tolerance_m=0.015))
    loose.on_base(0.013)
    assert loose.succeeds_after_settling()
    tight = Bench(StackTask(align_tolerance_m=0.002))
    tight.on_base(0.003)
    assert not tight.succeeds_after_settling()


@pytest.mark.parametrize("value", [0.0, -0.01, 0.0151, math.nan, math.inf])
def test_bad_tolerances_are_refused(value: float) -> None:
    with pytest.raises(ValueError, match="align_tolerance_m"):
        StackTask(align_tolerance_m=value)


def test_bad_options_are_refused() -> None:
    with pytest.raises(ValueError, match="cube_gap_m"):
        StackTask(cube_gap_m=0.0)
    with pytest.raises(ValueError, match="reach_radius_m"):
        StackTask(reach_radius_m=-1.0)


def test_any_yaw_on_top_counts(bench: Bench) -> None:
    bench.on_base(quat=tilt("z", 45.0))  # turned 45 degrees: its corners overhang, still a stack
    assert bench.succeeds_after_settling()


@pytest.mark.parametrize(
    ("name", "dz", "quat"),
    [
        ("hovering 2 mm above", 0.002 + RESTING_SINK, (1, 0, 0, 0)),
        ("sunk 6 mm into the blue cube", -0.006, (1, 0, 0, 0)),
        ("tilted 15 degrees on an edge", 0.003, tilt("x", 15.0)),
    ],
)
def test_not_seated_is_not_a_stack(bench: Bench, name: str, dz: float, quat: tuple[float, ...]) -> None:
    bench.on_base(dz=dz, quat=quat)
    assert not bench.succeeds_after_settling(), name
    pose = stack_pose(bench.model, bench.data, TOP, BASE)
    assert pose.offset_m == pytest.approx(0.0, abs=1e-9)
    assert not pose.seated()
    height_ok = abs(pose.height_m - 2 * H) <= SEAT_TOLERANCE_M
    flat = pose.top_tilt_deg <= MAX_TILT_DEG
    # Each case fails for its own reason: no contact; too low; on an edge.
    assert (pose.touching, height_ok, flat) == {
        "hovering 2 mm above": (False, True, True),
        "sunk 6 mm into the blue cube": (True, False, True),
        "tilted 15 degrees on an edge": (True, True, False),
    }[name]


def test_a_slight_tilt_still_counts(bench: Bench) -> None:
    bench.on_base(dz=0.0017, quat=tilt("y", 8.0))  # an 8 degree tilt raises the lowest edge by about 2 mm
    assert stack_pose(bench.model, bench.data, TOP, BASE).touching
    assert bench.succeeds_after_settling()


def test_the_blue_cube_on_the_red_one_is_the_wrong_way_round(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, TOP, BASE_AT)
    set_object_pose(bench.model, bench.data, BASE, (BASE_AT[0], BASE_AT[1], SEATED_Z))
    assert not bench.succeeds_after_settling()


def test_a_stack_floating_off_the_table_does_not_count(bench: Bench) -> None:
    lift = 0.01
    set_object_pose(bench.model, bench.data, BASE, (BASE_AT[0], BASE_AT[1], BASE_AT[2] + lift))
    bench.on_base(dz=lift)
    pose = stack_pose(bench.model, bench.data, TOP, BASE)
    assert pose.touching
    assert pose.base_clearance_m > 0.009
    assert not bench.succeeds_after_settling()


@pytest.mark.parametrize("sink", [0.003, 0.01])
def test_a_stack_sunk_into_the_table_does_not_count(bench: Bench, sink: float) -> None:
    # Tunnelling never counts (PLAN §6.3): the blue cube must stand on the table, not in it.
    set_object_pose(bench.model, bench.data, BASE, (BASE_AT[0], BASE_AT[1], BASE_AT[2] - sink))
    bench.on_base(dz=-sink)
    pose = stack_pose(bench.model, bench.data, TOP, BASE)
    assert pose.touching
    assert pose.base_clearance_m < -BASE_ON_TABLE_M
    assert not pose.seated()
    assert not bench.succeeds_after_settling()


SEATED_POSE = StackPose(
    offset_m=0.0, height_m=2 * H, top_tilt_deg=0.0, base_tilt_deg=0.0, base_clearance_m=0.0, touching=True
)


@pytest.mark.parametrize(
    ("change", "seated"),
    [
        ({}, True),
        ({"touching": False}, False),
        ({"height_m": 2 * H + SEAT_TOLERANCE_M - 1e-6}, True),
        ({"height_m": 2 * H - SEAT_TOLERANCE_M - 1e-4}, False),
        ({"top_tilt_deg": MAX_TILT_DEG}, True),
        ({"top_tilt_deg": 15.0}, False),
        ({"base_tilt_deg": MAX_TILT_DEG}, True),
        ({"base_tilt_deg": 15.0}, False),
        ({"base_clearance_m": BASE_ON_TABLE_M}, True),
        ({"base_clearance_m": -BASE_ON_TABLE_M}, True),
        ({"base_clearance_m": BASE_ON_TABLE_M + 1e-4}, False),
        ({"base_clearance_m": -BASE_ON_TABLE_M - 1e-4}, False),
    ],
)
def test_each_part_of_seated_matters(change: dict[str, float | bool], seated: bool) -> None:
    pose = replace(SEATED_POSE, **change)  # type: ignore[arg-type]
    assert pose.seated() is seated


def test_a_blue_cube_tilted_15_degrees_is_not_a_base(bench: Bench) -> None:
    # Tilt the whole stack 15 degrees about the blue cube's lowest edge: the cubes still touch face to face,
    # but neither lies flat, so it is not a stack.
    angle = math.radians(15.0)
    pivot = np.array([BASE_AT[0], BASE_AT[1] - H, BASE_AT[2] - H])
    rot = np.array([[1, 0, 0], [0, math.cos(angle), -math.sin(angle)], [0, math.sin(angle), math.cos(angle)]])
    quat = tilt("x", 15.0)
    for name, centre in ((BASE, BASE_AT), (TOP, (BASE_AT[0], BASE_AT[1], SEATED_Z))):
        moved = pivot + rot @ (np.asarray(centre) - pivot)
        set_object_pose(bench.model, bench.data, name, tuple(moved), quat)
    pose = stack_pose(bench.model, bench.data, TOP, BASE)
    assert pose.touching
    assert pose.base_tilt_deg == pytest.approx(15.0, abs=1e-6)
    assert abs(pose.base_clearance_m) <= BASE_ON_TABLE_M
    assert not pose.seated()
    assert not bench.succeeds_after_settling()


def test_a_blue_cube_lying_on_its_side_still_counts(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, BASE, BASE_AT, tilt("x", 90.0))
    bench.on_base()
    assert bench.succeeds_after_settling()


def test_beside_the_blue_cube_is_not_on_it(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, TOP, (BASE_AT[0] + 2 * H - 2e-4, *BASE_AT[1:]))  # side by side
    assert not bench.succeeds_after_settling()
    assert stack_pose(bench.model, bench.data, TOP, BASE).touching


def test_held_on_the_blue_cube_is_aligned_but_not_released(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, BASE, (0.15, 0.15, BASE_AT[2]))  # out of the way of the grasp
    bench.grasp_at((BASE_AT[0], BASE_AT[1], SEATED_Z - 0.0005))
    set_object_pose(bench.model, bench.data, BASE, BASE_AT)  # back under the held cube
    results = bench.tick(SETTLED + 5)
    assert not any(success for success, _, _ in results)
    stages = [stage for _, stage, _ in results]
    assert "align" in stages, "held square on the blue cube reaches align"
    assert "release" not in stages


@pytest.mark.parametrize(("x", "touches"), [(0.100, True), (0.108, False)])
def test_the_arm_touching_only_the_blue_cube_is_not_released(x: float, touches: bool) -> None:
    bench = Bench()  # the stack pushed against the arm's base: the blue cube touches it, the red one does not
    set_object_pose(bench.model, bench.data, BASE, (x, 0.0, BASE_AT[2]))
    set_object_pose(bench.model, bench.data, TOP, (x + 0.008, 0.0, SEATED_Z))
    assert touching(bench.model, bench.data, BASE, ROBOT) is touches
    assert not touching(bench.model, bench.data, TOP, ROBOT)
    assert bench.succeeds_after_settling() is not touches


def test_held_above_the_blue_cube_is_transport(bench: Bench) -> None:
    bench.grasp_at((BASE_AT[0], BASE_AT[1], 0.08))
    stages = [stage for _, stage, _ in bench.tick(3)]
    assert stages[-1] == "transport"


def test_letting_go_away_from_the_blue_cube_is_a_drop_and_over_it_is_not(bench: Bench) -> None:
    bench.grasp_at((0.20, -0.10, 0.07))
    bench.tick(3)
    set_object_pose(bench.model, bench.data, TOP, (0.30, 0.12, 0.10))  # out of the jaws, in the air
    assert bench.tick()[0][2] == {"dropped"}
    assert bench.metrics()["drops"] == 1.0
    bench.grasp_at((0.20, -0.10, 0.07))
    bench.tick(3)
    set_object_pose(bench.model, bench.data, TOP, (BASE_AT[0] + 0.01, BASE_AT[1], 0.08))  # over its top face
    assert bench.tick()[0][2] == frozenset()
    assert bench.metrics()["drops"] == 1.0


def test_knocking_the_blue_cube_away_is_measured(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, BASE, (BASE_AT[0] + 0.03, BASE_AT[1] - 0.04, BASE_AT[2]))
    bench.tick()
    set_object_pose(bench.model, bench.data, BASE, BASE_AT)  # put back: the metric keeps the furthest
    bench.tick()
    assert bench.metrics()["base_displacement_m"] == pytest.approx(0.05, abs=1e-6)


def test_a_cube_off_the_table_is_flagged(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, BASE, (0.70, 0.0, -0.10))
    assert "off_table" in bench.tick()[0][2]


def test_evaluate_before_begin_episode_says_what_to_do() -> None:
    task = StackTask()
    model = task.scene_spec().build()
    with pytest.raises(RuntimeError, match=r"call begin_episode\(\) first"):
        task.evaluate(model, mujoco.MjData(model))


def test_registry_and_defaults() -> None:
    task = make_task("stack")
    assert isinstance(task, StackTask)
    assert task.align_tolerance_m == 0.01
    assert task.episode_length == 450
    assert [obj.name for obj in task.scene_spec().objects] == [TOP, BASE]
    assert "red cube on" in task.instruction(np.random.default_rng(0))


@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_layouts_keep_the_cubes_apart_and_in_their_region(region: str) -> None:
    task = StackTask()
    apart = 2 * CUBE_HALF_DIAGONAL + task.cube_gap_m
    for seed in range(200):
        init = task.sample_init(RngStreams.from_seed(seed).objects, region)  # type: ignore[arg-type]
        top, base = init.objects[TOP].pos, init.objects[BASE].pos
        assert horizontal_distance(top, base) >= apart
        for pos in (top, base):
            assert pos[2] == H
            assert STACK_WORKSPACE.contains(region, pos)  # type: ignore[arg-type]
    first = task.sample_init(RngStreams.from_seed(3).objects, "in_distribution")
    assert first == task.sample_init(RngStreams.from_seed(3).objects, "in_distribution")


def test_a_region_too_small_for_both_cubes_says_so() -> None:
    tiny = Sector(radius=(0.2, 0.201), yaw_deg=(0.0, 0.5), height=(H, H))
    outer = Sector(radius=(0.19, 0.21), yaw_deg=(-1.0, 1.0), height=(H, H))
    task = StackTask(workspace=Workspace(in_distribution=tiny, outer=outer))
    with pytest.raises(RuntimeError, match="too small"):
        task.sample_init(RngStreams.from_seed(0).objects, "in_distribution")


def test_a_sloped_workspace_is_refused() -> None:
    sloped = Sector(radius=(0.17, 0.27), yaw_deg=(-45.0, 45.0), height=(H, 0.05))
    outer = Sector(radius=(0.15, 0.3), yaw_deg=(-60.0, 60.0), height=(H, 0.05))
    with pytest.raises(ValueError, match="flat"):
        StackTask(workspace=Workspace(in_distribution=sloped, outer=outer))
