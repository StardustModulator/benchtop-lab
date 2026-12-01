# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`obstacle_place` on constructed states: the goal check, `route` read from moves of the cube, collisions
with the wall, drops, stages and layouts."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from benchtop_sim import ObstaclePlaceTask, make_task
from benchtop_sim.builder import mocap_id
from benchtop_sim.constructed import CONTROL_DT, RESTING_SINK, grasp_in_air, set_arm, set_object_pose
from benchtop_sim.ik import DampedLeastSquaresIK, IKTarget
from benchtop_sim.kinematics import so101_chain
from benchtop_sim.oracles import top_down_rotation
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.rng import RngStreams
from benchtop_sim.route import ROUTE_CODES, WallFrame, classify_route, route_name
from benchtop_sim.so101 import HOME
from benchtop_sim.tasks._shared import CUBE_HALF_EDGE, yaw_quat
from benchtop_sim.tasks._wall import WALL, WALL_HALF_EXTENTS
from benchtop_sim.tasks.obstacle_place import (
    CUBE_OFFSET_M,
    GOAL_OFFSET_M,
    OBSTACLE_CUBE,
    OBSTACLE_WORKSPACE,
    ROUTE_MARGIN_M,
    SIDEWAYS_M,
    WALL_TURN_DEG,
)
from benchtop_sim.tasks.push import GOAL, GOAL_HALF_THICKNESS

CUBE = OBSTACLE_CUBE.name
H = CUBE_HALF_EDGE
WALL_AT = (0.22, 0.0)  # yaw 0: u is the world +x, v the world +y (the arm's left)
LOW = H - RESTING_SINK
START = (0.16, 0.0, LOW)
GOAL_AT = (0.28, 0.0, GOAL_HALF_THICKNESS)
SETTLED = 11  # a teleported cube moved since the previous step: the 10-step window starts one step later
HALF = WALL_HALF_EXTENTS[1]


class Bench:
    """An `ObstaclePlaceTask` on hand-built states: each `tick` advances time by one control step."""

    def __init__(self, yaw: float = 0.0) -> None:
        self.task = ObstaclePlaceTask()
        self.model = self.task.scene_spec().build()
        self.data = mujoco.MjData(self.model)
        self.data.mocap_pos[mocap_id(self.model, WALL.name)] = (*WALL_AT, WALL_HALF_EXTENTS[2])
        self.data.mocap_quat[mocap_id(self.model, WALL.name)] = yaw_quat(yaw)
        self.data.mocap_pos[mocap_id(self.model, GOAL.name)] = GOAL_AT
        set_arm(self.model, self.data, HOME)
        set_object_pose(self.model, self.data, CUBE, START)
        self.task.begin_episode(self.model, self.data)
        self.ik = DampedLeastSquaresIK(so101_chain(self.model))

    def tick(self, steps: int = 1) -> list[tuple[bool, str | None, frozenset[str]]]:
        out = []
        for _ in range(steps):
            self.data.time += CONTROL_DT
            mujoco.mj_forward(self.model, self.data)
            status = self.task.evaluate(self.model, self.data)
            out.append((status.success, status.stage, status.failure_flags))
        return out

    def move(self, *points: tuple[float, float, float]) -> list[tuple[bool, str | None, frozenset[str]]]:
        """Teleport the cube through `points`, one control step each."""
        out = []
        for point in points:
            set_object_pose(self.model, self.data, CUBE, point)
            out += self.tick()
        return out

    def grasp_at(self, centre: tuple[float, float, float]) -> None:
        tcp = np.asarray(centre, dtype=np.float64)
        for _ in range(2):  # the jaws hold the cube a little off the tool-centre point: aim again once
            pose = self.ik.solve(IKTarget(tcp, rotation=top_down_rotation(math.pi / 2)))
            assert pose.converged
            time = self.data.time
            grasp_in_air(self.model, self.data, CUBE, tuple(pose.lerobot(35.0)))
            self.data.time = time
            tcp = tcp + (np.asarray(centre) - self.data.body(CUBE).xpos)

    def metrics(self) -> dict[str, float]:
        return dict(self.task.metrics(self.model, self.data))


@pytest.fixture
def bench() -> Bench:
    return Bench()


def around(side: float, height: float = 0.03) -> list[tuple[float, float, float]]:
    """The cube carried 3 cm up, sideways past one end of the wall, across, and set down in the goal."""
    v = side * 0.12
    xs = np.linspace(START[0], GOAL_AT[0], 9)
    path = [(START[0], v * t, height) for t in np.linspace(0.0, 1.0, 7)]
    path += [(float(x), v, height) for x in xs[1:]]
    path += [(GOAL_AT[0], v * t, height) for t in np.linspace(1.0, 0.0, 7)[1:]]
    return [*path, (GOAL_AT[0], 0.0, LOW)]


ROUND = around(1.0)[:-1]  # around the left end, ending 3 cm over the goal


def test_the_cube_at_rest_in_the_goal_succeeds(bench: Bench) -> None:
    bench.move(*ROUND)
    results = bench.move((GOAL_AT[0] + 0.02, GOAL_AT[1] - 0.01, LOW)) + bench.tick(SETTLED - 1)
    assert [success for success, _, _ in results] == [False] * (SETTLED - 1) + [True]
    assert bench.metrics()["final_object_error_m"] == pytest.approx(math.hypot(0.02, 0.01), abs=1e-9)


@pytest.mark.parametrize(
    ("name", "pos"),
    [
        ("held 3 cm up over the goal", (GOAL_AT[0], 0.0, H + 0.03)),
        ("a corner over the goal's edge", (GOAL_AT[0] + 0.03, 0.0, LOW)),
        ("on the far side, beside the goal", (GOAL_AT[0], 0.09, LOW)),
        ("tunnelled into the table", (GOAL_AT[0], 0.0, LOW - 0.004)),
    ],
)
def test_not_in_the_goal_is_not_success(bench: Bench, name: str, pos: tuple[float, float, float]) -> None:
    bench.move(*ROUND, pos)
    assert bench.task.route == "left"
    assert not any(success for success, _, _ in bench.tick(SETTLED + 5)), name


def test_a_cube_still_in_the_jaws_over_the_goal_is_not_success(bench: Bench) -> None:
    bench.move(*ROUND)
    bench.grasp_at((GOAL_AT[0], 0.0, H + 0.002))
    assert bench.task.route == "left"
    assert not any(success for success, _, _ in bench.tick(SETTLED + 5))


@pytest.mark.parametrize(("side", "route"), [(1.0, "left"), (-1.0, "right")])
def test_carrying_the_cube_around_an_end_is_that_route(bench: Bench, side: float, route: str) -> None:
    path = around(side)
    bench.move(*path)
    assert bench.task.route == route
    assert route_name(bench.metrics()["route"]) == route
    assert bench.metrics()["collisions_with_obstacle"] == 0.0
    results = bench.tick(SETTLED)
    assert results[-1][0], "placed by either route, the cube succeeds"


def test_the_route_is_reported_from_the_first_step_on_the_far_side(bench: Bench) -> None:
    routes = []
    for point in around(1.0):
        bench.move(point)
        routes.append((point[0] > WALL_AT[0], bench.metrics()["route"]))
    assert all(code == ROUTE_CODES["left"] for far, code in routes if far)
    assert all(code == ROUTE_CODES["none"] for far, code in routes if not far)


@pytest.mark.parametrize("v", [0.0, 0.05, HALF + 0.009, -(HALF + 0.009)])
def test_lifting_the_cube_over_the_wall_is_route_none_and_never_succeeds(bench: Bench, v: float) -> None:
    over = [(START[0], v, 0.08), (WALL_AT[0] - 0.01, v, 0.08), (WALL_AT[0] + 0.01, v, 0.08)]
    results = bench.move(*over, (GOAL_AT[0], 0.0, 0.08), (GOAL_AT[0], 0.0, LOW)) + bench.tick(SETTLED + 5)
    assert bench.task.route == "none"
    assert bench.metrics()["route"] == 0.0
    assert not any(success for success, _, _ in results)
    assert {stage for _, stage, _ in results} == {None}


def test_a_cube_pushed_through_the_wall_never_succeeds(bench: Bench) -> None:
    xs = np.linspace(START[0], GOAL_AT[0], 13)  # at table height, straight through the wall
    results = bench.move(*((float(x), 0.0, LOW) for x in xs)) + bench.tick(SETTLED + 5)
    assert bench.task.route == "none"
    assert not any(success for success, _, _ in results)
    assert bench.metrics()["collisions_with_obstacle"] >= 1.0


@pytest.mark.parametrize(
    ("beyond", "route"),
    [(0.011, "none"), (0.021, "none"), (0.0215, "left"), (-0.021, "none"), (-0.0215, "right")],
)
def test_passing_just_beyond_an_end_must_clear_the_margin(bench: Bench, beyond: float, route: str) -> None:
    v = math.copysign(HALF + abs(beyond), beyond)
    bench.move((START[0], v, 0.08), (GOAL_AT[0], v, 0.08))
    assert bench.task.route == route


def test_the_margin_is_the_cubes_half_diagonal() -> None:
    assert pytest.approx(math.hypot(H, H)) == ROUTE_MARGIN_M


@pytest.mark.parametrize(
    ("beyond", "yaw_deg"), [(0.011, 0.0), (H + 0.002, 45.0), (ROUTE_MARGIN_M - 0.002, 45.0)]
)
def test_a_table_height_crossing_inside_the_margin_overlaps_the_wall(
    bench: Bench, beyond: float, yaw_deg: float
) -> None:
    """Regression (S13 review): with the old 1 cm margin a cube 1.1 cm past the end, square to the wall,
    was `left` although it overlaps the wall by 4 mm; turned 45°, it overlaps nearer than its half-diagonal.
    """
    v = HALF + beyond
    turned = yaw_quat(math.radians(yaw_deg))
    set_object_pose(bench.model, bench.data, CUBE, (WALL_AT[0], v, LOW), turned)
    bench.tick()
    assert bench.metrics()["collisions_with_obstacle"] >= 1.0  # the cube there is inside the wall's end
    for x in (WALL_AT[0] - 0.01, WALL_AT[0] + 0.01):
        set_object_pose(bench.model, bench.data, CUBE, (x, v, LOW), turned)
        bench.tick()
    assert bench.task.route == "none"


@pytest.mark.parametrize("yaw_deg", [0.0, 45.0])
def test_a_table_height_crossing_beyond_the_margin_clears_the_wall_and_counts(
    bench: Bench, yaw_deg: float
) -> None:
    v = HALF + ROUTE_MARGIN_M + 0.001
    turned = yaw_quat(math.radians(yaw_deg))
    for x in (WALL_AT[0] - 0.01, WALL_AT[0], WALL_AT[0] + 0.01):
        set_object_pose(bench.model, bench.data, CUBE, (x, v, LOW), turned)
        bench.tick()
    assert bench.metrics()["collisions_with_obstacle"] == 0.0
    assert bench.task.route == "left"


@pytest.mark.parametrize("yaw_deg", [40.0, -40.0])
def test_a_turned_wall_reads_left_and_right_in_its_own_frame(yaw_deg: float) -> None:
    bench = Bench(yaw=math.radians(yaw_deg))
    frame = WallFrame(centre=WALL_AT, yaw=math.radians(yaw_deg), half_length=HALF)

    def at(u: float, v: float) -> tuple[float, float, float]:
        x, y, z = (float(c) for c in frame.to_world(u, v, 0.03))
        return (x, y, z)

    for side, route in ((1.0, "left"), (-1.0, "right")):
        bench.move(at(-0.06, 0.0), at(-0.06, side * 0.12), at(0.06, side * 0.12), at(0.06, 0.0))
        assert bench.task.route == route, (yaw_deg, side)
        bench.move(at(0.06, side * 0.12), at(-0.06, side * 0.12))  # back the same way
        assert bench.task.route == "none"


def test_going_around_and_back_resets_the_route(bench: Bench) -> None:
    path = around(1.0)
    bench.move(*path[:-1])
    assert bench.task.route == "left"
    bench.move((GOAL_AT[0], -0.12, 0.03), (START[0], -0.12, 0.03))  # back around the right end
    assert route_name(bench.metrics()["route"]) == "none"


def test_touching_the_wall_counts_collisions_every_step(bench: Bench) -> None:
    face = WALL_AT[0] - WALL_HALF_EXTENTS[0] - H + 2e-4  # the cube pressed against the near face
    results = bench.move((face, 0.0, LOW), (face, 0.01, LOW), (START[0], 0.0, LOW))
    assert [flags for _, _, flags in results] == [{"collision"}, {"collision"}, frozenset()]
    assert bench.metrics()["collisions_with_obstacle"] == 2.0


def test_the_arm_touching_the_wall_is_a_collision(bench: Bench) -> None:
    pose = bench.ik.solve(
        IKTarget(np.array([WALL_AT[0], 0.0, 0.045]), rotation=top_down_rotation(math.pi / 2))
    )
    set_arm(bench.model, bench.data, tuple(pose.lerobot(0.0)))  # fingertips inside the wall's top
    assert bench.tick()[0][2] == {"collision"}
    assert bench.metrics()["collisions_with_obstacle"] == 1.0
    assert bench.metrics()["max_contact_force"] > 0.0


def test_letting_go_away_from_the_goal_is_a_drop_and_over_it_is_not(bench: Bench) -> None:
    bench.grasp_at((0.16, 0.10, 0.07))
    bench.tick(3)
    set_object_pose(bench.model, bench.data, CUBE, (0.30, -0.12, 0.10))  # out of the jaws, in the air
    assert bench.tick()[0][2] == {"dropped"}
    bench.grasp_at((0.16, 0.10, 0.07))
    bench.tick(3)
    set_object_pose(bench.model, bench.data, CUBE, (GOAL_AT[0] + 0.03, 0.0, 0.06))  # over the goal circle
    assert bench.tick()[0][2] == frozenset()
    assert bench.metrics()["drops"] == 1.0


def test_stages_run_reach_grasp_route_place(bench: Bench) -> None:
    bench.grasp_at((START[0], 0.0, 0.03))
    assert bench.tick()[0][1] == "grasp"
    bench.move((START[0], 0.12, 0.05), (GOAL_AT[0], 0.12, 0.05))
    assert bench.tick()[0][1] == "route"
    results = bench.move((GOAL_AT[0], 0.0, LOW)) + bench.tick(SETTLED - 1)  # set down in the goal
    assert [stage for _, stage, _ in results[:-1]] == ["route"] * (SETTLED - 1)
    assert results[-1][:2] == (True, "place")


def test_a_cube_off_the_table_is_flagged(bench: Bench) -> None:
    assert "off_table" in bench.move((0.70, 0.0, -0.10))[0][2]


def test_evaluate_before_begin_episode_says_what_to_do() -> None:
    task = ObstaclePlaceTask()
    model = task.scene_spec().build()
    with pytest.raises(RuntimeError, match=r"call begin_episode\(\) first"):
        task.evaluate(model, mujoco.MjData(model))


def test_registry_and_defaults() -> None:
    task = make_task("obstacle_place")
    assert isinstance(task, ObstaclePlaceTask)
    assert task.stages == ("reach", "grasp", "route", "place")
    assert task.route == "none"
    assert [obj.name for obj in task.scene_spec().objects] == [CUBE, WALL.name, GOAL.name]
    assert "green circle" in task.instruction(np.random.default_rng(0))
    assert set(task.metric_help) >= {"route", "collisions_with_obstacle"}


@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_layouts_put_the_wall_between_the_cube_and_the_goal(region: str) -> None:
    task = ObstaclePlaceTask()
    for seed in range(200):
        init = task.sample_init(RngStreams.from_seed(seed).objects, region)  # type: ignore[arg-type]
        wall = init.objects[WALL.name]
        assert OBSTACLE_WORKSPACE.contains(region, wall.pos)  # type: ignore[arg-type]
        w, _, _, z = wall.quat
        yaw = 2.0 * math.atan2(z, w)
        radial = math.atan2(wall.pos[1], wall.pos[0])
        assert abs(math.degrees(math.remainder(yaw - radial, 2 * math.pi))) <= WALL_TURN_DEG + 1e-9
        frame = WallFrame(centre=wall.pos[:2], yaw=yaw, half_length=HALF)
        (cube_u, cube_v), (goal_u, goal_v) = frame.to_local(
            [init.objects[CUBE].pos, init.objects[GOAL.name].pos]
        )
        assert abs(cube_u + CUBE_OFFSET_M[0]) <= CUBE_OFFSET_M[1] + 1e-12
        assert abs(goal_u - GOAL_OFFSET_M[0]) <= GOAL_OFFSET_M[1] + 1e-12
        assert max(abs(cube_v), abs(goal_v)) <= SIDEWAYS_M + 1e-12
        # The straight line from the cube to the goal runs through the wall: no route without going around.
        assert classify_route([(cube_u, cube_v), (goal_u, goal_v)], HALF) == "none"
        assert init.objects[CUBE].pos[2] == H
        assert init.objects[GOAL.name].pos[2] == GOAL_HALF_THICKNESS


def test_layouts_are_deterministic_per_seed() -> None:
    task = ObstaclePlaceTask()
    assert task.sample_init(RngStreams.from_seed(4).objects, "in_distribution") == task.sample_init(
        RngStreams.from_seed(4).objects, "in_distribution"
    )


def test_bad_options_are_refused() -> None:
    with pytest.raises(ValueError, match="max_height_m"):
        ObstaclePlaceTask(max_height_m=0.03)
    with pytest.raises(ValueError, match="reach_radius_m"):
        ObstaclePlaceTask(reach_radius_m=0.0)
    sloped = Sector(radius=(0.21, 0.23), yaw_deg=(-25.0, 25.0), height=(0.0, 0.05))
    outer = Sector(radius=(0.2, 0.24), yaw_deg=(-35.0, 35.0), height=(0.0, 0.05))
    with pytest.raises(ValueError, match="flat"):
        ObstaclePlaceTask(workspace=Workspace(in_distribution=sloped, outer=outer))


def test_the_task_card_states_the_layout_the_code_uses() -> None:
    from benchtop_sim.tasks import obstacle_place

    doc = " ".join((obstacle_place.__doc__ or "").split())
    length, thickness, height = (round(200 * v, 1) for v in (HALF, *WALL_HALF_EXTENTS[::2]))
    assert f"({length:g} cm long, {thickness:g} cm thick, {height:g} cm tall)" in doc
    assert f"the cube {CUBE_OFFSET_M[0] * 100:g} cm (± {CUBE_OFFSET_M[1] * 1000:g} mm) in front" in doc
    assert f"goal circle {GOAL_OFFSET_M[0] * 100:g} cm (± {GOAL_OFFSET_M[1] * 1000:g} mm) behind" in doc
    assert f"up to {WALL_TURN_DEG:g}° more" in doc
    assert f"up to {SIDEWAYS_M * 100:g} cm to either side" in doc
