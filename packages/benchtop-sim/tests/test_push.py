# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`push`: the success check on constructed states (positive and adversarial), stages, sampling, options."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, PushTask, make_task
from benchtop_sim.constructed import CONTROL_DT, RESTING_SINK, grasp_in_air, set_arm, set_object_pose
from benchtop_sim.ik import DampedLeastSquaresIK, IKTarget
from benchtop_sim.kinematics import so101_chain
from benchtop_sim.oracles import top_down_rotation
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.rng import RngStreams
from benchtop_sim.so101 import HOME
from benchtop_sim.tasks.push import GOAL, PUSH_CUBE, PUSH_WORKSPACE, push_check

CUBE = PUSH_CUBE.name
GOAL_XY = (0.24, 0.05)
REST_Z = 0.015 - RESTING_SINK
START = (0.20, -0.04, REST_Z)
RESTING_STEPS = 10


class Bench:
    """A `PushTask` evaluated on hand-built states: each `tick` advances time by one control step."""

    def __init__(self) -> None:
        self.task = PushTask()
        self.model = self.task.scene_spec().build()
        self.data = mujoco.MjData(self.model)
        set_arm(self.model, self.data, HOME)
        self.data.mocap_pos[0] = (*GOAL_XY, GOAL.pos[2])
        set_object_pose(self.model, self.data, CUBE, START)
        self.task.begin_episode(self.model, self.data)

    def tick(self, steps: int = 1) -> list[tuple[bool, str | None, frozenset[str]]]:
        out = []
        for _ in range(steps):
            self.data.time += CONTROL_DT
            mujoco.mj_forward(self.model, self.data)
            status = self.task.evaluate(self.model, self.data)
            out.append((status.success, status.stage, status.failure_flags))
        return out

    def place(self, xy: tuple[float, float], yaw: float = 0.0) -> None:
        quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        set_object_pose(self.model, self.data, CUBE, (*xy, REST_Z), quat)


@pytest.fixture
def bench() -> Bench:
    return Bench()


def test_check_needs_all_three() -> None:
    for in_goal in (False, True):
        for resting in (False, True):
            for released in (False, True):
                check = push_check(in_goal=in_goal, resting=resting, released=released)
                assert check.success == (in_goal and resting and released)


def test_cube_at_its_start_is_nothing(bench: Bench) -> None:
    results = bench.tick(RESTING_STEPS + 2)
    assert results[-1] == (False, None, frozenset())
    metrics = bench.task.metrics(bench.model, bench.data)
    assert metrics["final_object_error_m"] == pytest.approx(math.dist(START[:2], GOAL_XY), abs=1e-4)
    assert metrics["object_travel_m"] == pytest.approx(0.0, abs=1e-4)


def test_pushed_in_and_left_at_rest_succeeds_after_the_resting_window(bench: Bench) -> None:
    # Contact first: the cube in the closed jaws' path, then it slides into the goal and comes to rest.
    set_arm(bench.model, bench.data, (*HOME[:5], 0.0))
    grasp_in_air(bench.model, bench.data, CUBE, HOME)
    contact = bench.tick()
    assert contact[0][1] == "contact"
    set_arm(bench.model, bench.data, HOME)
    bench.place(GOAL_XY, yaw=0.3)
    results = bench.tick(RESTING_STEPS + 1)
    assert results[0][1] == "push"
    assert not results[0][0]  # the cube just moved: not at rest yet
    assert [r[0] for r in results] == [False] * RESTING_STEPS + [True]
    assert results[-1][1] == "settle"
    metrics = bench.task.metrics(bench.model, bench.data)
    assert metrics["final_object_error_m"] == pytest.approx(0.0, abs=1e-4)
    assert metrics["min_object_error_m"] == pytest.approx(0.0, abs=1e-4)


def test_teleported_in_without_contact_settles_but_stays_before_contact(bench: Bench) -> None:
    bench.place(GOAL_XY)
    results = bench.tick(RESTING_STEPS + 1)
    # The outcome is what counts: at rest in the goal, nothing touching it. The stage machine still
    # records that the arm never touched the cube.
    assert results[-1][0]
    assert bench.task._stages.stage is None


def test_cube_partly_outside_the_circle_does_not_count(bench: Bench) -> None:
    edge = 0.045 - 0.01  # centre 3.5 cm from the goal centre: one side pokes out of the 4.5 cm circle
    bench.place((GOAL_XY[0] + edge, GOAL_XY[1]))
    results = bench.tick(RESTING_STEPS + 3)
    assert not any(r[0] for r in results)


def test_cube_just_inside_the_circle_counts(bench: Bench) -> None:
    inside = 0.024  # an unrotated cube whose far corners are 42 mm from the centre, inside the 45 mm rim
    bench.place((GOAL_XY[0] + inside, GOAL_XY[1]))
    assert bench.tick(RESTING_STEPS + 1)[-1][0]


def test_cube_held_above_the_goal_does_not_count(bench: Bench) -> None:
    set_arm(bench.model, bench.data, HOME)
    grasp_in_air(bench.model, bench.data, CUBE, HOME)
    tip = bench.data.site("gripperframe").xpos.copy()
    bench.data.mocap_pos[0] = (float(tip[0]), float(tip[1]), GOAL.pos[2])
    results = bench.tick(RESTING_STEPS + 3)
    assert not any(r[0] for r in results)


def test_cube_in_the_goal_but_still_touched_by_the_arm_does_not_count(bench: Bench) -> None:
    # The cube rests on the table in the goal, right under the closed fingertips, pressed by them.
    ik = DampedLeastSquaresIK(so101_chain(bench.model))
    centre = (0.24, 0.05)
    bench.data.mocap_pos[0] = (*centre, GOAL.pos[2])
    pose = ik.solve(IKTarget((*centre, 0.031), rotation=top_down_rotation(0.0)))
    set_arm(bench.model, bench.data, tuple(pose.lerobot(0.0)))
    bench.place(centre)
    results = bench.tick(RESTING_STEPS + 3)
    assert bench.task._last.in_goal
    assert not bench.task._last.released
    assert not any(r[0] for r in results)


def test_cube_sliding_through_the_goal_does_not_count(bench: Bench) -> None:
    for step in range(RESTING_STEPS + 3):  # 3 mm per step = 9 cm/s, across the circle
        bench.place((GOAL_XY[0] - 0.02 + 0.003 * step, GOAL_XY[1]))
        assert not bench.tick()[0][0]


def test_a_cube_off_the_table_is_flagged(bench: Bench) -> None:
    bench.place((0.70, 0.0))
    set_object_pose(bench.model, bench.data, CUBE, (0.70, 0.0, -0.10))
    assert "off_table" in bench.tick()[0][2]


def test_evaluate_before_begin_episode_says_what_to_do() -> None:
    task = PushTask()
    model = task.scene_spec().build()
    with pytest.raises(RuntimeError, match="begin_episode"):
        task.evaluate(model, mujoco.MjData(model))


# --- options, sampling, registry ------------------------------------------------------------------------


def test_registry_and_defaults() -> None:
    task = make_task("push")
    assert isinstance(task, PushTask)
    assert task.stages == ("contact", "push", "settle")
    assert task.episode_length == 300
    assert task.scene_spec().objects[1] == GOAL


def test_a_resized_goal_resizes_the_marker_and_the_region() -> None:
    task = PushTask(goal_radius_m=0.05, min_goal_distance_m=0.08)
    assert task.scene_spec().objects[1].size[0] == 0.05
    assert task.goal_region.radius == 0.05


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"goal_radius_m": 0.0}, "goal_radius_m"),
        ({"goal_radius_m": math.nan}, "goal_radius_m"),
        ({"goal_radius_m": 0.02}, "diagonal"),
        ({"min_goal_distance_m": 0.06}, "min_goal_distance_m"),
        ({"max_goal_distance_m": 0.069}, "max_goal_distance_m"),
        ({"max_height_m": 0.03}, "max_height_m"),
        ({"max_height_m": -1.0}, "max_height_m"),
    ],
)
def test_rejects_bad_options(options: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PushTask(**options)  # type: ignore[arg-type]


def test_rejects_a_workspace_that_is_not_flat_at_the_cube_height() -> None:
    inner = Sector(radius=(0.19, 0.26), yaw_deg=(-35.0, 35.0), height=(0.0, 0.1))
    outer = Sector(radius=(0.15, 0.3), yaw_deg=(-50.0, 50.0), height=(0.0, 0.1))
    with pytest.raises(ValueError, match="flat"):
        PushTask(workspace=Workspace(in_distribution=inner, outer=outer))


def test_a_region_too_small_for_the_distances_says_so() -> None:
    tiny = Sector(radius=(0.20, 0.21), yaw_deg=(-1.0, 1.0), height=(0.015, 0.015))
    wider = Sector(radius=(0.19, 0.22), yaw_deg=(-2.0, 2.0), height=(0.015, 0.015))
    task = PushTask(workspace=Workspace(in_distribution=tiny, outer=wider))
    with pytest.raises(RuntimeError, match="too small"):
        task.sample_init(RngStreams.from_seed(0).objects, "in_distribution")


@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_samples_cube_and_goal_in_the_region_at_the_right_distance(region: str) -> None:
    task = PushTask()
    yaws = []
    for seed in range(200):
        init = task.sample_init(RngStreams.from_seed(seed).objects, region)  # type: ignore[arg-type]
        cube, goal = init.objects[CUBE], init.objects[GOAL.name]
        assert PUSH_WORKSPACE.region_of(cube.pos) == region
        assert PUSH_WORKSPACE.region_of((*goal.pos[:2], 0.015)) == region
        assert 0.07 <= math.dist(cube.pos[:2], goal.pos[:2]) <= 0.12
        assert goal.pos[2] == GOAL.pos[2]
        w, _, _, z = cube.quat
        yaws.append(2 * math.atan2(z, w))
    assert np.ptp(yaws) > 1.9 * math.pi


def test_env_places_the_goal_and_reports_the_metrics() -> None:
    env = BenchtopEnv(PushTask(), EnvConfig(cameras=(), environment_state=True))
    obs, _ = env.reset(seed=4)
    goal = env.task_def.goal_pos  # type: ignore[attr-defined]
    assert goal is not None
    np.testing.assert_allclose(env.data.body(GOAL.name).xpos, goal)
    assert obs["environment_state"].shape == (14,)  # cube and goal poses
    assert "green circle" in env.task_description
    _, _, _, _, info = env.step(obs["agent_pos"])
    assert set(PushTask.metric_help) <= set(info["metrics"])
    assert not info["is_success"]
    env.close()


@pytest.mark.parametrize(
    ("height", "counts"),
    [
        (0.020, True),  # 5 mm up, untouched and still: inside the 3.5 cm region
        (0.025, False),  # 1 cm up: its top is above `max_height_m`
        (0.0145, True),  # sunk 0.5 mm into the table: soft contact, still counts
        (0.010, False),  # sunk 5 mm: tunnelled through the region's floor
    ],
)
def test_the_goal_region_has_a_ceiling_and_a_floor(bench: Bench, height: float, counts: bool) -> None:
    set_object_pose(bench.model, bench.data, CUBE, (*GOAL_XY, height))
    results = bench.tick(RESTING_STEPS + 1)
    assert bench.task._last.released
    assert results[-1][0] is counts
