# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`pick_place`: the success check on constructed states (positive and adversarial), stages, drops."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, PickPlaceTask, make_task
from benchtop_sim.builder import mocap_id
from benchtop_sim.constructed import CONTROL_DT, RESTING_SINK, grasp_in_air, set_arm, set_object_pose
from benchtop_sim.ik import DampedLeastSquaresIK, IKTarget
from benchtop_sim.kinematics import so101_chain
from benchtop_sim.oracles import top_down_rotation
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.rng import RngStreams
from benchtop_sim.so101 import HOME
from benchtop_sim.tasks._box import BOX, BOX_FLOOR_TOP, BOX_HALF_DIAGONAL, CUBE_HALF_DIAGONAL
from benchtop_sim.tasks._shared import horizontal_distance, yaw_quat
from benchtop_sim.tasks.pick_lift import PICK_CUBE
from benchtop_sim.tasks.pick_place import PICK_PLACE_WORKSPACE, place_check

CUBE = PICK_CUBE.name
BOX_AT = (0.24, 0.0, BOX.pos[2])
START = (0.20, 0.12, 0.015 - RESTING_SINK)
ON_FLOOR = (BOX_AT[0], BOX_AT[1], BOX_AT[2] + BOX_FLOOR_TOP + 0.015 - RESTING_SINK)
REST_STEPS = 10
# A teleported cube moved since the previous step, so the resting window starts one step later.
SETTLED = REST_STEPS + 1


class Bench:
    """A `PickPlaceTask` evaluated on hand-built states: each `tick` advances time by one control step."""

    def __init__(self) -> None:
        self.task = PickPlaceTask()
        self.model = self.task.scene_spec().build()
        self.data = mujoco.MjData(self.model)
        self.data.mocap_pos[mocap_id(self.model, BOX.name)] = BOX_AT
        self.data.mocap_quat[mocap_id(self.model, BOX.name)] = yaw_quat(0.0)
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

    def grasp_at(self, centre: tuple[float, float, float]) -> None:
        """Grasp the cube in the air, pointing down, with its centre close to `centre`."""
        tcp = np.asarray(centre, dtype=np.float64)
        for _ in range(2):  # the jaws hold the cube a little off the tool-centre point: aim again once
            pose = self.ik.solve(IKTarget(tcp, rotation=top_down_rotation(math.pi / 2)))
            assert pose.converged
            time = self.data.time
            grasp_in_air(self.model, self.data, CUBE, tuple(pose.lerobot(50.0)))
            self.data.time = time
            tcp = tcp + (np.asarray(centre) - self.data.body(CUBE).xpos)

    def metrics(self) -> dict[str, float]:
        return dict(self.task.metrics(self.model, self.data))


@pytest.fixture
def bench() -> Bench:
    return Bench()


def test_check_needs_the_cube_in_the_box_at_rest_and_let_go() -> None:
    assert place_check(in_box=True, resting=True, released=True).success
    for missing in ("in_box", "resting", "released"):
        flags = {"in_box": True, "resting": True, "released": True, missing: False}
        assert not place_check(**flags).success


def test_cube_on_the_table_is_nothing(bench: Bench) -> None:
    results = bench.tick(REST_STEPS + 2)
    assert results[-1] == (False, None, frozenset())
    assert bench.metrics()["final_object_error_m"] == pytest.approx(horizontal_distance(START, BOX_AT))


def test_cube_resting_in_the_box_succeeds_after_the_resting_window(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, CUBE, ON_FLOOR, yaw_quat(0.3))
    results = bench.tick(SETTLED)
    assert [r[0] for r in results] == [False] * REST_STEPS + [True]
    assert bench.metrics()["final_object_error_m"] == pytest.approx(0.0, abs=1e-9)
    assert bench.metrics()["min_object_error_m"] == pytest.approx(0.0, abs=1e-9)


def test_a_cube_thrown_into_the_box_counts_only_once_it_is_still(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, CUBE, ON_FLOOR, linvel=(0.05, 0.0, 0.0))
    assert not any(r[0] for r in bench.tick(REST_STEPS + 5))  # still moving: never at rest
    set_object_pose(bench.model, bench.data, CUBE, ON_FLOOR)
    assert [r[0] for r in bench.tick(SETTLED)][-1]


def test_a_cube_teleported_around_inside_the_box_is_not_at_rest(bench: Bench) -> None:
    for step in range(REST_STEPS + 5):
        offset = 0.01 if step % 2 else -0.01  # zero velocity, but it moves 2 cm every step
        set_object_pose(bench.model, bench.data, CUBE, (ON_FLOOR[0] + offset, *ON_FLOOR[1:]))
        assert not bench.tick()[0][0]


def test_a_cube_held_above_the_box_is_transport_not_success(bench: Bench) -> None:
    bench.grasp_at((BOX_AT[0], BOX_AT[1], 0.07))
    results = bench.tick(REST_STEPS + 5)
    assert not any(r[0] for r in results)
    assert results[-1][1] == "transport"
    assert bench.task._stages.reached_at.keys() == {"reach", "grasp", "transport"}


def test_a_cube_still_in_the_jaws_inside_the_box_is_placed_not_released(bench: Bench) -> None:
    bench.grasp_at((0.20, -0.10, 0.07))
    cube = bench.data.body(CUBE).xpos.copy()
    # Slide the box (a mocap fixture) under the held cube, its floor 2 mm below the cube.
    bench.data.mocap_pos[mocap_id(bench.model, BOX.name)] = (*cube[:2], cube[2] - 0.017 - BOX_FLOOR_TOP)
    results = bench.tick(REST_STEPS + 5)
    assert not any(r[0] for r in results)
    assert results[-1][1] == "place"


@pytest.mark.parametrize(
    "where",
    [
        (BOX_AT[0] + 0.038, BOX_AT[1], 2 * BOX_AT[2] + 0.015),  # balanced on the rim
        (BOX_AT[0] + 0.03, BOX_AT[1], ON_FLOOR[2]),  # partly through the wall
        (BOX_AT[0], BOX_AT[1], 0.0),  # tunnelled through the floor
        (BOX_AT[0], BOX_AT[1], ON_FLOOR[2] + 0.03),  # stacked on something in the box
        (BOX_AT[0] + 0.07, BOX_AT[1], 0.015 - RESTING_SINK),  # beside the box
    ],
    ids=["on-rim", "through-wall", "tunnelled", "stacked", "beside"],
)
def test_a_still_cube_that_is_not_wholly_inside_never_succeeds(
    bench: Bench, where: tuple[float, ...]
) -> None:
    set_object_pose(bench.model, bench.data, CUBE, where)
    results = bench.tick(REST_STEPS + 5)
    assert not any(r[0] for r in results)


def test_stages_need_a_grasp_before_transport(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, CUBE, ON_FLOOR)
    results = bench.tick(SETTLED)
    assert results[-1][0]  # knocked in without a grasp still succeeds: the outcome counts ...
    assert results[-1][1] is None  # ... but the stages stay before `reach`, never skipping ahead


def test_letting_go_away_from_the_box_is_a_drop_and_over_it_is_not(bench: Bench) -> None:
    bench.grasp_at((0.20, -0.10, 0.07))
    bench.tick(3)
    set_object_pose(bench.model, bench.data, CUBE, (0.30, 0.12, 0.10))  # out of the jaws, in the air
    assert bench.tick()[0][2] == {"dropped"}
    assert bench.metrics()["drops"] == 1.0
    bench.grasp_at((0.20, -0.10, 0.07))
    bench.tick(3)
    over = (BOX_AT[0] + 0.02, BOX_AT[1] + 0.02, 0.07)  # let go in the air, but over the inside of the box
    set_object_pose(bench.model, bench.data, CUBE, over)
    assert bench.tick()[0][2] == frozenset()
    assert bench.metrics()["drops"] == 1.0


def test_setting_the_cube_down_on_the_rim_is_not_a_drop(bench: Bench) -> None:
    bench.grasp_at((0.20, -0.10, 0.07))
    bench.tick(3)
    rim = (BOX_AT[0] + 0.038, BOX_AT[1], 2 * BOX_AT[2] + 0.015 - RESTING_SINK)  # on the +x wall's top
    set_object_pose(bench.model, bench.data, CUBE, rim)
    assert bench.tick()[0][2] == frozenset()
    assert bench.metrics()["drops"] == 0.0


def test_a_cube_off_the_table_is_flagged(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, CUBE, (0.70, 0.0, -0.10))
    assert "off_table" in bench.tick()[0][2]


def test_evaluate_before_begin_episode_says_what_to_do() -> None:
    task = PickPlaceTask()
    model = task.scene_spec().build()
    with pytest.raises(RuntimeError, match=r"call begin_episode\(\) first"):
        task.evaluate(model, mujoco.MjData(model))


def test_registry_and_defaults() -> None:
    task = make_task("pick_place")
    assert isinstance(task, PickPlaceTask)
    assert task.episode_length == 450
    assert task.stages == ("reach", "grasp", "transport", "place", "release")
    assert set(task.metric_help) == {
        "final_object_error_m",
        "min_object_error_m",
        "drops",
        "max_contact_force",
        "path_length_m",
        "joint_jerk",
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [("box_gap_m", 0.0), ("box_gap_m", math.nan), ("reach_radius_m", -1.0), ("max_height_m", 0.02)],
)
def test_rejects_bad_options(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=f"PickPlaceTask: .*{field}"):
        PickPlaceTask(**{field: value})  # type: ignore[arg-type]


def test_rejects_a_workspace_that_is_not_flat_at_the_cube_height() -> None:
    tilted = Workspace(
        in_distribution=Sector(radius=(0.17, 0.26), yaw_deg=(-35.0, 35.0), height=(0.0, 0.05)),
        outer=Sector(radius=(0.15, 0.29), yaw_deg=(-50.0, 50.0), height=(0.0, 0.05)),
    )
    with pytest.raises(ValueError, match="must be flat"):
        PickPlaceTask(workspace=tilted)


@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_samples_the_box_and_the_cube_apart_in_the_region(region: str) -> None:
    task = PickPlaceTask()
    rng = np.random.default_rng(5)
    for _ in range(200):
        init = task.sample_init(rng, region)  # type: ignore[arg-type]
        cube, box = init.objects[CUBE], init.objects[BOX.name]
        assert PICK_PLACE_WORKSPACE.region_of(cube.pos) == region
        assert PICK_PLACE_WORKSPACE.region_of(box.pos) == region
        assert box.pos[2] == BOX.pos[2]
        assert (
            horizontal_distance(cube.pos, box.pos) >= BOX_HALF_DIAGONAL + CUBE_HALF_DIAGONAL + 0.015 - 1e-12
        )
        assert task.box_pos == box.pos


def test_sampling_is_deterministic_per_seed() -> None:
    task = PickPlaceTask()
    first = task.sample_init(RngStreams.from_seed(9).objects, "in_distribution")
    again = task.sample_init(RngStreams.from_seed(9).objects, "in_distribution")
    other = task.sample_init(RngStreams.from_seed(10).objects, "in_distribution")
    assert first == again
    assert first != other


def test_env_reports_the_metrics_the_instruction_and_both_poses() -> None:
    env = BenchtopEnv(PickPlaceTask(), EnvConfig(cameras=(), environment_state=True))
    obs, _ = env.reset(seed=3)
    assert "red cube" in env.task_description
    assert "box" in env.task_description
    assert obs["environment_state"].shape == (14,)  # the cube's pose, then the box's
    box = env.data.body(BOX.name).xpos
    assert np.allclose(obs["environment_state"][7:10], box)
    _, _, _, _, info = env.step(obs["agent_pos"])
    assert set(PickPlaceTask.metric_help) <= set(info["metrics"])
    env.close()
