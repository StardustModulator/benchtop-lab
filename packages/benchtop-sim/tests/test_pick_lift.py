# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`pick_lift`: the success check on constructed states (positive and adversarial), stages, drops."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, PickLiftTask, make_task
from benchtop_sim.constructed import CONTROL_DT, RESTING_SINK, grasp_in_air, set_arm, set_object_pose
from benchtop_sim.grasp import GraspCheck
from benchtop_sim.ik import DampedLeastSquaresIK, IKTarget
from benchtop_sim.kinematics import so101_chain
from benchtop_sim.oracles import top_down_rotation
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.rng import RngStreams
from benchtop_sim.so101 import HOME
from benchtop_sim.tasks.pick_lift import PICK_CUBE, PICK_LIFT_WORKSPACE, pick_lift_check

CUBE = PICK_CUBE.name
START = (0.22, 0.0, 0.015 - RESTING_SINK)
HOLD_STEPS = 30  # 1 s at 30 fps


class Bench:
    """A `PickLiftTask` evaluated on hand-built states: each `tick` advances time by one control step."""

    def __init__(self) -> None:
        self.task = PickLiftTask()
        self.model = self.task.scene_spec().build()
        self.data = mujoco.MjData(self.model)
        set_arm(self.model, self.data, HOME)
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

    def grasp_at(self, joints: tuple[float, ...] = HOME) -> float:
        """Grasp the cube in the air at `joints`; return its lift above the start, metres."""
        time = self.data.time
        grasp_in_air(self.model, self.data, CUBE, joints)
        self.data.time = time  # grasp_in_air simulates; keep the bench's clock monotonic but unchanged
        return float(self.data.body(CUBE).xpos[2]) - self.task.cube_start[2]  # type: ignore[index]


@pytest.fixture
def bench() -> Bench:
    return Bench()


# --- the pure check -------------------------------------------------------------------------------------


GRASPED = GraspCheck(True, True, True, on_table=False, clearance_m=0.06, grasped=True)
NOT_PINCHED = GraspCheck(True, True, False, on_table=False, clearance_m=0.06, grasped=False)


def test_check_needs_a_grasp_and_the_lift_for_the_whole_hold() -> None:
    check, entered = pick_lift_check(GRASPED, 0.05, 1.0, None, min_lift_m=0.05, hold_s=1.0)
    assert (check.lifted, check.success, entered, check.held_s) == (True, False, 1.0, 0.0)
    check, entered = pick_lift_check(GRASPED, 0.051, 1.999, entered, min_lift_m=0.05, hold_s=1.0)
    assert not check.success
    check, _ = pick_lift_check(GRASPED, 0.051, 2.0, entered, min_lift_m=0.05, hold_s=1.0)
    assert check.success
    assert check.held_s == pytest.approx(1.0)


@pytest.mark.parametrize(("grasp", "lift"), [(NOT_PINCHED, 0.08), (GRASPED, 0.0499)])
def test_check_fails_without_the_grasp_or_below_the_lift(grasp: GraspCheck, lift: float) -> None:
    check, entered = pick_lift_check(grasp, lift, 5.0, 1.0, min_lift_m=0.05, hold_s=1.0)
    assert (check.success, entered, check.held_s) == (False, None, 0.0)


# --- constructed states ---------------------------------------------------------------------------------


def test_cube_resting_on_the_table_is_nothing(bench: Bench) -> None:
    results = bench.tick(5)
    assert results[-1] == (False, None, frozenset())
    metrics = bench.task.metrics(bench.model, bench.data)
    assert metrics["final_object_error_m"] == pytest.approx(0.05, abs=1e-3)


def test_grasped_and_lifted_for_one_second_succeeds_with_every_stage_in_order(bench: Bench) -> None:
    lift = bench.grasp_at()
    assert lift > 0.05
    results = bench.tick(HOLD_STEPS + 1)
    assert [r[0] for r in results] == [False] * HOLD_STEPS + [True]
    assert results[0][1] == "lift"  # reach, grasp and lift all reached in the first step, in order
    assert results[-1][1] == "hold"
    assert dict(bench.task._stages.reached_at) == {"reach": 1, "grasp": 1, "lift": 1, "hold": HOLD_STEPS + 1}
    metrics = bench.task.metrics(bench.model, bench.data)
    assert metrics["lift_m"] == pytest.approx(lift)
    assert metrics["final_object_error_m"] == 0.0
    assert metrics["max_contact_force"] > 0.0  # the jaws squeeze the cube
    assert metrics["drops"] == 0.0


def test_grasped_but_not_high_enough_stays_at_grasp(bench: Bench) -> None:
    ik = DampedLeastSquaresIK(so101_chain(bench.model))
    low = ik.solve(IKTarget((0.22, 0.0, 0.045), rotation=top_down_rotation(math.pi / 2)))
    lift = bench.grasp_at(tuple(low.lerobot(50.0)))  # the cube 3 cm up: grasped, not lifted
    assert 0.0 < lift < 0.05, lift
    results = bench.tick(HOLD_STEPS + 5)
    assert not any(r[0] for r in results)
    assert results[-1][1] == "grasp"


def test_cube_floating_high_without_a_grasp_never_succeeds(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, CUBE, (0.30, 0.10, 0.12))  # lifted, but nothing holds it
    results = bench.tick(HOLD_STEPS + 5)
    assert not any(r[0] for r in results)
    assert results[-1][1] is None  # the tip is far away: not even `reach`


def test_cube_carried_on_top_of_the_closed_gripper_is_not_a_grasp(bench: Bench) -> None:
    set_arm(bench.model, bench.data, (*HOME[:5], 0.0))
    tip = bench.data.site("gripperframe").xpos.copy()
    set_object_pose(bench.model, bench.data, CUBE, tip + np.array([0.0, 0.0, 0.03]))
    results = bench.tick(HOLD_STEPS + 5)
    assert not any(r[0] for r in results)


def test_passing_through_the_hold_restarts_it(bench: Bench) -> None:
    bench.grasp_at()
    assert not any(r[0] for r in bench.tick(HOLD_STEPS - 5))
    saved = bench.data.qpos.copy()
    cube_z = bench.data.body(CUBE).xpos[2]
    adr = bench.model.jnt_qposadr[bench.model.body(CUBE).jntadr[0]]
    bench.data.qpos[adr : adr + 3] = (0.30, 0.10, cube_z)  # out of the jaws for one step
    assert not bench.tick()[0][0]
    bench.data.qpos[:] = saved
    results = bench.tick(HOLD_STEPS + 1)  # the hold starts again from the first step back in the jaws
    assert [r[0] for r in results] == [False] * HOLD_STEPS + [True]


def test_letting_go_in_the_air_is_a_drop(bench: Bench) -> None:
    bench.grasp_at()
    bench.tick(3)
    set_object_pose(bench.model, bench.data, CUBE, (0.30, 0.10, 0.10))  # fell out of the jaws, in the air
    ((success, _, flags),) = bench.tick()
    assert not success
    assert flags == {"dropped"}
    assert bench.tick()[0][2] == frozenset()  # one drop is counted once
    assert bench.task.metrics(bench.model, bench.data)["drops"] == 1.0


def test_setting_the_cube_down_on_the_table_is_not_a_drop(bench: Bench) -> None:
    bench.grasp_at()
    bench.tick(3)
    set_object_pose(bench.model, bench.data, CUBE, (0.30, 0.10, 0.015 - RESTING_SINK))
    assert bench.tick()[0][2] == frozenset()
    assert bench.task.metrics(bench.model, bench.data)["drops"] == 0.0


def test_a_cube_off_the_table_is_flagged(bench: Bench) -> None:
    set_object_pose(bench.model, bench.data, CUBE, (0.70, 0.0, -0.10))
    assert "off_table" in bench.tick()[0][2]


def test_evaluate_before_begin_episode_says_what_to_do() -> None:
    task = PickLiftTask()
    model = task.scene_spec().build()
    with pytest.raises(RuntimeError, match="begin_episode"):
        task.evaluate(model, mujoco.MjData(model))


# --- options, sampling, registry ------------------------------------------------------------------------


def test_registry_and_defaults() -> None:
    task = make_task("pick_lift")
    assert isinstance(task, PickLiftTask)
    assert task.stages == ("reach", "grasp", "lift", "hold")
    assert task.episode_length == 300
    assert (task.min_lift_m, task.hold_s) == (0.05, 1.0)


@pytest.mark.parametrize("field", ["min_lift_m", "hold_s", "reach_radius_m"])
@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
def test_rejects_bad_options(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        PickLiftTask(**{field: value})  # type: ignore[arg-type]


def test_rejects_a_workspace_that_is_not_flat_at_the_cube_height() -> None:
    raised = Sector(radius=(0.17, 0.26), yaw_deg=(-35.0, 35.0), height=(0.0, 0.1))
    with pytest.raises(ValueError, match="flat"):
        PickLiftTask(
            workspace=Workspace(
                in_distribution=raised,
                outer=raised.__class__(radius=(0.15, 0.3), yaw_deg=(-50.0, 50.0), height=(0.0, 0.1)),
            )
        )


@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_samples_the_cube_resting_in_the_region_at_any_yaw(region: str) -> None:
    task = PickLiftTask()
    yaws = []
    for seed in range(200):
        init = task.sample_init(RngStreams.from_seed(seed).objects, region)  # type: ignore[arg-type]
        pose = init.objects[CUBE]
        assert PICK_LIFT_WORKSPACE.region_of(pose.pos) == region
        assert pose.pos[2] == 0.015
        w, _, _, z = pose.quat
        yaws.append(2 * math.atan2(z, w))
    assert np.ptp(yaws) > 1.9 * math.pi  # spread over the whole circle


def test_sampling_is_deterministic_per_seed() -> None:
    task = PickLiftTask()
    first = task.sample_init(RngStreams.from_seed(7).objects, "in_distribution")
    again = task.sample_init(RngStreams.from_seed(7).objects, "in_distribution")
    other = task.sample_init(RngStreams.from_seed(8).objects, "in_distribution")
    assert first == again
    assert first != other


def test_env_reports_the_metrics_and_the_instruction() -> None:
    env = BenchtopEnv(PickLiftTask(), EnvConfig(cameras=(), environment_state=True))
    obs, _ = env.reset(seed=0)
    assert "red cube" in env.task_description
    assert obs["environment_state"].shape == (7,)
    _, _, _, _, info = env.step(obs["agent_pos"])
    assert set(PickLiftTask.metric_help) <= set(info["metrics"])
    env.close()
