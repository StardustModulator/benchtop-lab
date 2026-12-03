# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`JogSolver` and `CartesianTeleop`: key events become smooth, bounded, reachable joint targets."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask
from benchtop_sim.demo import EpisodeRun
from benchtop_sim.kinematics import arm_radians, so101_chain
from benchtop_sim.so101 import HOME
from benchtop_sim.teleop import (
    STEP_LEVELS,
    CartesianTeleop,
    Jog,
    JogSolver,
    TeleopBounds,
    ToolDelta,
    ToolPose,
    pitch_of,
    tool_pose,
)

CHAIN = so101_chain()
HOME_Q = arm_radians(np.array(HOME))


def started(**kwargs: Any) -> CartesianTeleop:
    teleop = CartesianTeleop(CHAIN, **kwargs)
    teleop.reset({"agent_pos": np.array(HOME, dtype=np.float32)}, {})
    return teleop


def tip(action: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    return CHAIN.fk(arm_radians(action.astype(np.float64))).position


def limited(teleop: CartesianTeleop) -> bool:
    return teleop.status.at_limit


def settle(teleop: CartesianTeleop, steps: int = 60) -> npt.NDArray[np.float32]:
    action = teleop.act({}, {})
    for _ in range(steps - 1):
        action = teleop.act({}, {})
    return action


# ---------------------------------------------------------------------------------------------- solver


def test_pitch_of_points() -> None:
    assert pitch_of(np.eye(3)) == pytest.approx(0.0)  # approach axis +x: straight out
    down = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # +x tool axis to -z world
    assert pitch_of(down) == pytest.approx(math.pi / 2)


def test_tool_pose_and_moved() -> None:
    pose = tool_pose(CHAIN, HOME_Q)
    assert pose.roll == pytest.approx(HOME_Q[4])
    moved = pose.moved(dx=0.01, dz=-0.02, dpitch=0.1, droll=-0.1)
    assert moved.position == pytest.approx(
        (pose.position[0] + 0.01, pose.position[1], pose.position[2] - 0.02)
    )
    assert (moved.pitch, moved.roll) == pytest.approx((pose.pitch + 0.1, pose.roll - 0.1))
    assert pose.with_position([0.2, 0.0, 0.1]).position == (0.2, 0.0, 0.1)


@pytest.mark.parametrize("move", [{"dx": 0.01}, {"dy": -0.01}, {"dz": 0.01}, {"dpitch": 0.1}])
def test_small_jogs_are_reached_with_the_pitch_held(move: dict[str, float]) -> None:
    target = tool_pose(CHAIN, HOME_Q).moved(**move)
    result = JogSolver(CHAIN).solve(target, HOME_Q)
    assert result.reached
    assert result.position_error < 1e-3
    assert abs(result.pitch_error) < 1e-3
    assert CHAIN.within_limits(result.q)


def test_roll_is_set_directly_and_clipped_to_its_limits() -> None:
    target = tool_pose(CHAIN, HOME_Q)
    rolled = JogSolver(CHAIN).solve(ToolPose(target.position, target.pitch, 1.0), HOME_Q)
    assert rolled.reached
    assert rolled.q[4] == pytest.approx(1.0)
    clipped = JogSolver(CHAIN).solve(ToolPose(target.position, target.pitch, 10.0), HOME_Q)
    assert clipped.q[4] == pytest.approx(CHAIN.upper[4])


def test_position_wins_when_the_pitch_is_out_of_reach() -> None:
    # Folded close to the base: keeping the start pitch would hold the tip back, so the pitch gives way.
    q = CHAIN.clip(np.radians([-45.3, -20.6, 96.8, -41.2, 0.0]))
    target = tool_pose(CHAIN, q).moved(dy=-0.004)
    result = JogSolver(CHAIN).solve(target, q)
    assert result.reached
    assert abs(result.pitch_error) > math.radians(2)


def test_an_unreachable_target_is_reported_not_faked() -> None:
    target = ToolPose((0.9, 0.0, 0.1), 0.5, 0.0)  # twice the arm's reach
    result = JogSolver(CHAIN).solve(target, HOME_Q)
    assert not result.reached
    assert result.position_error > 0.3
    assert CHAIN.within_limits(result.q)


def test_solver_rejects_bad_settings_and_targets() -> None:
    with pytest.raises(ValueError, match="position_tolerance"):
        JogSolver(CHAIN, position_tolerance=0.0)
    with pytest.raises(ValueError, match="iterations"):
        JogSolver(CHAIN, iterations=0)
    with pytest.raises(ValueError, match="finite"):
        JogSolver(CHAIN).solve(ToolPose((math.nan, 0.0, 0.1), 0.0, 0.0), HOME_Q)


# ---------------------------------------------------------------------------------------------- controller


def test_reset_holds_the_measured_pose() -> None:
    teleop = started()
    action = teleop.act({}, {})
    assert action.dtype == np.float32
    assert action == pytest.approx(np.array(HOME, dtype=np.float32), abs=1e-4)
    assert not teleop.status.at_limit


@pytest.mark.parametrize(
    ("key", "axis", "sign"), [("x", 0, 1), ("x", 0, -1), ("y", 1, 1), ("y", 1, -1), ("z", 2, 1), ("z", 2, -1)]
)
def test_a_key_press_moves_the_tip_one_step_along_its_axis(key: str, axis: int, sign: int) -> None:
    teleop = started()
    before = tip(teleop.act({}, {}))
    teleop.press(Jog(key, sign))  # type: ignore[arg-type]
    after = tip(teleop.act({}, {}))
    moved = after - before
    assert moved[axis] == pytest.approx(sign * STEP_LEVELS[1].position_m, abs=5e-4)
    assert np.delete(moved, axis) == pytest.approx(np.zeros(2), abs=5e-4)


def test_pitch_roll_and_gripper_keys() -> None:
    teleop = started()
    start = teleop.status.command
    for jog in (Jog("pitch", 1), Jog("roll", -1), Jog("gripper", -1)):
        teleop.press(jog)
    action = settle(teleop, 5)
    pose = tool_pose(CHAIN, arm_radians(action.astype(np.float64)))
    assert pose.pitch == pytest.approx(start.pitch + math.radians(5), abs=1e-3)
    assert pose.roll == pytest.approx(start.roll - math.radians(5), abs=1e-3)
    assert action[5] == pytest.approx(HOME[5] - 10.0)
    assert pose.position == pytest.approx(start.position, abs=1e-3)


def test_a_burst_of_presses_becomes_a_speed_limited_move() -> None:
    teleop = started(max_speed=0.15)
    for _ in range(20):
        teleop.press(Jog("x", 1))  # 10 cm at once
    tips = [tip(teleop.act({}, {})) for _ in range(30)]
    steps = np.linalg.norm(np.diff(tips, axis=0), axis=1)
    assert steps.max() <= 0.15 / 30 + 1e-4
    assert tips[-1][0] - tips[0][0] == pytest.approx(0.1 - 0.005, abs=1e-3)


def test_target_stays_above_the_table_and_within_reach() -> None:
    teleop = started()
    teleop.nudge(ToolDelta(dz=-1.0))
    assert teleop.status.target.position[2] == pytest.approx(TeleopBounds().z_min)
    assert limited(teleop)  # the edge of the workspace counts as a limit
    teleop.nudge(ToolDelta(dz=0.01))
    assert not limited(teleop)
    teleop.nudge(ToolDelta(dx=2.0))
    x, y, _ = teleop.status.target.position
    assert math.hypot(x, y) == pytest.approx(TeleopBounds().reach_max)
    teleop.nudge(ToolDelta(dpitch=10.0, droll=-10.0, dgripper=500.0))
    status = teleop.status
    assert status.target.pitch == pytest.approx(TeleopBounds().pitch_max)
    assert status.target.roll == pytest.approx(CHAIN.lower[4])
    assert status.gripper == 100.0


def test_bounds_clamp_a_tip_on_the_base_axis() -> None:
    pose = TeleopBounds().clamp(ToolPose((0.0, 0.0, 0.1), 0.0, 0.0), (0.0, 0.0, 0.0))
    assert pose.position == pytest.approx((TeleopBounds().reach_min, 0.0, 0.1))


def test_at_a_limit_the_arm_stops_where_it_is_and_says_so() -> None:
    teleop = started()
    for _ in range(40):
        teleop.press(Jog("x", -1))  # 20 cm back: the shoulder reaches its limit first
    settle(teleop)
    status = teleop.status
    assert status.at_limit
    assert status.target == status.command
    assert status.command.position[0] > 0.12
    teleop.press(Jog("z", -1))  # any new input clears the flag
    assert not teleop.status.at_limit


def test_home_returns_to_the_start_and_levels_saturate() -> None:
    teleop = started()
    start = teleop.status.command
    teleop.press(Jog("y", 1))
    settle(teleop, 3)
    teleop.home()
    settle(teleop, 5)
    assert teleop.status.command.position == pytest.approx(start.position)
    for _ in range(5):
        teleop.coarser()
    assert teleop.status.level == len(STEP_LEVELS) - 1
    for _ in range(5):
        teleop.finer()
    assert teleop.status.steps == STEP_LEVELS[0]
    teleop.nudge(ToolDelta())  # a zero delta is ignored
    assert teleop.status.target == teleop.status.command


def test_controller_needs_reset_and_valid_settings() -> None:
    teleop = CartesianTeleop(CHAIN)
    with pytest.raises(RuntimeError, match="reset"):
        teleop.act({}, {})
    with pytest.raises(RuntimeError, match="reset"):
        teleop.press(Jog("x", 1))
    with pytest.raises(ValueError, match="fps"):
        CartesianTeleop(CHAIN, fps=0)
    with pytest.raises(ValueError, match="max_speed"):
        CartesianTeleop(CHAIN, max_speed=-1.0)
    with pytest.raises(ValueError, match="level"):
        CartesianTeleop(CHAIN, level=3)
    with pytest.raises(ValueError, match="minimum"):
        TeleopBounds(z_min=0.5)
    with pytest.raises(ValueError, match="finite"):
        TeleopBounds(z_max=math.inf)


# ---------------------------------------------------------------------------------------------- in the env


def test_teleop_drives_the_simulation_to_the_reach_target() -> None:
    env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        run = EpisodeRun(env, seed=0)
        teleop = CartesianTeleop(so101_chain(env.model))
        teleop.reset(run.obs, run.info)
        goal = np.asarray(run.obs["environment_state"][:3], dtype=np.float64)
        teleop.nudge(ToolDelta(*(goal - np.asarray(teleop.status.command.position))))
        frames: list[dict[str, Any]] = []
        while not run.step(teleop.act(run.obs, run.info), frames.append):
            pass
        assert run.outcome == "success"
        assert len(frames) == run.frames < 90
    finally:
        env.close()


def test_episode_run_checks_actions_and_refuses_to_step_past_the_end() -> None:
    env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True, episode_length=2))
    try:
        run = EpisodeRun(env, seed=1)
        with pytest.raises(ValueError, match="6 finite joint targets"):
            run.step(np.zeros(5), lambda _: None)
        hold = np.asarray(run.obs["agent_pos"])
        assert not run.step(hold, lambda _: None)
        assert run.step(hold, lambda _: None)
        summary = run.summary()
        assert (summary.outcome, summary.frames, summary.seed) == ("failure", 2, 1)
        assert run.summary(outcome="expert_error", error="x").error == "x"
        with pytest.raises(RuntimeError, match="over"):
            run.step(hold, lambda _: None)
    finally:
        env.close()


def test_a_tilt_the_arm_cannot_hold_does_not_wind_up() -> None:
    """Regression: at full reach the wrist cannot point down; the pitch shown must be the real one."""
    teleop = started()
    teleop.nudge(ToolDelta(dx=0.3))  # to the edge of the reach
    settle(teleop, 60)
    for _ in range(30):
        teleop.press(Jog("pitch", 1))  # 150 degrees of "tip down"
        teleop.act({}, {})
    action = settle(teleop, 30)
    real = tool_pose(CHAIN, arm_radians(action.astype(np.float64))).pitch
    status = teleop.status
    assert status.at_limit
    assert status.command.pitch == pytest.approx(real, abs=math.radians(1.5))
    assert status.target.pitch == pytest.approx(status.command.pitch)
    teleop.press(Jog("pitch", -1))  # the first press back asks for less tilt than the arm has, not more
    assert teleop.status.target.pitch == pytest.approx(real - math.radians(5), abs=math.radians(1.5))
