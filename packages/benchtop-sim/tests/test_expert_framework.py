# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The scripted-expert framework: observation reading, gripper blends, the Cartesian planner and the FSM.

These tests do not roll out a task. Success rates live in `test_expert_rollouts.py`.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim import (
    JOINT_LIMITS,
    AxisAlignment,
    BenchtopEnv,
    EnvConfig,
    PickLiftTask,
    PushTask,
    ReachTask,
)
from benchtop_sim.experts import (
    CLOSED,
    OPEN,
    CartesianPlanner,
    ExpertError,
    FSMExpert,
    PickLiftExpert,
    PlanError,
    PlaybackExpert,
    PushExpert,
    ReachExpert,
    Trajectory,
    jaw_heading,
    make_expert,
    read_agent,
    read_objects,
    tool_down_rotation,
    yaw_of,
)
from benchtop_sim.experts import gripper as gripper_mod
from benchtop_sim.experts.gripper import blend_opening, check_opening, measured_opening, sample_blends
from benchtop_sim.experts.planner import SegmentPlayback
from benchtop_sim.kinematics import APPROACH_AXIS, arm_lerobot, arm_radians, so101_chain
from benchtop_sim.oracles import top_down_rotation
from benchtop_sim.so101 import HOME, NUM_JOINTS

if TYPE_CHECKING:
    from collections.abc import Mapping

CHAIN = so101_chain()
HOME_Q = np.asarray(HOME, dtype=np.float64)


def _obs(agent: npt.NDArray[np.float64], *poses: tuple[float, ...]) -> dict[str, npt.NDArray[np.float64]]:
    return {"agent_pos": np.asarray(agent, dtype=np.float64), "environment_state": np.concatenate(poses)}


def _pose(x: float, y: float, z: float) -> tuple[float, ...]:
    return (x, y, z, 1.0, 0.0, 0.0, 0.0)


class _TwoPhase(FSMExpert):
    """A tiny machine used to test phase changes without a robot."""

    start_phase: ClassVar[str] = "a"
    phases: ClassVar[tuple[str, ...]] = ("a", "b")
    entered: list[str]
    row: npt.NDArray[np.float64]

    def on_reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        del obs, info
        self.entered = []
        self.row = np.zeros(NUM_JOINTS)

    def on_enter(self, phase: str, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        del obs, info
        self.entered.append(phase)

    def tick(
        self, obs: Mapping[str, object], info: Mapping[str, object]
    ) -> tuple[npt.NDArray[np.float64], str | None]:
        del obs, info
        if self.phase == "a" and self.phase_step >= 1:
            return self.row, "b"
        return self.row, None


def test_blends_ease_in_and_finish_on_the_target() -> None:
    linear = sample_blends(4, "linear")
    np.testing.assert_allclose(linear, [0.25, 0.5, 0.75, 1.0])
    blends = sample_blends(30)
    deltas = np.diff(blends, prepend=0.0)
    assert blends[-1] == pytest.approx(1.0)
    assert deltas[0] < deltas[len(deltas) // 2]
    openings = blend_opening(0.0, OPEN, 30)
    assert np.all(np.diff(openings) > 0.0)
    assert openings[-1] == pytest.approx(OPEN)
    assert measured_opening([0, 0, 0, 0, 0, 140]) == pytest.approx(100.0)
    assert measured_opening([0, 0, 0, 0, 0, -3]) == pytest.approx(0.0)


def test_gripper_openings_outside_0_to_100_are_rejected() -> None:
    with pytest.raises(ValueError, match="100"):
        check_opening(150, what="The target gripper opening")
    with pytest.raises(ValueError, match="True"):
        check_opening(True, what="The target gripper opening")
    with pytest.raises(ValueError, match="at least 1"):
        sample_blends(0)
    with pytest.raises(ValueError, match="linear"):
        sample_blends(2, cast("gripper_mod.Timing", "cubic"))


def test_tool_down_frames_match_the_oracle_and_the_jaw_picks_a_face() -> None:
    for heading in (0.0, 0.4, -1.1, math.pi / 2.0):
        np.testing.assert_allclose(tool_down_rotation(heading), top_down_rotation(heading), atol=1e-12)
    assert yaw_of((1.0, 0.0, 0.0, 0.0)) == pytest.approx(0.0)
    assert jaw_heading(0.0, math.pi / 2.0) == pytest.approx(math.pi / 2.0)
    # A yaw just past 45° snaps to the next face, not back to 0.
    assert jaw_heading(0.1, math.pi / 4.0 + 0.2) == pytest.approx(0.1 + math.pi / 2.0)


def test_observations_are_decoded_or_rejected_with_the_next_step() -> None:
    raw = np.array(HOME, dtype=np.float64)
    agent = read_agent({"agent_pos": raw})
    assert agent.shape == (NUM_JOINTS,)
    agent[0] = 123.0
    assert raw[0] != pytest.approx(123.0)
    poses = read_objects({"environment_state": [0.2, 0.0, 0.015, 1, 0, 0, 0]}, ("cube",))
    np.testing.assert_allclose(poses["cube"].position, [0.2, 0.0, 0.015])
    with pytest.raises(ExpertError, match="agent_pos"):
        read_agent({})
    with pytest.raises(ExpertError, match="finite"):
        read_agent({"agent_pos": [0, 0, 0, 0, 0, math.nan]})
    with pytest.raises(ExpertError, match="environment_state=True"):
        read_objects({}, ("cube",))
    with pytest.raises(ExpertError, match="14"):
        read_objects({"environment_state": np.zeros(7)}, ("cube", "goal"))
    with pytest.raises(ExpertError, match="repeated"):
        read_objects({"environment_state": np.zeros(14)}, ("cube", "cube"))


def test_joint_move_eases_in_and_lands_on_the_solved_configuration() -> None:
    planner = CartesianPlanner(CHAIN)
    solved = planner.solve((0.22, 0.0, 0.08), start_q=arm_radians(HOME_Q))
    trajectory = planner.interpolate_joints(HOME_Q, solved.q, gripper=OPEN, steps=30)
    rows = [trajectory.pop() for _ in range(len(trajectory))]
    first = float(np.linalg.norm(rows[0][:5] - HOME_Q[:5]))
    middle = float(np.linalg.norm(rows[15][:5] - rows[14][:5]))
    assert first < middle
    np.testing.assert_allclose(rows[-1], arm_lerobot(solved.q, OPEN), atol=1e-6)
    assert np.all(np.diff([HOME_Q[5], *[row[5] for row in rows]]) >= -1e-9)
    tip, _rotation = CHAIN.site_pose(arm_radians(rows[-1]))
    assert np.linalg.norm(tip - np.array([0.22, 0.0, 0.08])) < 1e-3


def test_cartesian_segment_tracks_the_straight_line() -> None:
    planner = CartesianPlanner(CHAIN)
    start = planner.solve((0.20, 0.0, 0.05))
    goal = np.array([0.25, 0.02, 0.05])
    trajectory = planner.interpolate_cartesian(
        start.lerobot(CLOSED), goal, steps=12, gripper=CLOSED, timing="linear"
    )
    assert trajectory.positions is not None
    positions = trajectory.positions
    np.testing.assert_allclose(positions[-1], goal)
    for index in range(len(trajectory)):
        tip, _rotation = CHAIN.site_pose(arm_radians(trajectory.pop()))
        assert np.linalg.norm(tip - positions[index]) <= planner.track_tolerance_m + 1e-6
    line = positions[-1] - positions[0]
    length = float(np.linalg.norm(line))
    for point in positions:
        cross = float(np.linalg.norm(np.cross(point - positions[0], line)))
        assert cross / length < 1e-9


def test_straight_down_cartesian_move_near_the_table_holds_the_wrist() -> None:
    """A push travels at 12 mm with the wrist straight down. A short move there must track."""
    planner = CartesianPlanner(CHAIN)
    rotation = tool_down_rotation(math.pi / 2.0)
    start = planner.solve((0.18, 0.0, 0.012), rotation=rotation)
    goal = np.array([0.22, 0.0, 0.012])
    trajectory = planner.interpolate_cartesian(
        start.lerobot(CLOSED), goal, steps=10, gripper=CLOSED, rotation=rotation, timing="linear"
    )
    tip, final = CHAIN.site_pose(arm_radians(trajectory.actions[-1]))
    np.testing.assert_allclose(final, rotation, atol=1e-3)
    assert np.linalg.norm(tip - goal) <= planner.track_tolerance_m + 1e-6


def test_unreachable_waypoints_name_the_point_and_the_next_step() -> None:
    planner = CartesianPlanner(CHAIN)
    with pytest.raises(PlanError, match=r"2\.000, 2\.000, 2\.000") as caught:
        planner.solve((2.0, 2.0, 2.0))
    assert "closer to the table" in str(caught.value)
    assert "off the requested orientation" not in str(caught.value)
    with pytest.raises(PlanError, match="off the requested orientation") as turned:
        planner.solve((2.0, 2.0, 2.0), rotation=np.eye(3))
    assert turned.value.orientation_error_rad > 1e-3
    with pytest.raises(ValueError, match="not both"):
        planner.solve(
            (0.2, 0.0, 0.05),
            rotation=np.eye(3),
            align=AxisAlignment(APPROACH_AXIS, (0.0, 0.0, -1.0)),
        )
    with pytest.raises(ValueError, match="6"):
        planner.interpolate_joints(np.zeros(5), planner.solve((0.2, 0.0, 0.05)).q, gripper=OPEN, steps=2)
    with pytest.raises(ValueError, match="100"):
        planner.interpolate_joints(HOME_Q, np.zeros(5), gripper=150, steps=2)
    with pytest.raises(ValueError, match="at least 1"):
        planner.interpolate_joints(HOME_Q, np.zeros(5), gripper=OPEN, steps=0)


def test_playback_phase_agrees_with_the_action_and_then_holds() -> None:
    first = Trajectory(np.array([[1.0, 0, 0, 0, 0, 0], [2.0, 0, 0, 0, 0, 0]]), [[0.0, 0, 0], [0.1, 0, 0]])
    play = SegmentPlayback([("approach", first), ("descend", Trajectory.hold([3.0, 0, 0, 0, 0, 0], 1))])
    assert play.phase == "approach"
    np.testing.assert_allclose(play.pop(), [1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(first.last_position(), [0, 0, 0])
    np.testing.assert_allclose(play.pop(), [2, 0, 0, 0, 0, 0])
    assert play.phase == "approach"
    np.testing.assert_allclose(play.pop(), [3, 0, 0, 0, 0, 0])
    assert play.phase == "descend"
    repeated = play.pop()
    np.testing.assert_allclose(repeated, [3, 0, 0, 0, 0, 0])
    assert play.finished
    with pytest.raises(RuntimeError, match="No step"):
        Trajectory(np.ones((1, NUM_JOINTS))).last_position()
    with pytest.raises(ValueError, match="at least one"):
        SegmentPlayback([])


def test_fsm_changes_phase_after_the_action_and_refuses_to_act_early() -> None:
    machine = _TwoPhase(CHAIN, fps=30, object_names=("cube",))
    with pytest.raises(RuntimeError, match="reset"):
        machine.act({}, {})
    machine.reset({}, {})
    assert machine.phase == "a"
    assert repr(machine) == "_TwoPhase(phase='a', step=0)"
    assert machine.steps_for(1.5) == 45
    first = machine.act({}, {})
    assert machine.phase == "a"
    assert machine.phase_step == 1
    assert first.dtype == np.float32
    first[0] = 99.0
    second = machine.act({}, {})
    assert second[0] == pytest.approx(0.0)
    assert machine.phase == "b"
    assert machine.phase_step == 0
    assert machine.entered == ["b"]
    with pytest.raises(ValueError, match="fps"):
        _TwoPhase(CHAIN, fps=0, object_names=("cube",))
    with pytest.raises(ValueError, match="object_names"):
        _TwoPhase(CHAIN, fps=30, object_names=("",))
    with pytest.raises(ValueError, match="shorter"):
        machine.steps_for(1e-9)


def test_a_script_must_start_at_the_first_phase_and_name_only_known_phases() -> None:
    class _Bad(ReachExpert):
        def script(
            self, obs: Mapping[str, object], info: Mapping[str, object]
        ) -> list[tuple[str, Trajectory]]:
            del obs, info
            return [("hold", Trajectory(np.zeros((1, NUM_JOINTS))))]

    class _Unknown(ReachExpert):
        def script(
            self, obs: Mapping[str, object], info: Mapping[str, object]
        ) -> list[tuple[str, Trajectory]]:
            del obs, info
            return [("sideways", Trajectory(np.zeros((1, NUM_JOINTS))))]

    bad = _Bad(CHAIN, fps=30, object_names=("target",))
    with pytest.raises(RuntimeError, match="starts at"):
        bad.reset({"agent_pos": HOME, "environment_state": np.zeros(7)}, {})
    unknown = _Unknown(CHAIN, fps=30, object_names=("target",))
    with pytest.raises(RuntimeError, match="sideways"):
        unknown.reset({"agent_pos": HOME, "environment_state": np.zeros(7)}, {})


def test_constructors_reject_a_task_they_cannot_see() -> None:
    with pytest.raises(ValueError, match="target"):
        ReachExpert(CHAIN, fps=30, object_names=("cube",))
    with pytest.raises(ValueError, match="cube"):
        PushExpert(CHAIN, fps=30, object_names=("goal", "cube"))
    with pytest.raises(ValueError, match="diagonal"):
        PushExpert(CHAIN, fps=30, object_names=("cube", "goal"), standoff_m=0.01)
    with pytest.raises(ValueError, match="wholly inside"):
        PushExpert(CHAIN, fps=30, object_names=("cube", "goal"), goal_radius_m=0.02)
    expert = PushExpert(CHAIN, fps=30, object_names=("cube", "goal"))
    with pytest.raises(ValueError, match="same place"):
        expert.reset(_obs(HOME_Q, _pose(0.2, 0.0, 0.015), _pose(0.2, 0.0, 0.0)), {})
    capped = PushExpert(CHAIN, fps=30, object_names=("cube", "goal"), stop_at_m=0.02)
    assert capped.stop_at_m == pytest.approx(0.045 - math.sqrt(2.0) * 0.015 - 0.02)
    with pytest.raises(ValueError, match="lift_m"):
        PickLiftExpert(CHAIN, fps=30, object_names=("cube",), lift_m=0.0)
    low = np.array([limit.lerobot_min for limit in JOINT_LIMITS])
    high = np.array([limit.lerobot_max for limit in JOINT_LIMITS])
    assert np.all(low < HOME_Q)
    assert np.all(high > HOME_Q)


def test_make_expert_reads_the_task_and_refuses_a_blind_environment() -> None:
    blind = BenchtopEnv(ReachTask(), EnvConfig(cameras=()))
    try:
        with pytest.raises(ExpertError, match="environment_state=True"):
            make_expert(blind)
    finally:
        blind.close()
    reach = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
    push = BenchtopEnv(
        PushTask(goal_radius_m=0.05, min_goal_distance_m=0.12),
        EnvConfig(cameras=(), environment_state=True),
    )
    lift = BenchtopEnv(PickLiftTask(min_lift_m=0.08), EnvConfig(cameras=(), environment_state=True))
    try:
        assert isinstance(make_expert(reach), ReachExpert)
        made_push = make_expert(push)
        assert isinstance(made_push, PushExpert)
        assert made_push.goal_radius_m == pytest.approx(0.05)
        assert made_push.cube_half_m == pytest.approx(0.015)
        made_lift = make_expert(lift)
        assert isinstance(made_lift, PickLiftExpert)
        assert made_lift.lift_m == pytest.approx(0.10)
        # A non-numeric required lift is not a height, so the script keeps the 7 cm grasp clearance.
        object.__setattr__(lift.task_def, "min_lift_m", "high")
        fallback = make_expert(lift)
        assert isinstance(fallback, PickLiftExpert)
        assert fallback.lift_m == pytest.approx(0.07)
        reach.task = "push"
        with pytest.raises(ExpertError, match="goal_radius_m"):
            make_expert(reach)
        reach.task = "obstacle_place"
        with pytest.raises(ExpertError, match=r"obstacle_place.*'stack'.*cameras=\(\)"):
            make_expert(reach)
    finally:
        reach.close()
        push.close()
        lift.close()


def test_push_stroke_steps_by_one_sample_and_retreats_when_the_cube_leaves() -> None:
    expert = PushExpert(CHAIN, fps=30, object_names=("cube", "goal"))
    obs = _obs(HOME_Q, _pose(0.22, 0.0, 0.015), _pose(0.30, 0.0, 0.0))
    expert.reset(obs, {})
    while expert.phase == "approach":
        expert.act(obs, {})
    assert expert.phase == "push"
    parked = expert._tool.copy()
    expert.act(obs, {})
    assert np.linalg.norm(expert._tool - parked) == pytest.approx(expert.step_m)
    sideways = _obs(HOME_Q, _pose(0.22, 0.02, 0.015), _pose(0.30, 0.0, 0.0))
    assert expert._lost(sideways)
    _action, nxt = expert.tick(sideways, {})
    assert nxt == "retreat"


def test_push_keeps_a_short_inverse_kinematics_step_and_reaims_if_it_may() -> None:
    """A sample the wrist cannot reach is still executed. Retreating there drops the cube."""
    expert = PushExpert(CHAIN, fps=30, object_names=("cube", "goal"))
    expert.phase = "push"
    expert._ready = True
    expert._tool = np.array([1.5, 0.0, 0.012])
    expert._direction = np.array([1.0, 0.0, 0.0])
    expert._rotation = tool_down_rotation(math.pi / 2.0)
    expert._action = HOME_Q.copy()
    far = _obs(HOME_Q, _pose(1.5, 0.0, 0.015), _pose(1.7, 0.0, 0.0))
    action, nxt = expert._tick_push(far)
    assert nxt is None
    assert action.shape == (6,)
    assert np.all(np.isfinite(action))
    # Forty local iterations can walk well past 0.5 rad (about 2.4 rad here) without a restart.
    # The lock is that this stroke never searches other postures: a restart could flip the wrist.
    assert expert.planner._track.options.restarts == 0
    expert._tool = np.array([1.5, 0.0, 0.012])
    expert._action = HOME_Q.copy()
    repeated, _again = expert._tick_push(far)
    np.testing.assert_allclose(repeated, action)

    expert.phase = "retreat"
    expert._attempts_used = 1
    expert._play = SegmentPlayback([("retreat", Trajectory.hold(HOME_Q, 1))])
    short = _obs(HOME_Q, _pose(0.20, 0.0, 0.015), _pose(0.30, 0.0, 0.0))
    _action, again = expert.tick(short, {})
    assert again == "approach"
    expert._attempts_used = expert.attempts
    expert._play = SegmentPlayback([("retreat", Trajectory.hold(HOME_Q, 1))])
    _action, done = expert.tick(short, {})
    assert done == "settle"
    expert.phase = "settle"
    held, stay = expert.tick(short, {})
    assert stay is None
    np.testing.assert_allclose(held, expert._action)


def test_malformed_plans_name_the_field_and_a_line_that_leaves_the_workspace() -> None:
    planner = CartesianPlanner(CHAIN)
    with pytest.raises(ValueError, match="3 finite"):
        planner.solve((0.2, 0.0))
    with pytest.raises(ValueError, match="track_tolerance_m"):
        CartesianPlanner(CHAIN, track_tolerance_m=0.0)
    with pytest.raises(ValueError, match="shape"):
        Trajectory(np.zeros(NUM_JOINTS))
    with pytest.raises(ValueError, match="finite"):
        Trajectory(np.full((1, NUM_JOINTS), math.nan))
    with pytest.raises(ValueError, match="Tool positions"):
        Trajectory(np.zeros((1, NUM_JOINTS)), np.zeros((1, 2)))
    bare = Trajectory(np.ones((1, NUM_JOINTS)))
    bare.pop()
    with pytest.raises(RuntimeError, match="no planned"):
        bare.last_position()
    with pytest.raises(ValueError, match="3 finite"):
        Trajectory.hold(np.zeros(NUM_JOINTS), 1, position=(0.1, 0.2))
    with pytest.raises(ValueError, match="non-empty"):
        SegmentPlayback([("", Trajectory(np.zeros((1, NUM_JOINTS))))])
    with pytest.raises(ValueError, match="end_q"):
        planner.interpolate_joints(HOME_Q, np.zeros(4), gripper=OPEN, steps=2)
    solved = planner.solve((0.22, 0.0, 0.08), start_q=arm_radians(HOME_Q))
    linear = planner.interpolate_joints(HOME_Q, solved.q, gripper=OPEN, steps=4, timing="linear")
    np.testing.assert_allclose(linear.actions[-1], arm_lerobot(solved.q, OPEN), atol=1e-6)
    _tip, rotation = CHAIN.site_pose(solved.q)
    same = planner.interpolate_cartesian(
        solved.lerobot(OPEN),
        (0.23, 0.0, 0.08),
        steps=3,
        gripper=OPEN,
        rotation=rotation,
    )
    assert len(same) == 3
    with pytest.raises(PlanError, match="cannot reach"):
        planner.interpolate_cartesian(HOME_Q, (2.0, 2.0, 2.0), steps=3, gripper=OPEN)


def test_a_machine_rejects_a_bad_phase_a_bad_number_and_an_empty_hold() -> None:
    class _Missing(FSMExpert):
        start_phase: ClassVar[str] = "missing"
        phases: ClassVar[tuple[str, ...]] = ("a",)

        def on_reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
            del obs, info

        def tick(
            self, obs: Mapping[str, object], info: Mapping[str, object]
        ) -> tuple[npt.NDArray[np.float64], str | None]:
            del obs, info
            return np.zeros(NUM_JOINTS), None

    class _Short(_TwoPhase):
        def tick(
            self, obs: Mapping[str, object], info: Mapping[str, object]
        ) -> tuple[npt.NDArray[np.float64], str | None]:
            del obs, info
            return np.zeros(3), None

    class _Ghost(_TwoPhase):
        def tick(
            self, obs: Mapping[str, object], info: Mapping[str, object]
        ) -> tuple[npt.NDArray[np.float64], str | None]:
            del obs, info
            return self.row, "ghost"

    class _HoldEmpty(PlaybackExpert):
        start_phase: ClassVar[str] = "hold"
        phases: ClassVar[tuple[str, ...]] = ("hold",)

        def script(
            self, obs: Mapping[str, object], info: Mapping[str, object]
        ) -> list[tuple[str, Trajectory]]:
            del obs, info
            return [("hold", Trajectory(np.zeros((1, NUM_JOINTS))))]

    with pytest.raises(TypeError, match="start_phase"):
        _Missing(CHAIN, fps=30, object_names=("cube",))
    with pytest.raises(ValueError, match="positive finite"):
        _TwoPhase(CHAIN, fps=cast("float", True), object_names=("cube",))
    short = _Short(CHAIN, fps=30, object_names=("cube",))
    short.reset({}, {})
    with pytest.raises(RuntimeError, match="finite"):
        short.act({}, {})
    ghost = _Ghost(CHAIN, fps=30, object_names=("cube",))
    ghost.reset({}, {})
    with pytest.raises(RuntimeError, match="ghost"):
        ghost.act({}, {})
    empty = _HoldEmpty(CHAIN, fps=30, object_names=("cube",))
    empty.reset({}, {})
    with pytest.raises(RuntimeError, match="nothing to hold"):
        empty.act({}, {})
    with pytest.raises(ValueError, match="cube"):
        PickLiftExpert(CHAIN, fps=30, object_names=("block",))
    with pytest.raises(ValueError, match="grasp_height_m"):
        PickLiftExpert(CHAIN, fps=30, object_names=("cube",), grasp_height_m=cast("float", "low"))
    with pytest.raises(ValueError, match="attempts"):
        PushExpert(CHAIN, fps=30, object_names=("cube", "goal"), attempts=cast("int", True))
    with pytest.raises(ValueError, match="speed_mps"):
        PushExpert(CHAIN, fps=30, object_names=("cube", "goal"), speed_mps=cast("float", "fast"))
    with pytest.raises(ValueError, match="speed_mps"):
        PushExpert(CHAIN, fps=30, object_names=("cube", "goal"), speed_mps=-1.0)
    expert = PushExpert(CHAIN, fps=30, object_names=("cube", "goal"))
    obs = _obs(HOME_Q, _pose(0.22, 0.0, 0.015), _pose(0.30, 0.0, 0.0))
    expert.reset(obs, {})
    tool = expert._tool.copy()
    expert.on_enter("settle", obs, {})
    np.testing.assert_allclose(expert._tool, tool)
    expert.on_enter("retreat", obs, {})
    assert expert._play.phase == "retreat"


def test_experts_do_not_import_the_oracles_or_the_simulator() -> None:
    root = Path(make_expert.__code__.co_filename).resolve().parent
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.ImportFrom):
                modules.append(node.module or "")
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            assert all("oracles" not in module and module != "mujoco" for module in modules), path.name
