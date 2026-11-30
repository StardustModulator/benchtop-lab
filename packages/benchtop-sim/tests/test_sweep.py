# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `benchtop_sim.sweep`: the scripted joint sweep `benchtop envs view` plays."""

import numpy as np
import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, make_task
from benchtop_sim.kinematics import arm_radians, so101_chain
from benchtop_sim.so101 import HOME
from benchtop_sim.sweep import MIN_TIP_HEIGHT_M, RETURN_SECONDS, SWEEP, Keyframe, joint_sweep, min_jerk
from benchtop_sim.units import LEROBOT_MAX, LEROBOT_MIN

FPS = 30


def test_min_jerk_ends_on_target_with_zero_end_velocity() -> None:
    path = min_jerk([0.0, 10.0], [10.0, -10.0], 30)
    assert path.shape == (30, 2)
    np.testing.assert_allclose(path[-1], [10.0, -10.0])
    steps = np.diff(path[:, 0])
    assert np.all(steps > 0)  # monotonic towards the target
    assert steps[0] < steps[len(steps) // 2]
    assert steps[-1] < steps[len(steps) // 2]


def test_min_jerk_single_step_jumps_to_target() -> None:
    np.testing.assert_allclose(min_jerk([1.0], [2.0], 1), [[2.0]])


@pytest.mark.parametrize(("start", "stop", "steps"), [([0.0], [1.0, 2.0], 3), ([0.0], [1.0], 0)])
def test_min_jerk_rejects_bad_input(start: list[float], stop: list[float], steps: int) -> None:
    with pytest.raises(ValueError, match="min_jerk"):
        min_jerk(start, stop, steps)


def test_sweep_length_and_return_to_start() -> None:
    actions = joint_sweep(fps=FPS)
    expected = sum(round(frame.seconds * FPS) for frame in SWEEP) + round(RETURN_SECONDS * FPS)
    assert actions.shape == (expected, 6)
    assert actions.dtype == np.float32
    np.testing.assert_allclose(actions[-1], HOME, atol=1e-5)


def test_sweep_stays_inside_the_joint_limits_and_moves_smoothly() -> None:
    actions = joint_sweep(fps=FPS).astype(np.float64)
    assert np.all(actions >= LEROBOT_MIN - 1e-4)
    assert np.all(actions <= LEROBOT_MAX + 1e-4)
    # Peak speed under 8 units per step (240 deg/s at 30 fps), below the STS3215 servo's ~270 deg/s no-load
    # speed: the fastest moves are the 180-degree wrist roll in 1.5 s and the full gripper stroke in 1 s.
    assert np.max(np.abs(np.diff(actions, axis=0))) < 8.0


def test_sweep_starts_from_the_given_pose_and_clips_targets() -> None:
    start = np.array(HOME) + np.array([3.0, -2.0, 1.0, 0.0, 2.0, 0.0])
    actions = joint_sweep(fps=FPS, start=start)
    np.testing.assert_allclose(actions[-1], start, atol=1e-4)
    wild = (Keyframe("too far", (500.0, 0.0, 0.0, 0.0, 0.0, 200.0), 0.5),)
    clipped = joint_sweep(fps=FPS, keyframes=wild)
    assert clipped[:, 0].max() == pytest.approx(LEROBOT_MAX[0])
    assert clipped[:, 5].max() == pytest.approx(100.0)


def test_sweep_tip_stays_above_the_table_by_forward_kinematics() -> None:
    chain = so101_chain()
    positions, _ = chain.fk_batch(arm_radians(joint_sweep(fps=FPS)))
    assert positions[:, 2].min() >= MIN_TIP_HEIGHT_M


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"fps": 0}, "fps"),
        ({"fps": FPS, "start": (0.0,) * 5}, "six values|6 values"),
        ({"fps": FPS, "keyframes": ()}, "at least one keyframe"),
    ],
)
def test_sweep_rejects_bad_arguments(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        joint_sweep(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("joints", "seconds", "match"), [((0.0,) * 5, 1.0, "6 joint values"), ((0.0,) * 6, 0.0, "positive")]
)
def test_keyframe_validates(joints: tuple[float, ...], seconds: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Keyframe("bad", joints, seconds)


def test_sweep_in_simulation_moves_the_arm_and_keeps_the_tip_up() -> None:
    """Played through `reach` without cameras: the arm follows the targets and never dips to the table."""
    env = BenchtopEnv(make_task("reach"), EnvConfig(cameras=(), episode_length=10_000))
    chain = so101_chain(env.model)
    site = env.model.site("gripperframe").id
    try:
        observation, _ = env.reset(seed=0)
        actions = joint_sweep(fps=env.fps, start=observation["agent_pos"])
        lowest, spread = np.inf, []
        for action in actions:
            observation, _, terminated, truncated, _ = env.step(action)
            lowest = min(lowest, float(env.data.site_xpos[site][2]))
            spread.append(observation["agent_pos"])
            if terminated or truncated:
                break
        assert lowest >= MIN_TIP_HEIGHT_M - 0.01  # tracking lag may cost up to a centimetre
        travelled = np.ptp(np.asarray(spread), axis=0)
        assert np.all(travelled[[0, 1, 3, 4, 5]] > 40.0)  # pan, lift, wrist flex, roll and gripper all move
        assert chain.dof == 5
    finally:
        env.close()
