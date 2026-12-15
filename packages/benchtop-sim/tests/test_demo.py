# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop_sim.demo`: frames, features and episode summaries of recorded demonstrations (no rendering)."""

from __future__ import annotations

import itertools
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, PlanError, make_expert, make_task
from benchtop_sim.demo import (
    ACTION,
    ENV_STATE,
    POSE_COMPONENTS,
    STATE,
    DemoFeature,
    EpisodeSummary,
    demo_features,
    image_key,
    object_names,
    record_episode,
)
from benchtop_sim.so101 import JOINT_NAMES

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

JOINTS = tuple(JOINT_NAMES)
assert all(name.endswith(".pos") for name in JOINTS)  # LeRobot names, used as they are


def _env(task: str = "reach", **config: Any) -> BenchtopEnv:
    options: dict[str, Any] = {"cameras": (), "environment_state": True, **config}
    return BenchtopEnv(make_task(task), EnvConfig(**options))


@pytest.fixture
def reach() -> Iterator[BenchtopEnv]:
    env = _env()
    yield env
    env.close()


class Hold:
    """A controller that keeps the arm where it started (never succeeds)."""

    def __init__(self) -> None:
        self.start: np.ndarray[Any, Any] = np.zeros(6, np.float32)
        self.resets = 0

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        self.start = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
        self.resets += 1

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> np.ndarray[Any, Any]:
        return self.start.copy()


class GiveUp(Hold):
    """Raises the expert's own `PlanError` on step `at` (or at reset when `at` is None)."""

    def __init__(self, at: int | None) -> None:
        super().__init__()
        self.at = at
        self.steps = 0

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        super().reset(obs, info)
        if self.at is None:
            raise PlanError((0.5, 0.0, 0.1), position_error_m=0.05, orientation_error_rad=0.0)

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> np.ndarray[Any, Any]:
        if self.steps == self.at:
            raise PlanError((0.6, 0.0, 0.1), position_error_m=0.05, orientation_error_rad=0.0)
        self.steps += 1
        return super().act(obs, info)


class Returns(Hold):
    def __init__(self, value: Any) -> None:
        super().__init__()
        self.value = value

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> Any:
        return self.value


def test_expert_episode_frames_are_what_the_expert_saw_and_did(reach: BenchtopEnv) -> None:
    expert = make_expert(reach)
    frames: list[dict[str, Any]] = []
    summary = record_episode(reach, expert, seed=3, sink=frames.append)

    assert summary.success
    assert summary.outcome == "success"
    assert summary.error is None
    assert summary.frames == len(frames) == reach.elapsed_steps
    assert summary.task == reach.task_description
    assert summary.seed == 3
    assert all(set(f) == {STATE, ENV_STATE, ACTION, "task"} for f in frames)
    assert all(f["task"] == summary.task for f in frames)
    for key, size in ((STATE, 6), (ENV_STATE, 7), (ACTION, 6)):
        assert all(f[key].dtype == np.float32 and f[key].shape == (size,) for f in frames)
    # Frame t holds the observation the expert acted on: replay the actions and compare.
    obs, _ = reach.reset(seed=3)
    for frame in frames:
        np.testing.assert_array_equal(frame[STATE], obs["agent_pos"])
        np.testing.assert_array_equal(frame[ENV_STATE], obs["environment_state"])
        obs, *_ = reach.step(frame[ACTION])
    assert summary.metrics["success"] == 1.0
    assert summary.metrics["time_to_success"] == pytest.approx(len(frames) / 30)


def test_recording_is_deterministic_per_seed(reach: BenchtopEnv) -> None:
    def run(seed: int) -> tuple[EpisodeSummary, np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        frames: list[dict[str, Any]] = []
        summary = record_episode(reach, make_expert(reach), seed=seed, sink=frames.append)
        return summary, np.stack([f[ACTION] for f in frames]), frames[0][ENV_STATE]

    first, again, other = run(11), run(11), run(12)
    assert first[0] == again[0]
    np.testing.assert_array_equal(first[1], again[1])
    assert not np.array_equal(first[2], other[2])


def test_initial_state_and_json_metadata(reach: BenchtopEnv) -> None:
    frames: list[dict[str, Any]] = []
    summary = record_episode(reach, make_expert(reach), seed=5, sink=frames.append)
    first = frames[0]
    target = summary.initial_objects["target"]
    np.testing.assert_allclose(target.pos + target.quat, first[ENV_STATE], atol=1e-6)
    np.testing.assert_allclose(summary.initial_joints, first[STATE], atol=1e-5)

    data = json.loads(json.dumps(summary.to_json()))
    assert data["seed"] == 5
    assert data["success"] is True
    assert data["outcome"] == "success"
    assert list(data["initial_joints"]) == list(JOINTS)
    assert data["initial_objects"]["target"]["pos"] == list(target.pos)
    assert data["frames"] == len(frames)
    assert data["route"] is None
    assert data["error"] is None


def test_time_out_is_a_failure_with_every_frame() -> None:
    env = _env(episode_length=7)
    try:
        frames: list[dict[str, Any]] = []
        hold = Hold()
        summary = record_episode(env, hold, seed=0, sink=frames.append)
    finally:
        env.close()
    assert summary.outcome == "failure"
    assert not summary.success
    assert summary.frames == len(frames) == 7
    assert hold.resets == 1
    assert summary.metrics["success"] == 0.0


@pytest.mark.parametrize(("at", "frames"), [(None, 0), (0, 0), (4, 4)])
def test_expert_errors_end_the_episode_and_are_reported(
    reach: BenchtopEnv, at: int | None, frames: int
) -> None:
    seen: list[dict[str, Any]] = []
    summary = record_episode(reach, GiveUp(at), seed=1, sink=seen.append)
    assert summary.outcome == "expert_error"
    assert not summary.success
    assert summary.frames == len(seen) == frames
    assert summary.error is not None
    assert "cannot reach the waypoint" in summary.error
    assert summary.to_json()["error"] == summary.error


@pytest.mark.parametrize("value", [np.zeros(5), np.full(6, np.nan), np.full(6, np.inf), np.zeros((2, 6))])
def test_a_malformed_action_is_a_bug_not_a_failure(reach: BenchtopEnv, value: Any) -> None:
    with pytest.raises(ValueError, match=r"6 finite joint targets"):
        record_episode(reach, Returns(value), seed=0, sink=lambda frame: None)


def test_route_is_read_from_the_metrics_for_obstacle_place() -> None:
    env = _env("obstacle_place", episode_length=3)
    try:
        summary = record_episode(env, Hold(), seed=0, sink=lambda frame: None)
        names = object_names(env)
    finally:
        env.close()
    assert "route" in summary.metrics
    assert summary.route == "none"
    assert tuple(summary.initial_objects) == names


def test_features_follow_the_config_order_and_lerobot_names() -> None:
    env = BenchtopEnv(
        make_task("push"),
        EnvConfig(cameras=("wrist", "front"), image_size=(48, 64), environment_state=True),
    )
    try:
        features = demo_features(env)
        images = demo_features(env, video=False)
    finally:
        env.close()
    assert [f.key for f in features] == [STATE, ENV_STATE, image_key("wrist"), image_key("front"), ACTION]
    by_key = {f.key: f for f in features}
    assert by_key[STATE] == DemoFeature(STATE, "float32", (6,), JOINTS)
    assert by_key[ACTION] == DemoFeature(ACTION, "float32", (6,), JOINTS)
    names = by_key[ENV_STATE].names
    assert names[: len(POSE_COMPONENTS)] == tuple(f"cube.{p}" for p in POSE_COMPONENTS)
    assert names[len(POSE_COMPONENTS) :] == tuple(f"goal.{p}" for p in POSE_COMPONENTS)
    assert by_key[ENV_STATE].shape == (14,)
    wrist = by_key[image_key("wrist")]
    assert (wrist.dtype, wrist.shape, wrist.names) == ("video", (48, 64, 3), ("height", "width", "channels"))
    assert {f.dtype for f in images if f.key.startswith("observation.images.")} == {"image"}


def test_state_only_features_without_object_poses() -> None:
    env = BenchtopEnv(make_task("reach"), EnvConfig(cameras=()))
    try:
        assert [f.key for f in demo_features(env)] == [STATE, ACTION]
        frames: list[dict[str, Any]] = []
        summary = record_episode(env, Hold(), seed=0, sink=frames.append)
    finally:
        env.close()
    assert summary.initial_objects == {}
    assert ENV_STATE not in frames[0]


def test_summary_success_follows_the_outcome() -> None:
    base = {"seed": 0, "task": "t", "frames": 1, "initial_joints": (0.0,) * 6, "initial_objects": {}}
    assert EpisodeSummary(outcome="success", **base).success  # type: ignore[arg-type]
    assert not EpisodeSummary(outcome="failure", **base).success  # type: ignore[arg-type]
    assert not EpisodeSummary(outcome="expert_error", **base).success  # type: ignore[arg-type]


class ReusesBuffer(Hold):
    """Returns the same array every step, nudging its first joint (an ordinary teleop-script pattern)."""

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> np.ndarray[Any, Any]:
        if not hasattr(self, "buffer"):
            self.buffer = self.start.copy()
        self.buffer[0] += 0.1
        return self.buffer


def test_frames_own_their_action_even_when_the_controller_reuses_its_buffer(reach: BenchtopEnv) -> None:
    # Regression: a float32 action was stored by reference, so every frame held the last step's action.
    frames: list[dict[str, Any]] = []
    record_episode(reach, ReusesBuffer(), seed=3, sink=frames.append)
    pans = [float(frame[ACTION][0]) for frame in frames]
    assert len(frames) > 2
    assert all(later > earlier for earlier, later in itertools.pairwise(pans))
