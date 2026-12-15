# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Record demonstrations: run a controller in a `BenchtopEnv` and hand every frame to a sink.

This module knows the LeRobotDataset *feature names* (`observation.state`, `observation.images.<camera>`,
...), which are plain strings, but it does not import LeRobot: the sink that stores frames lives in
`benchtop_core.compat` (the `DatasetRecorder`), and the `benchtop demo` command connects the two.

A frame is what a policy saw and what it did at one control step, in LeRobot's layout:

| Key | Value |
| --- | --- |
| `observation.state` | `float32[6]`: the measured joints (`agent_pos`), LeRobot units |
| `observation.environment_state` | `float32[7 k]`: position and `wxyz` quaternion of each placeable object |
| `observation.images.<camera>` | `uint8[H, W, 3]`, one per camera |
| `action` | `float32[6]`: the joint targets the controller sent at this step |
| `task` | the episode's instruction (`env.task_description`) |

The observation of frame `t` is the one the controller acted on, so the observation after the last action
(the success state) is not a frame, as in every LeRobot recording.

Examples:
    >>> from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask, make_expert
    >>> env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
    >>> frames = []
    >>> summary = record_episode(env, make_expert(env), seed=0, sink=frames.append)
    >>> summary.success, summary.frames == len(frames)
    (True, True)
    >>> sorted(frames[0])
    ['action', 'observation.environment_state', 'observation.state', 'task']
    >>> env.close()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

import numpy as np

from benchtop_sim.experts.errors import ExpertError
from benchtop_sim.route import route_name
from benchtop_sim.so101 import JOINT_NAMES

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy.typing as npt

    from benchtop_sim.demo_noise import ActionNoise
    from benchtop_sim.env import BenchtopEnv

__all__ = [
    "ACTION",
    "ENV_STATE",
    "IMAGE_PREFIX",
    "POSE_COMPONENTS",
    "STATE",
    "DemoController",
    "DemoFeature",
    "EpisodeRun",
    "EpisodeSummary",
    "ObjectPoseRecord",
    "Outcome",
    "demo_features",
    "image_key",
    "object_names",
    "record_episode",
]

STATE: Final = "observation.state"
"""Feature key of the measured joints."""
ENV_STATE: Final = "observation.environment_state"
"""Feature key of the object poses."""
IMAGE_PREFIX: Final = "observation.images."
"""Prefix of each camera's feature key."""
ACTION: Final = "action"
"""Feature key of the joint targets."""
POSE_COMPONENTS: Final = ("x", "y", "z", "qw", "qx", "qy", "qz")
"""The seven numbers of one object's pose in `environment_state`: metres, then a `wxyz` quaternion."""

Outcome = Literal["success", "failure", "expert_error"]
"""How an episode ended: success held, the time ran out, or the controller raised `ExpertError`."""


def image_key(camera: str) -> str:
    """The feature key of a camera, e.g. `observation.images.front`."""
    return IMAGE_PREFIX + camera


@dataclass(frozen=True, slots=True)
class DemoFeature:
    """One column of a demonstration dataset, in the terms of LeRobot's `features` mapping.

    Attributes:
        key: Feature key, e.g. `observation.state`.
        dtype: `float32` for vectors; `video` or `image` for cameras (how the dataset stores them).
        shape: Shape of one value; `(height, width, 3)` for cameras.
        names: Component names of a vector, or `("height", "width", "channels")` for cameras.
    """

    key: str
    dtype: str
    shape: tuple[int, ...]
    names: tuple[str, ...]


class DemoController(Protocol):
    """Anything that acts like a scripted expert: `reset` once per episode, then `act` every step."""

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Start an episode from its first observation."""

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """The six joint targets for this step, LeRobot units."""


@dataclass(frozen=True, slots=True)
class ObjectPoseRecord:
    """Where an object started: position in metres (world frame) and a `wxyz` unit quaternion."""

    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class EpisodeSummary:
    """What happened in one recorded episode (stored with the episode as metadata).

    Attributes:
        seed: The episode seed (`env.reset(seed=...)`); replaying it reproduces the initial state.
        task: The episode's instruction, the `task` string of every frame.
        outcome: `success`, `failure` (time ran out) or `expert_error` (the controller gave up).
        frames: Number of frames handed to the sink.
        initial_joints: `agent_pos` at reset, in `JOINT_NAMES` order (LeRobot units).
        initial_objects: Each placeable object's pose at reset, in scene order.
        metrics: The environment's metrics after the last step (`info["metrics"]`); empty if no step ran.
        route: For `obstacle_place`, the way around the wall (`left`, `right` or `none`); otherwise `None`.
        error: The controller's error message when `outcome` is `expert_error`, else `None`.
    """

    seed: int
    task: str
    outcome: Outcome
    frames: int
    initial_joints: tuple[float, ...]
    initial_objects: Mapping[str, ObjectPoseRecord]
    metrics: Mapping[str, float] = field(default_factory=dict)
    route: str | None = None
    error: str | None = None

    @property
    def success(self) -> bool:
        """Whether the success condition held on the last step."""
        return self.outcome == "success"

    def to_json(self) -> dict[str, Any]:
        """A JSON-ready dict (plain floats, lists and strings) for the dataset's episode metadata."""
        return {
            "seed": self.seed,
            "task": self.task,
            "outcome": self.outcome,
            "success": self.success,
            "frames": self.frames,
            "initial_joints": dict(zip(JOINT_NAMES, self.initial_joints, strict=True)),
            "initial_objects": {
                name: {"pos": list(pose.pos), "quat": list(pose.quat)}
                for name, pose in self.initial_objects.items()
            },
            "metrics": dict(self.metrics),
            "route": self.route,
            "error": self.error,
        }


def object_names(env: BenchtopEnv) -> tuple[str, ...]:
    """The placeable objects whose poses `environment_state` lists, in scene order."""
    return tuple(obj.name for obj in env.task_def.scene_spec().objects if obj.placeable)


def demo_features(env: BenchtopEnv, *, video: bool = True) -> tuple[DemoFeature, ...]:
    """The dataset columns `record_episode` produces for `env`.

    Args:
        env: The environment that will be recorded; its config decides the cameras, the image size and whether
            object poses are present.
        video: Store camera frames as MP4 video (`video`, LeRobot's default and much smaller) or as PNG images
            (`image`).

    Returns:
        The state, then the object poses (if enabled), the cameras in config order, and the action.
    """
    joints = tuple(JOINT_NAMES)  # already LeRobot's `<joint>.pos` names
    features = [DemoFeature(STATE, "float32", (len(joints),), joints)]
    if env.config.environment_state:
        names = tuple(f"{name}.{part}" for name in object_names(env) for part in POSE_COMPONENTS)
        features.append(DemoFeature(ENV_STATE, "float32", (len(names),), names))
    height, width = env.config.image_size
    features.extend(
        DemoFeature(
            image_key(camera),
            "video" if video else "image",
            (height, width, 3),
            ("height", "width", "channels"),
        )
        for camera in env.config.cameras
    )
    features.append(DemoFeature(ACTION, "float32", (len(joints),), joints))
    return tuple(features)


def _frame(obs: Mapping[str, Any], action: npt.NDArray[np.float32], task: str) -> dict[str, Any]:
    frame: dict[str, Any] = {STATE: np.asarray(obs["agent_pos"], dtype=np.float32)}
    if "environment_state" in obs:
        frame[ENV_STATE] = np.asarray(obs["environment_state"], dtype=np.float32)
    for camera, image in obs.get("pixels", {}).items():
        frame[image_key(camera)] = image
    frame[ACTION] = action
    frame["task"] = task
    return frame


def _round(value: float) -> float:
    """A `float32` observation value as a short decimal: 6 places keep every significant digit it has here."""
    return round(float(value), 6)


def _initial_objects(env: BenchtopEnv, obs: Mapping[str, Any]) -> dict[str, ObjectPoseRecord]:
    if "environment_state" not in obs:
        return {}
    state = np.asarray(obs["environment_state"], dtype=np.float64).reshape(-1, len(POSE_COMPONENTS))
    return {
        name: ObjectPoseRecord(
            pos=(_round(row[0]), _round(row[1]), _round(row[2])),
            quat=(_round(row[3]), _round(row[4]), _round(row[5]), _round(row[6])),
        )
        for name, row in zip(object_names(env), state, strict=True)
    }


class EpisodeRun:
    """One episode stepped by the caller: the building block of `record_episode`, for interactive control.

    `record_episode` asks a controller for every action; a teleoperation loop instead decides itself when to
    step (only while recording) and when the episode ends (the operator may stop it early). Both record the
    same frames and the same `EpisodeSummary`.

    Args:
        env: The environment; it is reset with `seed` now.
        seed: Episode seed for `env.reset`.

    Attributes:
        obs: The latest observation (the one the next action answers).
        info: The latest `info` dict.
        task: The episode's instruction.
        frames: Frames handed to a sink so far.
        done: Whether the environment ended the episode (success or time limit).
        outcome: `success` once the success condition held, else `failure`.
    """

    def __init__(self, env: BenchtopEnv, seed: int) -> None:
        self.env = env
        self.seed = seed
        self.obs, self.info = env.reset(seed=seed)
        self.task = env.task_description
        self._initial_joints = tuple(_round(v) for v in np.asarray(self.obs["agent_pos"], dtype=np.float64))
        self._initial_objects = _initial_objects(env, self.obs)
        self.frames = 0
        self.done = False
        self.outcome: Outcome = "failure"
        self._metrics: dict[str, float] = {}

    def step(
        self,
        action: npt.ArrayLike,
        sink: Callable[[dict[str, Any]], None],
        *,
        disturbance: npt.ArrayLike | None = None,
    ) -> bool:
        """Record the frame of `action` on the current observation, then step the environment.

        Args:
            action: Six finite joint targets, LeRobot units: the frame's action.
            sink: Where the frame goes (see `record_episode`).
            disturbance: Added to `action` for the environment only (`benchtop_sim.demo_noise`): the arm
                executes the disturbed target while the frame keeps the controller's own.

        Returns:
            Whether the episode is over (the success condition held, or the time ran out).

        Raises:
            ValueError: If the action is not six finite numbers.
            RuntimeError: If the episode is already over.
        """
        if self.done:
            raise RuntimeError(f"Episode seed {self.seed} is over; start a new EpisodeRun.")
        checked = _checked(action)
        executed = checked if disturbance is None else checked + _disturbance(disturbance)
        sink(_frame(self.obs, checked, self.task))
        self.frames += 1
        self.obs, _, terminated, truncated, self.info = self.env.step(executed)
        self._metrics = {name: float(value) for name, value in self.info["metrics"].items()}
        if terminated or truncated:
            self.done = True
            self.outcome = "success" if terminated else "failure"
        return self.done

    def summary(self, *, outcome: Outcome | None = None, error: str | None = None) -> EpisodeSummary:
        """The episode's summary so far (`outcome` overrides the environment's, e.g. `expert_error`)."""
        metrics = dict(self._metrics)
        route = route_name(metrics["route"]) if "route" in metrics else None
        return EpisodeSummary(
            seed=self.seed,
            task=self.task,
            outcome=outcome or self.outcome,
            frames=self.frames,
            initial_joints=self._initial_joints,
            initial_objects=self._initial_objects,
            metrics=metrics,
            route=route,
            error=error,
        )


def _disturbance(disturbance: npt.ArrayLike) -> npt.NDArray[np.float32]:
    offset = np.asarray(disturbance, dtype=np.float32)
    if offset.shape != (len(JOINT_NAMES),) or not np.all(np.isfinite(offset)):
        raise ValueError(
            f"A disturbance must be {len(JOINT_NAMES)} finite joint offsets in LeRobot units, got shape "
            f"{offset.shape} (finite: {bool(np.all(np.isfinite(offset)))}); see `benchtop_sim.demo_noise`."
        )
    return offset


def _checked(action: npt.ArrayLike) -> npt.NDArray[np.float32]:
    checked = np.array(action, dtype=np.float32)  # A copy: a controller may reuse its buffer each step.
    if checked.shape != (len(JOINT_NAMES),) or not np.all(np.isfinite(checked)):
        raise ValueError(
            f"The controller returned {checked.shape} values (finite: {bool(np.all(np.isfinite(checked)))}); "
            f"a demonstration step needs {len(JOINT_NAMES)} finite joint targets in LeRobot units."
        )
    return checked


def record_episode(
    env: BenchtopEnv,
    controller: DemoController,
    seed: int,
    sink: Callable[[dict[str, Any]], None],
    *,
    noise: ActionNoise | None = None,
) -> EpisodeSummary:
    """Run one episode and hand each frame to `sink`.

    The episode ends when the environment terminates (success) or truncates (time limit), or when the
    controller raises `ExpertError` (for instance a `PlanError` for a cube it cannot reach). That error is not
    hidden: it becomes the `expert_error` outcome with its message, so the caller can count it, report it and
    leave the episode out of a dataset.

    Args:
        env: The environment. Its cameras and `environment_state` decide which keys every frame has.
        controller: The scripted expert (or a teleop controller) that chooses each action.
        seed: Episode seed for `env.reset`.
        sink: Where each frame goes (a `DatasetRecorder`'s `add_frame`, or `list.append`), called once per
            step with the frame (see the module docstring); the frame owns its arrays.
        noise: Disturb the executed targets (DART-style, `benchtop_sim.demo_noise`); each frame still stores
            the controller's clean target. The disturbance is drawn from its own generator derived from
            `seed`, so a recording is reproducible. `None` (or zero noise) executes the targets as given.

    Returns:
        The episode's summary; `frames` is the number of times `sink` was called.

    Raises:
        ValueError: If the controller returns anything but six finite numbers (a bug, not an expert failure).
    """
    run = EpisodeRun(env, seed)
    disturb = noise.sequence(seed) if noise is not None and noise.active else None
    try:
        controller.reset(run.obs, run.info)
        while not run.step(
            controller.act(run.obs, run.info),
            sink,
            disturbance=None if disturb is None else disturb.next(),
        ):
            pass
    except ExpertError as exc:
        return run.summary(outcome="expert_error", error=str(exc))
    return run.summary()
