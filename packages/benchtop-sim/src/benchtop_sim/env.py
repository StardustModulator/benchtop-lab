# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`BenchtopEnv`: a Gymnasium environment for one SO-101 task, following LeRobot's env contract.

- **Actions** are absolute joint targets in LeRobot units (degrees; gripper 0 to 100), `float32[6]` in
  `JOINT_NAMES` order, applied for one control step of `1 / fps` seconds. Targets beyond a joint limit are
  clipped, like a real servo; NaN or infinite values raise `ValueError`.
- **Observations** are `pixels` (a dict of `(H, W, 3)` `uint8` images, one per camera), `agent_pos`
  (`float32[6]`, the measured joint positions in LeRobot units) and, when enabled, `environment_state`
  (`float32[7·k]`: position and `(w, x, y, z)` quaternion of each of the `k` movable or mocap objects, in
  scene order).
- **Episodes** end with `terminated=True` on the first step where the task's success condition holds, or
  with `truncated=True` when the step limit runs out. `info` reports `is_success`, `stage` (the furthest
  stage reached, `""` before the first) and `metrics` (`{name: float}`) on every reset and step.
- **Randomness** comes only from the episode seed through `RngStreams`. `reset(seed=s)` always produces
  the same episode; `reset()` without a seed continues the sequence of the last seeded reset.
- **Perturbations** (`benchtop_sim.perturbations`) are drawn from their own stream every reset, so a seed
  places the objects identically with or without one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, TypeGuard

import gymnasium as gym
import mujoco
import numpy as np
import numpy.typing as npt
from gymnasium import spaces

from benchtop_sim.builder import free_qpos_adr, mocap_id
from benchtop_sim.perturbations import Perturbation, compile_scene
from benchtop_sim.regions import REGIONS, Region
from benchtop_sim.render import CameraRenderer
from benchtop_sim.rng import MAX_SEED, RngStreams, check_seed
from benchtop_sim.scene import FRONT_CAMERA, WRIST_CAMERA
from benchtop_sim.so101 import LEROBOT_SIM, NUM_JOINTS
from benchtop_sim.task import InitState, Task, TaskStatus, validate_task
from benchtop_sim.units import LEROBOT_MAX, LEROBOT_MIN, ctrl_to_lerobot, lerobot_to_ctrl

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["ENV_METRICS", "BenchtopEnv", "EnvConfig"]

RenderMode = Literal["rgb_array"]
Observation = dict[str, Any]
Action = npt.NDArray[np.float32]

ENV_METRICS: Final[tuple[str, ...]] = ("success", "stage_reached", "time_to_success")
"""Metrics the environment adds to every task's: `success` (0 or 1), `stage_reached` (number of stages
reached, 0 to `len(stages)`) and `time_to_success` (seconds). `time_to_success` is reported on the step that
ends the episode: the time of success, or the time limit when the episode is truncated (a right-censored
value). LeRobot reads a metric that was never reported as 0, so this keeps failed episodes from looking
instantly successful; always condition on `success` before averaging it."""

_FREE_QPOS: Final[int] = 7  # position (3) + quaternion (4) of a free joint


@dataclass(frozen=True, slots=True)
class EnvConfig:
    """Options of a `BenchtopEnv` that do not depend on the task.

    Attributes:
        cameras: Cameras to observe, in this order; any of the scene's cameras (`front`, `wrist`, ...).
            An empty tuple gives a state-only environment without `pixels` (fastest).
        image_size: `(height, width)` of every image. 128x128 by default (CPU-friendly); up to 480x640,
            the official Space's size.
        fps: Control rate in steps per second. LeRobot's SO-101 runs at 30.
        episode_length: Step limit; `None` uses the task's default.
        environment_state: Add `environment_state` (privileged object poses) to the observation.
        joint_noise: Half-width of the uniform noise added to each initial joint, in LeRobot units
            (degrees for the arm, percent for the gripper).
        camera_jitter_m: Half-width of the uniform jitter of each scene camera's position per axis, metres.
            The wrist camera rides on the gripper and is never jittered.
        region: Workspace region the task samples its initial state from: `"in_distribution"` (where
            demonstrations come from) or `"extrapolation"` (a ring around it, for coverage studies).

    Examples:
        >>> EnvConfig(cameras=("front",), image_size=(96, 96)).fps
        30
    """

    cameras: tuple[str, ...] = (FRONT_CAMERA, WRIST_CAMERA)
    image_size: tuple[int, int] = (128, 128)
    fps: int = 30
    episode_length: int | None = None
    environment_state: bool = False
    joint_noise: float = 3.0
    camera_jitter_m: float = 0.01
    region: Region = "in_distribution"

    def __post_init__(self) -> None:
        given: object = self.cameras  # A plain string would otherwise be split into letters.
        if isinstance(given, str):
            raise ValueError(
                f"EnvConfig: `cameras` must be a tuple of camera names, such as ({given!r},), "
                f"not the string {given!r}. Next: pass cameras=({given!r},), or () for state only."
            )
        object.__setattr__(self, "cameras", tuple(self.cameras))
        object.__setattr__(self, "image_size", tuple(self.image_size))
        if len(set(self.cameras)) != len(self.cameras):
            raise ValueError(f"EnvConfig: `cameras` lists a camera twice: {self.cameras!r}.")
        size: tuple[int, ...] = self.image_size
        if len(size) != 2 or not all(_is_int(v) and v > 0 for v in self.image_size):  # noqa: PLR2004
            raise ValueError(
                f"EnvConfig: `image_size` must be (height, width) in pixels, got {self.image_size!r}."
            )
        if not (_is_int(self.fps) and self.fps > 0):
            raise ValueError(f"EnvConfig: `fps` must be a positive integer, got {self.fps!r}.")
        if self.episode_length is not None and not (_is_int(self.episode_length) and self.episode_length > 0):
            raise ValueError(
                f"EnvConfig: `episode_length` must be a positive number of steps or None (the task's "
                f"default), got {self.episode_length!r}."
            )
        for name in ("joint_noise", "camera_jitter_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not (
                isinstance(value, int | float | np.integer | np.floating)
                and np.isfinite(value)
                and value >= 0
            ):
                raise ValueError(f"EnvConfig: `{name}` must be a finite number >= 0, got {value!r}.")
        if self.region not in REGIONS:
            raise ValueError(f"EnvConfig: unknown `region` {self.region!r}; use one of {list(REGIONS)}.")
        # Store NumPy scalars as Python numbers, so the config compares, hashes and prints plainly.
        object.__setattr__(self, "image_size", tuple(int(v) for v in self.image_size))
        object.__setattr__(self, "fps", int(self.fps))
        if self.episode_length is not None:
            object.__setattr__(self, "episode_length", int(self.episode_length))
        object.__setattr__(self, "joint_noise", float(self.joint_noise))
        object.__setattr__(self, "camera_jitter_m", float(self.camera_jitter_m))


def _perturbed_action(perturbation: Perturbation, action: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Pass a validated action through the perturbation's `apply_step` and check what comes back."""
    changed = np.asarray(perturbation.apply_step(np.asarray(action, dtype=np.float64)), dtype=np.float64)
    if changed.shape != (NUM_JOINTS,) or not np.all(np.isfinite(changed)):
        raise RuntimeError(
            f"{perturbation!r}.apply_step() returned {changed!r}, not {NUM_JOINTS} finite joint targets. "
            "The policy's action was valid; this is a bug in the perturbation."
        )
    return changed


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int | np.integer) and not isinstance(value, bool)


class BenchtopEnv(gym.Env[Observation, Action]):
    """One SO-101 task as a Gymnasium environment (see the module docstring for the contract).

    Args:
        task: The task to run. The environment owns it from now on.
        config: Task-independent options; defaults to `EnvConfig()`.
        render_mode: `"rgb_array"` to let `render()` return images, or `None`.
        perturbation: A perturbation to apply to every episode (e.g. `Lighting(severity=2)`), or `None`.
            The environment owns it from now on.

    Attributes:
        task: The task's name (LeRobot reads `env.task`).
        task_description: The current episode's instruction (LeRobot passes it to language policies).
        task_def: The `Task` object itself.
        perturbation: The perturbation applied to every episode, or `None`.
        config: The options in use.
        fps: Control rate.
        substeps: Physics steps per control step.
        LEROBOT_SIM: LeRobot's sim-robot description of the action and state (see `so101.LEROBOT_SIM`).

    Raises:
        TypeError: If `task` is not a `Task`, or `perturbation` is not a `Perturbation`.
        ValueError: If the task or the configuration is inconsistent, e.g. an unknown camera.
    """

    observation_space: spaces.Dict
    metadata: dict[str, Any] = {"render_modes": ["rgb_array"], "render_fps": LEROBOT_SIM["fps"]}  # noqa: RUF012

    def __init__(
        self,
        task: Task,
        config: EnvConfig | None = None,
        *,
        render_mode: RenderMode | None = None,
        perturbation: Perturbation | None = None,
    ) -> None:
        config = EnvConfig() if config is None else config
        validate_task(task)
        if perturbation is not None and not isinstance(perturbation, Perturbation):
            raise TypeError(
                f"`perturbation` must be a benchtop_sim.perturbations.Perturbation such as "
                f"Lighting(severity=2), or None; got {type(perturbation).__name__}."
            )
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unknown render_mode {render_mode!r}; use one of {self.metadata['render_modes']} or None."
            )
        scene = task.scene_spec()
        unknown = [name for name in config.cameras if name not in scene.camera_names]
        if unknown:
            raise ValueError(
                f"EnvConfig: unknown camera(s) {unknown}; the {task.name!r} scene has "
                f"{list(scene.camera_names)}."
            )
        self.task_def = task
        self.task = task.name
        self.perturbation = perturbation
        self.config = config
        self.render_mode = render_mode
        self.fps = config.fps
        self._max_episode_steps = config.episode_length or task.episode_length
        self.metadata = {**self.metadata, "render_fps": config.fps}

        self._model = compile_scene(scene, perturbation)
        # Choose the timestep so that a whole number of physics steps makes exactly one control step.
        self.substeps = max(1, round(1.0 / (config.fps * self._model.opt.timestep)))
        self._model.opt.timestep = 1.0 / (config.fps * self.substeps)
        self._data = mujoco.MjData(self._model)
        self._scene_cameras = tuple(
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, name) for name in scene.cameras
        )
        self._pristine_cam_pos = self._model.cam_pos.copy()
        # What the perturbation restores its fields from each reset (only those fields: models are large).
        self._pristine = {} if perturbation is None else perturbation.snapshot(self._model)
        self._free = {obj.name: free_qpos_adr(self._model, obj.name) for obj in scene.objects if obj.movable}
        self._mocap = {obj.name: mocap_id(self._model, obj.name) for obj in scene.objects if obj.mocap}
        self._placeable = tuple(obj.name for obj in scene.objects if obj.placeable)
        if config.environment_state and not self._placeable:
            raise ValueError(
                f"EnvConfig: `environment_state` reports movable or mocap objects, but the {task.name!r} "
                "scene has none; leave `environment_state` off for this task."
            )
        height, width = config.image_size
        self._renderer = CameraRenderer(self._model, height=height, width=width)
        self.LEROBOT_SIM = {**LEROBOT_SIM, "fps": config.fps}

        self.action_space = spaces.Box(
            low=LEROBOT_MIN.astype(np.float32), high=LEROBOT_MAX.astype(np.float32), dtype=np.float32
        )
        self.observation_space = self._observation_space()

        self.task_description = task.instruction(RngStreams.from_seed(0).language)
        self._episode_seed: int | None = None
        self._elapsed_steps = 0
        self._stage_index = -1
        self._done = True
        self._has_reset = False
        self._closed = False

    # ------------------------------------------------------------------ public read-only state

    @property
    def model(self) -> mujoco.MjModel:
        """The compiled MuJoCo model (shared; treat it as read-only)."""
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        """The live MuJoCo state (shared; treat it as read-only)."""
        return self._data

    @property
    def episode_seed(self) -> int | None:
        """Seed of the current episode (set by every `reset()`, including unseeded ones)."""
        return self._episode_seed

    @property
    def elapsed_steps(self) -> int:
        """Control steps taken in the current episode."""
        return self._elapsed_steps

    @property
    def stage(self) -> str:
        """The furthest stage reached in the current episode, `""` before the first."""
        return self.task_def.stages[self._stage_index] if self._stage_index >= 0 else ""

    # ------------------------------------------------------------------ Gymnasium API

    def reset(
        self, *, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        """Start an episode.

        Args:
            seed: Episode seed in `[0, 2**63 - 1]`. `None` draws the next seed from the sequence started
                by the last seeded reset (or from OS entropy if there was none).
            options: Accepted for Gymnasium compatibility; must be empty.

        Returns:
            The first observation and `info` (`is_success` is `False` and `stage` is `""`).

        Raises:
            ValueError: If the seed is invalid or `options` is not empty.
            RuntimeError: If the environment was closed.
        """
        self._check_open()
        if options:
            raise ValueError(f"BenchtopEnv.reset() takes no options yet, got {sorted(options)}.")
        if seed is not None:
            seed = check_seed(seed)
        super().reset(seed=seed)
        episode_seed = seed if seed is not None else int(self.np_random.integers(0, MAX_SEED, endpoint=True))
        rng = RngStreams.from_seed(episode_seed)

        model, data = self._model, self._data
        mujoco.mj_resetData(model, data)
        perturbation = self.perturbation
        if perturbation is not None:
            perturbation.restore_model(model, self._pristine)
        model.cam_pos[:] = self._pristine_cam_pos
        if self.config.camera_jitter_m > 0:
            jitter = self.config.camera_jitter_m
            for cam in self._scene_cameras:
                model.cam_pos[cam] += rng.camera.uniform(-jitter, jitter, size=3)
        init = self.task_def.sample_init(rng.objects, self.config.region)
        self._apply_init(init, rng.joints)
        mujoco.mj_forward(model, data)
        if perturbation is not None:
            # After the objects are placed (a family may read where they are), before the task looks.
            perturbation.reset(rng.perturbation)
            perturbation.apply_model(model, data, rng.perturbation)
            mujoco.mj_forward(model, data)
        self.task_def.begin_episode(model, data)
        self.task_description = self.task_def.instruction(rng.language)

        self._episode_seed = episode_seed
        self._elapsed_steps = 0
        self._stage_index = -1
        self._done = False
        self._has_reset = True
        return self._observation(), self._info(success=False, metrics={})

    def step(self, action: npt.ArrayLike) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Apply one action for `1 / fps` seconds.

        Args:
            action: Six joint targets in LeRobot units, in `JOINT_NAMES` order.

        Returns:
            `(observation, reward, terminated, truncated, info)`. The reward is 1.0 on the success step
            and 0.0 otherwise.

        Raises:
            ValueError: If the action does not have six finite values.
            RuntimeError: If `reset()` was not called, the episode is over, or the environment was closed.
        """
        self._check_open()
        if self._done:
            what = "call reset() before the first step" if not self._has_reset else "the episode is over"
            raise RuntimeError(f"BenchtopEnv.step(): {what}; call reset() to start an episode.")
        target = lerobot_to_ctrl(action)
        if target.shape != (NUM_JOINTS,):
            raise ValueError(f"An action must have shape ({NUM_JOINTS},), got {target.shape}.")
        if self.perturbation is not None:
            target = lerobot_to_ctrl(_perturbed_action(self.perturbation, action))
        self._data.ctrl[:NUM_JOINTS] = target
        mujoco.mj_step(self._model, self._data, nstep=self.substeps)
        # mj_step leaves positions, sites and contacts from before its last integration; recompute them so
        # checks, metrics and images describe the state at `data.time` (it does not change the trajectory).
        mujoco.mj_forward(self._model, self._data)
        self._elapsed_steps += 1

        status = self.task_def.evaluate(self._model, self._data)
        self._record_stage(status)
        metrics = dict(self.task_def.metrics(self._model, self._data))
        terminated = bool(status.success)
        truncated = not terminated and self._elapsed_steps >= self._max_episode_steps
        self._done = terminated or truncated
        info = self._info(success=terminated, metrics=metrics, ended=self._done)
        return self._observation(), float(terminated), terminated, truncated, info

    def render(self, camera: str | None = None) -> npt.NDArray[np.uint8] | None:
        """Render a camera at the configured image size.

        Args:
            camera: Camera name; defaults to the first observed camera, or `front`.

        Returns:
            A new `(height, width, 3)` `uint8` image, or `None` (with a warning) when `render_mode` is None.

        Raises:
            ValueError: If the camera does not exist.
            RuntimeError: If `reset()` was not called or the environment was closed.
        """
        self._check_open()
        if self.render_mode is None:
            gym.logger.warn("BenchtopEnv.render() needs render_mode='rgb_array'; it returns None otherwise.")
            return None
        if not self._has_reset:
            raise RuntimeError("BenchtopEnv.render(): call reset() first.")
        name = camera if camera is not None else (self.config.cameras or (FRONT_CAMERA,))[0]
        if mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0:
            raise ValueError(f"BenchtopEnv.render(): unknown camera {name!r}.")
        return self._renderer.render(self._data, name)

    def close(self) -> None:
        """Release the renderer. Safe to call more than once and before `reset()`."""
        self._closed = True
        self._done = True
        renderer = getattr(self, "_renderer", None)
        if renderer is not None:
            renderer.close()

    # ------------------------------------------------------------------ internals

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("This BenchtopEnv was closed; create a new one.")

    def _observation_space(self) -> spaces.Dict:
        height, width = self.config.image_size
        entries: dict[str, spaces.Space[Any]] = {}
        if self.config.cameras:
            entries["pixels"] = spaces.Dict(
                {
                    name: spaces.Box(0, 255, shape=(height, width, 3), dtype=np.uint8)
                    for name in self.config.cameras
                }
            )
        entries["agent_pos"] = spaces.Box(-np.inf, np.inf, shape=(NUM_JOINTS,), dtype=np.float32)
        if self.config.environment_state:
            size = _FREE_QPOS * len(self._placeable)
            entries["environment_state"] = spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        return spaces.Dict(entries)

    def _apply_init(self, init: InitState, joint_rng: np.random.Generator) -> None:
        joints = np.asarray(init.joints, dtype=np.float64)
        if self.config.joint_noise > 0:
            noise = self.config.joint_noise
            joints = joints + joint_rng.uniform(-noise, noise, size=NUM_JOINTS)
        target = lerobot_to_ctrl(joints)
        self._data.qpos[:NUM_JOINTS] = target
        self._data.ctrl[:NUM_JOINTS] = target
        for name, pose in init.objects.items():
            if name in self._free:
                adr = self._free[name]
                self._data.qpos[adr : adr + 3] = pose.pos
                self._data.qpos[adr + 3 : adr + _FREE_QPOS] = pose.quat
            elif name in self._mocap:
                self._data.mocap_pos[self._mocap[name]] = pose.pos
                self._data.mocap_quat[self._mocap[name]] = pose.quat
            else:
                raise ValueError(
                    f"Task {self.task!r}: sample_init() placed {name!r}, which is not a movable or mocap "
                    f"object of the scene (placeable: {sorted(self._placeable)})."
                )

    def _observation(self) -> Observation:
        obs: Observation = {}
        if self.config.cameras:
            obs["pixels"] = {name: self._renderer.render(self._data, name) for name in self.config.cameras}
        obs["agent_pos"] = ctrl_to_lerobot(self._data.qpos[:NUM_JOINTS]).astype(np.float32)
        if self.config.environment_state:
            obs["environment_state"] = np.concatenate(
                [self._object_pose(name) for name in self._placeable]
            ).astype(np.float32)
        return obs

    def _object_pose(self, name: str) -> npt.NDArray[np.float64]:
        if name in self._free:
            adr = self._free[name]
            pose: npt.NDArray[np.float64] = self._data.qpos[adr : adr + _FREE_QPOS]
            return pose
        mocap = self._mocap[name]
        return np.concatenate((self._data.mocap_pos[mocap], self._data.mocap_quat[mocap]))

    def _record_stage(self, status: TaskStatus) -> None:
        if status.success:  # success reaches the last stage, whatever stage the task reported
            self._stage_index = len(self.task_def.stages) - 1
            return
        if status.stage is None:
            return
        try:
            index = self.task_def.stages.index(status.stage)
        except ValueError:
            raise ValueError(
                f"Task {self.task!r}: evaluate() reported stage {status.stage!r}, which is not one of its "
                f"stages {self.task_def.stages}."
            ) from None
        self._stage_index = max(self._stage_index, index)

    def _info(self, *, success: bool, metrics: dict[str, float], ended: bool = False) -> dict[str, Any]:
        clash = sorted(set(metrics) & set(ENV_METRICS))
        if clash:
            raise ValueError(f"Task {self.task!r}: metrics() must not report the environment's own {clash}.")
        values = {name: float(value) for name, value in metrics.items()}
        values["success"] = float(success)
        values["stage_reached"] = float(self._stage_index + 1)
        if ended:
            values["time_to_success"] = self._elapsed_steps / self.fps
        return {"is_success": success, "stage": self.stage, "metrics": values}
