# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A tiny task for testing environments, wrappers and LeRobot integration. Not a learning task.

`ProbeTask` puts one movable cube on the table at a random spot and succeeds when the gripper has been
opened past a threshold for a few consecutive steps. Success is easy to reach on purpose (command the
gripper to 100) and impossible on the first step from `HOME` (gripper at 30), so tests can exercise
termination, truncation, stages, hold windows and metrics without a real task.

This module supports Benchtop Lab's own tests and is not a stable API; it is not part of EnvHub exports.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any, ClassVar, Final

import numpy as np

from benchtop_sim.env import BenchtopEnv, EnvConfig, RenderMode
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.so101 import NUM_JOINTS
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.tasks.reach import ReachTask
from benchtop_sim.units import ctrl_to_lerobot

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import mujoco
    import numpy.typing as npt

    from benchtop_sim.regions import Region

__all__ = [
    "PROBE_CUBE",
    "JointSpaceOracle",
    "ProbeTask",
    "changed_model_fields",
    "make_probe_env",
    "make_reach_env",
    "model_arrays",
    "rollout_digests",
]

PROBE_CUBE: Final[ObjectSpec] = ObjectSpec(
    "probe_cube", "box", (0.015, 0.015, 0.015), pos=(0.25, 0.0, 0.015), rgba=(0.0, 0.45, 0.70, 1.0)
)
"""The probe's cube: 3 cm, Okabe-Ito blue, resting on the table."""

_INSTRUCTIONS: Final[tuple[str, ...]] = ("Open the gripper.", "Open the gripper wide.", "Open your hand.")


class ProbeTask(Task):
    """Open the gripper past `open_at` (0 to 100) and keep it there for `hold_steps` steps.

    Stages: `"opening"` once the gripper reads at least halfway to `open_at` from 0, `"open"` once it
    reads `open_at`, `"held"` on success.

    Args:
        open_at: Gripper opening that counts as open.
        hold_steps: Consecutive open steps needed for success.

    Examples:
        >>> ProbeTask().stages
        ('opening', 'open', 'held')
    """

    name: ClassVar[str] = "probe"
    stages: ClassVar[tuple[str, ...]] = ("opening", "open", "held")
    episode_length: ClassVar[int] = 60

    def __init__(self, open_at: float = 90.0, hold_steps: int = 3) -> None:
        if not 0.0 < open_at <= 100.0:  # noqa: PLR2004
            raise ValueError(f"ProbeTask: `open_at` must be in (0, 100], got {open_at!r}.")
        if hold_steps < 1:
            raise ValueError(f"ProbeTask: `hold_steps` must be at least 1, got {hold_steps!r}.")
        self.open_at = open_at
        self.hold_steps = hold_steps
        self._open_steps = 0

    def scene_spec(self) -> SceneSpec:
        """One cube on the default table."""
        return SceneSpec(objects=(PROBE_CUBE,))

    def instruction(self, rng: np.random.Generator) -> str:
        """One of three wordings, chosen by the `language` stream."""
        return _INSTRUCTIONS[int(rng.integers(len(_INSTRUCTIONS)))]

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        """The cube at a random spot in a 10 cm square in front of the arm, with a random yaw.

        The probe has no workspace, so every region gets the same square.
        """
        del region
        x, y = rng.uniform((0.20, -0.05), (0.30, 0.05))
        yaw = rng.uniform(-np.pi, np.pi)
        quat = (float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2)))
        return InitState(objects={PROBE_CUBE.name: ObjectPose((float(x), float(y), PROBE_CUBE.pos[2]), quat)})

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Reset the hold counter."""
        self._open_steps = 0

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Count consecutive open steps; succeed after `hold_steps` of them."""
        gripper = self._gripper(data)
        self._open_steps = self._open_steps + 1 if gripper >= self.open_at else 0
        if self._open_steps >= self.hold_steps:
            return TaskStatus(success=True, stage="held")
        if self._open_steps > 0:
            return TaskStatus(success=False, stage="open")
        if gripper >= self.open_at / 2:
            return TaskStatus(success=False, stage="opening")
        return TaskStatus(success=False)

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        """`gripper_opening`: the gripper reading after the step (0 to 100)."""
        return {"gripper_opening": self._gripper(data)}

    @staticmethod
    def _gripper(data: mujoco.MjData) -> float:
        return float(ctrl_to_lerobot(data.qpos[:NUM_JOINTS])[NUM_JOINTS - 1])


def make_probe_env(config: EnvConfig | None = None, render_mode: RenderMode | None = None) -> BenchtopEnv:
    """Build a `BenchtopEnv` running `ProbeTask`.

    A module-level factory, so worker processes (`AsyncVectorEnv`, `spawn`) can import it by name.

    Args:
        config: Environment options; defaults to `EnvConfig()`.
        render_mode: `"rgb_array"` or `None`.

    Returns:
        A new environment with a new `ProbeTask`.
    """
    return BenchtopEnv(ProbeTask(), config, render_mode=render_mode)


def make_reach_env(config: EnvConfig | None = None, render_mode: RenderMode | None = None) -> BenchtopEnv:
    """Build a `BenchtopEnv` running `ReachTask` with its defaults (importable by worker processes)."""
    return BenchtopEnv(ReachTask(), config, render_mode=render_mode)


class JointSpaceOracle:
    """A reach policy that knows the answer: it reads `ReachTask.target_joints` (privileged).

    It moves every joint on a straight line in joint space from where the episode starts to the target
    configuration over `move_steps` steps, then holds. No inverse kinematics is needed, because the task
    built the target from that configuration. Used to prove the task is solvable on every seed.

    Args:
        env: An environment running `ReachTask`.
        move_steps: Steps to reach the target configuration (45 = 1.5 s at 30 fps).

    Raises:
        TypeError: If the environment does not run `ReachTask`.
    """

    def __init__(self, env: BenchtopEnv, move_steps: int = 45) -> None:
        if not isinstance(env.task_def, ReachTask):
            raise TypeError(f"JointSpaceOracle needs a ReachTask environment, got task {env.task!r}.")
        if move_steps < 1:
            raise ValueError(f"JointSpaceOracle: `move_steps` must be at least 1, got {move_steps!r}.")
        self._task = env.task_def
        self.move_steps = move_steps
        self._start: npt.NDArray[np.float64] = np.zeros(NUM_JOINTS)
        self._goal: npt.NDArray[np.float64] = np.zeros(NUM_JOINTS)
        self._step = 0

    def reset(self, obs: Mapping[str, object]) -> None:
        """Start an episode from its first observation."""
        if self._task.target_joints is None:
            raise RuntimeError("JointSpaceOracle.reset(): reset the environment first.")
        self._start = np.asarray(obs["agent_pos"], dtype=np.float64)
        self._goal = np.asarray(self._task.target_joints, dtype=np.float64)
        self._step = 0

    def act(self, obs: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """The next joint target."""
        del obs
        self._step += 1
        fraction = min(1.0, self._step / self.move_steps)
        return (self._start + fraction * (self._goal - self._start)).astype(np.float32)


def rollout_digests(env: BenchtopEnv, seed: int, actions: Sequence[npt.ArrayLike]) -> list[str]:
    """Run one episode with fixed actions and return a SHA-256 digest of each observation.

    The digests cover every observation array bit for bit, so two runs are identical exactly when their
    digests are. The episode stops early if it terminates or is truncated.

    Args:
        env: The environment (it is reset with `seed`).
        seed: Episode seed.
        actions: Actions to apply in order.

    Returns:
        One hex digest per observation: the reset observation, then one per step.
    """
    obs, _ = env.reset(seed=seed)
    digests = [_digest(obs)]
    for action in actions:
        obs, _, terminated, truncated, _ = env.step(action)
        digests.append(_digest(obs))
        if terminated or truncated:
            break
    return digests


def model_arrays(model: mujoco.MjModel) -> dict[str, npt.NDArray[Any]]:
    """Every numeric field of a model by name: its arrays and the settings of `opt`, `stat` and `vis.*`.

    Tests compare two models field by field with it (`changed_model_fields`); scalar settings come back as
    0-d arrays under dotted names such as `"stat.meaninertia"`.

    Args:
        model: A compiled model.

    Returns:
        `{field name: array}` (views of the model's arrays; copy them to keep a snapshot).
    """
    fields = {name: getattr(model, name) for name in dir(model) if not name.startswith("_")}
    arrays = {name: value for name, value in fields.items() if isinstance(value, np.ndarray)}
    structs = {
        "opt": model.opt,
        "stat": model.stat,
        **{
            f"vis.{part}": getattr(model.vis, part)
            for part in ("global_", "quality", "headlight", "map", "scale", "rgba")
        },
    }
    for prefix, struct in structs.items():
        for name in dir(struct):
            value = getattr(struct, name)
            if not name.startswith("_") and isinstance(value, int | float | np.ndarray):
                arrays[f"{prefix}.{name}"] = np.asarray(value)
    return arrays


def changed_model_fields(model: mujoco.MjModel, reference: mujoco.MjModel) -> set[str]:
    """Names (as in `model_arrays`) of the fields whose values differ bitwise between two models."""
    ours, theirs = model_arrays(model), model_arrays(reference)
    return {name for name, value in ours.items() if not np.array_equal(value, theirs[name], equal_nan=True)}


def _digest(obs: Mapping[str, object]) -> str:
    sha = hashlib.sha256()
    for key in sorted(obs):
        value = obs[key]
        if isinstance(value, dict):
            for name in sorted(value):
                sha.update(f"{key}/{name}".encode())
                sha.update(np.ascontiguousarray(value[name]).tobytes())
        else:
            sha.update(key.encode())
            sha.update(np.ascontiguousarray(value).tobytes())
    return sha.hexdigest()
