# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`reach`: move the gripper tip into a target sphere and hold it there for 0.5 s (PLAN §6.2).

**Target.** A sphere that nothing collides with, placed at the start of each episode. Its centre is the tip
position of a joint configuration drawn at random, so every target is reachable by construction; the
configuration is kept as `ReachTask.target_joints` for oracles and tests. A configuration counts only if the
arm touches nothing in it (table, itself), its tip lies in the requested workspace region, and the tip is at
least `min_start_distance_m` (8 cm) from where it is at `HOME`; the ±3° initial joint noise moves the tip by
at most about 3.5 cm, so with the 2 cm radius no episode begins inside the target.

**Success.** The tip (MuJoCo site `gripperframe`, between the fingertips) is within `radius_m` of the
target centre and has stayed within it continuously for `hold_s` seconds of simulation time. Passing through
the sphere, or leaving it for a single step, restarts the hold. The check is a pure function of the
episode's MuJoCo states (`reach_check`), sampled once per control step: an excursion out of the sphere
that is over before the next control step (under 1/30 s) is not seen.

**Stages.** `reach` while the tip is inside the sphere; `hold` on success.

**Metrics** (after every step; the final step's values describe the episode): `final_object_error_m` (tip
to target centre now, metres; the reached "object" is the tip), `min_distance_m` (closest approach so far),
`path_length_m` and `joint_jerk` (`benchtop_sim.metrics`).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

import mujoco
import numpy as np

from benchtop_sim.builder import mocap_id
from benchtop_sim.metrics import MotionTracker
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.so101 import HOME, JOINT_LIMITS, NUM_JOINTS
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.units import ctrl_to_lerobot, lerobot_to_ctrl

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

    from benchtop_sim.regions import Region

__all__ = ["REACH_WORKSPACE", "TARGET", "TIP_SITE", "ReachCheck", "ReachTask", "reach_check"]

TIP_SITE: Final[str] = "gripperframe"
"""The Menagerie SO-101 site between the fingertips: the point that must reach the target."""

TARGET: Final[ObjectSpec] = ObjectSpec(
    "target",
    "sphere",
    (0.02,),
    pos=(0.22, 0.0, 0.08),
    rgba=(0.835, 0.369, 0.0, 1.0),  # Okabe-Ito vermillion: stands out from the table in both cameras
    movable=False,
    collide=False,
    mocap=True,
)
"""The target sphere (default 2 cm radius; `ReachTask(radius_m=...)` resizes it)."""

REACH_WORKSPACE: Final[Workspace] = Workspace(
    in_distribution=Sector(radius=(0.16, 0.28), yaw_deg=(-35.0, 35.0), height=(0.04, 0.14)),
    outer=Sector(radius=(0.12, 0.33), yaw_deg=(-55.0, 55.0), height=(0.03, 0.18)),
)
"""Where targets go: a band in front of the arm, and a ring around it for extrapolation."""

_INSTRUCTIONS: Final[tuple[str, ...]] = (
    "Touch the red sphere with the gripper tip and hold it there.",
    "Move the gripper tip into the red ball and keep it still.",
    "Reach the red target and hold.",
)
_MAX_ATTEMPTS: Final[int] = 20_000
_PAN_MARGIN_DEG: Final[float] = 15.0  # sample shoulder_pan a little beyond the region's directions
_TIME_EPS: Final[float] = 1e-9  # simulation time is a float sum of substeps; forgive rounding in the hold


@dataclass(frozen=True, slots=True)
class ReachCheck:
    """The outcome of the reach success check for one state.

    Attributes:
        distance_m: Tip to target centre, metres.
        inside: Whether the tip is within the radius.
        held_s: How long the tip has been inside without a break, seconds (0.0 when outside).
        success: Whether it has been inside for the whole hold window.
    """

    distance_m: float
    inside: bool
    held_s: float
    success: bool


def reach_check(
    tip: npt.ArrayLike,
    target: npt.ArrayLike,
    time: float,
    entered_at: float | None,
    *,
    radius_m: float,
    hold_s: float,
) -> tuple[ReachCheck, float | None]:
    """The reach success condition as a pure function of one state and the hold bookkeeping.

    Args:
        tip: Tip position, metres.
        target: Target centre, metres.
        time: Simulation time of this state, seconds.
        entered_at: Time of the first state of the current unbroken stay inside, or `None` if the previous
            state was outside.
        radius_m: Target radius.
        hold_s: Required hold, seconds.

    Returns:
        The check, and the `entered_at` to pass with the next state.

    Examples:
        >>> check, entered = reach_check((0, 0, 0.01), (0, 0, 0), 1.0, None, radius_m=0.02, hold_s=0.5)
        >>> check.inside, check.success, entered
        (True, False, 1.0)
        >>> reach_check((0, 0, 0.01), (0, 0, 0), 1.5, entered, radius_m=0.02, hold_s=0.5)[0].success
        True
    """
    distance = math.dist(np.asarray(tip, dtype=np.float64), np.asarray(target, dtype=np.float64))
    inside = distance <= radius_m
    if not inside:
        return ReachCheck(distance, inside=False, held_s=0.0, success=False), None
    start = time if entered_at is None else entered_at
    held = time - start
    return ReachCheck(distance, inside=True, held_s=held, success=held >= hold_s - _TIME_EPS), start


class ReachTask(Task):
    """Move the gripper tip into a randomly placed sphere and hold it there (see the module docstring).

    Args:
        radius_m: Target radius: the tip must be this close to the centre.
        hold_s: How long the tip must stay inside, seconds of simulation time.
        workspace: Where targets may go.
        min_start_distance_m: Smallest distance from the target to the tip at `HOME`. It must exceed
            `radius_m`; keep a margin for the initial joint noise (±3° by default moves the tip by
            up to about 3.5 cm), or an episode could start inside the target.

    Attributes:
        target_joints: A configuration (LeRobot units, `JOINTS` order) whose tip is exactly on the current
            target, or `None` before the first episode. For oracles and tests; a learner's policy must not
            read it.
        target_pos: The current target centre, metres, or `None` before the first episode.

    Examples:
        >>> ReachTask().stages
        ('reach', 'hold')
    """

    name: ClassVar[str] = "reach"
    stages: ClassVar[tuple[str, ...]] = ("reach", "hold")
    episode_length: ClassVar[int] = 150
    metric_help: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "final_object_error_m": "Distance from the gripper tip to the target centre now, metres.",
            "min_distance_m": "Closest the tip has come to the target centre so far, metres.",
            "path_length_m": "Distance the tip has travelled so far, metres.",
            "joint_jerk": "RMS jerk of the arm joints so far, degrees per second cubed (lower is smoother).",
        }
    )

    def __init__(
        self,
        *,
        radius_m: float = 0.02,
        hold_s: float = 0.5,
        workspace: Workspace = REACH_WORKSPACE,
        min_start_distance_m: float = 0.08,
    ) -> None:
        for name, value in (("radius_m", radius_m), ("hold_s", hold_s)):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"ReachTask: `{name}` must be a positive number, got {value!r}.")
        if not (math.isfinite(min_start_distance_m) and min_start_distance_m > radius_m):
            raise ValueError(
                "ReachTask: `min_start_distance_m` must exceed `radius_m`, or an episode could start inside "
                f"the target; got {min_start_distance_m!r} with radius {radius_m!r}."
            )
        self.radius_m = float(radius_m)
        self.hold_s = float(hold_s)
        self.workspace = workspace
        self.min_start_distance_m = float(min_start_distance_m)
        self.target_joints: tuple[float, ...] | None = None
        self.target_pos: tuple[float, float, float] | None = None
        self._kinematics: _Kinematics | None = None
        self._tip_site = -1
        self._mocap = -1
        self._entered_at: float | None = None
        self._last = ReachCheck(math.inf, inside=False, held_s=0.0, success=False)
        self._min_distance = math.inf
        self._motion = MotionTracker()

    def __getstate__(self) -> dict[str, object]:
        # The kinematics model is a cache; rebuild it on the other side of a pickle (e.g. a worker process).
        state = dict(self.__dict__)
        state["_kinematics"] = None
        return state

    def scene_spec(self) -> SceneSpec:
        """The default table with the target sphere."""
        return SceneSpec(objects=(_target_spec(self.radius_m),))

    def instruction(self, rng: np.random.Generator) -> str:
        """One of three wordings, chosen by the `language` stream."""
        return _INSTRUCTIONS[int(rng.integers(len(_INSTRUCTIONS)))]

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        """Draw reachable joint configurations until one puts the tip in `region`; target its tip.

        Raises:
            RuntimeError: If no configuration is found (a workspace the arm cannot reach).
        """
        if self._kinematics is None:
            self._kinematics = _Kinematics(self.scene_spec())
        kin = self._kinematics
        low, high = _sampling_box(self.workspace)
        for _ in range(_MAX_ATTEMPTS):
            joints = rng.uniform(low, high)
            tip = kin.tip(joints)
            if (
                tip is not None
                and self.workspace.contains(region, tip)
                and math.dist(tip, kin.home_tip) >= self.min_start_distance_m
            ):
                self.target_joints = tuple(float(v) for v in joints)
                self.target_pos = (float(tip[0]), float(tip[1]), float(tip[2]))
                return InitState(objects={TARGET.name: ObjectPose(self.target_pos)})
        raise RuntimeError(
            f"ReachTask: found no reachable target in the {region!r} region after {_MAX_ATTEMPTS} tries; the "
            "workspace is probably outside the arm's reach. Check `ReachTask(workspace=...)`."
        )

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Clear the hold window and start the motion metrics from the initial state."""
        self._tip_site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TIP_SITE))
        self._mocap = mocap_id(model, TARGET.name)
        self._entered_at = None
        tip = data.site_xpos[self._tip_site]
        distance = math.dist(tip, data.mocap_pos[self._mocap])
        self._last = ReachCheck(distance, inside=False, held_s=0.0, success=False)
        self._min_distance = distance
        self._motion.reset(tip, _arm_degrees(data), float(data.time))

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Check the hold window after one step and update the motion metrics."""
        tip = data.site_xpos[self._tip_site]
        check, self._entered_at = reach_check(
            tip,
            data.mocap_pos[self._mocap],
            float(data.time),
            self._entered_at,
            radius_m=self.radius_m,
            hold_s=self.hold_s,
        )
        self._last = check
        self._min_distance = min(self._min_distance, check.distance_m)
        self._motion.update(tip, _arm_degrees(data), float(data.time))
        return TaskStatus(success=check.success, stage="reach" if check.inside else None)

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        """`final_object_error_m`, `min_distance_m`, `path_length_m` and `joint_jerk` (module docstring)."""
        return {
            "final_object_error_m": self._last.distance_m,
            "min_distance_m": self._min_distance,
            "path_length_m": self._motion.path_length_m,
            "joint_jerk": self._motion.joint_jerk,
        }


def _target_spec(radius_m: float) -> ObjectSpec:
    return TARGET if radius_m == TARGET.size[0] else dataclasses.replace(TARGET, size=(radius_m,))


def _arm_degrees(data: mujoco.MjData) -> npt.NDArray[np.float64]:
    return ctrl_to_lerobot(data.qpos[:NUM_JOINTS])[: NUM_JOINTS - 1]


def _sampling_box(workspace: Workspace) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Joint ranges to sample targets from.

    The full arm range, with the pan limited to the workspace's directions (plus a margin) and the wrist
    roll and gripper held at `HOME`. A positive pan turns the tip towards -y (a negative yaw), so the pan
    range is the yaw range mirrored.
    """
    low = np.array([limit.lerobot_min for limit in JOINT_LIMITS])
    high = np.array([limit.lerobot_max for limit in JOINT_LIMITS])
    yaw_lo, yaw_hi = workspace.outer.yaw_deg
    low[0] = max(low[0], -yaw_hi - _PAN_MARGIN_DEG)
    high[0] = min(high[0], -yaw_lo + _PAN_MARGIN_DEG)
    low[4:] = high[4:] = HOME[4:]
    return low, high


class _Kinematics:
    """A private copy of the scene for forward kinematics and collision checks of candidate targets."""

    def __init__(self, scene: SceneSpec) -> None:
        self._model = scene.build()
        self._data = mujoco.MjData(self._model)
        self._site = int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, TIP_SITE))
        home_tip = self.tip(np.asarray(HOME, dtype=np.float64))
        if home_tip is None:  # pragma: no cover - the vendored model is collision-free at HOME (tested)
            raise RuntimeError("ReachTask: the arm is in collision at HOME; the scene is broken.")
        self.home_tip = home_tip

    def tip(self, joints: npt.NDArray[np.float64]) -> npt.NDArray[np.float64] | None:
        """The tip position for a configuration, or `None` if the arm touches anything there."""
        data = self._data
        data.qpos[:NUM_JOINTS] = lerobot_to_ctrl(joints)
        mujoco.mj_kinematics(self._model, data)
        mujoco.mj_collision(self._model, data)
        if data.ncon:
            return None
        tip: npt.NDArray[np.float64] = data.site_xpos[self._site].copy()
        return tip
