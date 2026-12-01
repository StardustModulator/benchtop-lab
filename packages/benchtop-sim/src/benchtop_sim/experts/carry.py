# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Pick a cube up, carry it somewhere and let go: the script shared by `pick_place`, `sort` and `stack`.

`CarryExpert` plans one open-loop script at `reset` from the first observation. A subclass only says what
to pick and where to put it (`CarryPlan`); the motion is the same for every carrying task:

1. `approach`: joint-space move to a pre-grasp 6 cm above the cube, jaws open, then settle.
2. `descend`: straight down to the pinch height, then settle.
3. `close`: close the jaws and squeeze.
4. `lift`: rise straight up to the carry height.
5. `carry`: joint-space move to above the destination with the jaws turned to its faces, then settle.
6. `lower`: down to the release height, then settle.
7. `release`: open the jaws.
8. `retreat`: rise with the jaws open, so the arm no longer touches the cube, then `hold`.

The waypoints are the ones `PlaceOracle` and `StackOracle` validated (ADR-023, ADR-027), but read from
`environment_state` instead of the simulator. Durations are in seconds and convert to steps with `fps`, so
the script lasts as long at any control rate (at 30 fps it is the oracles' step counts).

The grasp configuration is solved from the middle of the joint limits (the branch spike A measured; the
nearest pose to the current arm can flip the wrist), the pre-grasp and the lift from the grasp, and each
later waypoint from the one before it.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final

import numpy as np

from benchtop_sim.experts.base import PlaybackExpert
from benchtop_sim.experts.frames import tool_down_rotation
from benchtop_sim.experts.gripper import CLOSED, OPEN
from benchtop_sim.experts.observe import read_agent
from benchtop_sim.experts.planner import Trajectory
from benchtop_sim.kinematics import KinematicChain, arm_lerobot

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    FloatArray = npt.NDArray[np.float64]

__all__ = ["CarryExpert", "CarryPlan", "CarryTiming"]

_UP: Final = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True, slots=True)
class CarryPlan:
    """What a carrying expert picks up and where it puts it, in the table plane.

    Args:
        pick_xy: Centre of the cube to pick, world `x, y`, metres.
        grasp_heading: Jaw-axis heading at the grasp, radians from world `+x` (a cube face normal).
        place_xy: Point the cube's centre is released above, world `x, y`, metres.
        place_heading: Jaw-axis heading over the destination, radians from world `+x`.

    Raises:
        ValueError: If a coordinate or a heading is not finite.
    """

    pick_xy: tuple[float, float]
    grasp_heading: float
    place_xy: tuple[float, float]
    place_heading: float

    def __post_init__(self) -> None:
        pick = np.asarray(self.pick_xy, dtype=np.float64)
        place = np.asarray(self.place_xy, dtype=np.float64)
        headings = np.asarray([self.grasp_heading, self.place_heading], dtype=np.float64)
        shapes_ok = pick.shape == place.shape == (2,)
        if not (shapes_ok and np.all(np.isfinite([*pick, *place])) and np.all(np.isfinite(headings))):
            raise ValueError(f"CarryPlan needs finite x, y pairs and finite headings; got {self!r}.")


@dataclass(frozen=True, slots=True)
class CarryTiming:
    """How long each part of the carry takes, in seconds. The defaults are the oracles' 30 fps steps.

    Attributes:
        approach: Move from the start pose to the pre-grasp.
        settle_above: Hold at the pre-grasp.
        descend: Lower to the pinch height.
        settle_at_cube: Hold with the open jaws around the cube.
        close: Close the jaws.
        squeeze: Hold the closed jaws before lifting.
        lift: Rise to the carry height.
        carry: Move to above the destination.
        settle_over: Hold above the destination, so the swinging cube calms down.
        lower: Lower to the release height.
        settle_low: Hold before opening.
        release: Open the jaws.
        retreat: Rise away from the released cube.
    """

    approach: float = 1.5
    settle_above: float = 5 / 30
    descend: float = 1.0
    settle_at_cube: float = 8 / 30
    close: float = 0.5
    squeeze: float = 1 / 3
    lift: float = 1.0
    carry: float = 2.0
    settle_over: float = 1 / 3
    lower: float = 2 / 3
    settle_low: float = 5 / 30
    release: float = 0.5
    retreat: float = 25 / 30


class CarryExpert(PlaybackExpert):
    """Grasp a cube from above, carry it, lower it and let go (see the module docstring).

    Subclasses implement `plan_carry`, which reads the first observation (and the instruction, for a
    language task) and returns a `CarryPlan`.

    Args:
        chain: The arm, from `so101_chain(env.model)`.
        fps: Control rate.
        object_names: The placeable objects `environment_state` lists, in scene order.
        grasp_height_m: Tool-centre height above the table at the pinch, metres.
        pregrasp_m: How far above the pinch the approach stops, metres.
        carry_height_m: Tool-centre height while carrying, metres. Keep it at or below about 6.5 cm: higher
            waypoints far from the base leave the arm's reach with the wrist straight down.
        release_height_m: Tool-centre height when the jaws open, metres.
        retreat_m: How far above `carry_height_m` the open jaws rise at the end, metres (0 rises back to the
            carry height).
        timing: Durations of the parts of the script.

    Raises:
        ValueError: If a height is not a positive finite number, `retreat_m` is negative, or the release
            height is above the carry height.
    """

    start_phase: ClassVar[str] = "approach"
    phases: ClassVar[tuple[str, ...]] = (
        "approach",
        "descend",
        "close",
        "lift",
        "carry",
        "lower",
        "release",
        "retreat",
        "hold",
    )

    def __init__(
        self,
        chain: KinematicChain,
        *,
        fps: float,
        object_names: Sequence[str],
        grasp_height_m: float = 0.008,
        pregrasp_m: float = 0.06,
        carry_height_m: float = 0.058,
        release_height_m: float = 0.044,
        retreat_m: float = 0.0,
        timing: CarryTiming | None = None,
    ) -> None:
        super().__init__(chain, fps=fps, object_names=object_names)
        name = type(self).__name__
        self.grasp_height_m = _number(name, "grasp_height_m", grasp_height_m, minimum=0.0, strict=True)
        self.pregrasp_m = _number(name, "pregrasp_m", pregrasp_m, minimum=0.0, strict=True)
        self.carry_height_m = _number(name, "carry_height_m", carry_height_m, minimum=0.0, strict=True)
        self.release_height_m = _number(name, "release_height_m", release_height_m, minimum=0.0, strict=True)
        self.retreat_m = _number(name, "retreat_m", retreat_m, minimum=0.0, strict=False)
        if self.release_height_m > self.carry_height_m:
            raise ValueError(
                f"{name}: `release_height_m` ({release_height_m}) must not be above `carry_height_m` "
                f"({carry_height_m}); the cube is lowered to the release height."
            )
        self.timing = timing or CarryTiming()
        self._steps = {field: self.steps_for(getattr(self.timing, field)) for field in _TIMING_FIELDS}

    @abstractmethod
    def plan_carry(self, obs: Mapping[str, object], info: Mapping[str, object]) -> CarryPlan:
        """What to pick and where to put it, from the episode's first observation."""

    def script(self, obs: Mapping[str, object], info: Mapping[str, object]) -> list[tuple[str, Trajectory]]:
        """The open-loop carry, planned from the first observation."""
        plan = self.plan_carry(obs, info)
        agent = read_agent(obs)
        at_cube = tool_down_rotation(plan.grasp_heading)
        at_place = tool_down_rotation(plan.place_heading)
        grasp = np.array([*plan.pick_xy, self.grasp_height_m])
        above = grasp + self.pregrasp_m * _UP
        lifted_at = np.array([*plan.pick_xy, self.carry_height_m])
        over = np.array([*plan.place_xy, self.carry_height_m])
        low = np.array([*plan.place_xy, self.release_height_m])
        away = over + self.retreat_m * _UP
        solve = self.planner.solve
        q_grasp = solve(grasp, rotation=at_cube).q
        q_pre = solve(above, rotation=at_cube, start_q=q_grasp).q
        q_lift = solve(lifted_at, rotation=at_cube, start_q=q_grasp).q
        q_over = solve(over, rotation=at_place, start_q=q_lift).q
        q_low = solve(low, rotation=at_place, start_q=q_over).q
        q_away = solve(away, rotation=at_place, start_q=q_over).q
        steps = self._steps
        move = self.planner.interpolate_joints
        hold = Trajectory.hold
        return [
            ("approach", move(agent, q_pre, gripper=OPEN, steps=steps["approach"])),
            ("approach", hold(arm_lerobot(q_pre, OPEN), steps["settle_above"], position=above)),
            ("descend", move(arm_lerobot(q_pre, OPEN), q_grasp, gripper=OPEN, steps=steps["descend"])),
            ("descend", hold(arm_lerobot(q_grasp, OPEN), steps["settle_at_cube"], position=grasp)),
            ("close", move(arm_lerobot(q_grasp, OPEN), q_grasp, gripper=CLOSED, steps=steps["close"])),
            ("close", hold(arm_lerobot(q_grasp, CLOSED), steps["squeeze"], position=grasp)),
            ("lift", move(arm_lerobot(q_grasp, CLOSED), q_lift, gripper=CLOSED, steps=steps["lift"])),
            ("carry", move(arm_lerobot(q_lift, CLOSED), q_over, gripper=CLOSED, steps=steps["carry"])),
            ("carry", hold(arm_lerobot(q_over, CLOSED), steps["settle_over"], position=over)),
            ("lower", move(arm_lerobot(q_over, CLOSED), q_low, gripper=CLOSED, steps=steps["lower"])),
            ("lower", hold(arm_lerobot(q_low, CLOSED), steps["settle_low"], position=low)),
            ("release", move(arm_lerobot(q_low, CLOSED), q_low, gripper=OPEN, steps=steps["release"])),
            ("retreat", move(arm_lerobot(q_low, OPEN), q_away, gripper=OPEN, steps=steps["retreat"])),
        ]


_TIMING_FIELDS: Final[tuple[str, ...]] = tuple(CarryTiming.__dataclass_fields__)


def _number(owner: str, name: str, value: object, *, minimum: float, strict: bool) -> float:
    """A finite number above `minimum` (or at it, when not `strict`), rejecting `bool`."""
    bound = "positive" if strict else "non-negative"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{owner}: `{name}` must be a {bound} finite number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or number < minimum or (strict and number == minimum):
        raise ValueError(f"{owner}: `{name}` must be a {bound} finite number, got {value!r}.")
    return number
