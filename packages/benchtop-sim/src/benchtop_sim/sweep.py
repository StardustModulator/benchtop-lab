# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A scripted joint sweep: a short, smooth tour of what the SO-101 can do, for `benchtop envs view`.

The sweep is not a task solution. It shows the scene and the arm moving: from the start pose it pans left and
right, raises the arm, reaches forward and down over the table, rolls the wrist, opens and closes the gripper,
and returns. Every segment is a minimum-jerk move between keyframes (LeRobot units), so the motion is
smooth and the commanded targets never leave the joint limits. The keyframes keep the gripper tip at least
`MIN_TIP_HEIGHT_M` above the table (checked by the tests with forward kinematics and in simulation).

Examples:
    >>> actions = joint_sweep(fps=30)
    >>> actions.shape
    (420, 6)
    >>> actions[-1].tolist() == list(HOME)
    True
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_sim.so101 import HOME, NUM_JOINTS
from benchtop_sim.units import LEROBOT_MAX, LEROBOT_MIN

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = ["MIN_TIP_HEIGHT_M", "RETURN_SECONDS", "SWEEP", "Keyframe", "joint_sweep", "min_jerk"]

MIN_TIP_HEIGHT_M: Final[float] = 0.03
"""The sweep keeps the gripper tip at least this high above the table top, metres."""


@dataclass(frozen=True, slots=True)
class Keyframe:
    """A pose the sweep moves to.

    Attributes:
        label: What the move shows, e.g. `"pan left"`.
        joints: Target in LeRobot units, `JOINT_NAMES` order (degrees; gripper percent open).
        seconds: Duration of the move from the previous keyframe.
    """

    label: str
    joints: tuple[float, ...]
    seconds: float

    def __post_init__(self) -> None:
        if len(self.joints) != NUM_JOINTS:
            raise ValueError(
                f"Keyframe {self.label!r}: give {NUM_JOINTS} joint values, got {len(self.joints)}."
            )
        if not self.seconds > 0:
            raise ValueError(f"Keyframe {self.label!r}: `seconds` must be positive, got {self.seconds!r}.")


_H: Final = HOME
SWEEP: Final[tuple[Keyframe, ...]] = (
    Keyframe("pan left", (45.0, *_H[1:]), 1.5),
    Keyframe("pan right", (-45.0, *_H[1:]), 2.0),
    Keyframe("centre", _H, 1.0),
    Keyframe("raise", (0.0, -90.0, 40.0, 0.0, 0.0, _H[5]), 1.5),
    Keyframe("reach forward and down", (0.0, -30.0, 40.0, 65.0, 0.0, _H[5]), 2.0),
    Keyframe("roll wrist", (0.0, -30.0, 40.0, 65.0, 90.0, _H[5]), 1.0),
    Keyframe("roll back", (0.0, -30.0, 40.0, 65.0, -90.0, _H[5]), 1.5),
    Keyframe("open gripper", (0.0, -30.0, 40.0, 65.0, 0.0, 100.0), 1.0),
    Keyframe("close gripper", (0.0, -30.0, 40.0, 65.0, 0.0, 0.0), 1.0),
)
"""The default keyframes, from `HOME`; `joint_sweep` adds the return to the start pose."""

RETURN_SECONDS: Final[float] = 1.5
"""Duration of the final move back to the start pose."""


def min_jerk(start: npt.ArrayLike, stop: npt.ArrayLike, steps: int) -> npt.NDArray[np.float64]:
    """A minimum-jerk move from `start` to `stop` in `steps` samples, excluding `start` and including `stop`.

    Args:
        start: Starting values, shape `(n,)`.
        stop: Final values, shape `(n,)`.
        steps: Number of samples, at least 1.

    Returns:
        Shape `(steps, n)`. Velocity and acceleration are zero at both ends.

    Raises:
        ValueError: If `steps` is below 1 or the shapes differ.

    Examples:
        >>> min_jerk([0.0], [1.0], 2).ravel().tolist()
        [0.5, 1.0]
    """
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(stop, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(
            f"min_jerk: `start` and `stop` must be 1-D with one shape, got {a.shape} and {b.shape}."
        )
    if steps < 1:
        raise ValueError(f"min_jerk: `steps` must be at least 1, got {steps}.")
    s = np.arange(1, steps + 1, dtype=np.float64) / steps
    blend = 10 * s**3 - 15 * s**4 + 6 * s**5
    return a + np.outer(blend, b - a)


def joint_sweep(
    *, fps: int, start: Sequence[float] = HOME, keyframes: Sequence[Keyframe] = SWEEP
) -> npt.NDArray[np.float32]:
    """The sweep as one joint-target action per control step.

    Args:
        fps: Control rate in steps per second.
        start: Pose the arm starts from (LeRobot units); the sweep returns to it at the end.
        keyframes: The moves, in order. A final `RETURN_SECONDS` move back to `start` is added.

    Returns:
        `(steps, 6)` float32 actions in LeRobot units, clipped to the joint limits. The last row is `start`
        (also clipped).

    Raises:
        ValueError: If `fps` is not positive, `start` does not have six values, or `keyframes` is empty.
    """
    if fps <= 0:
        raise ValueError(f"joint_sweep: `fps` must be positive, got {fps}.")
    origin = np.asarray(start, dtype=np.float64)
    if origin.shape != (NUM_JOINTS,):
        raise ValueError(f"joint_sweep: `start` must have {NUM_JOINTS} values, got shape {origin.shape}.")
    origin = np.clip(origin, LEROBOT_MIN, LEROBOT_MAX)
    pose = origin
    if not keyframes:
        raise ValueError("joint_sweep: give at least one keyframe.")
    segments = []
    for frame in keyframes:
        target = np.clip(np.asarray(frame.joints, dtype=np.float64), LEROBOT_MIN, LEROBOT_MAX)
        segments.append(min_jerk(pose, target, max(1, round(frame.seconds * fps))))
        pose = target
    segments.append(min_jerk(pose, origin, max(1, round(RETURN_SECONDS * fps))))
    return np.concatenate(segments).astype(np.float32)
