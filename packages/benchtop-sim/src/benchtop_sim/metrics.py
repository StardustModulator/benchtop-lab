# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-episode motion metrics shared by every task (PLAN §6.5): `path_length_m` and `joint_jerk`.

- `path_length_m` is how far a point (the gripper tip) travelled, summed over control steps, in metres.
- `joint_jerk` is the root-mean-square jerk of the five arm joints in degrees per second cubed: the third
  finite difference of the measured joint positions at the control rate. A smooth reach scores in the
  thousands at 30 fps; a policy that twitches between targets scores orders of magnitude higher (the grader's
  `jitter` failure category reads it).

`MotionTracker` accumulates both over an episode without storing the trajectory; `path_length` and
`rms_jerk` compute the same numbers from a whole trajectory, for tests and offline analysis.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["MotionTracker", "path_length", "rms_jerk"]

_JERK_TAPS: Final[npt.NDArray[np.float64]] = np.array([-1.0, 3.0, -3.0, 1.0])
"""Third-difference weights for samples `t-3, t-2, t-1, t`."""


def path_length(points: npt.ArrayLike) -> float:
    """Total length of a polyline, in the points' units.

    Args:
        points: `(T, 3)` positions in time order.

    Examples:
        >>> path_length([[0, 0, 0], [3, 4, 0], [3, 4, 1]])
        6.0
    """
    p = np.asarray(points, dtype=np.float64)
    if p.shape[0] < 2:  # noqa: PLR2004
        return 0.0
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def rms_jerk(positions: npt.ArrayLike, dt: float) -> float:
    """Root-mean-square jerk of joint trajectories sampled every `dt` seconds.

    Args:
        positions: `(T, J)` joint positions in time order (e.g. degrees).
        dt: Sampling period in seconds (`1 / fps`).

    Returns:
        The RMS over all joints and all `T - 3` jerk samples, in units per second cubed; 0.0 when fewer than
        four samples exist.

    Examples:
        >>> rms_jerk([[0.0], [0.0], [0.0], [1.0]], dt=1.0)
        1.0
    """
    q = np.asarray(positions, dtype=np.float64)
    if q.shape[0] < len(_JERK_TAPS):
        return 0.0
    jerk = np.diff(q, n=3, axis=0) / dt**3
    return float(np.sqrt(np.mean(jerk * jerk)))


class MotionTracker:
    """Accumulate `path_length_m` and `joint_jerk` step by step, in constant memory.

    Call `reset` with the initial state, then `update` after every control step. The control period is
    measured from the simulation time, so the tracker works at any `fps`.

    Examples:
        >>> tracker = MotionTracker()
        >>> tracker.reset(point=(0, 0, 0), joints=(0.0,), time=0.0)
        >>> tracker.update(point=(0.3, 0.4, 0), joints=(0.0,), time=0.1)
        >>> round(tracker.path_length_m, 6)
        0.5
    """

    def __init__(self) -> None:
        self._point: npt.NDArray[np.float64] = np.zeros(3)
        self._history: list[npt.NDArray[np.float64]] = []
        self._time = 0.0
        self._path = 0.0
        self._jerk_sq = 0.0
        self._jerk_n = 0

    def reset(self, point: npt.ArrayLike, joints: npt.ArrayLike, time: float) -> None:
        """Start a new episode from the initial tip position, joint positions and simulation time."""
        self._point = np.array(point, dtype=np.float64)
        self._history = [np.array(joints, dtype=np.float64)]
        self._time = float(time)
        self._path = 0.0
        self._jerk_sq = 0.0
        self._jerk_n = 0

    def update(self, point: npt.ArrayLike, joints: npt.ArrayLike, time: float) -> None:
        """Add the state after one control step.

        Raises:
            ValueError: If simulation time did not advance (call `reset` at the start of each episode).
        """
        dt = float(time) - self._time
        if not dt > 0.0:
            raise ValueError(
                f"MotionTracker.update(): simulation time must advance, got {time!r} after {self._time!r}; "
                "call reset() at the start of each episode."
            )
        p = np.asarray(point, dtype=np.float64)
        self._path += math.dist(p, self._point)
        self._point = np.array(p)
        self._time = float(time)
        self._history.append(np.array(joints, dtype=np.float64))
        if len(self._history) > len(_JERK_TAPS):
            self._history.pop(0)
        if len(self._history) == len(_JERK_TAPS):
            jerk = (_JERK_TAPS @ np.stack(self._history)) / dt**3
            self._jerk_sq += float(jerk @ jerk)
            self._jerk_n += jerk.size

    @property
    def path_length_m(self) -> float:
        """Distance the point travelled since `reset`, metres."""
        return self._path

    @property
    def joint_jerk(self) -> float:
        """RMS joint jerk since `reset`, joint units per second cubed (0.0 before four samples)."""
        return math.sqrt(self._jerk_sq / self._jerk_n) if self._jerk_n else 0.0
