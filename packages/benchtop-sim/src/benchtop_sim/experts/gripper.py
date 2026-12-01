# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Gripper openings for scripted experts, and the smooth blend between two of them.

Openings are LeRobot units: 0 is closed and 100 is open. A change of opening is spread over the same
samples as the arm's move (`sample_blends`), so the jaws start and stop smoothly instead of snapping.
`OPEN` clears the tasks' 3 cm cube; `CLOSED` pinches it.
"""

from __future__ import annotations

import math
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

__all__ = ["CLOSED", "OPEN", "blend_opening", "check_opening", "measured_opening", "sample_blends"]

FloatArray = npt.NDArray[np.float64]
Timing = Literal["min_jerk", "linear"]

_FULL_OPEN: Final[float] = 100.0
"""The top of the LeRobot gripper range. 0 is closed."""

OPEN: Final[float] = 50.0
"""Opening that clears a 3 cm cube on the way to a grasp (0 is closed, 100 is fully open)."""

CLOSED: Final[float] = 0.0
"""Closed gripper: the pinch of a grasp, and the flat face that pushes a cube."""


def check_opening(value: float, *, what: str) -> float:
    """Return `value` if it is a finite gripper opening from 0 to 100.

    Args:
        value: The opening to check.
        what: Name of the argument, used in the error.

    Returns:
        `value` as a float.

    Raises:
        ValueError: If `value` is not a finite number in `[0, 100]`.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{what} must be a gripper opening from 0 (closed) to 100 (open); got {value!r}.")
    opening = float(value)
    if not math.isfinite(opening) or not 0.0 <= opening <= _FULL_OPEN:
        raise ValueError(f"{what} must be a gripper opening from 0 (closed) to 100 (open); got {value!r}.")
    return opening


def measured_opening(agent: npt.ArrayLike) -> float:
    """The gripper opening in a six-joint reading, clipped to `[0, 100]`.

    A measured `agent_pos` can sit a fraction outside the limits. Commanding that fraction back would
    be rejected, so readings are clipped and commanded openings are checked exactly.

    Args:
        agent: Shape `(6,)`, LeRobot units.

    Returns:
        The clipped gripper opening.
    """
    return float(np.clip(np.asarray(agent, dtype=np.float64)[5], 0.0, _FULL_OPEN))


def sample_blends(steps: int, timing: Timing = "min_jerk") -> FloatArray:
    """Blend factors for `steps` samples, each in `(0, 1]`, ending at 1.

    `min_jerk` is the standard minimum-jerk profile (zero slope at both ends). `linear` moves at constant
    speed, which a push needs so the cube stays in contact. The start sample is not included: a segment
    is the samples that leave the current pose.

    Args:
        steps: Number of samples, at least 1.
        timing: `min_jerk` or `linear`.

    Returns:
        Shape `(steps,)`.

    Raises:
        ValueError: If `steps` is below 1 or `timing` is unknown.

    Examples:
        >>> sample_blends(2, "linear").tolist()
        [0.5, 1.0]
        >>> float(sample_blends(2, "min_jerk")[0])
        0.5
    """
    # `steps` is typed as int, but bool is an int at runtime and must not count as one step.
    count: object = steps
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"A blend needs at least 1 step, got {steps!r}.")
    fraction = np.arange(1, count + 1, dtype=np.float64) / count
    if timing == "linear":
        return fraction
    if timing == "min_jerk":
        return 10.0 * fraction**3 - 15.0 * fraction**4 + 6.0 * fraction**5
    raise ValueError(f"Blend timing must be 'min_jerk' or 'linear', got {timing!r}.")


def blend_opening(start: float, stop: float, steps: int, *, timing: Timing = "min_jerk") -> FloatArray:
    """Smooth gripper openings from `start` to `stop` in `steps` samples, including `stop`.

    Args:
        start: Opening at the sample before the first returned one.
        stop: Opening of the last sample.
        steps: Number of samples, at least 1.
        timing: Passed to `sample_blends`.

    Returns:
        Shape `(steps,)`, every value between the two openings.

    Raises:
        ValueError: If an opening is outside 0 to 100, or `steps` is below 1.

    Examples:
        >>> blend_opening(0.0, 50.0, 2, timing="linear").tolist()
        [25.0, 50.0]
    """
    opened = check_opening(start, what="The starting gripper opening")
    closed = check_opening(stop, what="The target gripper opening")
    blends = sample_blends(steps, timing)
    return opened + blends * (closed - opened)
