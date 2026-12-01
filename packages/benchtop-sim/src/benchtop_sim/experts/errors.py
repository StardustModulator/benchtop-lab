# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Errors raised by scripted experts."""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import numpy.typing as npt

__all__ = ["ExpertError", "PlanError"]

_REPORT_ORIENTATION_RAD: Final[float] = 1e-3
"""Orientation error, in radians, above which `PlanError` mentions the missed wrist pose."""


class ExpertError(Exception):
    """A scripted expert cannot run on the observation or task it was given.

    The message says what is wrong, why, and the call to make next.
    """


class PlanError(ExpertError):
    """Inverse kinematics could not reach a Cartesian waypoint.

    Attributes:
        position: The waypoint that was missed, metres.
        position_error_m: Remaining distance from the tool-centre point to the waypoint, metres.
        orientation_error_rad: Remaining orientation error, radians (0 for a position-only waypoint).
    """

    def __init__(
        self, position: npt.ArrayLike, *, position_error_m: float, orientation_error_rad: float
    ) -> None:
        point = np.asarray(position, dtype=np.float64)
        self.position: npt.NDArray[np.float64] = point
        self.position_error_m = float(position_error_m)
        self.orientation_error_rad = float(orientation_error_rad)
        orientation = ""
        if orientation_error_rad > _REPORT_ORIENTATION_RAD:
            orientation = f" and {math.degrees(orientation_error_rad):.1f}° off the requested orientation"
        super().__init__(
            "The arm cannot reach the waypoint at "
            f"({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}) m: inverse kinematics stopped "
            f"{position_error_m * 1000:.1f} mm away{orientation}. The point may be outside the SO-101 "
            "workspace, or the approach direction may be unreachable (a straight-down wrist only solves "
            "close to the table). Try a point closer to the table, or leave the orientation free."
        )
