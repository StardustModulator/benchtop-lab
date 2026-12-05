# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Turn an episode's final `info["metrics"]` into a validated `EpisodeMetrics` (ARCHITECTURE §3).

A metric the task does not report stays `None` (not applicable), never 0. A value that is not finite, a
negative or fractional count, or an unknown route code is refused, because a grade built on it would be wrong.
`sort`'s `<colour>_in_box` flags become `objects_in_box`, the cubes in the box at the end, in reported order.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import EpisodeMetrics
from benchtop_sim.route import route_name

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["episode_metrics"]

_FLOAT_METRICS: tuple[str, ...] = (
    "path_length_m",
    "joint_jerk",
    "max_contact_force",
    "final_object_error_m",
)
_COUNT_METRICS: tuple[str, ...] = ("collisions_with_obstacle", "drops")
_IN_BOX: str = "_in_box"
"""Suffix of `sort`'s per-cube metrics, e.g. `red_in_box`: 1 while that cube is in the box."""
_COUNT_TOLERANCE: float = 1e-6
"""How far a reported count may sit from a whole number and still be that count."""


def episode_metrics(raw: Mapping[str, object], *, success: bool, steps: int, fps: float) -> EpisodeMetrics:
    fields: dict[str, object] = {}
    for name in _FLOAT_METRICS:
        if name in raw:
            fields[name] = _nonnegative(raw[name], name)
    for name in _COUNT_METRICS:
        if name in raw:
            fields[name] = _count(raw[name], name)
    if "wrong_object" in raw:
        fields["wrong_object"] = _flag(raw["wrong_object"])
    in_box = [name for name in raw if name.endswith(_IN_BOX) and len(name) > len(_IN_BOX)]
    if in_box:
        fields["objects_in_box"] = [name.removesuffix(_IN_BOX) for name in in_box if _flag(raw[name], name)]
    if "route" in raw:
        fields["route"] = _route(raw["route"])
    if success:
        fields["time_to_success"] = steps / fps
    return EpisodeMetrics.model_validate(fields)


def _nonnegative(value: object, name: str) -> float:
    number = _finite(value, name)
    if number < 0:
        raise SuiteRunnerError(
            f"Metric {name} is {number}, which is negative.",
            cause="The results schema stores this metric as a number >= 0.",
            fix="This is a bug in the task's metrics(); report it.",
        )
    return number


def _count(value: object, name: str) -> int:
    number = _finite(value, name)
    nearest = round(number)
    if number < 0 or abs(number - nearest) > _COUNT_TOLERANCE:
        raise SuiteRunnerError(
            f"Metric {name} is {number}, not a whole number >= 0.",
            cause="Drops and collision counts are integers.",
            fix="This is a bug in the task's metrics(); report it.",
        )
    return nearest


def _flag(value: object, name: str = "wrong_object") -> bool:
    number = _finite(value, name)
    if number == 0.0:
        return False
    if number == 1.0:
        return True
    cause = (
        "The task reports 1 once any other cube has been in the box, else 0."
        if name == "wrong_object"
        else f"The task reports {name} as 1 while that object is in the box, else 0."
    )
    raise SuiteRunnerError(
        f"Metric {name} is {number}, not 0 or 1.",
        cause=cause,
        fix="This is a bug in the task's metrics(); report it.",
    )


def _route(value: object) -> str:
    number = _finite(value, "route")
    try:
        return route_name(number)
    except ValueError as exc:
        raise SuiteRunnerError(
            f"Metric route is {number}, not a route code.",
            cause="obstacle_place reports +1 left, −1 right and 0 none.",
            fix="This is a bug in the task's metrics(); report it.",
        ) from exc


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        raise SuiteRunnerError(
            f"Metric {name} is {value!r}, not a number.",
            cause="Environment metrics are floats.",
            fix="This is a bug in the task's metrics(); report it.",
        )
    number = float(value)
    if not math.isfinite(number):
        raise SuiteRunnerError(
            f"Metric {name} is {value!r}, which is not finite.",
            cause="A metric was NaN or infinite, and results.json cannot store that.",
            fix="This is a bug in the task's metrics(); report it.",
        )
    return number
