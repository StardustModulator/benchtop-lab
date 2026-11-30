# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Which components of the state and action are arm joints and which the gripper, and in what units.

For an SO-101 the units are LeRobot's (degrees; gripper percent), so thresholds are absolute. For other robots
the units are unknown, so thresholds are fractions of each component's range over the dataset.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from benchtop_data.dataset import DoctorDataset
from benchtop_data.so101 import JOINT_NAMES, is_so101

__all__ = ["Layout", "component_span", "layout", "layout_skip_reason"]

type FloatArray = npt.NDArray[np.float64]

_SO101_ARM: Final = tuple(range(5))
_SO101_GRIPPER: Final = 5
_LOW_PERCENTILE: Final = 1.0
_HIGH_PERCENTILE: Final = 99.0


@dataclass(frozen=True, slots=True)
class Layout:
    """The components the motion checks look at, shared by every feature they compare.

    Attributes:
        arm: Indices of the arm-joint components (everything but the gripper).
        gripper: Index of the gripper component, or `None` when there is none.
        names: A readable name per component (`shoulder_pan.pos`, or `component 3` when unnamed).
        so101: Whether the values are in the SO-101's LeRobot units (degrees; gripper 0 to 100).
    """

    arm: tuple[int, ...]
    gripper: int | None
    names: tuple[str, ...]
    so101: bool


def layout(dataset: DoctorDataset, *features: str) -> Layout | None:
    """Work out the components of one or more features that share the same layout.

    Args:
        dataset: The dataset.
        *features: Feature names, e.g. `observation.state` and `action`.

    Returns:
        The layout, or `None` when a feature is missing, not a flat vector, or the features disagree in shape
        or component names (D1 reports those).
    """
    specs = [dataset.features.get(name) for name in features]
    if not specs or any(spec is None or len(spec.shape) != 1 for spec in specs):
        return None
    shapes = {spec.shape for spec in specs if spec is not None}
    names = {spec.names for spec in specs if spec is not None}
    if len(shapes) != 1 or len(names) != 1:
        return None
    (width,) = shapes.pop()
    declared = names.pop()
    if declared is not None and len(declared) != width:
        return None
    if declared == JOINT_NAMES and is_so101(dataset.robot_type):
        return Layout(arm=_SO101_ARM, gripper=_SO101_GRIPPER, names=JOINT_NAMES, so101=True)
    labels = declared or tuple(f"component {index}" for index in range(width))
    grippers = [index for index, name in enumerate(labels) if "gripper" in name.lower()]
    gripper = grippers[0] if grippers else None
    arm = tuple(index for index in range(width) if index != gripper)
    return Layout(arm=arm, gripper=gripper, names=labels, so101=False)


def layout_skip_reason(dataset: DoctorDataset, *features: str) -> str | None:
    """Why the motion checks cannot run on these features, or `None` when they can."""
    if not dataset.episodes:
        return "the dataset has no episodes (see D1)"
    for name in features:
        if not dataset.has(name):
            return f"the dataset has no {name} (see D1)"
    if layout(dataset, *features) is None:
        joined = " and ".join(features)
        return f"{joined} are not flat vectors with the same components (see D1)"
    return None


def component_span(dataset: DoctorDataset, feature: str, columns: tuple[int, ...]) -> FloatArray:
    """Each component's range over the dataset, from the 1st to the 99th percentile of its finite values.

    Args:
        dataset: The dataset.
        feature: Feature name.
        columns: Component indices.

    Returns:
        One non-negative span per column (0 for a component that never changes or has no finite value).
    """
    arrays = [array[:, list(columns)] for e in dataset.episodes if (array := e.get(feature)) is not None]
    if not columns or not arrays:
        return np.zeros(len(columns))
    values = np.concatenate(arrays)
    values = np.where(np.isfinite(values), values, np.nan)
    spans = np.zeros(len(columns))
    for position in range(len(columns)):
        column = values[:, position]
        column = column[~np.isnan(column)]
        if len(column):
            low, high = np.percentile(column, [_LOW_PERCENTILE, _HIGH_PERCENTILE])
            spans[position] = float(high - low)
    return spans
