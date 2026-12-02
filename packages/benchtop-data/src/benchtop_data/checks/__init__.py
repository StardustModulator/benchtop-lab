# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The doctor's checks (PLAN §8), registered in `benchtop_data.registry.REGISTRY` when imported."""

from benchtop_data.checks.calibration import CalibrationCheck
from benchtop_data.checks.camera import CameraCheck
from benchtop_data.checks.chatter import ChatterCheck
from benchtop_data.checks.exposure import ExposureCheck
from benchtop_data.checks.frozen import FrozenCheck
from benchtop_data.checks.idle import IdleCheck
from benchtop_data.checks.joints import JointCheck
from benchtop_data.checks.lag import LagCheck
from benchtop_data.checks.lengths import LengthCheck
from benchtop_data.checks.schema import SchemaCheck
from benchtop_data.checks.smoothness import SmoothnessCheck
from benchtop_data.checks.start_pose import StartPoseCheck
from benchtop_data.checks.statistics import StatsCheck
from benchtop_data.checks.strategy import StrategyCheck
from benchtop_data.checks.success import SuccessCheck
from benchtop_data.checks.timing import TimingCheck
from benchtop_data.checks.workspace import WorkspaceCheck
from benchtop_data.registry import REGISTRY

__all__ = [
    "CalibrationCheck",
    "CameraCheck",
    "ChatterCheck",
    "ExposureCheck",
    "FrozenCheck",
    "IdleCheck",
    "JointCheck",
    "LagCheck",
    "LengthCheck",
    "SchemaCheck",
    "SmoothnessCheck",
    "StartPoseCheck",
    "StatsCheck",
    "StrategyCheck",
    "SuccessCheck",
    "TimingCheck",
    "WorkspaceCheck",
]

for _check in (
    SchemaCheck(),
    TimingCheck(),
    LengthCheck(),
    IdleCheck(),
    JointCheck(),
    LagCheck(),
    SmoothnessCheck(),
    ChatterCheck(),
    SuccessCheck(),
    StrategyCheck(),
    WorkspaceCheck(),
    StartPoseCheck(),
    CameraCheck(),
    ExposureCheck(),
    FrozenCheck(),
    StatsCheck(),
    CalibrationCheck(),
):
    if _check.id not in REGISTRY:
        REGISTRY.add(_check)
