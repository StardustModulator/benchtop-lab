# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop real calib-check`: compare the leader's and the follower's calibrations (PLAN §9).

`run_calib_check` reads both arms (from `benchtop_core.compat.connect_so101`) in each reference pose and
returns a `CalibCheckReport`; `render_markdown` writes it for people. Read-only unless the follower was opened
with `allow_motion=True`.
"""

from benchtop_real.calib.models import ArmRecord, CalibCheckReport, JointResult, PoseCapture, Thresholds
from benchtop_real.calib.poses import REFERENCE_POSES, ReferencePose, ramp
from benchtop_real.calib.procedure import (
    SAFETY_CHECKLIST,
    CheckSettings,
    CheckStoppedError,
    MotionStoppedError,
    Operator,
    PoseStep,
    run_calib_check,
)
from benchtop_real.calib.rehearsal import RehearsalOperator, open_rehearsal
from benchtop_real.calib.report import render_markdown

__all__ = [
    "REFERENCE_POSES",
    "SAFETY_CHECKLIST",
    "ArmRecord",
    "CalibCheckReport",
    "CheckSettings",
    "CheckStoppedError",
    "JointResult",
    "MotionStoppedError",
    "Operator",
    "PoseCapture",
    "PoseStep",
    "ReferencePose",
    "RehearsalOperator",
    "Thresholds",
    "open_rehearsal",
    "ramp",
    "render_markdown",
    "run_calib_check",
]
