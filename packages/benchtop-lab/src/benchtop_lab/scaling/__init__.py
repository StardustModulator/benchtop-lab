# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P3's scaling experiment: record, train and practice-grade one recipe at several dataset sizes (ADR-056).

`run_experiment` runs chapter 7's commands per size and writes `outputs/scaling.json` (`ScalingRecord`) and
`outputs/scaling.svg`; `parse_predictions` reads the learner's predictions from `reflections.md`. The P3
checker (`benchtop_lab.checkers.p3_first_policy`) measures the rubric's scaling checks from those files.
"""

from __future__ import annotations

from benchtop_lab.scaling.experiment import (
    BASELINE,
    DEFAULT_SIZES,
    PLOT,
    PRACTICE_EPISODES,
    Command,
    Recipe,
    SizePlan,
    checkpoint_facts,
    dataset_size,
    demo_command,
    grade_command,
    plan_for,
    run_experiment,
    train_command,
)
from benchtop_lab.scaling.plot import scaling_svg
from benchtop_lab.scaling.record import (
    RECORD,
    PredictionError,
    ScalingRecord,
    ScalingRun,
    parse_predictions,
    read_record,
    write_record,
)

__all__ = [
    "BASELINE",
    "DEFAULT_SIZES",
    "PLOT",
    "PRACTICE_EPISODES",
    "RECORD",
    "Command",
    "PredictionError",
    "Recipe",
    "ScalingRecord",
    "ScalingRun",
    "SizePlan",
    "checkpoint_facts",
    "dataset_size",
    "demo_command",
    "grade_command",
    "parse_predictions",
    "plan_for",
    "read_record",
    "run_experiment",
    "scaling_svg",
    "train_command",
    "write_record",
]
