# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU reference recipes and the helpers the Kaggle and Colab notebooks in `notebooks/` run.

The recipes and runtime are S39's (ADR-050); their reference measurements on exam seeds are S40's (ADR-051).
"""

from benchtop_lab.notebooks.measure import (
    EXAM_EPISODES,
    MEASUREMENTS,
    Measurement,
    MeasurementPlan,
    get_measurement,
    measurement_rubric,
    plan_measurement,
)
from benchtop_lab.notebooks.recipes import (
    DRY_RUN,
    RECIPES,
    Comparison,
    DemoSpec,
    GpuRecipe,
    RunPlan,
    Scale,
    display_command,
    get_recipe,
    merge_flags,
    plan_run,
    practice_rubric,
)
from benchtop_lab.notebooks.runtime import (
    RECORD_VERSION,
    Platform,
    StepResult,
    bundle_checkpoints,
    default_root,
    detect_platform,
    dry_run_requested,
    gpu_memory_used_mib,
    grade_summary,
    run_step,
    spec_rows,
    write_record,
)

__all__ = [
    "DRY_RUN",
    "EXAM_EPISODES",
    "MEASUREMENTS",
    "RECIPES",
    "RECORD_VERSION",
    "Comparison",
    "DemoSpec",
    "GpuRecipe",
    "Measurement",
    "MeasurementPlan",
    "Platform",
    "RunPlan",
    "Scale",
    "StepResult",
    "bundle_checkpoints",
    "default_root",
    "detect_platform",
    "display_command",
    "dry_run_requested",
    "get_measurement",
    "get_recipe",
    "gpu_memory_used_mib",
    "grade_summary",
    "measurement_rubric",
    "merge_flags",
    "plan_measurement",
    "plan_run",
    "practice_rubric",
    "run_step",
    "spec_rows",
    "write_record",
]
