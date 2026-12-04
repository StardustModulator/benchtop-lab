# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU reference recipes and the helpers the Kaggle and Colab notebooks in `notebooks/` run (S39, ADR-050)."""

from benchtop_lab.notebooks.recipes import (
    DRY_RUN,
    RECIPES,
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
    "RECIPES",
    "RECORD_VERSION",
    "DemoSpec",
    "GpuRecipe",
    "Platform",
    "RunPlan",
    "Scale",
    "StepResult",
    "default_root",
    "detect_platform",
    "display_command",
    "dry_run_requested",
    "get_recipe",
    "gpu_memory_used_mib",
    "grade_summary",
    "merge_flags",
    "plan_run",
    "practice_rubric",
    "run_step",
    "spec_rows",
    "write_record",
]
