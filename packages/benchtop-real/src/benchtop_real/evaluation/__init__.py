# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop real eval`: the real evaluation protocol (PLAN §9).

Twenty trials (by default) on the 3 × 3 grid mat, about two per zone in a seeded order, each started from the
same reset. The person runs the policy with their own tools and enters each trial's outcome, failure
category, note and video path; `run_trials` saves a `RealEvalLog` after every trial. `render_markdown`,
`zone_heatmap` and `check_values` turn the log into the report, the zone heatmap and the numbers a rubric
grades. Nothing here moves or reads the arm.
"""

from benchtop_real.evaluation.files import LOG_FILE, MARKDOWN_FILE, load_log, save_log, write_text
from benchtop_real.evaluation.heatmap import HEATMAP_FILE, zone_heatmap
from benchtop_real.evaluation.models import (
    Protocol,
    RealEvalLog,
    RobotRecord,
    Summary,
    Trial,
    ZoneCell,
    summarise,
)
from benchtop_real.evaluation.protocol import (
    CATEGORY_INFO,
    DEFAULT_TIME_LIMIT,
    DEFAULT_TRIALS,
    FAILURE_CATEGORIES,
    MAT_ID,
    MAX_TRIALS,
    MIN_TRIALS,
    RESET_STEPS,
    ZONE_IDS,
    ZONES,
    FailureCategory,
    Outcome,
    Zone,
    parse_category,
    parse_outcome,
    plan_trials,
)
from benchtop_real.evaluation.report import (
    CHECK_IDS,
    PASS_LOWER_BOUND,
    check_values,
    headline,
    index_ranges,
    missing_videos,
    pass_bar,
    render_markdown,
)
from benchtop_real.evaluation.session import (
    DEFAULT_VIDEO_PATTERN,
    Recorder,
    TrialEntry,
    TrialStep,
    new_log,
    run_trials,
    video_path,
)

__all__ = [
    "CATEGORY_INFO",
    "CHECK_IDS",
    "DEFAULT_TIME_LIMIT",
    "DEFAULT_TRIALS",
    "DEFAULT_VIDEO_PATTERN",
    "FAILURE_CATEGORIES",
    "HEATMAP_FILE",
    "LOG_FILE",
    "MARKDOWN_FILE",
    "MAT_ID",
    "MAX_TRIALS",
    "MIN_TRIALS",
    "PASS_LOWER_BOUND",
    "RESET_STEPS",
    "ZONES",
    "ZONE_IDS",
    "FailureCategory",
    "Outcome",
    "Protocol",
    "RealEvalLog",
    "Recorder",
    "RobotRecord",
    "Summary",
    "Trial",
    "TrialEntry",
    "TrialStep",
    "Zone",
    "ZoneCell",
    "check_values",
    "headline",
    "index_ranges",
    "load_log",
    "missing_videos",
    "new_log",
    "parse_category",
    "parse_outcome",
    "pass_bar",
    "plan_trials",
    "render_markdown",
    "run_trials",
    "save_log",
    "summarise",
    "video_path",
    "write_text",
    "zone_heatmap",
]
