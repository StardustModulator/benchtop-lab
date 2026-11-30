# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Success-rate statistics shared by the grader and the real-evaluation protocol (PLAN §7.2, ARCHITECTURE §2).

- `wilson_interval`: 95% Wilson score interval for a success count, the same method `lerobot-eval` reports.
- `newcombe_interval`: interval for the difference of two success rates, for policy comparisons.
- `min_successes` and the `episodes_*` helpers: how many successes or episodes a question needs.
- `wilson_bounds` and `newcombe_bounds`: the same intervals for a rate rather than a count, for planning.
- `describe_success`, `describe_threshold` and `describe_difference`: plain-language explanations, each with a
  machine-readable `Verdict`.

Standard library only, with no global state, so every package (and a learner's notebook) can use it.

Example:
    >>> from benchtop_core.stats import describe_threshold
    >>> print(describe_threshold(13, 20, threshold=0.40).headline)
    Meets the criterion: the lower bound of the 95% interval is 43%, at or above the required 40%.
"""

from benchtop_core.stats.interpret import (
    DEFAULT_TARGET_WIDTH,
    Interpretation,
    Verdict,
    describe_difference,
    describe_success,
    describe_threshold,
    format_percent,
    format_points,
)
from benchtop_core.stats.intervals import (
    DEFAULT_CONFIDENCE,
    Interval,
    StatsInputError,
    newcombe_bounds,
    newcombe_interval,
    wilson_bounds,
    wilson_interval,
    z_value,
)
from benchtop_core.stats.planning import (
    MAX_PLANNED_EPISODES,
    episodes_for_width,
    episodes_to_clear,
    episodes_to_separate,
    min_successes,
)

__all__ = [
    "DEFAULT_CONFIDENCE",
    "DEFAULT_TARGET_WIDTH",
    "MAX_PLANNED_EPISODES",
    "Interpretation",
    "Interval",
    "StatsInputError",
    "Verdict",
    "describe_difference",
    "describe_success",
    "describe_threshold",
    "episodes_for_width",
    "episodes_to_clear",
    "episodes_to_separate",
    "format_percent",
    "format_points",
    "min_successes",
    "newcombe_bounds",
    "newcombe_interval",
    "wilson_bounds",
    "wilson_interval",
    "z_value",
]
