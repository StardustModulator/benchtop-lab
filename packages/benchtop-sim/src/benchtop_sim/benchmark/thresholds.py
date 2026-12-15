# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Performance regression thresholds: catch a slowdown against a recorded baseline (S64, ADR-072).

The PLAN §6.6 budgets (`--check`) say what the simulator should reach; rendering on a CPU-only machine does
not reach its budget yet (ADR-015), so a budget check alone cannot guard it. A thresholds file records what
one machine measured (the baseline) and, per measurement, a floor (for rates) or a ceiling (for latencies)
well clear of that machine's run-to-run noise. `python -m benchtop_sim.benchmark --thresholds FILE` exits
with status 1 when a measurement falls past its limit or could not be made, so the nightly job turns red on a
real regression and stays green on an ordinary noisy night.

The file is JSON::

    {
      "version": 1,
      "description": "...",
      "machine": {"runner": "ubuntu-latest", ...},
      "command": "python -m benchtop_sim.benchmark ...",
      "thresholds": [
        {"measurement": "State-only step", "unit": "steps/s", "baseline": 11257.0, "min": 4500.0},
        {"measurement": "reset(), 95th percentile", "unit": "ms", "baseline": 5.34, "max": 13.35}
      ]
    }
"""

from __future__ import annotations

import json
import math
import textwrap
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_sim.benchmark import BenchmarkReport

__all__ = [
    "Threshold",
    "ThresholdError",
    "ThresholdResult",
    "Thresholds",
    "check_thresholds",
    "format_thresholds",
    "load_thresholds",
    "parse_thresholds",
]

VERSION: Final[int] = 1
_WIDTH: Final[int] = 80


class ThresholdError(ValueError):
    """A thresholds file that cannot be used, with what is wrong and how to fix it."""


@dataclass(frozen=True, slots=True)
class Threshold:
    """The limit for one benchmark measurement.

    Attributes:
        measurement: The measurement's name, exactly as the benchmark reports it.
        unit: Its unit, which must match the report's.
        baseline: What the reference machine measured.
        min: The lowest acceptable value (for rates), or `None`.
        max: The highest acceptable value (for latencies), or `None`. Exactly one of `min` and `max` is set.
    """

    measurement: str
    unit: str
    baseline: float
    min: float | None = None
    max: float | None = None

    @property
    def limit_text(self) -> str:
        """The limit as text, e.g. `≥ 3,000` or `≤ 15.00`."""
        if self.min is not None:
            return f"≥ {_number(self.min, self.unit)}"
        return f"≤ {_number(self.max, self.unit)}"

    def allows(self, value: float) -> bool:
        """Whether `value` is within the limit (the limit itself is allowed)."""
        if self.min is not None:
            return value >= self.min
        assert self.max is not None  # noqa: S101 - parse_thresholds guarantees one limit
        return value <= self.max


@dataclass(frozen=True, slots=True)
class Thresholds:
    """A parsed thresholds file.

    Attributes:
        thresholds: One limit per measurement, in file order.
        description: What the baseline is and where it came from.
        machine: The reference machine.
        command: The benchmark command the baseline and the nightly job run.
    """

    thresholds: tuple[Threshold, ...]
    description: str = ""
    machine: dict[str, str] = field(default_factory=dict)
    command: str = ""


@dataclass(frozen=True, slots=True)
class ThresholdResult:
    """One measurement checked against its threshold.

    Attributes:
        threshold: The limit.
        value: What this run measured, or `None` if the measurement is missing or was skipped.
        passed: Whether the value is within the limit (`False` when there is no value).
        note: Why there is no value, when there is none.
    """

    threshold: Threshold
    value: float | None
    passed: bool
    note: str = ""

    @property
    def change(self) -> float | None:
        """The value relative to the baseline (`0.25` is 25% above it), or `None` without a value."""
        if self.value is None or self.threshold.baseline == 0:
            return None
        return self.value / self.threshold.baseline - 1.0


def _number(value: float | None, unit: str) -> str:
    if value is None:
        return "–"
    if unit == "ms":
        return f"{value:,.2f}"
    return f"{value:,.0f}" if abs(value) >= 1_000 else f"{value:,.1f}"  # noqa: PLR2004


def _fail(where: str, problem: str) -> ThresholdError:
    return ThresholdError(
        f"{where}: {problem}. Fix the thresholds file (format: `python -m benchtop_sim.benchmark --help` and "
        "the docstring of benchtop_sim.benchmark.thresholds), or pass another --thresholds file."
    )


def _finite(entry: dict[str, object], key: str, where: str) -> float | None:
    value = entry.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise _fail(where, f"`{key}` must be a finite number, not {value!r}")
    return float(value)


def _threshold(entry: object, where: str) -> Threshold:
    if not isinstance(entry, dict):
        raise _fail(where, "each threshold must be a JSON object")
    unknown = set(entry) - {"measurement", "unit", "baseline", "min", "max"}
    if unknown:
        raise _fail(where, f"unknown keys {sorted(unknown)}")
    name, unit = entry.get("measurement"), entry.get("unit")
    if not isinstance(name, str) or not name or not isinstance(unit, str) or not unit:
        raise _fail(where, "`measurement` and `unit` must be non-empty strings")
    where = f"{where} ({name})"
    baseline = _finite(entry, "baseline", where)
    low, high = _finite(entry, "min", where), _finite(entry, "max", where)
    if baseline is None or baseline <= 0:
        raise _fail(where, "`baseline` must be a positive number")
    if (low is None) == (high is None):
        raise _fail(where, "set exactly one of `min` (for rates) and `max` (for latencies)")
    if low is not None and not 0 < low <= baseline:
        raise _fail(where, f"`min` {low} must be above 0 and at most the baseline {baseline}")
    if high is not None and high < baseline:
        raise _fail(where, f"`max` {high} must be at least the baseline {baseline}")
    return Threshold(name, unit, baseline, low, high)


def parse_thresholds(data: object, source: str = "thresholds") -> Thresholds:
    """Validate a thresholds document (already parsed from JSON).

    Args:
        data: The document.
        source: Where it came from, for error messages.

    Returns:
        The thresholds.

    Raises:
        ThresholdError: If the document is not a valid version-1 thresholds file.
    """
    if not isinstance(data, dict):
        raise _fail(source, "the file must hold a JSON object")
    if data.get("version") != VERSION:
        raise _fail(source, f"`version` must be {VERSION}, not {data.get('version')!r}")
    entries = data.get("thresholds")
    if not isinstance(entries, list) or not entries:
        raise _fail(source, "`thresholds` must be a non-empty list")
    thresholds = tuple(_threshold(entry, f"{source}, threshold {i + 1}") for i, entry in enumerate(entries))
    names = [t.measurement for t in thresholds]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise _fail(source, f"measurements listed more than once: {repeated}")
    machine = data.get("machine", {})
    if not isinstance(machine, dict):
        raise _fail(source, "`machine` must be an object")
    return Thresholds(
        thresholds,
        description=str(data.get("description", "")),
        machine={str(k): str(v) for k, v in machine.items()},
        command=str(data.get("command", "")),
    )


def load_thresholds(path: Path) -> Thresholds:
    """Read and validate a thresholds file.

    Args:
        path: The JSON file.

    Returns:
        The thresholds.

    Raises:
        ThresholdError: If the file cannot be read, is not JSON, or is not a valid thresholds file.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ThresholdError(
            f"cannot read the thresholds file {path}: {error.strerror or error}. Check the path, e.g. "
            "baselines/performance/nightly-ubuntu.json from the repository root."
        ) from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise _fail(str(path), f"not valid JSON ({error.msg} at line {error.lineno})") from None
    return parse_thresholds(data, str(path))


def check_thresholds(report: BenchmarkReport, thresholds: Thresholds) -> tuple[ThresholdResult, ...]:
    """Check every threshold against a benchmark report.

    A threshold whose measurement is missing from the report, was skipped (no OpenGL, say) or has another unit
    fails: a nightly job that silently stopped measuring something would hide a regression.

    Args:
        report: The benchmark run.
        thresholds: The limits.

    Returns:
        One result per threshold, in the thresholds' order.
    """
    measured = {m.name: m for m in report.measurements}
    results: list[ThresholdResult] = []
    for threshold in thresholds.thresholds:
        m = measured.get(threshold.measurement)
        if m is None:
            results.append(ThresholdResult(threshold, None, passed=False, note="not in this run's report"))
        elif m.unit != threshold.unit:
            note = f"measured in {m.unit}, threshold in {threshold.unit}"
            results.append(ThresholdResult(threshold, None, passed=False, note=note))
        elif m.value is None:
            results.append(ThresholdResult(threshold, None, passed=False, note=m.detail or "skipped"))
        else:
            results.append(ThresholdResult(threshold, m.value, passed=threshold.allows(m.value)))
    return tuple(results)


def _status(result: ThresholdResult) -> str:
    if result.value is None:
        return "✕ not measured"
    return "✓ within" if result.passed else "✕ regressed"


def _change(result: ThresholdResult) -> str:
    change = result.change
    return "–" if change is None else f"{change:+.0%}".replace("-", "−")


def format_thresholds(results: tuple[ThresholdResult, ...], source: str) -> str:
    """The threshold check as an aligned plain-text table, like the benchmark report.

    Examples:
        >>> rate = Threshold("State-only step", "steps/s", 8000.0, min=3000.0)
        >>> print(format_thresholds((ThresholdResult(rate, 6000.0, True),), "nightly.json"))
        Regression thresholds · nightly.json
        <BLANKLINE>
        Measurement      Result  Baseline  Change  Limit    Status
        State-only step   6,000     8,000    −25%  ≥ 3,000  ✓ within
        <BLANKLINE>
        Every measurement is within its threshold.
    """
    header = ("Measurement", "Result", "Baseline", "Change", "Limit", "Status")
    rows = [
        (
            r.threshold.measurement,
            _number(r.value, r.threshold.unit),
            _number(r.threshold.baseline, r.threshold.unit),
            _change(r),
            r.threshold.limit_text,
            _status(r),
        )
        for r in results
    ]
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    right = {1, 2, 3}

    def line(row: tuple[str, ...]) -> str:
        pairs = enumerate(zip(row, widths, strict=True))
        cells = [cell.rjust(w) if i in right else cell.ljust(w) for i, (cell, w) in pairs]
        return "  ".join(cells).rstrip()

    table = [f"Regression thresholds · {source}", "", line(header), *(line(row) for row in rows), ""]
    lines: list[str] = []
    failed = [r for r in results if not r.passed]
    if not failed:
        lines.append("Every measurement is within its threshold.")
    else:
        lines.append(f"{len(failed)} of {len(results)} measurements outside their thresholds:")
        for r in failed:
            if r.value is None:
                why = f"not measured: {r.note}"
            else:
                why = (
                    f"{_number(r.value, r.threshold.unit)} {r.threshold.unit}, limit {r.threshold.limit_text}"
                )
            lines.append(f"  • {r.threshold.measurement}: {why}")
        lines.append(
            "Re-run the benchmark to rule out a noisy machine. If the slowdown is real, find the change that "
            "caused it; if it is intended, record new limits in the thresholds file with the reason."
        )
    return "\n".join(table + _wrap_long(lines))


def _wrap_long(lines: list[str]) -> list[str]:
    wrapped: list[str] = []
    for text in lines:
        if len(text) <= _WIDTH:
            wrapped.append(text)
        else:
            indent = " " * (len(text) - len(text.lstrip()) + 2) if text.lstrip().startswith("•") else ""
            wrapped += textwrap.wrap(text, width=_WIDTH, subsequent_indent=indent, break_on_hyphens=False)
    return wrapped
