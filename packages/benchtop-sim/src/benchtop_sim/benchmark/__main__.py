# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Command line of the throughput benchmark: `python -m benchtop_sim.benchmark --help`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

from benchtop_sim import benchmark
from benchtop_sim.benchmark.report import format_report
from benchtop_sim.benchmark.thresholds import (
    ThresholdError,
    check_thresholds,
    format_thresholds,
    load_thresholds,
)
from benchtop_sim.rng import MAX_SEED
from benchtop_sim.tasks import TASKS

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["main"]

_MAX_COUNT: Final[int] = 10_000_000
_MAX_START_SEED: Final[int] = MAX_SEED - 2 * _MAX_COUNT  # every episode seed the run uses stays valid


def _size(text: str) -> tuple[int, int]:
    """Parse `WIDTHxHEIGHT` (e.g. `128x128`, `640x480`) into `(height, width)`."""
    parts = text.lower().replace("×", "x").split("x")
    try:
        width, height = (int(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"image size {text!r} is not WIDTHxHEIGHT, e.g. 128x128 or 640x480"
        ) from None
    if not (0 < width <= 640 and 0 < height <= 480):  # noqa: PLR2004 (the scenes' offscreen buffer)
        raise argparse.ArgumentTypeError(f"image size {text!r} must be between 1x1 and 640x480")
    return height, width


def _integer(text: str, low: int, high: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if not low <= value <= high:
        raise argparse.ArgumentTypeError(f"{value} is outside {low:,}–{high:,}")
    return value


def _count(text: str) -> int:
    return _integer(text, 1, _MAX_COUNT)


def _seed(text: str) -> int:
    return _integer(text, 0, _MAX_START_SEED)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchtop_sim.benchmark",
        description="Measure environment throughput against the PLAN §6.6 budget.",
    )
    add = parser.add_argument
    add("--task", default="reach", choices=sorted(TASKS), help="task (default: reach)")
    add("--steps", type=_count, default=3_000, help="state-only steps to time (default: 3000)")
    add("--resets", type=_count, default=200, help="resets to time (default: 200)")
    add("--render-steps", type=_count, default=60, help="rendered steps per image size (default: 60)")
    add(
        "--sizes",
        type=_size,
        nargs="+",
        default=[benchmark.RENDER_BUDGET_SIZE],
        metavar="WxH",
        help="image sizes to render, width x height (default: 128x128)",
    )
    add("--no-render", action="store_true", help="skip every rendering measurement")
    add("--quality-sweep", action="store_true", help="also time 4x MSAA and shadows on and off")
    add("--seed", type=_seed, default=0, help="first episode seed (default: 0)")
    add("--json", type=Path, metavar="PATH", help="also write the report as JSON to PATH")
    add("--check", action="store_true", help="exit with status 1 unless every budget is measured and met")
    add(
        "--thresholds",
        type=Path,
        metavar="PATH",
        help="regression thresholds (JSON, e.g. baselines/performance/nightly-ubuntu.json): exit with status "
        "1 when a measurement falls past its limit or is not measured",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark; return the exit status.

    0 ok; 1 a budget missed with `--check` or a threshold crossed with `--thresholds`; 2 a usage error.
    """
    args = _parser().parse_args(argv)
    thresholds = None
    if args.thresholds is not None:
        try:
            thresholds = load_thresholds(args.thresholds)
        except ThresholdError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    if args.json is not None and not args.json.parent.is_dir():
        print(
            f"error: cannot write the JSON report to {args.json}: the folder {args.json.parent} does not "
            "exist. Create it first or choose another --json path.",
            file=sys.stderr,
        )
        return 2
    if hasattr(sys.stdout, "reconfigure"):  # a non-UTF-8 pipe must not crash on the status glyphs
        sys.stdout.reconfigure(errors="replace")
    report = benchmark.run_benchmark(
        args.task,
        steps=args.steps,
        resets=args.resets,
        render_steps=args.render_steps,
        sizes=args.sizes,
        render=not args.no_render,
        sweep=args.quality_sweep,
        seed=args.seed,
    )
    print(format_report(report))
    document = report.to_dict()
    regressed = False
    if thresholds is not None:
        results = check_thresholds(report, thresholds)
        regressed = not all(r.passed for r in results)
        print()
        print(format_thresholds(results, str(args.thresholds)))
        document["thresholds"] = {
            "file": str(args.thresholds),
            "results": [
                {
                    "measurement": r.threshold.measurement,
                    "unit": r.threshold.unit,
                    "value": r.value,
                    "baseline": r.threshold.baseline,
                    "min": r.threshold.min,
                    "max": r.threshold.max,
                    "passed": r.passed,
                    "note": r.note,
                }
                for r in results
            ],
        }
    if args.json is not None:
        try:
            args.json.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", "utf-8")
        except OSError as error:
            print(
                f"error: could not write the JSON report to {args.json}: {error.strerror or error}. "
                "Check the path and its permissions, or choose another --json path.",
                file=sys.stderr,
            )
            return 2
    return 1 if regressed or (args.check and not report.budgets_met) else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
