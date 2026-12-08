# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P3 chapter 7: the scaling experiment, end to end.

For each size (25, 50 and 100 demonstrations by default) this records the demonstrations, trains the chapter 2
MLP recipe and practice-grades it: the commands chapter 7 shows, printed before they run. It refuses to start
unless `reflections.md` predicts every size, reads each prediction again just before that size's grade, and
writes `outputs/scaling.json` and `outputs/scaling.svg` after every size. Run it from the project folder:

    uv run python starter/scaling.py --dry-run    # check your predictions and see the plan
    uv run python starter/scaling.py              # about two hours on an 8-core CPU; longer on a laptop

Interrupt it whenever you like: finished datasets, checkpoints and grades are kept, and the next run carries
on from there. `benchtop grade` measures the `scaling_sizes` and `scaling_predicted` checks from these files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from benchtop_core.errors import BenchtopError
from benchtop_lab.scaling import BASELINE, DEFAULT_SIZES, PLOT, RECORD, Recipe, run_experiment


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="starter/scaling.py",
        description="P3's scaling experiment: record, train and practice-grade the MLP at several sizes.",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        metavar="N",
        help="numbers of demonstrations, each predicted in reflections.md (default: 25 50 100)",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help=f"do not grade chapter 2's policy ({BASELINE}) as the largest point",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        metavar="N",
        help="worker processes for each practice grade (default: the grader's; try 2 if memory is short)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="check the predictions and print the plan; run nothing"
    )
    parser.add_argument(
        "--project", type=Path, default=Path(), help="the project folder (default: the current folder)"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the experiment; return the exit status (0 done, 1 refused or failed, 130 interrupted)."""
    args = _parser().parse_args(argv)
    project: Path = args.project
    if not (project / "rubric.yaml").is_file():
        print(
            f"There is no rubric.yaml in {project.resolve()}.\n"
            "Likely cause: the script was started from another folder.\n"
            "Next step: cd projects/p3_first_policy && uv run python starter/scaling.py",
            file=sys.stderr,
        )
        return 1
    try:
        run_experiment(
            project,
            args.sizes,
            recipe=Recipe(grade_workers=args.workers),
            baseline=None if args.no_baseline else BASELINE,
            dry_run=args.dry_run,
            say=lambda line: print(line, flush=True),
        )
    except BenchtopError as error:
        print(f"\n{error.what}\nLikely cause: {error.cause}\nNext step: {error.fix}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Finished sizes are kept; run the same command to carry on.", file=sys.stderr)
        return 130
    if not args.dry_run:
        print(f"Open {PLOT} to see the result; {RECORD} holds the numbers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
