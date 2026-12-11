# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P2's exam dataset: three planted problems the learner does not know, drawn from a seed (ADR-058, ADR-062).

The project's `exam.yaml` holds only a seed. The three problems are drawn from it, so neither the exam
dataset's folder nor the project ships their names; the checker draws them again from the same seed to grade
`outputs/diagnosis.yaml`. An instructor makes a private variant by changing the seed in their copy of
`exam.yaml` and handing out the dataset written with it:

```bash
uv run python -m benchtop_lab.checkers.p2_exam --out outputs/exam              # the seed in ./exam.yaml
uv run python -m benchtop_lab.checkers.p2_exam --out exam-2027 --seed 2027     # an instructor's variant
```

Every draw carries the same side files whatever is planted: object positions with their area (D11) and a
calibration reference (D17), so which files exist, and which checks run, names no problem. Every draw also
holds at least one problem whose check reports several kinds of fault (`TEXT_IDENTIFIED`), so the finding's
text, not only its check id, says which problem it is. A draw is kept only if the dataset doctor finds
exactly the planted problems, each with its own check; otherwise the next draw from the same generator is
tried. This is honest practice, not a secret: the code is open, so a determined learner can draw the answer.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

from rich.markup import escape

from benchtop_core.errors import BenchtopError
from benchtop_lab.console import STATUS_GLYPHS, make_console

if TYPE_CHECKING:
    from collections.abc import Sequence

    from benchtop_data.broken import BrokenDataset

__all__ = [
    "EPISODES",
    "EXAM_DATASET",
    "EXAM_FILE",
    "PLANTED",
    "TEXT_IDENTIFIED",
    "ExamSpec",
    "build_exam",
    "draw_problems",
    "exam_pool",
    "load_exam",
    "main",
    "write_exam",
]

EXAM_FILE: Final = "exam.yaml"
"""The exam's seed, in the project folder."""
EXAM_DATASET: Final = "outputs/exam"
"""Where the learner writes the exam dataset, in the project folder."""
EPISODES: Final = 20
EXAM_LABEL: Final = "synthetic://p2-exam"
"""The exam dataset's source label: it names nothing that was planted."""
PLANTED: Final = 3
TEXT_IDENTIFIED: Final = frozenset({"idle-start", "flipped-gripper"})
"""Problems whose check reports several kinds of fault (D4: an idle start, an idle end or an arm that never
moves; D5: values out of range, the wrong units or a gripper the wrong way round), so only the finding's
text names the problem. Every exam holds one of them (they cannot be planted together)."""
_STREAM: Final = 46
_MAX_DRAWS: Final = 200


@dataclass(frozen=True, slots=True)
class ExamSpec:
    """Which exam: the seed its problems and data are drawn from.

    Attributes:
        seed: The seed (a non-negative integer).
        episodes: Episodes in the dataset.
    """

    seed: int
    episodes: int = EPISODES


def load_exam(path: Path) -> ExamSpec:
    """Read an `exam.yaml` (`seed: <int>`).

    Raises:
        BenchtopError: If the file is missing, is not YAML, or has no non-negative integer `seed`.
    """
    import yaml  # noqa: PLC0415

    fix = f"Restore it with `git checkout -- {path.name}`, or write `seed: <a whole number>` in it."
    if not path.is_file():
        raise BenchtopError(
            f"There is no exam file {path}.",
            cause="the command reads the exam's seed from exam.yaml in the folder it runs in.",
            fix="Run it from projects/p2_demonstrations, where exam.yaml is, or pass --seed N.",
        )
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise BenchtopError(f"The exam file {path} is not readable.", cause=str(error), fix=fix) from error
    seed = data.get("seed") if isinstance(data, dict) else None
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise BenchtopError(
            f"The exam file {path} has no seed.", cause="it needs `seed:` and a whole number ≥ 0.", fix=fix
        )
    return ExamSpec(seed=seed)


def exam_pool() -> tuple[str, ...]:
    """The problems an exam can hold: those a dataset folder can store and that combine with others."""
    from benchtop_data.broken import PROBLEMS  # noqa: PLC0415
    from benchtop_data.broken.problems import ALONE  # noqa: PLC0415

    return tuple(name for name, problem in PROBLEMS.items() if problem.writable and name not in ALONE)


def _found(built: BrokenDataset) -> bool:
    """Whether the doctor finds exactly the planted problems: one finding per planted check, no other."""
    from benchtop_data import Severity, diagnose  # noqa: PLC0415

    report = diagnose(built.dataset, config=built.config)
    flagged = [f.check_id for f in report.findings if f.severity is not Severity.INFO]
    return sorted(flagged) == sorted(p.problem.check_id for p in built.planted)


def _draws(spec: ExamSpec) -> BrokenDataset:
    import numpy as np  # noqa: PLC0415

    from benchtop_data.broken import BrokenDatasetError, broken_dataset  # noqa: PLC0415

    pool = exam_pool()
    rng = np.random.default_rng([spec.seed, _STREAM])
    for _ in range(_MAX_DRAWS):
        names = sorted(str(name) for name in rng.choice(pool, size=PLANTED, replace=False))
        if not TEXT_IDENTIFIED.intersection(names):
            continue
        data_seed = int(rng.integers(2**31))
        try:
            built = broken_dataset(
                *names, n_episodes=spec.episodes, seed=data_seed, needs=("positions", "reference")
            )
        except BrokenDatasetError as error:
            if error.kind != "combination":
                raise
            continue  # these three cannot be planted together: draw again
        if _found(built):
            return built
    msg = f"no exam could be drawn from seed {spec.seed} in {_MAX_DRAWS} draws"  # pragma: no cover
    raise RuntimeError(msg)  # pragma: no cover


def build_exam(spec: ExamSpec) -> BrokenDataset:
    """The exam dataset of a seed, in memory, with what was planted in it."""
    return _draws(spec)


def draw_problems(spec: ExamSpec) -> frozenset[str]:
    """The names of the three problems planted in a seed's exam (the answer key)."""
    return frozenset(planted.problem.name for planted in build_exam(spec).planted)


def write_exam(spec: ExamSpec, out: Path) -> str:
    """Write a seed's exam dataset to a new folder.

    Returns:
        The `benchtop data check` command that checks it with its side files.

    Raises:
        BenchtopError: If the folder exists and is not empty, or LeRobot's writer refuses the data.
    """
    from benchtop_data.writer import write_dataset  # noqa: PLC0415

    built = build_exam(spec)
    # The in-memory label names the planted problems and the data seed: it would travel into the recording
    # log and the annotations file, so the exam is written under a neutral one.
    dataset = replace(built.dataset, source=EXAM_LABEL, path=EXAM_LABEL)
    written = write_dataset(dataset, out, repo_id="local/p2-exam", config=built.config)
    return written.check_command()


def _say_error(error: BenchtopError) -> None:
    """Print a refusal as every Benchtop command does: what happened, the likely cause, the next step."""
    console = make_console(stderr=True)
    glyph = STATUS_GLYPHS["error"] if console.encoding.lower().startswith("utf") else "x"
    console.print(f"[error]{glyph} {escape(error.what)}[/error]", soft_wrap=True)
    if error.cause:
        console.print(f"  {escape(error.cause)}", soft_wrap=True)
    if error.fix:
        console.print(f"  [muted]Next:[/muted] {escape(error.fix)}", soft_wrap=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the exam dataset (`python -m benchtop_lab.checkers.p2_exam --out outputs/exam`).

    Returns:
        0 when written, 2 otherwise.
    """
    parser = argparse.ArgumentParser(
        prog="uv run python -m benchtop_lab.checkers.p2_exam",
        description="Write P2's exam dataset: 20 episodes with three planted problems it does not name.",
    )
    parser.add_argument("--out", type=Path, default=Path(EXAM_DATASET), help="folder to create")
    parser.add_argument("--seed", type=int, help=f"the exam's seed (default: the one in ./{EXAM_FILE})")
    args = parser.parse_args(argv)
    try:
        if args.seed is not None and args.seed < 0:
            raise BenchtopError(
                f"--seed {args.seed} is not a seed.",
                cause="exam seeds are whole numbers ≥ 0.",
                fix="Pass --seed with a whole number ≥ 0.",
            )
        spec = ExamSpec(args.seed) if args.seed is not None else load_exam(Path(EXAM_FILE))
        if args.out.exists():
            raise BenchtopError(
                f"{args.out} already exists.",
                cause="the exam is written to a new folder, so an older draw is never mixed in.",
                fix=f"Delete it first (rm -r {args.out}), or pass another --out.",
            )
        command = write_exam(spec, args.out)
    except BenchtopError as error:
        _say_error(error)
        return 2
    console = make_console()
    glyph = STATUS_GLYPHS["success"] if console.encoding.lower().startswith("utf") else "+"
    console.print(
        f"[success]{glyph}[/success] Wrote the exam dataset to {escape(str(args.out))}: "
        f"{spec.episodes} episodes, three problems planted.",
        soft_wrap=True,
    )
    console.print(
        f"  [muted]Next:[/muted] uv run {escape(command)} --out {escape(str(args.out))}-doctor",
        soft_wrap=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
