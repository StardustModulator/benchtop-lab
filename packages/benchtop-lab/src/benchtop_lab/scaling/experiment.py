# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Run P3's scaling experiment: record, train and practice-grade the chapter 2 MLP recipe at several sizes.

Each size runs the three commands chapter 7 shows (`benchtop demo`, `lerobot-train`, `benchtop grade
--suites practice`; see `benchtop_lab.scaling.commands`), printed before they run, with the size in every
path. A size whose prediction is missing from `reflections.md` is refused before anything runs, and the
prediction is read again just before its grade starts and stored with the time. Finished work is reused: a
complete dataset or checkpoint is not rebuilt, a size already in `outputs/scaling.json` whose files still bear
it out (`benchtop_lab.scaling.evidence.check_run`) is not graded again, and a grade found on disk with no
entry (typed by hand, or a record that was deleted) is recorded as it is, not run again, so a prediction read
after it does not count. An interrupted run continues where it stopped. After every size the record and the
plot are rewritten.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import write_text_atomic
from benchtop_lab.scaling.commands import (
    PRACTICE_EPISODES,
    SCALING_DIR,
    Command,
    Recipe,
    Runner,
    SizePlan,
    demo_command,
    grade_command,
    plan_for,
    subprocess_runner,
    train_command,
)
from benchtop_lab.scaling.evidence import (
    check_run,
    checkpoint_facts,
    dataset_size,
    inside,
    measured_run,
    practice_suite,
    training_problem,
)
from benchtop_lab.scaling.plot import scaling_svg
from benchtop_lab.scaling.record import (
    PREDICTION_SECTION,
    RECORD,
    ScalingRecord,
    ScalingRun,
    parse_predictions,
    read_record,
    utc_now,
    write_record,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import datetime

    from benchtop_grade.models import Suite

__all__ = ["BASELINE", "DEFAULT_SIZES", "PLOT", "run_experiment"]

DEFAULT_SIZES: Final = (25, 50, 100)
BASELINE: Final = "outputs/train/mlp/checkpoints/last/pretrained_model"
"""Chapter 2's MLP (trained on chapter 1's 400 demonstrations): the experiment's largest point."""
PLOT: Final = "outputs/scaling.svg"
_TRAIN_FINISHED: Final = "model.safetensors"


def _missing_prediction(size: int) -> BenchtopError:
    return BenchtopError(
        f"reflections.md has no prediction for {size} demonstrations.",
        cause=f"Every size needs its prediction in the {PREDICTION_SECTION} section before it runs.",
        fix=(
            f"Add the line `- {size} demonstrations: <successes> of {PRACTICE_EPISODES}` under "
            f"`## {PREDICTION_SECTION}` in reflections.md, then run the script again."
        ),
    )


def _predictions(project: Path) -> dict[int, int]:
    path = project / "reflections.md"
    if not path.is_file():
        raise BenchtopError(
            f"There is no reflections.md in {project}.",
            cause="The predictions are written before the experiment runs (chapter 7).",
            fix="Copy starter/reflections.md to the project folder and write your scaling_prediction first.",
        )
    return parse_predictions(path.read_text(encoding="utf-8"), episodes=PRACTICE_EPISODES)


def _run(command: Command, project: Path, runner: Runner, say: Callable[[str], None]) -> None:
    say(f"$ {command.shown}")
    status = runner(command, project)
    if status != 0:
        raise BenchtopError(
            f"`{command.shown}` failed with exit status {status}.",
            cause="Its own message above says why (a missing dataset, a full disk, an interrupted run).",
            fix="Fix that, then run the scaling script again: finished sizes are kept.",
        )


def _ensure_dataset(
    project: Path, plan: SizePlan, recipe: Recipe, runner: Runner, say: Callable[[str], None]
) -> None:
    folder = project / plan.dataset
    try:
        size = dataset_size(folder)
    except ValueError:
        size = None
    if size is not None and size[0] == plan.demonstrations:
        say(f"Reusing {plan.dataset} ({size[0]} demonstrations).")
        return
    if folder.exists():
        raise BenchtopError(
            f"{plan.dataset} exists but is not a dataset of {plan.demonstrations} demonstrations.",
            cause="An earlier recording was interrupted or used another size.",
            fix=f"Delete it (rm -rf {plan.dataset}) and run the scaling script again.",
        )
    _run(demo_command(plan, recipe), project, runner, say)


def _ensure_checkpoint(
    project: Path, plan: SizePlan, recipe: Recipe, runner: Runner, say: Callable[[str], None]
) -> None:
    if (project / plan.checkpoint / _TRAIN_FINISHED).is_file():
        # Checked before its 30-episode grade, not after: a checkpoint trained another way never counts.
        problem = training_problem(project, plan.checkpoint, plan.demonstrations, recipe)
        if problem is not None:
            raise BenchtopError(
                f"{plan.checkpoint} cannot be reused for {plan.demonstrations} demonstrations: {problem}.",
                cause="That folder was trained by another run, with another recipe or dataset.",
                fix=f"Delete it (rm -rf {plan.train_dir}) and run the scaling script again.",
            )
        say(f"Reusing {plan.checkpoint}.")
        return
    if (project / plan.train_dir).exists():
        raise BenchtopError(
            f"{plan.train_dir} exists but holds no finished checkpoint.",
            cause="An earlier training run was interrupted (lerobot-train will not reuse a folder).",
            fix=f"Delete it (rm -rf {plan.train_dir}) and run the scaling script again.",
        )
    _run(train_command(plan, recipe), project, runner, say)


def _baseline_plan(project: Path, baseline: str, say: Callable[[str], None]) -> SizePlan | None:
    checkpoint = project / baseline
    if not (checkpoint / _TRAIN_FINISHED).is_file():
        say(f"No finished checkpoint at {baseline} (chapter 2 trains it), so it adds no point.")
        return None
    try:
        facts = checkpoint_facts(checkpoint)
        folder = inside(project, facts.dataset)
        size = dataset_size(folder) if folder is not None else None
    except ValueError as error:
        say(f"{baseline} adds no point: {error}.")
        return None
    if size is None:
        say(
            f"{baseline} adds no point: the dataset it was trained on ({facts.dataset}) is not a dataset "
            "inside this folder."
        )
        return None
    return SizePlan(
        demonstrations=size[0],
        dataset=facts.dataset,
        repo_id="",
        train_dir=str(Path(baseline).parents[2]),
        checkpoint=baseline,
        grade_dir=f"{SCALING_DIR}/grade-{size[0]}",
        trained_here=False,
    )


def _dry_runner(command: Command, project: Path) -> int:
    return 0


def _plans(
    project: Path, ordered: list[int], baseline: str | None, say: Callable[[str], None]
) -> list[SizePlan]:
    plans = [plan_for(size) for size in ordered]
    extra = _baseline_plan(project, baseline, say) if baseline else None
    if extra is not None and extra.demonstrations not in ordered:
        plans.append(extra)
    return plans


def _prediction_now(project: Path, plan: SizePlan, clock: Callable[[], datetime]) -> tuple[int, datetime]:
    current = _predictions(project)
    if plan.demonstrations not in current:
        raise _missing_prediction(plan.demonstrations)
    return current[plan.demonstrations], clock()


def run_experiment(
    project: Path,
    sizes: Sequence[int] = DEFAULT_SIZES,
    *,
    recipe: Recipe | None = None,
    baseline: str | None = BASELINE,
    runner: Runner = subprocess_runner,
    say: Callable[[str], None] = print,
    clock: Callable[[], datetime] = utc_now,
    dry_run: bool = False,
) -> ScalingRecord:
    """Run the experiment for every size and write `outputs/scaling.json` and `outputs/scaling.svg`.

    Args:
        project: The project folder (holds `rubric.yaml` and `reflections.md`).
        sizes: Dataset sizes to record, train and grade, each predicted in `reflections.md`.
        recipe: The training recipe; chapter 2's by default.
        baseline: A finished checkpoint (chapter 2's) to practice-grade as one more, unpredicted, point;
            `None`, a missing checkpoint or one trained on a dataset outside `project` adds nothing.
        runner: Runs one command; the default runs it as a subprocess.
        say: Prints one line of progress.
        clock: The time a prediction is read (tests pass a fixed clock).
        dry_run: Check the predictions and print the commands that would run, but run and write nothing.

    Returns:
        The record as written (with `dry_run`, the record as it already was).

    Raises:
        BenchtopError: If a size has no prediction, a command fails, or a folder is in the way.
    """
    recipe = recipe or Recipe()
    ordered = sorted(set(sizes))
    if not ordered or ordered[0] < 1:
        raise BenchtopError(
            f"The sizes {list(sizes)} are not a list of positive numbers of demonstrations.",
            cause="The --sizes option was empty or held zero.",
            fix="Run the script with --sizes 25 50 100.",
        )
    predictions = _predictions(project)
    missing = [size for size in ordered if size not in predictions]
    if missing:
        raise _missing_prediction(missing[0])
    record_path = project / RECORD
    record = read_record(record_path) or ScalingRecord()
    expected = practice_suite(project)
    run_command = _dry_runner if dry_run else runner
    for plan in _plans(project, ordered, baseline, say):
        say(f"\n{plan.demonstrations:,} demonstrations")
        done = record.run_for(plan.demonstrations)
        if (
            done is not None
            and done.checkpoint == plan.checkpoint
            and check_run(project, done, expected, recipe).problem is None
        ):
            say(f"Already graded: {done.successes} of {done.episodes} (kept, with its prediction).")
            continue
        prediction: int | None = None
        predicted_at: datetime | None = None
        if plan.trained_here:
            _ensure_dataset(project, plan, recipe, run_command, say)
            _ensure_checkpoint(project, plan, recipe, run_command, say)
            prediction, predicted_at = _prediction_now(project, plan, clock)
            say(f"Prediction read from reflections.md: {prediction} of {PRACTICE_EPISODES}.")
        if (project / plan.results).is_file():
            _say_found(plan, say)
        else:
            _run(grade_command(plan, recipe), project, run_command, say)
        if dry_run:
            continue
        run = _measured(
            project, plan, predicted=(prediction, predicted_at), expected=expected, recipe=recipe, say=say
        )
        if run is None:
            continue
        record = record.with_run(run)
        write_record(record, record_path)
        _write_plot(record, project / PLOT)
        say(f"Graded: {run.successes} of {run.episodes}, 95% interval [{run.low:.2f}, {run.high:.2f}].")
    if dry_run:
        say("\nDry run: nothing was run or written.")
        return record
    write_record(record, record_path)
    _write_plot(record, project / PLOT)
    say(f"\nWrote {RECORD} and {PLOT}.")
    return record


def _write_plot(record: ScalingRecord, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(scaling_svg(record), path)


def _say_found(plan: SizePlan, say: Callable[[str], None]) -> None:
    if plan.trained_here:
        say(
            f"Found {plan.results}, graded before this prediction was read: recorded as it is, so it counts "
            f"as a size but not as predicted. To have the prediction count, delete {plan.grade_dir} and run "
            "the script again."
        )
    else:
        say(f"Found {plan.results}: recorded as it is.")


def _measured(
    project: Path,
    plan: SizePlan,
    *,
    predicted: tuple[int | None, datetime | None],
    expected: Suite,
    recipe: Recipe,
    say: Callable[[str], None],
) -> ScalingRun | None:
    """The size's record entry, checked against its files; `None` for a baseline that does not count."""
    try:
        run = measured_run(project, plan, *predicted)
    except ValueError as error:
        raise BenchtopError(
            f"Could not read what {plan.demonstrations} demonstrations produced: {error}.",
            cause="A file of the dataset, the checkpoint or the grade is missing or damaged.",
            fix="Check the folder named above, delete it if it is broken, and run the script again.",
        ) from error
    problem = check_run(project, run, expected, recipe).problem
    if problem is None:
        return run
    if not plan.trained_here:
        say(f"{plan.checkpoint} adds no point: {problem}.")
        return None
    raise BenchtopError(
        f"{plan.demonstrations:,} demonstrations do not count: {problem}.",
        cause=(
            "The files in its folders are not this size's chapter 7 run: another checkpoint or recipe, "
            "an edited rubric, or a grade that stopped early."
        ),
        fix=f"Delete {plan.grade_dir} (and {plan.train_dir} if it was trained differently), then run the "
        "scaling script again.",
    )
