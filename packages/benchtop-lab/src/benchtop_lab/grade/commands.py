# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop grade`: grade a project's policies, verify a `results.json`, or grade a folder of submissions.

The command parses options and prints; `benchtop_grade.grading`, `.verify` and `.batch` do the work.
Implementations are imported when the command runs, so `benchtop --help` stays fast.
"""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer
from rich.markup import escape

from benchtop_lab.console import STATUS_GLYPHS, make_console

if TYPE_CHECKING:
    from rich.console import Console

    from benchtop_grade.grading import GradeOptions
    from benchtop_grade.models import Rubric
    from benchtop_grade.policy_spec import GradedPolicy
    from benchtop_grade.scoring import Submission
    from benchtop_lab.checkers import Measurement

__all__ = ["fail", "grade"]

DEFAULT_OUT = Path("outputs") / "benchtop" / "grade"
"""Run folders go in `outputs/benchtop/grade/<project>/` unless `--out` says otherwise."""
INTERRUPTED = 130
DEFAULT_SAMPLE = 5
PRACTICE_NOTE = "a practice run measures no checks; grade without --suites or --episodes to measure them"
"""Why a project's measured checks are missing from a practice run's grade (ADR-057)."""
_ONLY_WITH = {
    "verify": ("--suites", "--episodes", "--out"),
    "batch": ("--submission", "--rename-map", "--sample", "--sample-seed"),
    "grade": ("--sample", "--sample-seed"),
}
"""Options that make no sense in each mode: `--verify`, `--batch`, or a plain grade."""


def _check_combination(*, verify: Path | None, batch: Path | None, used: dict[str, bool]) -> None:
    """Refuse options the chosen mode would silently ignore."""
    if verify is not None and batch is not None:
        fail(
            "--verify and --batch cannot be combined.", cause="Each is its own mode.", fix="Pick one.", code=2
        )
    mode = "verify" if verify is not None else "batch" if batch is not None else "grade"
    ignored = [flag for flag in _ONLY_WITH[mode] if used[flag]]
    if ignored:
        where = {"verify": "with --verify", "batch": "with --batch", "grade": "without --verify"}[mode]
        fail(
            f"{', '.join(ignored)} {'does' if len(ignored) == 1 else 'do'} nothing {where}.",
            cause="The option belongs to another mode of benchtop grade.",
            fix=f"Drop {', '.join(ignored)}, or see benchtop grade --help.",
            code=2,
        )


def fail(what: str, *, cause: str = "", fix: str = "", code: int = 1) -> NoReturn:
    """Print an error (what happened, the likely cause, the next step) to stderr and exit."""
    console = make_console(stderr=True)
    glyph = STATUS_GLYPHS["error"] if console.encoding.lower().startswith("utf") else "x"
    console.print(f"[error]{glyph} {escape(what)}[/error]", soft_wrap=True)
    if cause:
        console.print(f"  {escape(cause)}", soft_wrap=True)
    if fix:
        console.print(f"  [muted]Next:[/muted] {escape(fix)}", soft_wrap=True)
    raise typer.Exit(code)


def _split(values: list[str] | None) -> tuple[str, ...]:
    """`--suites a,b --suites c` → `("a", "b", "c")`."""
    return tuple(part.strip() for value in values or () for part in value.split(",") if part.strip())


def _rename_map(text: str | None) -> dict[str, str] | None:
    if text is None:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in data.items()
    ):
        fail(
            "--rename-map is not a JSON object of strings.",
            cause="It maps the environment's keys to the checkpoint's, as lerobot-eval's --rename_map does.",
            fix="""Pass --rename-map '{"observation.images.front": "observation.images.top"}'.""",
        )
    return data


def _videos_work(console: Console) -> bool:
    """Probe offscreen rendering once; without it, grade without videos and say so."""
    from benchtop_lab.doctor.runner import render_in_subprocess  # noqa: PLC0415

    outcome = render_in_subprocess(os.environ.get("MUJOCO_GL") or None)
    if outcome.ok:
        return True
    console.print(
        f"[warning]{STATUS_GLYPHS['warning']} No episode videos[/warning]: offscreen rendering failed "
        f"({escape(outcome.detail)}). Grading continues without them; `benchtop doctor` shows the fix, "
        "or pass --no-videos to skip this check.",
        soft_wrap=True,
    )
    return False


def _practice_reason(suites: tuple[str, ...], episodes: int | None) -> str:
    parts = []
    if suites:
        parts.append(f"--suites {','.join(suites)}")
    if episodes is not None:
        parts.append(f"--episodes {episodes}")
    return ", ".join(parts)


def _load_policies(
    targets: dict[str, str],
    rubric: Rubric,
    *,
    base: Path,
    device: str,
    rename_map: dict[str, str] | None,
    console: Console,
    untrusted: frozenset[str] = frozenset(),
) -> list[GradedPolicy]:
    """Load each policy; names in `untrusted` (read from a results file) may not run code or download."""
    from benchtop_grade.policy_spec import load_policy  # noqa: PLC0415

    with console.status("Loading policies\N{HORIZONTAL ELLIPSIS}") if console.is_terminal else _nothing():
        return [
            load_policy(
                name,
                target,
                rubric,
                base=base,
                device=device,
                rename_map=rename_map,
                allow_code=name not in untrusted,
                allow_hub=name not in untrusted,
            )
            for name, target in targets.items()
        ]


class _nothing:  # noqa: N801  (a context manager used like `console.status`)
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None


def grade(  # noqa: PLR0917 (Typer passes CLI arguments and options as parameters)
    project: Annotated[
        str | None,
        typer.Argument(
            help="Project to grade: a name such as p3 or p3_first_policy, its folder, or its rubric.yaml.",
            show_default=False,
        ),
    ] = None,
    policy: Annotated[
        list[str] | None,
        typer.Option(
            "--policy",
            "-p",
            help="Policy to grade as NAME=PATH (repeat for comparisons) or just PATH. PATH is a LeRobot "
            "checkpoint folder, recorded actions (.npz), package.module:object, expert, or a Hub id.",
            show_default=False,
        ),
    ] = None,
    submission: Annotated[
        Path | None,
        typer.Option(
            help="Folder with the artifacts, reflections.md and checks.json. Default: the project folder.",
            show_default=False,
        ),
    ] = None,
    suites: Annotated[
        list[str] | None,
        typer.Option(
            "--suites", help="Run only these suites, comma-separated (a practice run).", show_default=False
        ),
    ] = None,
    episodes: Annotated[
        int | None,
        typer.Option(
            help="Episodes per suite instead of the rubric's (a practice run, not official).",
            show_default=False,
        ),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(help="Run folder. Default: outputs/benchtop/grade/<project>.", show_default=False),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option(
            help="Worker processes per suite. Default: usable processors minus one.", show_default=False
        ),
    ] = None,
    device: Annotated[
        str, typer.Option(help="Torch device for checkpoints: cpu, cuda, cuda:N, mps or auto.")
    ] = "cpu",
    rename_map: Annotated[
        str | None,
        typer.Option(
            help="JSON map from environment keys to checkpoint keys (lerobot-eval's --rename_map).",
            show_default=False,
        ),
    ] = None,
    videos: Annotated[
        bool, typer.Option("--videos/--no-videos", help="Film failures and sampled successes for the report.")
    ] = True,
    verify: Annotated[
        Path | None,
        typer.Option(
            help="Check a results.json: task versions, seeds, the grade, and re-run a sample.",
            show_default=False,
        ),
    ] = None,
    sample: Annotated[
        int, typer.Option(help="With --verify: episodes to re-run per suite (0 for none).", min=0)
    ] = DEFAULT_SAMPLE,
    sample_seed: Annotated[
        int | None,
        typer.Option(
            help="With --verify: seed of the sample draw. Default: a fresh random seed, printed.", min=0
        ),
    ] = None,
    batch: Annotated[
        Path | None,
        typer.Option(
            help="Grade every submission folder in this folder (instructors; see the guide).",
            show_default=False,
        ),
    ] = None,
) -> None:
    """Grade a project's policy on held-out exam seeds and write results.json.

    Runs every suite of the project's rubric, evaluates the Pass, Merit and Distinction criteria and prints
    the grade. Rerunning the same command after an interruption resumes. Exit status: 0 when graded (or
    verified, or every submission graded), 1 otherwise, 130 when interrupted.
    """
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415

    console = make_console()
    _check_combination(
        verify=verify,
        batch=batch,
        used={
            "--suites": bool(suites),
            "--episodes": episodes is not None,
            "--out": out is not None,
            "--no-videos": not videos,
            "--submission": submission is not None,
            "--rename-map": rename_map is not None,
            "--sample": sample != DEFAULT_SAMPLE,
            "--sample-seed": sample_seed is not None,
        },
    )
    try:
        if verify is not None:
            _verify(
                console,
                project=project,
                path=verify,
                policy=policy,
                submission=submission,
                device=device,
                rename_map=rename_map,
                sample=sample,
                seed=sample_seed,
                workers=workers,
            )
            return
        if project is None:
            fail(
                "Which project?",
                cause="benchtop grade needs the project whose rubric to run.",
                fix="Run, for example: benchtop grade p3 --policy outputs/act/pretrained_model",
                code=2,
            )
        from benchtop_grade.grading import GradeOptions  # noqa: PLC0415

        options = GradeOptions(
            suites=_split(suites), episodes=episodes, workers=workers, videos=videos, progress=True
        )
        if batch is not None:
            _batch(
                console,
                project=project,
                submissions=batch,
                out=out,
                options=options,
                device=device,
                policy=policy,
            )
            return
        _grade(
            console,
            project=project,
            policy=policy,
            submission=submission,
            out=out,
            options=options,
            device=device,
            rename_map=rename_map,
        )
    except BenchtopError as error:
        fail(error.what, cause=error.cause, fix=error.fix)
    except KeyboardInterrupt:
        console.print()
        console.print(
            f"[warning]{STATUS_GLYPHS['warning']} Stopped.[/warning] Finished episodes are saved; "
            "rerun the same command to resume."
        )
        raise typer.Exit(INTERRUPTED) from None


def _grade(
    console: Console,
    *,
    project: str,
    policy: list[str] | None,
    submission: Path | None,
    out: Path | None,
    options: GradeOptions,
    device: str,
    rename_map: str | None,
) -> None:
    from dataclasses import replace  # noqa: PLC0415

    from benchtop_grade.documents import load_rubric  # noqa: PLC0415
    from benchtop_grade.grading import find_rubric, grade, select_suites  # noqa: PLC0415
    from benchtop_grade.policy_spec import assign_policies, parse_policy_spec  # noqa: PLC0415
    from benchtop_lab.grade.present import print_plan, print_results  # noqa: PLC0415

    rubric_path = find_rubric(project)
    rubric = load_rubric(rubric_path)
    if not rubric.grades_policy:
        _grade_hand_in(
            console,
            project=project,
            rubric=rubric,
            rubric_path=rubric_path,
            policy=policy,
            submission=submission,
            out=out,
            options=options,
        )
        return
    folder = submission or rubric_path.parent
    targets = assign_policies([parse_policy_spec(text) for text in policy or ()], rubric)
    _, official = select_suites(rubric, options.suites, options.episodes)
    run_dir = out or DEFAULT_OUT / (rubric.project if official else f"{rubric.project}-practice")
    print_plan(
        console,
        rubric,
        policies=list(targets.items()),
        run_dir=run_dir,
        official=official,
        reason=_practice_reason(options.suites, options.episodes),
    )
    loaded = _load_policies(
        targets, rubric, base=folder, device=device, rename_map=_rename_map(rename_map), console=console
    )
    if options.videos and not _videos_work(console):
        options = replace(options, videos=False)
    handed_in = _hand_in(console, rubric, rubric_path, folder, run_dir, measure=official)
    outcome = grade(
        rubric,
        rubric_path,
        loaded,
        handed_in,
        run_dir=run_dir,
        options=options,
        console=console,
    )
    command = ["benchtop", "grade", project, "--verify", str(outcome.path)]
    if submission is not None:
        command += ["--submission", str(submission)]
    report = outcome.reports.html if outcome.reports else None
    print_results(
        console, outcome.results, outcome.path, command=_verify_hint(command, policy), report=report
    )


def _verify_hint(command: list[str], policy: list[str] | None) -> str:
    """The verify command, with the `-p` options and PYTHONPATH that code policies need to run again.

    `--verify` runs Python code only when it is named on the command line (ADR-061), so a hint for an
    expert such as `p1.expert:PickLiftFSM` repeats its `-p` option, and the PYTHONPATH it was imported from.
    """
    from benchtop_grade.policy_spec import is_code, parse_policy_spec  # noqa: PLC0415

    code = [text for text in policy or () if is_code(parse_policy_spec(text).target)]
    hint = shlex.join([*command, *(part for text in code for part in ("-p", text))])
    path = os.environ.get("PYTHONPATH")
    return f"PYTHONPATH={shlex.quote(path)} {hint}" if code and path else hint


def _unmeasured(rubric: Rubric) -> Measurement:
    """Every check of the rubric without a value, each saying a practice run does not measure it."""
    from benchtop_lab.checkers import Measured, Measurement  # noqa: PLC0415

    return Measurement(tuple(Measured(check.id, None, PRACTICE_NOTE) for check in rubric.checks))


def _hand_in(
    console: Console, rubric: Rubric, rubric_path: Path, folder: Path, run_dir: Path, *, measure: bool = True
) -> Submission:
    """Read the hand-in; a project with a registered checker has its checks measured, not read (ADR-053).

    The measured values are written to the run folder's `checks.json`; a `checks.json` in the hand-in is then
    ignored, whether the rubric grades policies (P3, ADR-057) or only files (P0). With `measure` false (a
    practice run, which grades nothing official) a project with a checker has no checks at all, only a note
    saying why: its checks are measured only when they count, and a hand-written `checks.json` never counts.
    """
    from dataclasses import replace  # noqa: PLC0415

    from benchtop_grade.submission import CHECKS_FILE, read_submission, write_checks  # noqa: PLC0415
    from benchtop_lab.checkers import checker_for  # noqa: PLC0415
    from benchtop_lab.grade.present import print_measurement  # noqa: PLC0415

    checker = checker_for(rubric.project)
    handed_in = read_submission(folder, rubric, read_checks_file=checker is None)
    if checker is None:
        return handed_in
    if not measure:
        return replace(handed_in, check_notes=_unmeasured(rubric).notes)
    with (
        console.status("Measuring the hand-in\N{HORIZONTAL ELLIPSIS}") if console.is_terminal else _nothing()
    ):
        measurement = checker(rubric_path.parent, folder)
    print_measurement(console, measurement, rubric)
    write_checks(measurement.values, run_dir / CHECKS_FILE)
    return replace(handed_in, checks=measurement.values, check_notes=measurement.notes)


def _require_checks_only_options(rubric: Rubric, options: GradeOptions) -> None:
    """Refuse --suites and --episodes for a rubric with no suites, as the usage error (exit 2) they are."""
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_grade.grading import require_checks_only_options  # noqa: PLC0415

    try:
        require_checks_only_options(rubric, options)
    except BenchtopError as error:
        fail(error.what, cause=error.cause, fix=error.fix, code=2)


def _grade_hand_in(
    console: Console,
    *,
    project: str,
    rubric: Rubric,
    rubric_path: Path,
    policy: list[str] | None,
    submission: Path | None,
    out: Path | None,
    options: GradeOptions,
) -> None:
    """Grade a checks-only rubric (P0, ADR-052): measure the hand-in, write checks.json, grade, report."""
    from benchtop_grade.grading import grade  # noqa: PLC0415
    from benchtop_lab.grade.present import print_plan, print_results  # noqa: PLC0415

    if policy:
        fail(
            f"{rubric.project} grades no policy, so --policy has nothing to grade.",
            cause="Its rubric has no exam suites: the grade comes from the files you hand in.",
            fix=f"Drop --policy and run: benchtop grade {project}",
            code=2,
        )
    _require_checks_only_options(rubric, options)
    folder = submission or rubric_path.parent
    run_dir = out or DEFAULT_OUT / rubric.project
    print_plan(console, rubric, policies=[("hand-in", str(folder))], run_dir=run_dir, official=True)
    handed_in = _hand_in(console, rubric, rubric_path, folder, run_dir)
    outcome = grade(rubric, rubric_path, [], handed_in, run_dir=run_dir, options=options, console=console)
    command = ["benchtop", "grade", project, "--verify", str(outcome.path)]
    if submission is not None:
        command += ["--submission", str(submission)]
    report = outcome.reports.html if outcome.reports else None
    print_results(console, outcome.results, outcome.path, command=shlex.join(command), report=report)


def _verify(
    console: Console,
    *,
    project: str | None,
    path: Path,
    policy: list[str] | None,
    submission: Path | None,
    device: str,
    rename_map: str | None,
    sample: int,
    seed: int | None,
    workers: int | None,
) -> None:
    import numpy as np  # noqa: PLC0415

    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_grade.documents import load_results, load_rubric  # noqa: PLC0415
    from benchtop_grade.grading import find_rubric  # noqa: PLC0415
    from benchtop_grade.policy_spec import assign_policies, parse_policy_spec  # noqa: PLC0415
    from benchtop_grade.verify import policy_targets, verify  # noqa: PLC0415
    from benchtop_lab.grade.present import print_verify  # noqa: PLC0415

    results = load_results(path)
    rubric_path = find_rubric(project if project is not None else results.project)
    rubric = load_rubric(rubric_path)
    folder = submission or rubric_path.parent
    targets = policy_targets(results, folder)
    explicit = assign_policies([parse_policy_spec(text) for text in policy], rubric) if policy else {}
    targets |= explicit
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 2**32)  # type: ignore[operator]
    try:
        policies = _load_policies(
            targets,
            rubric,
            base=folder,
            device=device,
            rename_map=_rename_map(rename_map),
            console=console,
            untrusted=frozenset(targets) - frozenset(explicit),
        )
    except BenchtopError:
        static = verify(results, rubric, rubric_path, {}, sample=0)
        print_verify(console, static, results, path, sample_seed=None, loaded=False)
        raise
    report = verify(
        results,
        rubric,
        rubric_path,
        {p.name: p for p in policies},
        sample=sample,
        seed=seed,
        workers=workers,
        console=console,
    )
    print_verify(console, report, results, path, sample_seed=seed if sample > 0 else None)
    if not report.verified:
        raise typer.Exit(1)


def _batch(
    console: Console,
    *,
    project: str,
    submissions: Path,
    out: Path | None,
    options: GradeOptions,
    device: str,
    policy: list[str] | None,
) -> None:
    from benchtop_grade.batch import SUMMARY_FILE, grade_batch  # noqa: PLC0415
    from benchtop_grade.documents import load_rubric  # noqa: PLC0415
    from benchtop_grade.grading import find_rubric, select_suites  # noqa: PLC0415
    from benchtop_lab.checkers import checker_for  # noqa: PLC0415
    from benchtop_lab.grade.present import print_batch  # noqa: PLC0415

    if policy:
        fail(
            "--batch does not take --policy.",
            cause="Each submission's checkpoint is read from its own policy/ (or policies/<name>/) folder.",
            fix="Drop --policy, or grade one submission with --submission and --policy.",
            code=2,
        )
    rubric_path = find_rubric(project)
    rubric = load_rubric(rubric_path)
    if rubric.grades_policy:
        _, official = select_suites(rubric, options.suites, options.episodes)
    else:
        _require_checks_only_options(rubric, options)
        official = True
    checker = checker_for(rubric.project)

    def measure(folder: Path) -> Measurement:
        assert checker is not None  # noqa: S101  (only passed on when there is a checker)
        # A practice batch counts for nothing, so it measures nothing, as a single practice run (ADR-057).
        return checker(rubric_path.parent, folder) if official else _unmeasured(rubric)

    run_dir = out or DEFAULT_OUT / f"{rubric.project}-batch{'' if official else '-practice'}"

    def started(name: str, index: int, total: int) -> None:
        console.print()
        console.print(f"[accent]{index}/{total}[/accent] {escape(name)}")

    if options.videos and not _videos_work(console):
        from dataclasses import replace  # noqa: PLC0415

        options = replace(options, videos=False)
    entries = grade_batch(
        rubric,
        rubric_path,
        submissions,
        run_dir,
        options=options,
        device=device,
        console=console,
        on_start=started,
        measure=measure if checker is not None else None,
    )
    print_batch(console, entries, run_dir / SUMMARY_FILE)
    if any(entry.level is None for entry in entries):
        raise typer.Exit(1)
