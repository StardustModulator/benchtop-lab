# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop data check` and `benchtop data broken` (PLAN §8, ADR-041).

`check` runs the dataset doctor on a local folder or a Hub dataset, prints the findings, writes
`doctor-report.json` and `doctor-report.md` with `--out`, and sets the exit status for CI: 0 when the dataset
passes the gate (`--fail-on`, `--min-score`), 1 when it does not, 2 when it could not be checked.
`broken` writes a synthetic dataset with known problems planted in it (`benchtop_data.broken`) to practise on.
The work is imported when a command runs, so `benchtop --help` stays fast.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, cast

import typer
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from benchtop_lab.completion import complete_check, complete_fail_on, complete_problem
from benchtop_lab.console import STATUS_GLYPHS, make_console
from benchtop_lab.errors import fail

if TYPE_CHECKING:
    from rich.console import Console

    from benchtop_data import DoctorConfig, DoctorReport
    from benchtop_lab.data.workspace import RecordedArea

__all__ = ["REPORT_JSON", "REPORT_MARKDOWN", "broken", "check", "data_app", "with_recorded_area"]

REPORT_JSON: Final = "doctor-report.json"
REPORT_MARKDOWN: Final = "doctor-report.md"
_FAIL_ON: Final = ("error", "warning", "never")

data_app = typer.Typer(
    name="data",
    help="Check LeRobot datasets with the dataset doctor, and make broken ones to practise on.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


def _split(values: list[str] | None) -> tuple[str, ...]:
    """`--only D1,D2 --only D5` → `("D1", "D2", "D5")`, upper-cased."""
    return tuple(part.strip().upper() for value in values or () for part in value.split(",") if part.strip())


def _config(path: Path | None) -> DoctorConfig:
    from pydantic import ValidationError  # noqa: PLC0415

    from benchtop_data import DoctorConfig  # noqa: PLC0415

    if path is None:
        return DoctorConfig()
    try:
        return DoctorConfig.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError as error:
        fail(
            f"Cannot read the doctor settings file {path}.",
            cause=str(error.strerror or error),
            fix="Pass an existing JSON file with --config, or drop --config to use the default thresholds.",
            code=2,
        )
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "the file"
        fail(
            f"The doctor settings in {path} are not valid.",
            cause=f"{where}: {first['msg']} ({error.error_count()} problem(s) in total).",
            fix='Compare with the defaults: python -c "from benchtop_data import DoctorConfig; '
            'print(DoctorConfig().model_dump_json(indent=2))"',
            code=2,
        )


def with_recorded_area(
    config: DoctorConfig, dataset: str, annotations: Path | None, config_file: Path | None
) -> tuple[DoctorConfig, list[str]]:
    """Use a simulated recording's demonstration region as D11's area, unless one was given."""
    from benchtop_data.annotations import load_annotations  # noqa: PLC0415
    from benchtop_data.config import CoverageConfig  # noqa: PLC0415
    from benchtop_lab.data.workspace import recorded_area  # noqa: PLC0415

    root = Path(dataset)
    if config.coverage.area is not None or not root.is_dir():
        return config, []
    recorded: RecordedArea | None = recorded_area(root)
    if recorded is None:
        return config, []
    if annotations is not None and load_annotations(annotations).workspace is not None:
        return config, []
    if recorded.area is None:
        return config, [f"D11 has no area to judge coverage against: {recorded.note}."]
    where = f"the {recorded.task} task's in_distribution region"
    note = f"D11 judges coverage of {where} (from meta/benchtop/recording.json)."
    if config_file is not None:
        note += " Set coverage.area in --config to use another."
    coverage = CoverageConfig.model_validate({**config.coverage.model_dump(), "area": recorded.area})
    return config.model_copy(update={"coverage": coverage}), [note]


@data_app.command()
def check(  # noqa: PLR0917  (Typer: one parameter per option)
    dataset: Annotated[
        str,
        typer.Argument(
            help="A LeRobot dataset folder, or a Hugging Face Hub dataset id such as user/so101_pick.",
            show_default=False,
            metavar="DATASET",
        ),
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            help=f"Folder to write {REPORT_JSON} and {REPORT_MARKDOWN} to (created if needed).",
            show_default=False,
        ),
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the report as JSON instead of the summary (for CI).")
    ] = False,
    markdown: Annotated[
        bool, typer.Option("--markdown", help="Print the report as Markdown instead of the summary.")
    ] = False,
    fail_on: Annotated[
        str,
        typer.Option(
            autocompletion=complete_fail_on,
            help="Exit with status 1 when there are findings this serious: error, warning or never.",
            metavar="LEVEL",
        ),
    ] = "error",
    min_score: Annotated[
        int | None,
        typer.Option(help="Also exit with status 1 when the score is below this (0 to 100).", min=0, max=100),
    ] = None,
    only: Annotated[
        list[str] | None,
        typer.Option(
            autocompletion=complete_check,
            help="Run only these checks, e.g. --only D1,D2 (repeatable).",
            show_default=False,
        ),
    ] = None,
    skip: Annotated[
        list[str] | None,
        typer.Option(
            autocompletion=complete_check,
            help="Leave these checks out, e.g. --skip D13,D14,D15 (repeatable).",
            show_default=False,
        ),
    ] = None,
    annotations: Annotated[
        Path | None,
        typer.Option(
            help="Annotations file: success labels (D9) and object start positions and area (D11).",
            show_default=False,
        ),
    ] = None,
    calibration_reference: Annotated[
        Path | None,
        typer.Option(
            help="Calibration fingerprint of the same arm to compare with (D17).", show_default=False
        ),
    ] = None,
    video: Annotated[
        bool,
        typer.Option(
            "--video", help="Decode the camera videos so D13-D15 run (slower; Hub videos are downloaded)."
        ),
    ] = False,
    config: Annotated[
        Path | None,
        typer.Option(help="JSON file of doctor thresholds (a DoctorConfig).", show_default=False),
    ] = None,
    revision: Annotated[
        str | None,
        typer.Option(help="Hub branch, tag or commit (Hub datasets only).", show_default=False),
    ] = None,
) -> None:
    """Run the dataset doctor on a LeRobot dataset and report what would hurt a policy trained on it.

    Reads the dataset without changing it. Use --out to save doctor-report.json and doctor-report.md.

    Exit status: 0 when the dataset passes --fail-on and --min-score, 1 when it does not,
    2 when it could not be checked.
    """
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_data import diagnose  # noqa: PLC0415
    from benchtop_lab.data.render import Gate, print_report, print_verdict  # noqa: PLC0415

    fail_on = fail_on.strip().lower()
    if fail_on not in _FAIL_ON:
        fail(
            f"--fail-on {fail_on} is not a level.",
            cause="it names the least serious finding that fails the run, and only three levels exist.",
            fix="Use --fail-on error (the default), --fail-on warning or --fail-on never.",
            code=2,
        )
    if json_output and markdown:
        fail(
            "--json and --markdown both ask for the whole report on standard output.",
            cause="one output can hold one format.",
            fix="Choose one, or use --out DIR to save both files.",
            code=2,
        )
    settings = _config(config)
    console = make_console(stderr=json_output or markdown)
    try:
        settings, notes = with_recorded_area(settings, dataset, annotations, config)
        with _status(console, f"Examining {dataset}"):
            report = diagnose(
                dataset,
                config=settings,
                only=_split(only) or None,
                skip=_split(skip),
                revision=revision,
                annotations=annotations,
                video=video,
                calibration_reference=calibration_reference,
            )
    except BenchtopError as error:
        fail(error.what, cause=error.cause, fix=error.fix, code=2)
    gate = Gate(cast("Literal['error', 'warning', 'never']", fail_on), min_score)
    if out is not None:
        report, written = _write(report, out)
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    elif markdown:
        from benchtop_data.markdown import render_markdown  # noqa: PLC0415

        typer.echo(render_markdown(report), nl=False)
    if json_output or markdown:
        # the report is on standard output; the notes and the verdict (why the run fails) go to standard error
        print_verdict(report, console, gate=gate, notes=notes)
    else:
        print_report(report, console, gate=gate, notes=notes)
    if out is not None:
        console.print(f"[muted]Report:[/muted]   {escape(str(written[1]))}", soft_wrap=True)
        console.print(f"[muted]JSON:[/muted]     {escape(str(written[0]))}", soft_wrap=True)
        if written[2] is not None:
            console.print(f"[muted]Figure:[/muted]   {escape(str(written[2]))}", soft_wrap=True)
    raise typer.Exit(1 if gate.reasons(report) else 0)


def _status(console: Console, message: str) -> AbstractContextManager[object]:
    """A spinner on an interactive terminal; nothing otherwise (CI logs stay clean)."""
    if console.is_terminal and not console.no_color:
        return console.status(escape(message) + "\N{HORIZONTAL ELLIPSIS}")
    return nullcontext()


def _write(report: DoctorReport, out: Path) -> tuple[DoctorReport, tuple[Path, Path, Path | None]]:
    """Save the figure, then the report (which lists the figure) as JSON and Markdown."""
    from benchtop_data.figures import POINTS_FIGURE, points_figure  # noqa: PLC0415
    from benchtop_data.markdown import render_markdown  # noqa: PLC0415
    from benchtop_data.models import Plot  # noqa: PLC0415

    figure = points_figure(report)
    figure_path = out / POINTS_FIGURE if figure is not None else None
    if figure is not None:
        plot = Plot(
            title="Points lost per check",
            path=POINTS_FIGURE,
            alt="Bar chart of the points of the 100 that each check cost, with its status: the same "
            "numbers as the Points lost column of the checks table.",
        )
        report = report.model_validate(
            {**report.model_dump(), "plots": [*report.model_dump()["plots"], plot]}
        )
    try:
        out.mkdir(parents=True, exist_ok=True)
        json_path, markdown_path = out / REPORT_JSON, out / REPORT_MARKDOWN
        if figure_path is not None and figure is not None:
            figure_path.write_text(figure, encoding="utf-8")
        json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        markdown_path.write_text(render_markdown(report), encoding="utf-8")
    except OSError as error:
        fail(
            f"Cannot write the report to {out}.",
            cause=str(error.strerror or error),
            fix="Choose a folder you can write to with --out.",
            code=2,
        )
    return report, (json_path, markdown_path, figure_path)


@data_app.command()
def broken(
    problems: Annotated[
        list[str] | None,
        typer.Argument(
            autocompletion=complete_problem,
            help="Problems to plant (see --list); none gives a clean dataset.",
            show_default=False,
            metavar="[PROBLEM]...",
        ),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(help="Folder to write the dataset to; it must not exist yet.", show_default=False),
    ] = None,
    episodes: Annotated[int, typer.Option(help="Episodes in the dataset.", min=10, max=500)] = 20,
    seed: Annotated[int, typer.Option(help="Seed: the same problems and seed give the same dataset.")] = 0,
    list_problems: Annotated[
        bool, typer.Option("--list", help="List the problems that can be planted, then exit.")
    ] = False,
) -> None:
    """Write a synthetic SO-101 dataset with known problems planted in it, to practise the doctor on.

    Each problem is found by exactly one check: plant some, then find them with benchtop data check.

    Exit status: 0 when written, 2 otherwise.
    """
    from benchtop_data.broken import PROBLEMS  # noqa: PLC0415

    console = make_console()
    if list_problems:
        _print_problems(console)
        raise typer.Exit
    if out is None:
        fail(
            "No folder to write the dataset to.",
            cause="benchtop data broken writes a LeRobot dataset folder.",
            fix="Add --out, for example: benchtop data broken idle-start --out bad_demo "
            "(or --list to see the problems).",
            code=2,
        )
    names = tuple(problems or ())
    memory_only = [name for name in names if name in PROBLEMS and not PROBLEMS[name].writable]
    if memory_only:
        fail(
            f"{memory_only[0]} cannot be written to a dataset folder.",
            cause="LeRobot's writer re-stamps frames and this command writes no camera videos, so it exists "
            "in memory only.",
            fix="Use it from Python (benchtop_data.broken.broken_dataset), or choose a problem marked "
            "'folder' in: benchtop data broken --list",
            code=2,
        )
    _write_broken(names, out, episodes, seed, console)


def _write_broken(names: tuple[str, ...], out: Path, episodes: int, seed: int, console: Console) -> None:

    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_data.broken import BrokenDatasetError, broken_dataset  # noqa: PLC0415
    from benchtop_data.writer import write_dataset  # noqa: PLC0415

    try:
        built = broken_dataset(*names, n_episodes=episodes, seed=seed)
    except BrokenDatasetError as error:
        if error.kind == "unknown":
            fail(
                "No such problem.",
                cause=str(error),
                fix="See the problems with: benchtop data broken --list",
                code=2,
            )
        if error.kind == "episodes":
            fail(
                f"{episodes} episodes are too few for these problems.",
                cause="each problem needs its own episodes, and most episodes must stay clean.",
                fix=f"Use --episodes {error.needed} (or plant fewer problems).",
                code=2,
            )
        fail(
            "These problems cannot be planted together.",
            cause=str(error),
            fix="Name each problem once, then plant clashing ones in separate datasets; "
            "see the problems with: benchtop data broken --list",
            code=2,
        )
    try:
        with _status(console, f"Writing {out}"):
            written = write_dataset(built.dataset, out, config=built.config)
    except BenchtopError as error:
        fail(error.what, cause=error.cause, fix=error.fix, code=2)
    glyph = STATUS_GLYPHS["success"] if console.encoding.lower().startswith("utf") else "+"
    console.print(
        f"[success]{glyph}[/success] Wrote {episodes} episodes to {escape(str(out))}"
        + (f" with {len(names)} planted problem{'s' if len(names) != 1 else ''}." if names else " (clean)."),
        soft_wrap=True,
    )
    console.print("[muted]Next:[/muted] " + escape(written.check_command()), soft_wrap=True)


def _print_problems(console: Console) -> None:

    from benchtop_data.broken import PROBLEMS  # noqa: PLC0415

    table = Table(header_style="accent", pad_edge=False, box=None)
    table.add_column("Problem", no_wrap=True)
    table.add_column("Check", no_wrap=True)
    table.add_column("Severity", no_wrap=True)
    table.add_column("Where", no_wrap=True)
    table.add_column("What was done", overflow="fold")
    for problem in PROBLEMS.values():
        table.add_row(
            problem.name,
            problem.check_id,
            Text(problem.severity.value, style=problem.severity.value),
            "folder" if problem.writable else "memory",
            problem.summary,
        )
    console.print(table)
    console.print(
        "[muted]folder: benchtop data broken can write it; memory: Python only "
        "(benchtop_data.broken.broken_dataset).[/muted]",
        soft_wrap=True,
    )
