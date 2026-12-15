# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `benchtop` command-line interface.

This module owns the application object, the global options and the thin command functions. Commands import
their implementation when they run, so `benchtop --help` stays fast (PLAN §11).
"""

import json
import os
from typing import Annotated

import typer

from benchtop_lab import __version__
from benchtop_lab.clinic.commands import clinic_app
from benchtop_lab.console import configure_help_output, make_console
from benchtop_lab.data.commands import data_app
from benchtop_lab.demo.commands import demo
from benchtop_lab.envs.commands import envs_app
from benchtop_lab.errors import unexpected_errors
from benchtop_lab.grade.commands import grade
from benchtop_lab.helptext import BenchtopGroup
from benchtop_lab.real.commands import real_app
from benchtop_lab.report.commands import report
from benchtop_lab.teleop.commands import teleop

__all__ = ["app", "main"]

app = typer.Typer(
    name="benchtop",
    help="Benchtop Lab: graded, sim-first robot-learning projects for the SO-101 arm.",
    cls=BenchtopGroup,
    no_args_is_help=True,
    add_completion=True,
    pretty_exceptions_show_locals=False,
)

app.add_typer(envs_app)
app.add_typer(data_app)
app.add_typer(clinic_app)
app.add_typer(real_app)
app.command()(demo)
app.command()(teleop)
app.command()(grade)
app.command()(report)


def _print_version(value: bool) -> None:
    if value:
        make_console().print(f"[accent]benchtop[/accent] {__version__}")
        raise typer.Exit


@app.callback()
def root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            help="Print the Benchtop Lab version and exit.",
            callback=_print_version,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Benchtop Lab: graded, sim-first robot-learning projects for the SO-101 arm.

    Run `benchtop COMMAND --help` for help on a command.
    """


@app.command()
def doctor(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print the full report (checks and environment fingerprint) as JSON."),
    ] = False,
) -> None:
    """Check that this machine can run Benchtop Lab, and show how to fix what cannot.

    Exits with status 1 when a required check fails (Python, disk space, MuJoCo, offscreen rendering, LeRobot,
    PyTorch); warnings and optional checks never change the exit status.
    """
    from benchtop_lab.doctor import print_report, run_checks  # noqa: PLC0415  (lazy: keeps --help fast)
    from benchtop_lab.doctor.report import is_unicode  # noqa: PLC0415

    console = make_console()
    unicode = is_unicode(console)
    if json_output or not console.is_terminal or console.no_color or not unicode:
        report = run_checks()
    else:
        with console.status("Checking this machine\N{HORIZONTAL ELLIPSIS}"):
            report = run_checks()
    if json_output:
        text = report.model_dump_json(indent=2)
        # A stream that cannot encode Unicode gets JSON's ASCII escapes: still valid JSON, and the same data.
        typer.echo(text if unicode else json.dumps(json.loads(text), indent=2, ensure_ascii=True))
    else:
        print_report(report, console)
    raise typer.Exit(report.exit_code)


def main() -> None:
    """Entry point for the `benchtop` console script and `python -m benchtop_lab`."""
    configure_help_output(os.environ)
    with unexpected_errors(os.environ):
        app(prog_name="benchtop")
