# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop real`: tools for a real SO-101 (PLAN §9).

`calib-check` compares the leader's and the follower's calibrations; `eval` logs a real evaluation on the grid
mat (`benchtop_lab.real.evaluate`; it never touches the arm); `mat` writes that printable mat
(`benchtop_lab.real.mat`). Read-only by default: without `--allow-motion` nothing is written to either arm.
Exit status 0 when every joint passes, 1 when one fails, 2 when the check could not run or was stopped.
`--rehearse` walks through the same procedure with two simulated arms, for learners without hardware.
"""

from __future__ import annotations

import time
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final

import typer

from benchtop_lab.console import make_console
from benchtop_lab.grade.commands import fail
from benchtop_lab.real.evaluate import evaluate
from benchtop_lab.real.mat import mat

if TYPE_CHECKING:
    from collections.abc import Callable

    from rich.console import Console

    from benchtop_real.calib import CheckSettings, Operator

__all__ = ["REPORT_JSON", "REPORT_MARKDOWN", "calib_check", "prepare_out", "real_app"]

REPORT_JSON: Final = "calib-check.json"
REPORT_MARKDOWN: Final = "calib-check.md"
DEFAULT_OUT: Final = Path("outputs/benchtop/real/calib-check")

real_app = typer.Typer(
    name="real",
    help="Tools for a real SO-101: check the arms' calibrations (read-only by default), print the grid mat "
    "and log a real evaluation on it.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


def _require(value: str | None, flag: str) -> str:
    if value is None or not value.strip():
        fail(
            f"{flag} is required.",
            cause="The check reads a real follower and leader; it needs each arm's port and calibration id.",
            fix="Find the ports with lerobot-find-port, then pass --follower-port, --follower-id, "
            "--leader-port and --leader-id; or practise without an arm: benchtop real calib-check --rehearse",
            code=2,
        )
    return value


@real_app.command("calib-check")
def calib_check(  # noqa: PLR0917  (a command's options)
    follower_port: Annotated[
        str | None, typer.Option(help="The follower's serial port, e.g. /dev/ttyACM0 (lerobot-find-port).")
    ] = None,
    follower_id: Annotated[str | None, typer.Option(help="The id the follower was calibrated with.")] = None,
    leader_port: Annotated[
        str | None, typer.Option(help="The leader's serial port, e.g. /dev/ttyACM1.")
    ] = None,
    leader_id: Annotated[str | None, typer.Option(help="The id the leader was calibrated with.")] = None,
    follower_calibration_dir: Annotated[
        Path | None,
        typer.Option(help="Folder of the follower's calibration file (LeRobot's default if unset)."),
    ] = None,
    leader_calibration_dir: Annotated[
        Path | None,
        typer.Option(help="Folder of the leader's calibration file (LeRobot's default if unset)."),
    ] = None,
    allow_motion: Annotated[
        bool,
        typer.Option(
            "--allow-motion",
            help="Active check: the follower drives itself slowly into each pose and you match the "
            "leader to it. Shows a safety checklist first. Without it nothing moves and nothing is written "
            "to either arm.",
        ),
    ] = False,
    rehearse: Annotated[
        bool, typer.Option("--rehearse", help="Practise with two simulated arms (no hardware is touched).")
    ] = False,
    seed: Annotated[int, typer.Option(help="Seed of a rehearsal's reading noise and hand error.")] = 0,
    threshold: Annotated[
        float, typer.Option(min=0.1, help="Largest offset an arm joint may show and pass, in degrees.")
    ] = 3.0,
    gripper_threshold: Annotated[
        float, typer.Option(min=0.1, help="Largest gripper offset that passes, in points of opening (0–100).")
    ] = 5.0,
    out: Annotated[
        Path, typer.Option(help=f"Folder for {REPORT_JSON} and {REPORT_MARKDOWN}.", file_okay=False)
    ] = DEFAULT_OUT,
) -> None:
    """Compare the leader's and the follower's calibrations, joint by joint.

    You put both arms in seven reference poses; the check reads them in each and reports the follower's
    reading minus the leader's (the offset). A joint passes while its largest offset stays below the threshold
    (3° by default; P8 asks for under 3° on every joint).

    Examples:
        benchtop real calib-check --rehearse

        benchtop real calib-check --follower-port /dev/ttyACM0 --follower-id my_follower
        --leader-port /dev/ttyACM1 --leader-id my_leader
    """
    from benchtop_core.compat import connect_so101  # noqa: PLC0415  (lazy: keeps --help fast)
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_lab.real.terminal import TerminalOperator, print_report  # noqa: PLC0415
    from benchtop_real.calib import (  # noqa: PLC0415
        CheckSettings,
        RehearsalOperator,
        Thresholds,
        open_rehearsal,
        render_markdown,
        run_calib_check,
    )

    console = make_console()
    if not rehearse:  # every argument checked before any port opens
        ports = {
            "follower": (_require(follower_port, "--follower-port"), _require(follower_id, "--follower-id")),
            "leader": (_require(leader_port, "--leader-port"), _require(leader_id, "--leader-id")),
        }
    prepare_out(out)
    operator: Operator = TerminalOperator(console)
    settings = CheckSettings(thresholds=Thresholds(degrees=threshold, gripper=gripper_threshold))
    sleep: Callable[[float], None] = time.sleep
    try:
        with ExitStack() as arms:
            if rehearse:
                follower, leader, rehearsal = open_rehearsal(
                    out / "rehearsal-calibration", allow_motion=allow_motion, seed=seed
                )
                arms.callback(leader.close)
                arms.callback(follower.close)
                operator = RehearsalOperator(operator, rehearsal)
                sleep = _no_wait
            else:
                follower = connect_so101(
                    "follower",
                    *ports["follower"],
                    calibration_dir=follower_calibration_dir,
                    allow_motion=allow_motion,
                )
                arms.callback(follower.close)
                leader = connect_so101("leader", *ports["leader"], calibration_dir=leader_calibration_dir)
                arms.callback(leader.close)
            _announce(console, settings, allow_motion=allow_motion, rehearse=rehearse)
            report = run_calib_check(follower, leader, operator, settings, rehearsal=rehearse, sleep=sleep)
    except BenchtopError as error:
        fail(error.what, cause=error.cause, fix=error.fix, code=2)
    except (
        OSError,
        RuntimeError,
    ) as error:  # ConnectionError included: a cable pulled, a motor not answering
        fail(
            "Lost contact with an arm during the calibration check.",
            cause=f"{str(error).strip() or type(error).__name__} (a loose USB cable, a power dip, or another "
            "program opened the port).",
            fix="Check both arms' USB and power cables, then run the check again.",
            code=2,
        )
    except KeyboardInterrupt:
        fail(
            "The calibration check was interrupted.",
            cause="Ctrl-C. Any motion was stopped and the follower released."
            if allow_motion
            else "Ctrl-C. Nothing was written to either arm.",
            fix="Run the check again when the arms are ready.",
            code=2,
        )
    json_path, markdown_path = out / REPORT_JSON, out / REPORT_MARKDOWN
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print_report(report, console, (json_path, markdown_path))
    raise typer.Exit(0 if report.verdict == "pass" else 1)


def prepare_out(out: Path) -> None:
    """Create the report folder before the check, so a full run is never lost to an unwritable folder."""
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe = out / ".benchtop-write-test"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
    except OSError as error:
        fail(
            f"Cannot write the report to {out}.",
            cause=str(error.strerror or error),
            fix="Pass a folder you can write to with --out.",
            code=2,
        )


def _no_wait(_: float) -> None:
    """A rehearsal reads simulated arms: nothing to wait for."""


def _announce(console: Console, settings: CheckSettings, *, allow_motion: bool, rehearse: bool) -> None:
    where = "two simulated arms" if rehearse else "your leader and follower"
    count = len(settings.poses)
    if allow_motion:
        console.print(
            f"[accent]Active calibration check[/accent] on {where}: the follower drives itself into {count} "
            f"poses at up to {settings.speed:g}°/s; you match the leader to it."
        )
    else:
        console.print(
            f"[accent]Calibration check[/accent] on {where} (read-only: nothing is written to either arm). "
            f"You will pose both arms by hand {count} times."
        )


real_app.command("eval")(evaluate)
real_app.command("mat")(mat)
