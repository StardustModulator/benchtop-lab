# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop real eval`: log a real-arm evaluation on the grid mat, trial by trial (PLAN §9).

The command never touches the arm: the policy runs in its own program and the person enters each trial's
outcome. It writes `real-eval.json` after every trial, and at the end (or on `q`) `real-eval.md`, the zone
heatmap `zone-heatmap.svg` and, with `--checks`, the summary numbers into a project's `checks.json` for the
report card. `--resume` continues an unfinished log; on a finished one it rewrites the reports. Exit status 0
when every planned trial is logged, 2 when the run stopped early or could not start.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final

import typer

from benchtop_lab.console import make_console
from benchtop_lab.grade.commands import fail

if TYPE_CHECKING:
    from benchtop_real.evaluation import RealEvalLog, RobotRecord

__all__ = ["DEFAULT_OUT", "evaluate"]

DEFAULT_OUT: Final = Path("outputs/benchtop/real/eval")


def _robot(calib_check: Path | None, robot_id: str | None, calibration_dir: Path | None) -> RobotRecord:
    """Which follower ran: from a calibration-check report, or from its id and calibration file."""
    from pydantic import ValidationError  # noqa: PLC0415  (lazy: keeps --help fast)

    from benchtop_real.calib import CalibCheckReport  # noqa: PLC0415
    from benchtop_real.evaluation import RobotRecord  # noqa: PLC0415

    robot_id = (robot_id or "").strip() or None
    if calib_check is not None:
        if calibration_dir is not None:
            fail(
                "--calibration-dir is used only with --robot-id.",
                cause="With --calib-check, the report already names the follower and its calibration's hash.",
                fix="Drop --calibration-dir, or drop --calib-check and pass --robot-id.",
                code=2,
            )
        try:
            report = CalibCheckReport.model_validate_json(calib_check.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            fail(
                f"Cannot use {calib_check} as a calibration check report.",
                cause=str(getattr(error, "strerror", None) or error).splitlines()[0],
                fix="Pass the calib-check.json written by: benchtop real calib-check",
                code=2,
            )
        if report.rehearsal:
            fail(
                f"{calib_check} is a rehearsal: it checked two simulated arms, not yours.",
                cause="A real evaluation log must name the real follower and the calibration it ran with.",
                fix="Check the real arms with: benchtop real calib-check --follower-port <port> "
                "--follower-id <id> --leader-port <port> --leader-id <id>, then pass that calib-check.json.",
                code=2,
            )
        if robot_id is not None and robot_id != report.follower.id:
            fail(
                f"--robot-id {robot_id} is not the follower of {calib_check} ({report.follower.id}).",
                cause="The log would name one arm and the calibration of another.",
                fix="Drop --robot-id (the report names the follower), or pass the report of this arm.",
                code=2,
            )
        return RobotRecord(
            id=report.follower.id,
            calibration_sha256=report.follower.calibration_sha256,
            calib_check=report.verdict,
        )
    if not robot_id:
        fail(
            "Say which follower ran the trials.",
            cause="The log records the arm and its calibration, so a result can be traced to them.",
            fix="Pass --calib-check outputs/benchtop/real/calib-check/calib-check.json (from benchtop real "
            "calib-check), or --robot-id with the id the follower was calibrated with.",
            code=2,
        )
    from benchtop_core.compat import calibration_file  # noqa: PLC0415  (imports lerobot without a folder)

    path = calibration_file("follower", robot_id, calibration_dir)
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        fail(
            f"No calibration file for the follower {robot_id!r} at {path}.",
            cause="The follower was calibrated under another id or folder, or not yet.",
            fix="Pass --calibration-dir with the folder of <id>.json, or calibrate the arm with "
            "lerobot-calibrate --robot.type=so101_follower --robot.port=<port> --robot.id=" + robot_id,
            code=2,
        )
    return RobotRecord(id=robot_id, calibration_sha256=digest)


def _read_checks(path: Path) -> dict[str, float]:
    """The project's checks.json (empty when absent); a file that is not one exits 2."""
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_grade.submission import read_checks  # noqa: PLC0415

    try:
        return read_checks(path)
    except BenchtopError as error:
        fail(error.what, cause=error.cause, fix=error.fix, code=2)


def _write_outputs(log: RealEvalLog, out: Path, checks: Path | None) -> tuple[list[Path], list[int]]:
    from benchtop_real.evaluation import (  # noqa: PLC0415
        CHECK_IDS,
        HEATMAP_FILE,
        MARKDOWN_FILE,
        check_values,
        missing_videos,
        render_markdown,
        write_text,
        zone_heatmap,
    )

    missing = missing_videos(log, out)
    markdown, heatmap = out / MARKDOWN_FILE, out / HEATMAP_FILE
    write_text(markdown, render_markdown(log, missing=missing))
    write_text(heatmap, zone_heatmap(log))
    files = [markdown, heatmap]
    if checks is not None:
        # Re-read now (the session may have lasted an hour) and drop every earlier real_* value, so a
        # shorter run cannot leave a stale lower bound beside its own counts.
        kept = {key: value for key, value in _read_checks(checks).items() if key not in CHECK_IDS}
        merged = kept | check_values(log, out)
        checks.parent.mkdir(parents=True, exist_ok=True)
        write_text(checks, json.dumps(merged, indent=2) + "\n")
        files.append(checks)
    return files, missing


def _check_resume_robot(
    log: RealEvalLog, calib_check: Path | None, robot_id: str | None, calibration_dir: Path | None
) -> None:
    """Refuse arm options that name another arm or calibration than the log being resumed."""
    if calib_check is None and robot_id is None and calibration_dir is None:
        return
    robot = _robot(calib_check, robot_id, calibration_dir)
    stored = log.robot
    if (robot.id, robot.calibration_sha256) != (stored.id, stored.calibration_sha256):
        fail(
            f"The arm given ({robot.id}) is not the one in the log being resumed ({stored.id}), or its "
            "calibration changed.",
            cause="A resumed run keeps the arm and calibration it started with, so its trials compare.",
            fix="Drop the arm options, or start a new evaluation in another --out folder.",
            code=2,
        )


def _check_resume(log: RealEvalLog, given: dict[str, object]) -> None:
    """Refuse protocol options that disagree with the log being resumed."""
    stored = {
        "--task": log.protocol.task,
        "--policy": log.protocol.policy,
        "--trials": log.protocol.trials,
        "--seed": log.protocol.seed,
        "--time-limit": log.protocol.time_limit,
    }
    for flag, value in given.items():
        if value is not None and value != stored[flag]:
            fail(
                f"{flag} {value} does not match the log being resumed ({stored[flag]}).",
                cause="A resumed run keeps the protocol it started with, so its trials stay comparable.",
                fix=f"Drop {flag}, or start a new evaluation in another --out folder.",
                code=2,
            )


def _open_log(
    log_path: Path,
    *,
    resume: bool,
    protocol: dict[str, object],
    arm: tuple[Path | None, str | None, Path | None],
) -> RealEvalLog:
    """Load the log to resume (checking the options against it), or start a new one (never overwriting)."""
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_real.evaluation import (  # noqa: PLC0415
        DEFAULT_TIME_LIMIT,
        DEFAULT_TRIALS,
        LOG_FILE,
        load_log,
        new_log,
    )

    if resume:
        if not log_path.is_file():
            fail(
                f"There is no evaluation to resume in {log_path.parent}.",
                cause=f"{LOG_FILE} is missing: the evaluation was started with another --out, or never.",
                fix="Pass the --out of the evaluation, or start one without --resume.",
                code=2,
            )
        try:
            log = load_log(log_path)
        except BenchtopError as error:
            fail(error.what, cause=error.cause, fix=error.fix, code=2)
        _check_resume(log, protocol)
        _check_resume_robot(log, *arm)
        return log
    if log_path.exists():
        fail(
            f"{log_path} already holds an evaluation.",
            cause="Starting again would overwrite its trials.",
            fix="Continue it with --resume, or pass another --out for a new evaluation.",
            code=2,
        )
    task, policy = protocol["--task"], protocol["--policy"]
    if not isinstance(task, str) or not task.strip() or not isinstance(policy, str) or not policy.strip():
        fail(
            "--task and --policy are required for a new evaluation.",
            cause="The log records what was evaluated, so the result can be read later.",
            fix='Pass, for example, --task "pick_place: cube into the bin" --policy <checkpoint path>.',
            code=2,
        )
    trials, seed, time_limit = protocol["--trials"], protocol["--seed"], protocol["--time-limit"]
    return new_log(
        robot=_robot(*arm),
        task=task.strip(),
        policy=policy.strip(),
        trials=trials if isinstance(trials, int) else DEFAULT_TRIALS,
        seed=seed if isinstance(seed, int) else 0,
        time_limit=float(time_limit) if isinstance(time_limit, int | float) else DEFAULT_TIME_LIMIT,
    )


def evaluate(  # noqa: PLR0917  (a command's options)
    task: Annotated[
        str | None, typer.Option(help="What the policy must do, e.g. 'pick_place: cube into the bin'.")
    ] = None,
    policy: Annotated[
        str | None, typer.Option(help="Which policy runs: its checkpoint path or Hub id.")
    ] = None,
    calib_check: Annotated[
        Path | None,
        typer.Option(
            help="The follower's calib-check.json (from benchtop real calib-check): names the arm and "
            "its calibration.",
            dir_okay=False,
        ),
    ] = None,
    robot_id: Annotated[
        str | None, typer.Option(help="The follower's calibration id (when there is no --calib-check).")
    ] = None,
    calibration_dir: Annotated[
        Path | None,
        typer.Option(
            help="Folder of the follower's calibration file (LeRobot's default if unset).", file_okay=False
        ),
    ] = None,
    trials: Annotated[
        int | None, typer.Option(min=9, max=200, help="Trials to run (default 20: about 2 per zone + 2).")
    ] = None,
    seed: Annotated[int | None, typer.Option(min=0, help="Seed of the zone order (default 0).")] = None,
    time_limit: Annotated[
        float | None, typer.Option(min=1, max=3600, help="Seconds a trial may run (default 60).")
    ] = None,
    video_pattern: Annotated[
        str,
        typer.Option(help="Suggested video path per trial, relative to --out; {index} is the trial number."),
    ] = "videos/trial-{index:02d}.mp4",
    checks: Annotated[
        Path | None,
        typer.Option(
            help="Also write the summary numbers (real_success_lb95, …) into this checks.json for the report "
            "card, e.g. projects/p8_real_arm/checks.json.",
            dir_okay=False,
        ),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option("--resume", help="Continue the log in --out (or rewrite its reports when complete)."),
    ] = False,
    out: Annotated[
        Path,
        typer.Option(help="Folder for real-eval.json, real-eval.md and zone-heatmap.svg.", file_okay=False),
    ] = DEFAULT_OUT,
) -> None:
    """Log a real evaluation on the grid mat: where each trial started and how it ended.

    It plans the trials (about two per zone of the 3 × 3 mat, in a seeded order),
    tells you where to place the object and asks how each trial ended.
    Run the policy with your own tools in between: this command never moves or reads the arm.
    The log is saved after every trial: type q to stop, and --resume to continue.

    Exit status: 0 when every planned trial is logged, 2 when the run stopped early or could not start.

    Examples:
        benchtop real eval --task "pick_place: cube into the bin"
        --policy outputs/train/act/checkpoints/last
        --calib-check outputs/benchtop/real/calib-check/calib-check.json

        benchtop real eval --resume --checks projects/p8_real_arm/checks.json
    """
    from benchtop_lab.real.commands import prepare_out  # noqa: PLC0415
    from benchtop_lab.real.eval_terminal import TerminalRecorder, print_intro, print_summary  # noqa: PLC0415
    from benchtop_real.evaluation import LOG_FILE, MAX_TRIALS, run_trials, save_log, video_path  # noqa: PLC0415
    from benchtop_real.evaluation.models import MAX_VIDEO  # noqa: PLC0415

    console = make_console()
    log_path = out / LOG_FILE
    try:
        longest = video_path(video_pattern or None, MAX_TRIALS) or ""
    except ValueError as error:
        fail(
            f"--video-pattern cannot be used: {error}.",
            fix="Use {index}, e.g. videos/trial-{index:02d}.mp4",
            code=2,
        )
    if len(longest) > MAX_VIDEO:
        fail(
            f"--video-pattern gives paths longer than {MAX_VIDEO} characters.",
            cause="The log keeps each trial's video path, up to that length.",
            fix="Use a shorter pattern, e.g. videos/trial-{index:02d}.mp4",
            code=2,
        )
    log = _open_log(
        log_path,
        resume=resume,
        protocol={
            "--task": task,
            "--policy": policy,
            "--trials": trials,
            "--seed": seed,
            "--time-limit": time_limit,
        },
        arm=(calib_check, robot_id, calibration_dir),
    )
    if checks is not None:
        _read_checks(checks)  # fail now, not after an hour of trials
    prepare_out(out)
    if not resume:
        save_log(log, log_path)
    interrupted = False
    if not log.complete:
        print_intro(log, console)
        saved = log

        def save(updated: RealEvalLog) -> None:
            nonlocal saved
            save_log(updated, log_path)
            saved = updated

        try:
            log = run_trials(log, TerminalRecorder(console, out), save, video_pattern=video_pattern or None)
        except KeyboardInterrupt:
            interrupted = True
            log = saved
            console.print()
    files, missing = _write_outputs(log, out, checks)
    print_summary(log, console, [log_path, *files], missing=missing)
    if interrupted:
        console.print("[muted]Interrupted (Ctrl-C); every trial entered before it is saved.[/muted]")
    raise typer.Exit(0 if log.complete else 2)
