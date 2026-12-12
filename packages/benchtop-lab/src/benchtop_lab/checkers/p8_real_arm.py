# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P8's checker: measure the checks of `projects/p8_real_arm/rubric.yaml` from a hand-in's files (ADR-065).

| Check | Measured from |
| --- | --- |
| `calib_passed`, `calib_max_offset_deg` | `outputs/calib-check/calib-check.json`, re-validated on load |
| `calib_matches_eval` | that report's follower against the evaluation log's `robot` (id, calibration hash) |
| `dataset_episodes`, `doctor_errors` | `outputs/real-dataset`, the doctor re-run here (`p8_dataset`) |
| `real_*`, `unfilmed_trials` | `outputs/real-eval/real-eval.json` and the video files inside the hand-in |
| `sim_grade_nominal` | `outputs/sim-grade/results.json`: P4's `nominal` grade of a model (`p8_sim_grade`) |

Nothing is taken from `checks.json`: the evaluation's numbers are recomputed from its log, which is checked
against its own plan and summary on load (ADR-046), so an edited number cannot change a result. The
calibration report is re-validated the same way (every statistic must follow from its poses), and it is
judged at the default thresholds (3° for the arm joints, 5 points for the gripper) whatever thresholds it
was run with; a report run with looser thresholds, or a rehearsal, does not count. Every file is read only
inside the hand-in (`_p8_files`), and nothing in it is run.

What this cannot rule out: the files are self-reported. A report, a log or a recording can be made up by
someone determined to; the trial videos are the evidence an instructor checks against the log (PLAN §5.3,
"semi-automatic, self-reported with video evidence"). The checker makes misreporting costly, not impossible.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_lab.checkers import Measured, Measurement
from benchtop_lab.checkers._p8_files import (
    CALIB_COMMAND,
    CALIB_REPORT,
    DOCTOR_REPORT,
    EVAL_COMMAND,
    EVAL_LOG,
    MAX_JSON_BYTES,
    REAL_DATASET,
    SIM_GRADE,
    first_error,
    read_text,
    resolved_inside,
    say,
    scrub,
)
from benchtop_lab.checkers.p8_dataset import measure_dataset
from benchtop_lab.checkers.p8_sim_grade import NOMINAL_EPISODES, measure_sim_grade

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_real.calib import CalibCheckReport
    from benchtop_real.evaluation import RealEvalLog

__all__ = [
    "CALIB_REPORT",
    "CHECKS",
    "DOCTOR_REPORT",
    "EVAL_LOG",
    "MAX_JSON_BYTES",
    "MIN_VIDEO_BYTES",
    "NOMINAL_EPISODES",
    "REAL_DATASET",
    "SIM_GRADE",
    "is_video",
    "measure",
    "measure_calibration",
    "measure_dataset",
    "measure_evaluation",
    "measure_match",
    "measure_sim_grade",
]

CHECKS: Final = (
    "calib_passed",
    "calib_max_offset_deg",
    "calib_matches_eval",
    "dataset_episodes",
    "doctor_errors",
    "real_trials",
    "real_complete",
    "real_successes",
    "real_success_rate",
    "real_success_lb95",
    "real_zones_tested",
    "real_zones_succeeded",
    "real_videos",
    "unfilmed_trials",
    "sim_grade_nominal",
)
"""Every check P8's checker measures, in the rubric's order."""
MIN_VIDEO_BYTES: Final = 1024
"""The smallest file counted as a trial's video (a second of phone video is hundreds of kilobytes)."""


def is_video(head: bytes) -> bool:
    """Whether a file's first bytes are a video container: MP4/MOV (`ftyp`), Matroska/WebM or AVI."""
    return (
        head[4:8] == b"ftyp"
        or head[:4] == b"\x1aE\xdf\xa3"
        or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")
    )


def _load_calib(hand_in: Path) -> CalibCheckReport | str:
    """The hand-in's calibration report, or why it cannot be used."""
    from benchtop_real.calib import CalibCheckReport  # noqa: PLC0415

    try:
        return CalibCheckReport.model_validate_json(read_text(hand_in, CALIB_REPORT))
    except FileNotFoundError:
        return f"no `{CALIB_REPORT}`: check your arms with `{CALIB_COMMAND}`"
    except (OSError, ValueError) as error:
        return (
            f"`{CALIB_REPORT}` is not a usable calibration check report ({first_error(error)}); run the "
            f"check again: `{CALIB_COMMAND}`"
        )


def _load_log(hand_in: Path) -> RealEvalLog | str:
    """The hand-in's evaluation log, or why it cannot be used."""
    from benchtop_real.evaluation import RealEvalLog  # noqa: PLC0415

    try:
        return RealEvalLog.model_validate_json(read_text(hand_in, EVAL_LOG))
    except FileNotFoundError:
        return (
            f"no `{EVAL_LOG}`: run chapter 6's evaluation, `uv run benchtop real eval --task <task> --policy "
            f"<checkpoint> --calib-check {CALIB_REPORT} --checks checks.json --out outputs/real-eval`"
        )
    except (OSError, ValueError) as error:
        return (
            f"`{EVAL_LOG}` is not a valid real evaluation log ({first_error(error)}): it was edited or cut "
            f"off, and logs are checked on load so an edited number cannot change a result; restore it from "
            f"your copy, or `{EVAL_COMMAND}` if it is unfinished"
        )


def measure_calibration(report: CalibCheckReport | str) -> tuple[Measured, Measured]:
    """Measure `calib_passed` and `calib_max_offset_deg` from a calibration report (or why there is none).

    The joints are judged at the default thresholds, whatever the report was run with: stricter thresholds
    change nothing, looser ones are refused (ADR-063), and a rehearsal is not a check of real arms.
    """
    from benchtop_real.calib import Thresholds  # noqa: PLC0415

    ids = ("calib_passed", "calib_max_offset_deg")
    if isinstance(report, str):
        return Measured(ids[0], None, report), Measured(ids[1], None, f"see `{ids[0]}`")
    if report.rehearsal:
        why = (
            f"`{CALIB_REPORT}` is a rehearsal (`--rehearse`, two simulated arms), not a check of your real "
            f"arms; run `{CALIB_COMMAND}` with both arms connected"
        )
        return Measured(ids[0], 0.0, why), Measured(ids[1], None, f"see `{ids[0]}`")
    arm = [result for result in report.joints if result.joint != "gripper"]
    worst = max(arm, key=lambda result: result.max_abs_offset)
    offset = Measured(
        ids[1],
        round(worst.max_abs_offset, 4),
        f"largest arm-joint offset {worst.max_abs_offset:.2f}° ({worst.joint}, at {worst.worst_pose})",
    )
    defaults = Thresholds()
    looser = [
        f"{name} {getattr(report.thresholds, name):g} > {getattr(defaults, name):g}"
        for name in ("degrees", "gripper")
        if getattr(report.thresholds, name) > getattr(defaults, name)
    ]
    if looser:
        why = (
            f"the check ran with looser thresholds than the defaults ({', '.join(looser)}); run it again "
            f"without --threshold or --gripper-threshold: `{CALIB_COMMAND}`"
        )
        return Measured(ids[0], 0.0, why), offset
    failing = [
        f"{result.joint} {result.max_abs_offset:.2f}"
        for result in report.joints
        if result.max_abs_offset >= defaults.for_joint(result.joint)
    ]
    if failing:
        why = (
            f"joints over the default thresholds ({defaults.degrees:g}° arm, {defaults.gripper:g} points "
            f"gripper): {', '.join(failing)}; recalibrate them (chapter 1) and check again"
        )
        return Measured(ids[0], 0.0, why), offset
    passed = Measured(
        ids[0],
        1.0,
        f"every joint of follower `{report.follower.id}` and leader `{report.leader.id}` within the "
        f"default thresholds ({report.mode} check, {len(report.poses)} poses)",
    )
    return passed, offset


def measure_match(report: CalibCheckReport | str, log: RealEvalLog | str) -> Measured:
    """`calib_matches_eval`: 1 when the evaluated follower is the checked one, with the same calibration."""
    check = "calib_matches_eval"
    if isinstance(report, str) or isinstance(log, str):
        missing = "calib_passed" if isinstance(report, str) else "real_trials"
        return Measured(check, None, f"needs both reports; see `{missing}`")
    follower, robot = report.follower, log.robot
    if robot.calibration_sha256 is None:
        return Measured(
            check,
            0.0,
            f"`{EVAL_LOG}` does not record the follower's calibration hash; start the evaluation with "
            f"`--calib-check {CALIB_REPORT}` (chapter 6)",
        )
    problems = []
    if robot.id != follower.id:
        problems.append(f"the log's follower is `{robot.id}`, the calibration check's is `{follower.id}`")
    if robot.calibration_sha256 != follower.calibration_sha256:
        problems.append(
            f"the calibration hashes differ ({robot.calibration_sha256[:12]}… in the log, "
            f"{follower.calibration_sha256[:12]}… in the check): the arm was recalibrated in between"
        )
    if problems:
        return Measured(check, 0.0, "; ".join(problems) + " (see the lesson's common failures)")
    return Measured(
        check,
        1.0,
        f"follower `{follower.id}` with calibration {follower.calibration_sha256[:12]}… in both reports",
    )


def _video(hand_in: Path, folder: Path, video: str | None) -> Path | None:
    """A trial's video file, resolved, when it is a video inside the hand-in; else `None`."""
    from pathlib import Path  # noqa: PLC0415

    if video is None:
        return None
    try:
        given = Path(video)
        path = resolved_inside(hand_in, given if given.is_absolute() else folder / given)
        if path is None or not path.is_file() or path.stat().st_size < MIN_VIDEO_BYTES:
            return None
        with path.open("rb") as handle:
            return path if is_video(handle.read(12)) else None
    except (OSError, ValueError):
        return None


def _videos(log: RealEvalLog, hand_in: Path) -> tuple[int, list[int]]:
    """Distinct video files inside the hand-in, and the trials without one of their own."""
    folder = (hand_in / EVAL_LOG).parent
    seen: set[Path] = set()
    unfilmed = []
    for trial in log.trials:
        path = _video(hand_in, folder, trial.video)
        if path is None or path in seen:
            unfilmed.append(trial.index)
        else:
            seen.add(path)
    return len(seen), unfilmed


def measure_evaluation(log: RealEvalLog | str, hand_in: Path) -> tuple[Measured, ...]:
    """Measure the eight `real_*` checks and `unfilmed_trials` from the evaluation log itself.

    `real_videos` counts a video only when it is a file inside the hand-in of at least `MIN_VIDEO_BYTES` that
    starts like a video container, and no earlier trial named the same file.
    """
    from benchtop_real.evaluation import CHECK_IDS, check_values  # noqa: PLC0415

    ids = (*CHECK_IDS, "unfilmed_trials")
    if isinstance(log, str):
        return (Measured(ids[0], None, log), *(Measured(check, None, f"see `{ids[0]}`") for check in ids[1:]))
    values = check_values(log, (hand_in / EVAL_LOG).parent)
    filmed, unfilmed = _videos(log, hand_in)
    values["real_videos"] = float(filmed)
    summary = log.summary
    rate = f"{summary.successes} of {summary.n} trials succeeded"
    if summary.lb95 is not None and summary.ub95 is not None:
        rate += f" (95% Wilson interval {summary.lb95:.2f}–{summary.ub95:.2f})"
    planned = log.protocol.trials
    details = {
        "real_trials": f"{summary.n} of {planned} planned trials run, from `{EVAL_LOG}`",
        "real_complete": "every planned trial run"
        if log.complete
        else f"{planned - summary.n} planned trials not run yet: finish with `{EVAL_COMMAND}`",
        "real_successes": rate,
        "real_success_rate": "see `real_successes`",
        "real_success_lb95": "see `real_successes`",
        "real_zones_tested": f"{values['real_zones_tested']:.0f} of 9 zones with at least one trial",
        "real_zones_succeeded": f"{values['real_zones_succeeded']:.0f} of 9 zones with at least one success",
        "real_videos": f"{filmed} trials with a video file of their own inside the hand-in",
    }
    measured = [Measured(check, values.get(check), details[check]) for check in CHECK_IDS]
    if unfilmed:
        shown = ", ".join(str(index) for index in unfilmed)
        note = (
            f"trials without a video of their own inside the hand-in: {shown} (a file of at least "
            f"{MIN_VIDEO_BYTES:,} bytes in a video format, at the path the log names); copy each video "
            f"there, then `{EVAL_COMMAND}`"
        )
    else:
        note = "every trial has its own video file"
    measured.append(Measured("unfilmed_trials", float(len(unfilmed)), note))
    return tuple(measured)


def measure(project: Path, hand_in: Path) -> Measurement:
    """Measure every P8 check from a hand-in.

    Args:
        project: The project folder (`projects/p8_real_arm`); P4's rubric is read from the folder next to it.
        hand_in: The folder with `outputs/` (the project folder when learners grade their own work).

    Returns:
        The checks in `CHECKS` order; a value is `None` when it could not be measured. No detail holds the
        hand-in's absolute path.
    """
    report = _load_calib(hand_in)
    log = _load_log(hand_in)
    try:
        sim = measure_sim_grade(project, hand_in)
    except BenchtopError as error:  # P4's rubric is missing or broken: an install problem, not the learner's
        sim = Measured("sim_grade_nominal", None, f"P4's rubric cannot be read: {say(error)}")
    measured = {
        item.check: item
        for item in (
            *measure_calibration(report),
            measure_match(report, log),
            *measure_dataset(hand_in),
            *measure_evaluation(log, hand_in),
            sim,
        )
    }
    return Measurement(
        tuple(
            Measured(check, measured[check].value, scrub(measured[check].detail, hand_in)) for check in CHECKS
        )
    )
