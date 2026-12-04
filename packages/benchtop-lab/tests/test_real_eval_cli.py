# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop real eval` driven by scripted input: a full run, stop and resume, refusals and the output."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from benchtop_lab.cli import app
from benchtop_real.evaluation import RealEvalLog, load_log

if TYPE_CHECKING:
    from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SHA = "ab" * 32
SUCCESS = "s\n\n\n"  # outcome, note, video (accept the suggested path)
FAILURE = "f\n2\ngripper closed early\n-\n"  # outcome, category 2 (missed grasp), note, no video


def _run(args: list[str], stdin: str = "", env: dict[str, str] | None = None) -> tuple[int, str]:
    result = CliRunner().invoke(
        app, ["real", "eval", *args], input=stdin, env={"NO_COLOR": "1", "COLUMNS": "120", **(env or {})}
    )
    return result.exit_code, result.output


def _calibration(tmp_path: Path) -> list[str]:
    folder = tmp_path / "calibration"
    folder.mkdir(exist_ok=True)
    (folder / "my_follower.json").write_text('{"shoulder_pan": {}}\n', encoding="utf-8")
    return ["--robot-id", "my_follower", "--calibration-dir", str(folder)]


def _new(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--task",
        "pick_place: cube into the bin",
        "--policy",
        "outputs/act/last",
        *_calibration(tmp_path),
        "--out",
        str(tmp_path / "eval"),
        *extra,
    ]


def _log(tmp_path: Path) -> RealEvalLog:
    return load_log(tmp_path / "eval" / "real-eval.json")


def test_a_scripted_run_of_twenty_trials_writes_every_output(tmp_path: Path) -> None:
    checks = tmp_path / "project" / "checks.json"
    checks.parent.mkdir()
    checks.write_text('{"fk_error_mm": 0.4}\n', encoding="utf-8")
    stdin = (SUCCESS * 2 + FAILURE) * 6 + SUCCESS * 2
    code, output = _run(_new(tmp_path, "--checks", str(checks)), stdin)
    assert code == 0, output
    log = _log(tmp_path)
    assert log.complete
    assert (log.summary.n, log.summary.successes) == (20, 14)
    assert log.summary.failure_categories == {"missed_grasp": 6}
    assert log.trials[2].note == "gripper closed early"
    assert log.trials[2].video is None
    assert log.trials[0].video == "videos/trial-01.mp4"
    expected = hashlib.sha256(b'{"shoulder_pan": {}}\n').hexdigest()
    assert log.robot.calibration_sha256 == expected
    assert log.robot.calib_check is None
    out = tmp_path / "eval"
    assert (out / "real-eval.md").read_text(encoding="utf-8").startswith("# Real evaluation")
    assert (out / "zone-heatmap.svg").read_text(encoding="utf-8").startswith("<svg")
    values = json.loads(checks.read_text(encoding="utf-8"))
    assert values["fk_error_mm"] == 0.4, "other checks are kept"
    assert values["real_trials"] == 20
    assert values["real_success_lb95"] == pytest.approx(log.summary.lb95)
    assert values["real_videos"] == 0, "suggested paths without files are not evidence"
    assert "✓ Real evaluation complete" in output
    assert "14 of 20 trials succeeded (70%)" in output
    assert "Trial 20 of 20" in output
    assert "Failures: Missed grasp 6" in output
    assert "No video file yet for trials 1–2, 4–5, 7–8," in " ".join(output.split())
    assert "No file at videos/trial-01.mp4 yet" in " ".join(output.split()), "warned at once, while fixable"
    assert "P8 Pass bar: lower bound 48% ≥ 40% ✓ met" in output
    assert ANSI.search(output) is None


def test_the_zone_table_puts_the_robot_at_the_bottom(tmp_path: Path) -> None:
    code, output = _run(_new(tmp_path), SUCCESS * 20)
    assert code == 0, output
    rows = [line for line in output.splitlines() if line.startswith(("far", "middle", "near"))]
    assert [row.split()[0] for row in rows] == ["far", "middle", "near"]
    assert "C1 " in rows[0]
    assert "A3 " in rows[2]


def test_unreadable_answers_are_asked_again(tmp_path: Path) -> None:
    stdin = "maybe\nf\n99\nother\n\nthe cube rolled away\nclip.mp4\n" + "q\n"
    code, output = _run(_new(tmp_path), stdin)
    assert code == 2
    assert "Type s for a success or f for a failure" in output
    assert "Type a number from 1 to 12" in output
    assert "'Other' needs a note" in output
    trial = _log(tmp_path).trials[0]
    assert (trial.failure_category, trial.note, trial.video) == ("other", "the cube rolled away", "clip.mp4")


def test_stop_then_resume_continues_at_the_next_trial(tmp_path: Path) -> None:
    code, output = _run(_new(tmp_path), SUCCESS * 3 + "q\n")
    assert code == 2
    assert "3 of 20 trials" in output
    assert "--resume" in output
    assert len(_log(tmp_path).trials) == 3
    first_plan = _log(tmp_path).protocol.schedule
    code, output = _run(["--resume", "--out", str(tmp_path / "eval")], FAILURE * 17)
    assert code == 0, output
    assert "Resuming after trial 3" in output
    assert "Trial 4 of 20" in output
    assert "Trial 1 of 20" not in output
    log = _log(tmp_path)
    assert log.complete
    assert log.protocol.schedule == first_plan
    assert log.summary.successes == 3


def test_end_of_input_stops_and_keeps_what_was_entered(tmp_path: Path) -> None:
    code, _ = _run(_new(tmp_path), SUCCESS + "f\n")
    assert code == 2
    assert len(_log(tmp_path).trials) == 1


def test_resuming_a_complete_log_rewrites_the_reports(tmp_path: Path) -> None:
    _run(_new(tmp_path), SUCCESS * 20)
    report = tmp_path / "eval" / "real-eval.md"
    report.unlink()
    code, output = _run(["--resume", "--out", str(tmp_path / "eval")])
    assert code == 0, output
    assert report.is_file()
    assert "Trial" not in output


def test_ctrl_c_keeps_the_saved_trials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchtop_lab.real import eval_terminal

    calls = {"n": 0}
    original = eval_terminal.TerminalRecorder.trial

    def interrupting(self: eval_terminal.TerminalRecorder, step: object) -> object:
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(self, step)  # type: ignore[arg-type]

    monkeypatch.setattr(eval_terminal.TerminalRecorder, "trial", interrupting)
    code, output = _run(_new(tmp_path), SUCCESS * 5)
    assert code == 2
    assert "Interrupted (Ctrl-C)" in output
    assert len(_log(tmp_path).trials) == 2
    assert (tmp_path / "eval" / "real-eval.md").is_file()


def _calib_report(tmp_path: Path, *, rehearsal: bool) -> Path:
    """A calib-check.json from a rehearsal, optionally relabelled as a real check (as if from real arms)."""
    calib_out = tmp_path / "calib"
    calib = CliRunner().invoke(
        app,
        ["real", "calib-check", "--rehearse", "--threshold", "10", "--out", str(calib_out)],
        input="\n" * 7,
        env={"NO_COLOR": "1"},
    )
    assert calib.exit_code == 0, calib.output
    report = calib_out / "calib-check.json"
    if not rehearsal:
        data = json.loads(report.read_text(encoding="utf-8"))
        data["rehearsal"] = False
        report.write_text(json.dumps(data), encoding="utf-8")
    return report


def test_calib_check_report_names_the_arm(tmp_path: Path) -> None:
    report = _calib_report(tmp_path, rehearsal=False)
    stored = json.loads(report.read_text(encoding="utf-8"))
    args = ["--task", "reach", "--policy", "p", "--calib-check", str(report), "--out", str(tmp_path / "eval")]
    code, output = _run(args, "q\n")
    assert code == 2, output
    robot = _log(tmp_path).robot
    assert robot.id == stored["follower"]["id"]
    assert robot.calibration_sha256 == stored["follower"]["calibration_sha256"]
    assert robot.calib_check == "pass"
    code, output = _run([*args[:-2], "--robot-id", "someone_else", "--out", str(tmp_path / "other")])
    assert code == 2
    assert "is not the follower of" in output
    code, output = _run([*args[:-2], "--calibration-dir", str(tmp_path), "--out", str(tmp_path / "other")])
    assert code == 2
    assert "--calibration-dir is used only with --robot-id" in output
    code, output = _run(["--resume", "--calib-check", str(report), "--out", str(tmp_path / "eval")], "q\n")
    assert code == 2
    assert "is not the one in the log being resumed" not in " ".join(output.split()), "the same arm resumes"
    assert "Resuming" in output or "Trial 1 of 20" in output


def test_a_rehearsal_report_is_not_a_real_arm(tmp_path: Path) -> None:
    report = _calib_report(tmp_path, rehearsal=True)
    args = ["--task", "reach", "--policy", "p", "--calib-check", str(report), "--out", str(tmp_path / "eval")]
    code, output = _run(args, SUCCESS)
    assert code == 2
    text = " ".join(output.split())
    assert "is a rehearsal: it checked two simulated arms" in text
    assert "benchtop real calib-check --follower-port" in text
    assert not (tmp_path / "eval" / "real-eval.json").exists()


def test_resume_refuses_another_arm(tmp_path: Path) -> None:
    _run(_new(tmp_path), SUCCESS + "q\n")
    other = tmp_path / "other-calibration"
    other.mkdir()
    (other / "my_follower.json").write_text('{"changed": true}\n', encoding="utf-8")
    resume = ["--resume", "--out", str(tmp_path / "eval")]
    code, output = _run([*resume, "--robot-id", "my_follower", "--calibration-dir", str(other)], SUCCESS)
    assert code == 2
    assert "is not the one in the log being resumed" in " ".join(output.split())
    assert len(_log(tmp_path).trials) == 1
    code, output = _run([*resume, *_calibration(tmp_path)], "q\n")
    assert code == 2
    assert "Resuming after trial 1" in output


@pytest.mark.parametrize("stdin", [SUCCESS[:2] + "q\n", "s\n\nq\n", "f\n1\nq\n"])
def test_q_stops_at_every_prompt_without_saving_that_trial(tmp_path: Path, stdin: str) -> None:
    code, output = _run(_new(tmp_path), SUCCESS + stdin)
    assert code == 2, output
    log = _log(tmp_path)
    assert len(log.trials) == 1
    assert log.trials[0].note == ""


def test_typed_video_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "eval"
    home = tmp_path / "home"
    (home / "clips").mkdir(parents=True)
    (home / "clips" / "t2.mp4").write_bytes(b"x")
    monkeypatch.setenv("HOME", str(home))
    inside = out / "videos" / "own.mp4"
    stdin = (
        "s\n\nclips/one.mp4\n"  # relative: stored as typed, relative to --out
        + "s\n\n~/clips/t2.mp4\n"  # ~ expanded; outside --out: kept absolute with a warning
        + f"s\n\n{inside}\n"  # absolute inside --out: stored relative
        + "s\n\n"
        + "x" * 600
        + "\n-\n"  # too long: asked again; then none
        + "q\n"
    )
    code, output = _run(_new(tmp_path), stdin, env={"HOME": str(home)})
    assert code == 2, output
    text = " ".join(output.split())
    videos = [trial.video for trial in _log(tmp_path).trials]
    assert videos == ["clips/one.mp4", str(home / "clips" / "t2.mp4"), "videos/own.mp4", None]
    assert "No file at clips/one.mp4 yet" in text
    assert "That video is outside" in text
    assert "Keep the path under 500 characters" in text
    assert "relative to" in text


def test_checks_merge_drops_stale_real_values_and_keeps_the_rest(tmp_path: Path) -> None:
    checks = tmp_path / "project" / "checks.json"
    checks.parent.mkdir()
    checks.write_text(
        json.dumps({"fk_error_mm": 0.4, "real_success_lb95": 0.53, "real_success_rate": 0.75}),
        encoding="utf-8",
    )
    code, _ = _run(_new(tmp_path, "--checks", str(checks)), "q\n")
    assert code == 2
    values = json.loads(checks.read_text(encoding="utf-8"))
    assert values["fk_error_mm"] == 0.4
    assert values["real_trials"] == 0
    assert "real_success_lb95" not in values, "an earlier run's lower bound must not survive"
    assert "real_success_rate" not in values


def test_checks_are_reread_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchtop_lab.real import eval_terminal

    checks = tmp_path / "checks.json"
    checks.write_text('{"a": 1}', encoding="utf-8")
    original = eval_terminal.TerminalRecorder.trial

    def edits_meanwhile(self: eval_terminal.TerminalRecorder, step: object) -> object:
        checks.write_text('{"a": 1, "b": 2}', encoding="utf-8")  # another tool writes during the session
        return original(self, step)  # type: ignore[arg-type]

    monkeypatch.setattr(eval_terminal.TerminalRecorder, "trial", edits_meanwhile)
    _run(_new(tmp_path, "--checks", str(checks)), SUCCESS + "q\n")
    values = json.loads(checks.read_text(encoding="utf-8"))
    assert (values["a"], values["b"], values["real_trials"]) == (1, 2, 1)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--task", "t", "--policy", "p"], "Say which follower ran the trials"),
        (["--task", "t", "--robot-id", "x"], "--task and --policy are required"),
        (["--task", " ", "--policy", "p", "--robot-id", "x"], "--task and --policy are required"),
        (["--resume"], "There is no evaluation to resume"),
        (
            ["--task", "t", "--policy", "p", "--robot-id", "x", "--video-pattern", "{n}.mp4"],
            "--video-pattern",
        ),
        (
            ["--task", "t", "--policy", "p", "--robot-id", "x", "--video-pattern", "v" * 600 + "{index}"],
            "--video-pattern gives paths longer than 500 characters",
        ),
        (
            ["--task", "t", "--policy", "p", "--robot-id", " ", "--calib-check", "missing.json"],
            "Cannot use missing.json",
        ),
    ],
)
def test_missing_or_wrong_options_exit_2(tmp_path: Path, args: list[str], message: str) -> None:
    code, output = _run([*args, "--out", str(tmp_path / "eval")])
    assert code == 2
    assert message in " ".join(output.split())
    assert not (tmp_path / "eval" / "real-eval.json").exists()


def test_a_missing_calibration_file_names_the_calibrate_command(tmp_path: Path) -> None:
    args = ["--task", "t", "--policy", "p", "--robot-id", "ghost", "--calibration-dir", str(tmp_path)]
    code, output = _run([*args, "--out", str(tmp_path / "eval")])
    assert code == 2
    assert "No calibration file for the follower 'ghost'" in output
    assert "lerobot-calibrate --robot.type=so101_follower" in " ".join(output.split())


def test_an_unusable_calib_check_file_exits_2(tmp_path: Path) -> None:
    bad = tmp_path / "calib-check.json"
    bad.write_text("{}", encoding="utf-8")
    args = ["--task", "t", "--policy", "p", "--calib-check", str(bad), "--out", str(tmp_path / "e")]
    code, output = _run(args)
    assert code == 2
    assert "Cannot use" in output


def test_an_existing_log_is_never_overwritten(tmp_path: Path) -> None:
    _run(_new(tmp_path), SUCCESS + "q\n")
    before = (tmp_path / "eval" / "real-eval.json").read_text(encoding="utf-8")
    code, output = _run(_new(tmp_path), SUCCESS * 20)
    assert code == 2
    assert "already holds an evaluation" in output
    assert (tmp_path / "eval" / "real-eval.json").read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    ("flag", "value"), [("--trials", "30"), ("--seed", "4"), ("--task", "other"), ("--time-limit", "90")]
)
def test_resume_refuses_a_different_protocol(tmp_path: Path, flag: str, value: str) -> None:
    _run(_new(tmp_path), "q\n")
    code, output = _run(["--resume", flag, value, "--out", str(tmp_path / "eval")], SUCCESS)
    assert code == 2
    assert "does not match the log being resumed" in output
    assert _log(tmp_path).trials == []


def test_resume_refuses_an_edited_log(tmp_path: Path) -> None:
    _run(_new(tmp_path), SUCCESS * 2 + "q\n")
    path = tmp_path / "eval" / "real-eval.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["summary"]["successes"] = 9
    path.write_text(json.dumps(data), encoding="utf-8")
    code, output = _run(["--resume", "--out", str(tmp_path / "eval")], SUCCESS)
    assert code == 2
    assert "is not a valid real evaluation log" in " ".join(output.split())


def test_a_broken_checks_file_fails_before_any_trial(tmp_path: Path) -> None:
    checks = tmp_path / "checks.json"
    checks.write_text("[1, 2]", encoding="utf-8")
    code, output = _run(_new(tmp_path, "--checks", str(checks)), SUCCESS * 20)
    assert code == 2
    assert "not an object" in output
    assert "Trial 1" not in output


def test_help_says_it_never_moves_the_arm() -> None:
    result = CliRunner().invoke(app, ["real", "eval", "--help"], env={"NO_COLOR": "1", "COLUMNS": "100"})
    assert result.exit_code == 0
    text = " ".join(result.output.split())
    assert "never moves or reads the arm" in text
    assert "--resume" in text
    real = CliRunner().invoke(app, ["real", "--help"], env={"NO_COLOR": "1", "COLUMNS": "100"})
    assert "eval" in real.output
