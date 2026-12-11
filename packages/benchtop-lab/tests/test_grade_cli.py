# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop grade` through Typer's runner: a state-only `reach` project graded with the real expert."""

from __future__ import annotations

import csv
import json
import re
import shlex
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from benchtop_grade.policy_spec import load_policy as real_load_policy
from benchtop_lab.cli import app
from benchtop_lab.doctor.checks import RenderOutcome
from benchtop_lab.grade.commands import PRACTICE_NOTE

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_grade.models import Rubric
    from benchtop_grade.policy_spec import GradedPolicy

RUBRIC = """\
schema_version: 1
project: p0_cli
title: "CLI test"
task: reach
policy_inputs: [state]
suites:
  - {id: nominal, episodes: 2}
  - {id: dim, episodes: 2, perturbation: {family: lighting, severity: 1}}
grades:
  pass:
    - {suite: nominal, metric: success_rate, op: ">=", value: 0.5}
  merit:
    - {reflection: why, min_words: 3}
reflections:
  - {id: why, prompt: "Why?"}
"""
COMPARE = RUBRIC.replace("task: reach\n", "task: reach\npolicies: [expert, still]\n")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "140")
    folder = tmp_path / "projects" / "p0_cli"
    folder.mkdir(parents=True)
    (folder / "rubric.yaml").write_text(RUBRIC)
    (folder / "reflections.md").write_text("## why\nIt reads the target.\n")
    return folder


def _run(*args: str) -> Any:
    return CliRunner().invoke(app, list(args), catch_exceptions=False)


def test_grade_prints_suites_criteria_and_the_grade(project: Path, tmp_path: Path) -> None:
    result = _run("grade", "p0", "--policy", "expert", "--no-videos", "--workers", "1")
    assert result.exit_code == 0, result.output
    out = result.output
    assert not ANSI.search(out)
    assert "Grading p0_cli · CLI test" in out
    assert re.search(r"policy\s+nominal\s+2/2\s+1\.00\s+\[0\.34, 1\.00\]", out)
    assert "✓ met" in out
    assert "`" not in out
    assert "Grade: ✓ Merit" in out
    assert "practice" not in out
    path = tmp_path / "outputs" / "benchtop" / "grade" / "p0_cli" / "results.json"
    assert f"Verify:  benchtop grade p0 --verify {path.relative_to(tmp_path)}" in out
    assert f"Report:  {path.parent.relative_to(tmp_path) / 'report.html'}" in out
    report = (path.parent / "report.html").read_text(encoding="utf-8")
    assert "<h1>CLI test</h1>" in report
    assert "It reads the target." in report
    assert (path.parent / "report.md").read_text(encoding="utf-8").startswith("# CLI test: ✓ Merit")
    data = json.loads(path.read_text())
    assert data["official"] is True
    assert data["grade"]["level"] == "merit"

    verified = _run("grade", "--verify", str(path), "--sample", "1", "--workers", "1")
    assert verified.exit_code == 0, verified.output
    assert re.search(r"Re-ran 2 episodes \(sample seed \d+\); 2 match their record", verified.output)
    assert "✓ Verified: the recorded grade Merit stands." in verified.output


def test_practice_runs_default_to_their_own_folder(project: Path, tmp_path: Path) -> None:
    result = _run("grade", "p0", "-p", "expert", "--episodes", "1", "--no-videos", "--workers", "1")
    assert result.exit_code == 0, result.output
    folder = tmp_path / "outputs" / "benchtop" / "grade"
    assert (folder / "p0_cli-practice" / "results.json").is_file()
    assert not (folder / "p0_cli").exists()


def test_practice_run_is_marked_and_kept_apart(project: Path, tmp_path: Path) -> None:
    out = tmp_path / "practice"
    result = _run(
        "grade", str(project), "-p", "policy=expert", "--episodes", "1", "--suites", "nominal", "--no-videos",
        "--workers", "1", "--out", str(out),
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "▲ Practice run (--suites nominal, --episodes 1)" in result.output
    assert "(practice run, not official)" in result.output
    assert json.loads((out / "results.json").read_text())["official"] is False


def test_comparison_of_two_named_policies(project: Path, tmp_path: Path) -> None:
    (project / "rubric.yaml").write_text(
        COMPARE.replace("policy_inputs", "exam_salt: cli-2026\npolicy_inputs")
    )
    result = _run(
        "grade", "p0_cli", "-p", "still=benchtop_grade.adapters:hold_position", "-p", "expert=expert",
        "--no-videos", "--workers", "1",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert re.search(
        r"nominal\s+expert − still\s+\+1\.00\s+\[\+0\.\d\d, \+1\.00\]\s+✓ expert is better", result.output
    )
    data = json.loads((tmp_path / "outputs/benchtop/grade/p0_cli/results.json").read_text())
    assert [p["id"] for p in data["policies"]] == ["expert", "still"]
    assert data["exam_salt"] == "cli-2026"


@pytest.mark.parametrize(
    ("args", "message", "code"),
    [
        (("grade",), "Which project?", 2),
        (("grade", "p9", "-p", "expert"), "There is no project 'p9'", 1),
        (("grade", "p0", "-p", "act=expert"), "has no policy called 'act'", 1),
        (("grade", "p0"), "No policy to grade", 1),
        (("grade", "p0", "-p", "expert", "--suites", "hard"), "has no suite 'hard'", 1),
        (("grade", "p0", "-p", "expert", "--rename-map", "[1]"), "--rename-map is not a JSON object", 1),
        (("grade", "p0", "--batch", "subs", "-p", "expert"), "--batch does not take --policy", 2),
        (("grade", "--verify", "r.json", "--episodes", "3"), "--episodes does nothing with --verify", 2),
        (
            ("grade", "p0", "--batch", "subs", "--submission", "x"),
            "--submission does nothing with --batch",
            2,
        ),
        (("grade", "p0", "-p", "expert", "--sample", "2"), "--sample does nothing without --verify", 2),
        (("grade", "--verify", "r.json", "--batch", "subs"), "--verify and --batch cannot be combined", 2),
    ],
)
def test_errors_say_what_happened_and_what_to_do(
    project: Path, args: tuple[str, ...], message: str, code: int
) -> None:
    result = _run(*args, "--no-videos")
    assert result.exit_code == code
    assert message in result.output
    assert "Next:" in result.output


def test_videos_are_skipped_with_a_warning_when_rendering_fails(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "benchtop_lab.doctor.runner.render_in_subprocess",
        lambda backend: RenderOutcome(ok=False, detail="no EGL display"),
    )
    result = _run("grade", "p0", "-p", "expert", "--workers", "1", "--episodes", "1")
    assert result.exit_code == 0, result.output
    assert "▲ No episode videos: offscreen rendering failed (no EGL display)" in result.output


def test_verify_fails_on_a_stale_task(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run("grade", "p0", "-p", "expert", "--no-videos", "--workers", "1").exit_code == 0
    monkeypatch.setattr("benchtop_grade.verify.task_versions", lambda tasks: dict.fromkeys(tasks, 2))
    path = tmp_path / "outputs/benchtop/grade/p0_cli/results.json"
    result = _run("grade", "p0", "--verify", str(path))
    assert result.exit_code == 1
    assert "▲ stale `reach`" not in result.output
    assert "▲ stale reach ran at task_version 1; this install has 2" in result.output
    assert "▲ Stale: a task changed since this run" in result.output
    assert "Next: benchtop grade p0_cli --policy NAME=PATH" in result.output


def test_verify_on_another_platform_names_what_it_compares(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run("grade", "p0", "-p", "expert", "--no-videos", "--workers", "1").exit_code == 0
    monkeypatch.setattr("benchtop_grade.verify.same_platform", lambda _results: False)
    path = tmp_path / "outputs/benchtop/grade/p0_cli/results.json"
    result = _run("grade", "p0", "--verify", str(path), "--sample", "1", "--workers", "1")
    assert result.exit_code == 0, result.output
    rule = "other platform: success and instruction compared, up to 1 success flip tolerated"
    assert rule in " ".join(result.output.split())


def test_batch_grades_each_submission_and_refuses_unsafe_ones(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subs = tmp_path / "subs"
    for name in ("ada", "bob", "eve"):
        (subs / name / "policy").mkdir(parents=True)
    (subs / "ada" / "policy" / "config.json").write_text("{}")
    (subs / "ada" / "reflections.md").write_text("## why\nIt reads the target.\n")
    (subs / "eve" / "policy" / "config.json").write_text("{}")
    (subs / "eve" / "policy" / "model.pt").write_bytes(b"x")
    seen: list[dict[str, Any]] = []

    def fake_load(name: str, target: str, rubric: Rubric, **options: Any) -> GradedPolicy:
        seen.append({"target": target, **options})
        return real_load_policy(name, "expert", rubric, base=options["base"])

    monkeypatch.setattr("benchtop_grade.batch.load_policy", fake_load)
    out = tmp_path / "grades"
    before = sorted(subs.rglob("*"))
    result = _run("grade", "p0", "--batch", str(subs), "--out", str(out), "--no-videos", "--workers", "1")
    assert result.exit_code == 1, result.output  # two submissions could not be graded
    assert "1/3 ada" in result.output
    assert re.search(r"ada\s+✓ Merit", result.output)
    assert "bob has no checkpoint at policy/" in result.output
    assert "eve contains files batch grading refuses: policy/model.pt" in result.output
    assert seen == [{"target": str(subs / "ada" / "policy"), "base": subs / "ada", "device": "cpu",
                     "allow_code": False, "allow_hub": False}]  # fmt: skip
    rows = list(csv.DictReader((out / "grades.csv").read_text().splitlines()))
    assert [(r["submission"], r["grade"], r["official"]) for r in rows] == [
        ("ada", "merit", "yes"),
        ("bob", "not graded", ""),
        ("eve", "not graded", ""),
    ]
    assert rows[0]["results"] == "ada/results.json"
    assert sorted(subs.rglob("*")) == before  # nothing was written into the submissions

    inside = _run("grade", "p0", "--batch", str(subs), "--out", str(subs / "out"), "--no-videos")
    assert inside.exit_code == 1
    assert "is inside the submissions folder" in inside.output


def test_grade_is_listed_in_the_help() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert "grade" in result.output
    help_text = CliRunner().invoke(app, ["grade", "--help"], env={"COLUMNS": "200"}).output
    for option in ("--policy", "--suites", "--episodes", "--verify", "--batch", "--submission", "--out"):
        assert option in help_text


def test_ascii_terminals_get_plain_stand_ins() -> None:
    import io

    from rich.console import Console

    from benchtop_lab.grade.present import _Look

    class AsciiStream(io.StringIO):
        encoding = "ascii"

    look = _Look(Console(file=AsciiStream()))
    assert look("✓ met · ✕ not met ▲ 0.44 ≥ 0.40 ≤ − →") == "+ met | x not met ^ 0.44 >= 0.40 <= - ->"
    assert look.signed(-0.25) == "-0.25"

    class Utf8Stream(io.StringIO):
        encoding = "utf-8"

    assert _Look(Console(file=Utf8Stream())).signed(-0.25) == "\N{MINUS SIGN}0.25"


def test_verify_runs_code_named_in_results_only_when_asked(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "60")  # narrower than the hint, which must still print on one line
    code = "benchtop_grade.adapters:hold_position"
    graded = _run("grade", "p0", "-p", code, "--no-videos", "--workers", "1")
    assert graded.exit_code == 0
    path = str(tmp_path / "outputs/benchtop/grade/p0_cli/results.json")
    hint = f"--verify outputs/benchtop/grade/p0_cli/results.json -p {code}"
    verify = next(line for line in graded.output.splitlines() if line.startswith("Verify:"))
    assert verify.endswith(hint)  # one unwrapped line that can be copied and still runs the code
    refused = _run("grade", "p0", "--verify", path)
    assert refused.exit_code == 1
    assert "Verifying" in refused.output  # the static checks are still shown
    assert "is Python code (benchtop_grade.adapters:hold_position)" in refused.output
    allowed = _run(
        "grade", "p0", "--verify", path, "-p", code, "--sample", "1", "--sample-seed", "7", "--workers", "1"
    )
    assert allowed.exit_code == 0, allowed.output
    assert "(sample seed 7)" in allowed.output


CHECKS_ONLY = """\
schema_version: 1
project: p0_cli
title: "Checks only"
checks:
  - {id: quiz_score, description: "Share of right answers.", unit: "%"}
grades:
  pass:
    - {check: quiz_score, op: ">=", value: 80}
"""


def test_a_checks_only_rubric_is_graded_from_checks_json_without_a_policy(
    project: Path, tmp_path: Path
) -> None:
    (project / "rubric.yaml").write_text(CHECKS_ONLY)
    (project / "checks.json").write_text('{"quiz_score": 90}')
    result = _run("grade", "p0")
    assert result.exit_code == 0, result.output
    assert "hand-in" in result.output
    assert "Suites" not in result.output
    assert "Measured from your hand-in" not in result.output  # p0_cli has no checker
    assert "Grade: ✓ Pass" in result.output
    run = tmp_path / "outputs" / "benchtop" / "grade" / "p0_cli"
    assert (run / "report.html").is_file()
    verified = _run("grade", "p0", "--verify", str(run / "results.json"))
    assert verified.exit_code == 0, verified.output
    assert "no episodes to re-run" in verified.output
    assert "Verified" in verified.output


def test_a_registered_checker_measures_the_hand_in_and_writes_checks_json(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchtop_lab import checkers
    from benchtop_lab.checkers import Measured, Measurement

    calls: list[tuple[str, str]] = []

    def measure(folder: Path, hand_in: Path) -> Measurement:
        calls.append((folder.name, hand_in.name))
        return Measurement((Measured("quiz_score", 100.0, "10 of 10 right"),))

    monkeypatch.setitem(checkers.CHECKERS, "p0_cli", measure)
    (project / "rubric.yaml").write_text(CHECKS_ONLY)
    (project / "checks.json").write_text('{"quiz_score": 0}')  # a hand-written value is not trusted
    result = _run("grade", "p0", "--out", "run")
    assert result.exit_code == 0, result.output
    assert re.search(r"quiz_score\s+100 %\s+10 of 10 right", result.output)
    assert json.loads((tmp_path / "run" / "checks.json").read_text()) == {"quiz_score": 100}
    assert "Grade: ✓ Pass" in result.output
    (tmp_path / "subs" / "ana").mkdir(parents=True)
    batch = _run("grade", "p0", "--batch", "subs", "--out", "graded")
    assert batch.exit_code == 0, batch.output
    assert json.loads((tmp_path / "graded" / "ana" / "checks.json").read_text()) == {"quiz_score": 100}
    assert calls == [("p0_cli", "p0_cli"), ("p0_cli", "ana")]


def test_a_registered_checker_also_measures_a_rubric_that_grades_policies(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P3: policies graded on suites, and checks measured from the hand-in by the project's checker."""
    from benchtop_lab import checkers
    from benchtop_lab.checkers import Measured, Measurement

    def measure(folder: Path, hand_in: Path) -> Measurement:
        return Measurement((Measured("sizes", 3.0, "Sizes trained and graded: 25, 50, 100."),))

    rubric = RUBRIC.replace(
        "reflections:\n", 'checks:\n  - {id: sizes, description: "Sizes graded."}\nreflections:\n'
    ).replace("  merit:\n", '  merit:\n    - {check: sizes, op: ">=", value: 3}\n')
    monkeypatch.setitem(checkers.CHECKERS, "p0_cli", measure)
    (project / "rubric.yaml").write_text(rubric)
    (project / "checks.json").write_text('{"sizes": 0}')  # a hand-written value is not trusted
    args = ("grade", "p0", "--policy", "expert", "--no-videos", "--workers", "1")
    result = _run(*args, "--out", "measured")
    assert result.exit_code == 0, result.output
    assert "Measured from your hand-in" in result.output
    assert re.search(r"sizes\s+3\s+Sizes trained and graded: 25, 50, 100\.", result.output)
    run = tmp_path / "measured"
    assert json.loads((run / "checks.json").read_text()) == {"sizes": 3}
    met = [c for c in json.loads((run / "results.json").read_text())["grade"]["criteria"] if c["met"]]
    assert {"check": "sizes", "op": ">=", "value": 3.0} in [c["criterion"] for c in met]

    # A practice run counts for nothing, so the hand-in is not measured, and checks.json is still not read.
    practice = _run(*args, "--suites", "nominal", "--out", "practice")
    assert practice.exit_code == 0, practice.output
    assert "Measured from your hand-in" not in practice.output
    assert not (tmp_path / "practice" / "checks.json").exists()
    criteria = json.loads((tmp_path / "practice" / "results.json").read_text())["grade"]["criteria"]
    sizes = [c for c in criteria if c["criterion"].get("check") == "sizes"]
    assert [c["met"] for c in sizes] == [False]
    # It says why, without sending the learner to a checks.json that is never read.
    assert sizes[0]["detail"] == f"not measured: {PRACTICE_NOTE}"
    assert "checks.json" not in sizes[0]["detail"]

    monkeypatch.delitem(checkers.CHECKERS, "p0_cli")  # without a checker, checks.json is read as before
    plain = _run(*args, "--out", "read")
    assert plain.exit_code == 0, plain.output
    assert "Measured from your hand-in" not in plain.output
    assert not (tmp_path / "read" / "checks.json").exists()
    criteria = json.loads((tmp_path / "read" / "results.json").read_text())["grade"]["criteria"]
    assert [c["met"] for c in criteria if c["criterion"].get("check") == "sizes"] == [False]  # read: 0


def test_a_practice_batch_measures_no_checks_and_says_why(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-057: a batch with --suites or --episodes is practice, so the checker does not run (as for one)."""
    from benchtop_lab import checkers
    from benchtop_lab.checkers import Measured, Measurement

    calls: list[str] = []

    def measure(folder: Path, hand_in: Path) -> Measurement:
        calls.append(hand_in.name)
        return Measurement((Measured("sizes", 3.0, "Sizes trained and graded: 25, 50, 100."),))

    def load(name: str, target: str, rubric: Rubric, **options: Any) -> GradedPolicy:
        return real_load_policy(name, "expert", rubric, base=options["base"])

    rubric = RUBRIC.replace(
        "reflections:\n", 'checks:\n  - {id: sizes, description: "Sizes graded."}\nreflections:\n'
    ).replace("  merit:\n", '  merit:\n    - {check: sizes, op: ">=", value: 3}\n')
    (project / "rubric.yaml").write_text(rubric)
    monkeypatch.setitem(checkers.CHECKERS, "p0_cli", measure)
    monkeypatch.setattr("benchtop_grade.batch.load_policy", load)
    (tmp_path / "subs" / "ana" / "policy").mkdir(parents=True)
    (tmp_path / "subs" / "ana" / "policy" / "config.json").write_text("{}")
    (tmp_path / "subs" / "ana" / "checks.json").write_text('{"sizes": 9}')  # never read
    args = ("grade", "p0", "--batch", "subs", "--no-videos", "--workers", "1")
    for extra, out in ((("--suites", "nominal"), "suites"), (("--episodes", "1"), "episodes")):
        result = _run(*args, *extra, "--out", out)
        assert result.exit_code == 0, result.output
        assert calls == []
        criteria = json.loads((tmp_path / out / "ana" / "results.json").read_text())["grade"]["criteria"]
        sizes = [(c["met"], c["detail"]) for c in criteria if c["criterion"].get("check") == "sizes"]
        assert sizes == [(False, f"not measured: {PRACTICE_NOTE}")]
        assert json.loads((tmp_path / out / "ana" / "checks.json").read_text()) == {}
    official = _run(*args, "--out", "official")
    assert official.exit_code == 0, official.output
    assert calls == ["ana"]
    assert json.loads((tmp_path / "official" / "ana" / "checks.json").read_text()) == {"sizes": 3}


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        (("-p", "expert"), 2, "p0_cli grades no policy, so --policy has nothing to grade."),
        (("--episodes", "3"), 2, "p0_cli grades no policy, so --episodes has nothing to change."),
        (("--suites", "nominal"), 2, "p0_cli grades no policy, so --suites has nothing to change."),
    ],
    ids=["policy", "episodes", "suites"],
)
def test_a_checks_only_grade_refuses_policy_options_with_a_next_step(
    project: Path, args: tuple[str, ...], code: int, message: str
) -> None:
    (project / "rubric.yaml").write_text(CHECKS_ONLY)
    result = _run("grade", "p0", *args)
    assert result.exit_code == code
    assert message in result.output
    assert "Next:" in result.output


def test_the_cli_labels_a_criterion_over_several_policies() -> None:
    from benchtop_grade.models import MetricCriterion
    from benchtop_lab.grade.present import criterion_label

    best = MetricCriterion(
        suite="nominal", metric="success_lb95", op=">=", value=0.3, policies=["mlp", "act"], aggregate="max"
    )
    assert criterion_label(best) == "success_lb95 on nominal (max of mlp, act)"


def test_the_verify_hint_names_code_policies_and_their_pythonpath(monkeypatch: pytest.MonkeyPatch) -> None:
    from benchtop_lab.grade.commands import _verify_hint

    command = ["benchtop", "grade", "rubric.yaml", "--verify", "outputs/grade/results.json"]
    monkeypatch.delenv("PYTHONPATH", raising=False)
    assert (
        _verify_hint(command, ["expert"]) == "benchtop grade rubric.yaml --verify outputs/grade/results.json"
    )
    assert _verify_hint(command, None).endswith("results.json")
    assert _verify_hint(command, ["expert:pick_lift"]).endswith("results.json")  # built in, not code
    assert _verify_hint(command, ["p1.expert:PickLiftFSM"]).endswith("results.json -p p1.expert:PickLiftFSM")
    monkeypatch.setenv("PYTHONPATH", "my starter")
    hint = _verify_hint(command, ["mlp=outputs/mlp", "act=p3.policy:Act"])
    assert hint == f"PYTHONPATH='my starter' {shlex.join(command)} -p act=p3.policy:Act"
    assert not _verify_hint(command, ["outputs/mlp"]).startswith("PYTHONPATH")  # no code: no PYTHONPATH
