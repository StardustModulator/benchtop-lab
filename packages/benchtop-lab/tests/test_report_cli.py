# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop report` through Typer's runner, on the example results."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from benchtop_grade.documents import dump_results, file_sha256, write_results
from benchtop_grade.examples import example_results
from benchtop_lab.cli import app

if TYPE_CHECKING:
    from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
RUBRIC = """\
schema_version: 1
project: p3_first_policy
title: "Your first policy"
task: pick_place
policies: [act_state, mlp_bc]
policy_inputs: [state, environment_state]
suites:
  - {id: nominal, episodes: 20}
  - {id: mass, episodes: 10, perturbation: {family: object_mass, severity: 2}}
grades:
  pass:
    - {suite: nominal, metric: success_lb95, op: ">=", value: 0.60}
reflections:
  - {id: scaling_explanation, prompt: "Explain why success changed with the number of demos."}
"""


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "160")
    folder = tmp_path / "outputs" / "run"
    write_results(example_results(), folder / "results.json")
    return folder


def _run(*args: str) -> Any:
    return CliRunner().invoke(app, ["report", *args], catch_exceptions=False)


def test_report_from_a_run_folder(run: Path) -> None:
    result = _run(str(run))
    assert result.exit_code == 0, result.output
    assert not ANSI.search(result.output)
    assert "✓ Report cards written." in result.output
    assert "rubric of p3_first_policy was not found" in result.output
    html = (run / "report.html").read_text(encoding="utf-8")
    assert "<h1>p3_first_policy</h1>" in html
    assert (run / "report.md").read_text(encoding="utf-8").startswith("# p3_first_policy: ✓ Merit")


def test_report_uses_the_project_rubric_and_reflections(run: Path, tmp_path: Path) -> None:
    project = tmp_path / "projects" / "p3_first_policy"
    project.mkdir(parents=True)
    (project / "rubric.yaml").write_text(RUBRIC)
    (project / "reflections.md").write_text("## scaling_explanation\nMore demos, more coverage.\n")
    results = example_results().model_copy(update={"rubric_sha256": file_sha256(project / "rubric.yaml")})
    (run / "results.json").write_text(dump_results(results))
    out = tmp_path / "shared"
    result = _run(str(run / "results.json"), "--out", str(out))
    assert result.exit_code == 0, result.output
    assert "not found" not in result.output
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "<h1>Your first policy</h1>" in html
    assert "More demos, more coverage." in html
    assert not (run / "report.html").exists()


def test_a_changed_rubric_is_reported(run: Path, tmp_path: Path) -> None:
    rubric = tmp_path / "rubric.yaml"
    rubric.write_text(RUBRIC)
    result = _run(str(run), "--rubric", str(rubric))
    assert result.exit_code == 0, result.output
    assert "▲ The rubric at" in result.output
    assert "has changed since this run" in result.output


def test_missing_results_say_what_to_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    result = CliRunner().invoke(app, ["report", str(tmp_path)])
    assert result.exit_code == 2
    assert "No results file at" in result.output
    assert "benchtop report outputs/benchtop/grade/" in result.output


def test_invalid_results_fail_cleanly(run: Path) -> None:
    (run / "results.json").write_text("{}")
    result = CliRunner().invoke(app, ["report", str(run)])
    assert result.exit_code == 1
    assert "results.json" in result.output


def test_missing_submission_folder(run: Path, tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["report", str(run), "--submission", str(tmp_path / "nope")])
    assert result.exit_code == 2
    assert "No submission folder" in result.output
