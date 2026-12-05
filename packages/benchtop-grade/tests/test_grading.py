# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Grading a project end to end (`benchtop_grade.grading`) and verifying it (`benchtop_grade.verify`)."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import load_results, load_rubric
from benchtop_grade.episode import suite_seeds
from benchtop_grade.grading import (
    GradeOptions,
    env_config_for,
    find_rubric,
    grade,
    seed_list_sha256,
    select_suites,
)
from benchtop_grade.models import CriterionResult, Grade
from benchtop_grade.policy_spec import GradedPolicy, load_policy
from benchtop_grade.scoring import Submission
from benchtop_grade.submission import read_submission
from benchtop_grade.verify import policy_targets, static_findings, verify

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_grade.models import Rubric

RUBRIC = """\
schema_version: 1
project: p0_grading
title: "Grading test"
task: reach
policies: [expert, still]
policy_inputs: [state]
suites:
  - {id: nominal, episodes: 3}
  - {id: dim, episodes: 2, perturbation: {family: lighting, severity: 1}}
grades:
  pass:
    - {suite: nominal, metric: success_rate, op: ">=", value: 0.5, policy: expert}
  merit:
    - {artifact: versus}
    - {reflection: why, min_words: 3}
artifacts:
  - {id: versus, kind: comparison, policies: [expert, still], suites: [nominal]}
reflections:
  - {id: why, prompt: "Why does the expert win?"}
"""
FAST = GradeOptions(workers=1, progress=False)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "projects" / "p0_grading"
    folder.mkdir(parents=True)
    (folder / "rubric.yaml").write_text(RUBRIC)
    (folder / "reflections.md").write_text("## why\nIt reads the target pose.\n")
    return folder


def _policies(project: Path, still: str = "benchtop_grade.adapters:hold_position") -> list[GradedPolicy]:
    rubric = load_rubric(project / "rubric.yaml")
    return [
        load_policy("expert", "expert", rubric, base=project),
        load_policy("still", still, rubric, base=project),
    ]


def _grade(project: Path, run_dir: Path, options: GradeOptions = FAST) -> tuple[Path, Path]:
    rubric_path = project / "rubric.yaml"
    rubric = load_rubric(rubric_path)
    outcome = grade(
        rubric,
        rubric_path,
        _policies(project),
        read_submission(project, rubric),
        run_dir=run_dir,
        options=options,
    )
    return outcome.path, rubric_path


def test_find_rubric_by_path_folder_name_and_prefix(project: Path, tmp_path: Path) -> None:
    rubric = project / "rubric.yaml"
    assert find_rubric(rubric) == rubric
    assert find_rubric(project) == rubric
    assert find_rubric("p0_grading", root=tmp_path) == rubric
    assert find_rubric("p0", root=tmp_path) == rubric
    other = tmp_path / "projects" / "p0_other"
    other.mkdir()
    (other / "rubric.yaml").write_text(RUBRIC)
    assert find_rubric("p0_grading", root=tmp_path) == rubric
    with pytest.raises(BenchtopError, match="matches several projects"):
        find_rubric("p0", root=tmp_path)
    with pytest.raises(BenchtopError, match="There is no project 'p9'"):
        find_rubric("p9", root=tmp_path)


def test_select_suites_marks_overrides_as_practice(project: Path) -> None:
    rubric = load_rubric(project / "rubric.yaml")
    suites, official = select_suites(rubric, (), None)
    assert ([s.id for s in suites], official) == (["nominal", "dim"], True)
    suites, official = select_suites(rubric, ("dim",), None)
    assert ([s.id for s in suites], official) == (["dim"], False)
    suites, official = select_suites(rubric, ("dim", "nominal"), None)
    assert ([s.id for s in suites], official) == (["nominal", "dim"], True)
    suites, official = select_suites(rubric, (), 7)
    assert ([s.episodes for s in suites], official) == ([7, 7], False)
    suites, official = select_suites(rubric, (), 3)
    assert official is False  # `dim` has 2 episodes in the rubric
    with pytest.raises(BenchtopError, match="has no suite 'hard'"):
        select_suites(rubric, ("hard",), None)
    with pytest.raises(BenchtopError, match="out of range"):
        select_suites(rubric, (), 0)


def test_env_config_follows_the_rubric_inputs(project: Path) -> None:
    rubric = load_rubric(project / "rubric.yaml")
    assert env_config_for(rubric).cameras == ()
    assert env_config_for(rubric).environment_state is False
    vision = rubric.model_copy(
        update={"policy_inputs": ["state", "wrist", "environment_state"], "image_size": (96, 64)}
    )
    config = env_config_for(vision)
    assert (config.cameras, config.image_size, config.environment_state) == (("wrist",), (96, 64), True)


def test_grade_writes_valid_results_and_resumes(project: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    path, _ = _grade(project, run_dir)
    results = load_results(path)
    assert results.official is True
    assert results.exam_salt == "p0_grading"
    assert results.task_versions == {"reach": 1}
    assert [p.id for p in results.policies] == ["expert", "still"]
    expert, still = results.policies
    assert (expert.kind, expert.ref, still.kind) == ("expert", "reach", "callable")
    assert [s.suite_id for s in expert.suites] == ["nominal", "dim"]
    assert [e.seed for e in expert.suites[0].episodes] == suite_seeds("exam", "reach", 3, "p0_grading")
    assert results.seed_list_sha256 == seed_list_sha256(expert.suites)
    assert expert.suites[0].successes == 3
    assert still.suites[0].successes == 0
    assert [(c.suite_id, c.policy_a, c.policy_b) for c in results.comparisons] == [
        ("nominal", "expert", "still"),
        ("dim", "expert", "still"),
    ]
    assert results.grade.level == "merit"
    assert [c.met for c in results.grade.criteria] == [True, True, True]

    files = sorted((run_dir / "episodes").rglob("*.jsonl"))
    assert len(files) == 4
    sizes = [f.stat().st_size for f in files]
    again, _ = _grade(project, run_dir)  # resumes: every episode is already recorded
    assert [f.stat().st_size for f in sorted((run_dir / "episodes").rglob("*.jsonl"))] == sizes
    assert load_results(again).policies == results.policies


def test_a_practice_run_is_not_official_and_keeps_separate_resume_files(
    project: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    path, _ = _grade(project, run_dir, replace(FAST, suites=("nominal",), episodes=1))
    results = load_results(path)
    assert results.official is False
    assert [s.n for s in results.policies[0].suites] == [1]
    # The comparison artifact only needs `nominal`; the Pass metric is met on one episode.
    assert results.grade.level == "merit"
    _grade(project, run_dir, replace(FAST, suites=("nominal",), episodes=2))
    assert len(list((run_dir / "episodes" / "expert").glob("nominal-*.jsonl"))) == 2


def test_verify_a_fresh_run(project: Path, tmp_path: Path) -> None:
    path, rubric_path = _grade(project, tmp_path / "run")
    results, rubric = load_results(path), load_rubric(rubric_path)
    targets = policy_targets(results, project)
    assert targets == {"expert": "expert", "still": "benchtop_grade.adapters:hold_position"}
    policies = {name: load_policy(name, target, rubric, base=project) for name, target in targets.items()}
    report = verify(results, rubric, rubric_path, policies, sample=2, workers=1)
    assert report.verified, report.findings
    assert report.same_platform
    assert len(report.checks) == 8  # 2 policies x 2 suites x 2 seeds
    assert not any(check.differences for check in report.checks)


def test_verify_catches_a_different_policy(project: Path, tmp_path: Path) -> None:
    path, rubric_path = _grade(project, tmp_path / "run")
    results, rubric = load_results(path), load_rubric(rubric_path)
    swapped = {
        "expert": load_policy("expert", "benchtop_grade.adapters:hold_position", rubric, base=project),
        "still": load_policy("still", "expert", rubric, base=project),
    }
    report = verify(results, rubric, rubric_path, swapped, sample=1, workers=1)
    assert not report.verified
    assert all(f.kind == "mismatch" for f in report.findings)
    assert any("success True → False" in f.message for f in report.findings)


def test_verify_tolerates_a_flip_across_platforms(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, rubric_path = _grade(project, tmp_path / "run")
    results, rubric = load_results(path), load_rubric(rubric_path)
    monkeypatch.setattr("benchtop_grade.verify.same_platform", lambda _results: False)
    policies = {
        "expert": load_policy("expert", "expert", rubric, base=project),
        # One flipped episode out of the eight re-runs is within the cross-platform tolerance of one.
        "still": load_policy("still", "benchtop_grade.adapters:hold_position", rubric, base=project),
    }
    report = verify(results, rubric, rubric_path, policies, sample=2, workers=1)
    assert (report.same_platform, report.tolerance, report.verified) == (False, 1, True)


def test_static_findings_flag_stale_tasks_and_changed_inputs(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, rubric_path = _grade(project, tmp_path / "run")
    results = load_results(path)
    rubric = load_rubric(rubric_path)
    assert static_findings(results, rubric, rubric_path) == []

    monkeypatch.setattr("benchtop_grade.verify.task_versions", lambda tasks: dict.fromkeys(tasks, 2))
    report = verify(results, rubric, rubric_path, {}, sample=3)
    assert report.stale
    assert report.checks == []  # a changed task is not re-run
    assert "task_version 1; this install has 2" in report.findings[0].message
    monkeypatch.setattr("benchtop_grade.verify.task_versions", lambda tasks: dict.fromkeys(tasks, 1))

    rubric_path.write_text(RUBRIC.replace("task: reach\n", "task: reach\nexam_salt: other-salt\n"))
    edited = load_rubric(rubric_path)
    messages = [f.message for f in static_findings(results, edited, rubric_path)]
    assert any("rubric.yaml changed" in m for m in messages)
    assert any("exam salt 'p0_grading'; the rubric now uses 'other-salt'" in m for m in messages)

    weights = GradedPolicy(
        "expert", load_policy("expert", "expert", rubric, base=project).adapter, "id", "0" * 64
    )
    recorded = results.model_copy(
        update={
            "policies": [
                results.policies[0].model_copy(update={"checkpoint_sha256": "1" * 64}),
                results.policies[1],
            ]
        }
    )
    messages = [f.message for f in static_findings(recorded, rubric, project / "rubric.yaml", [weights])]
    assert any("weights are not the ones graded" in m for m in messages)


def test_static_findings_recompute_the_grade_and_the_seeds(project: Path, tmp_path: Path) -> None:
    path, rubric_path = _grade(project, tmp_path / "run")
    results, rubric = load_results(path), load_rubric(rubric_path)
    first = results.grade.criteria[0]
    lowered = CriterionResult(level=first.level, criterion=first.criterion, met=False, detail="edited")
    criteria = [lowered, *results.grade.criteria[1:]]
    edited = results.model_copy(update={"grade": Grade(level="fail", criteria=criteria)})
    findings = static_findings(edited, rubric, rubric_path)
    assert [f.kind for f in findings] == ["mismatch"]
    assert "recorded as not met" in findings[0].message

    data = json.loads(path.read_text())
    data["seed_list_sha256"] = "0" * 64
    data["exam_salt"] = "p0_grading-other"
    (tmp_path / "bad.json").write_text(json.dumps(data))
    findings = static_findings(load_results(tmp_path / "bad.json"), rubric, rubric_path)
    messages = [f.message for f in findings]
    assert any("did not run the exam seeds of salt 'p0_grading-other'" in m for m in messages)
    assert any("seed_list_sha256" in m for m in messages)

    other = rubric.model_copy(update={"project": "p0_other"})
    assert [f.message for f in static_findings(results, other, rubric_path)] == [
        "results.json is for project `p0_grading`, not `p0_other`"
    ]


def test_grade_needs_a_policy(project: Path, tmp_path: Path) -> None:
    rubric = load_rubric(project / "rubric.yaml")
    with pytest.raises(BenchtopError, match="No policy to grade"):
        grade(rubric, project / "rubric.yaml", [], Submission(), run_dir=tmp_path)


def test_rubric_salt_defaults_to_the_project_and_refuses_padding(project: Path) -> None:
    rubric = load_rubric(project / "rubric.yaml")
    assert rubric.salt == "p0_grading"
    assert rubric.model_copy(update={"exam_salt": "spring-2027"}).salt == "spring-2027"
    data = rubric.model_dump(by_alias=True)
    for bad in ("", " padded", "x" * 201):
        with pytest.raises(ValueError, match="exam_salt"):
            type(rubric).model_validate({**data, "exam_salt": bad})


def test_runner_runs_only_the_requested_seeds_of_the_plan(project: Path) -> None:
    from benchtop_grade.adapters import ExpertAdapter
    from benchtop_grade.runner import SuiteRunner

    rubric = load_rubric(project / "rubric.yaml")
    suite = rubric.suites[0]
    seeds = suite_seeds("exam", "reach", 3, rubric.salt)
    runner = SuiteRunner(rubric.salt, env_config=env_config_for(rubric), workers=1, progress=False)
    run = runner.run(suite, ExpertAdapter(), task="reach", seeds=[seeds[2], seeds[0]])
    assert [e.seed for e in run.episodes] == [seeds[0], seeds[2]]
    assert run.remaining == (seeds[1],)
    assert run.result is None
    with pytest.raises(BenchtopError, match="not in this suite's plan"):
        runner.run(suite, ExpertAdapter(), task="reach", seeds=[seeds[0], 12345])
    with pytest.raises(BenchtopError, match="more than once"):
        runner.run(suite, ExpertAdapter(), task="reach", seeds=[seeds[0], seeds[0]])


def test_find_submissions_and_the_summary(tmp_path: Path) -> None:
    from benchtop_grade.batch import BatchEntry, find_submissions, write_summary

    with pytest.raises(BenchtopError, match="is not a folder"):
        find_submissions(tmp_path / "missing")
    (tmp_path / "subs" / ".hidden").mkdir(parents=True)
    with pytest.raises(BenchtopError, match="holds no submission folders"):
        find_submissions(tmp_path / "subs")
    (tmp_path / "subs" / "b").mkdir()
    (tmp_path / "subs" / "a").mkdir()
    assert [p.name for p in find_submissions(tmp_path / "subs")] == ["a", "b"]
    out = tmp_path / "out"
    entries = [BatchEntry("a", "pass", False, out / "a" / "results.json"), BatchEntry("b", error="broken")]
    text = write_summary(entries, out).read_text()
    assert text.splitlines() == [
        "submission,grade,official,results,error",
        "a,pass,no (practice),a/results.json,",
        "b,not graded,,,broken",
    ]


def test_resume_files_start_over_when_the_task_version_or_filming_changes(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from benchtop_grade.grading import checkpoint_path

    rubric = load_rubric(project / "rubric.yaml")
    policy = _policies(project)[0]
    config = env_config_for(rubric)

    def path(*, videos: bool = False) -> Path:
        suite = rubric.suites[0]
        return checkpoint_path(
            tmp_path, policy, suite, task="reach", salt=rubric.salt, config=config, videos=videos
        )

    first = path()
    assert first == path()
    assert first.parent == tmp_path / "episodes" / "expert"
    assert path(videos=True) != first
    monkeypatch.setattr("benchtop_grade.grading.make_task", lambda task: SimpleNamespace(task_version=2))
    assert path() != first


def test_verify_notices_a_criterion_removed_from_the_file(project: Path, tmp_path: Path) -> None:
    path, rubric_path = _grade(project, tmp_path / "run")
    results, rubric = load_results(path), load_rubric(rubric_path)
    trimmed = results.grade.criteria[:-1]  # drop the Merit reflection; the rest still earns Merit
    edited = results.model_copy(update={"grade": Grade(level="merit", criteria=trimmed)})
    messages = [f.message for f in static_findings(edited, rubric, rubric_path)]
    assert messages == [
        "results.json lists 2 criteria that are not the rubric's 3 (a criterion was added, removed or edited)"
    ]


def test_one_broken_submission_does_not_stop_the_batch(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from benchtop_grade.batch import grade_batch

    rubric = load_rubric(project / "rubric.yaml")
    subs = tmp_path / "subs"
    for name in ("ada", "bob"):
        for policy in ("expert", "still"):
            (subs / name / "policies" / policy).mkdir(parents=True)
            (subs / name / "policies" / policy / "config.json").write_text("{}")
    if os.name != "nt":
        (subs / "zed").symlink_to(subs / "ada", target_is_directory=True)

    def explode(*args: object, **kwargs: object) -> GradedPolicy:
        raise RuntimeError("safetensors header is corrupt")

    monkeypatch.setattr("benchtop_grade.batch.load_policy", explode)
    entries = grade_batch(rubric, project / "rubric.yaml", subs, tmp_path / "out", options=FAST)
    assert [e.name for e in entries][:2] == ["ada", "bob"]
    assert entries[0].error is not None
    assert entries[0].error.startswith("RuntimeError: safetensors header is corrupt Grade it alone")
    if os.name != "nt":
        assert entries[2].error is not None
        assert "is a symbolic link" in entries[2].error


def test_summary_cells_cannot_become_spreadsheet_formulas(tmp_path: Path) -> None:
    from benchtop_grade.batch import BatchEntry, write_summary

    text = write_summary([BatchEntry("=cmd()", error="-1 +2")], tmp_path).read_text()
    assert text.splitlines()[1] == "'=cmd(),not graded,,,'-1 +2"


CHECKS_ONLY = {
    "project": "p0_lib",
    "title": "Checks only",
    "checks": [{"id": "quiz_score", "description": "Right answers.", "unit": "%"}],
    "grades": {"pass": [{"check": "quiz_score", "op": ">=", "value": 80}]},
}


def _checks_only(tmp_path: Path) -> tuple[Rubric, Path]:
    import yaml

    from benchtop_grade.models import Rubric

    path = tmp_path / "rubric.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, **CHECKS_ONLY}), encoding="utf-8")
    return Rubric.model_validate(CHECKS_ONLY), path


def test_a_checks_only_rubric_is_graded_from_the_hand_in_without_running_anything(tmp_path: Path) -> None:
    rubric, path = _checks_only(tmp_path)
    passed = grade(rubric, path, [], Submission(checks={"quiz_score": 90.0}), run_dir=tmp_path / "run")
    results = load_results(passed.path)
    assert results.checks_only
    assert results.policies == []
    assert results.task_versions == {}
    assert results.official
    assert results.primary_suites == []
    assert results.grade.level == "pass"
    assert results.grade.criteria[0].observed == 90.0
    assert static_findings(results, rubric, path) == []
    failed = grade(rubric, path, [], Submission(checks={"quiz_score": 70.0}), run_dir=tmp_path / "again")
    assert failed.results.grade.level == "fail"
    missing = grade(rubric, path, [], Submission(), run_dir=tmp_path / "none")
    assert missing.results.grade.criteria[0].detail == "no value for `quiz_score` in checks.json"
    unmeasured = Submission(check_notes={"quiz_score": "no outputs/quiz.json: copy starter/quiz.json"})
    noted = grade(rubric, path, [], unmeasured, run_dir=tmp_path / "noted")
    assert (
        noted.results.grade.criteria[0].detail == "not measured: no outputs/quiz.json: copy starter/quiz.json"
    )
    assert passed.reports is not None
    markdown = passed.reports.markdown.read_text(encoding="utf-8")
    html = passed.reports.html.read_text(encoding="utf-8")
    assert "This project grades no policy" in markdown
    assert "## Success by suite" not in markdown
    assert "Failure" not in markdown
    assert "Intervals are 95% Wilson" not in markdown
    assert "This project grades no policy" in html
    assert 'id="success"' not in html
    assert 'id="gallery"' not in html
    assert 'id="failures"' not in html
    assert 'id="criteria"' in html


def test_a_checks_only_grade_refuses_policies_and_practice_options(project: Path, tmp_path: Path) -> None:
    rubric, path = _checks_only(tmp_path)
    policy = _policies(project)[0]
    with pytest.raises(BenchtopError, match="p0_lib grades no policy, but 1 policy was given"):
        grade(rubric, path, [policy], Submission(), run_dir=tmp_path / "run")
    for options, flag in (
        (GradeOptions(episodes=5), "--episodes"),
        (GradeOptions(suites=("nominal",)), "--suites"),
        (GradeOptions(suites=("nominal",), episodes=5), "--suites and --episodes"),
    ):
        with pytest.raises(BenchtopError, match=f"so {flag} has nothing to change"):
            grade(rubric, path, [], Submission(), run_dir=tmp_path / "run", options=options)
    assert not (tmp_path / "run").exists()


def test_grade_batch_measures_each_checks_only_submission_with_the_checker(tmp_path: Path) -> None:
    from dataclasses import dataclass

    from benchtop_grade.batch import grade_batch
    from benchtop_grade.documents import load_results
    from benchtop_grade.submission import read_checks

    @dataclass(frozen=True)
    class Measured:
        values: dict[str, float]
        notes: dict[str, str]

    rubric, path = _checks_only(tmp_path)
    subs = tmp_path / "subs"
    for name, score in (("ana", 100.0), ("ben", 50.0)):
        (subs / name).mkdir(parents=True)
        (subs / name / "score.txt").write_text(str(score))
        (subs / name / "checks.json").write_text('{"quiz_score": 100}')  # ignored: the checker measures
    seen: list[str] = []

    def measure(folder: Path) -> Measured:
        seen.append(folder.name)
        score = float((folder / "score.txt").read_text())
        return Measured({"quiz_score": score}, {"quiz_score": f"{score:g} from score.txt"})

    entries = grade_batch(rubric, path, subs, tmp_path / "out", measure=measure)
    assert seen == ["ana", "ben"]
    assert [(entry.name, entry.level) for entry in entries] == [("ana", "pass"), ("ben", "fail")]
    assert read_checks(tmp_path / "out" / "ben" / "checks.json") == {"quiz_score": 50.0}
    details = [c.detail for c in load_results(tmp_path / "out" / "ben" / "results.json").grade.criteria]
    assert "50\N{NO-BREAK SPACE}% not ≥ 80\N{NO-BREAK SPACE}%: 50 from score.txt" in details  # says why

    # A broken checks.json in a submission is never read when the project has a checker (ADR-053).
    (subs / "ana" / "checks.json").write_text('{"quiz_score": "x"}')
    again = grade_batch(rubric, path, subs, tmp_path / "again", measure=measure)
    assert [(entry.level, entry.error) for entry in again] == [("pass", None), ("fail", None)]
    (subs / "ana" / "checks.json").write_text('{"quiz_score": 100}')
    unmeasured = grade_batch(rubric, path, subs, tmp_path / "plain")
    assert [entry.level for entry in unmeasured] == ["pass", "pass"]
    with pytest.raises(BenchtopError, match="--episodes has nothing to change"):
        grade_batch(rubric, path, subs, tmp_path / "x", options=GradeOptions(episodes=3))
