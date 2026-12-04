# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""S38: the threshold evidence (`tools/calibration_evidence.py`) and the committed calibration records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import calibrate_dataset as cd
import calibrate_kinematics as ck
import calibration_evidence as ce
from benchtop_core.stats.intervals import wilson_interval
from benchtop_grade.documents import load_rubric
from benchtop_grade.models import Rubric

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "baselines" / "calibration"


def _suite(suite_id: str, successes: int, n: int = 10) -> dict[str, Any]:
    return {
        "suite_id": suite_id,
        "task": "pick_lift",
        "split": "exam",
        "region": "in_distribution",
        "perturbation": None,
        "n": n,
        "successes": successes,
        "rate": successes / n,
        "lb95": 0.123456,
        "ub95": 0.987654,
        "stage_funnel": [{"stage": "reach", "entered": n}, {"stage": "grasp", "entered": successes}],
        "taxonomy_counts": {"missed_grasp": n - successes},
        "episodes": [{"seed": 1}],
    }


def _results() -> dict[str, Any]:
    return {
        "benchtop_version": "0.1.0",
        "sim_version": "0.1.0",
        "seed_list_sha256": "ab" * 32,
        "fingerprint": {"packages": {"mujoco": "4.0.1", "numpy": "2", "torch": "2.15.0"}},
        "policies": [
            {
                "id": "policy",
                "ref": "expert",
                "checkpoint_sha256": "cd" * 32,
                "suites": [_suite("nominal", 9), _suite("mass2", 7)],
            }
        ],
    }


def test_summarise_keeps_suite_statistics_and_drops_episode_records() -> None:
    summary = ce.summarise_results(_results())
    suites = summary["policies"]["policy"]["suites"]
    assert list(suites) == ["nominal", "mass2"]
    nominal = suites["nominal"]
    assert (nominal["episodes"], nominal["successes"], nominal["lb95"], nominal["ub95"]) == (
        10,
        9,
        0.1235,
        0.9877,
    )
    assert nominal["stage_funnel"] == {"reach": 10, "grasp": 9}
    assert nominal["failure_categories"] == {"missed_grasp": 1}
    assert "episodes" not in json.dumps(suites).replace('"episodes": 10', "")
    assert summary["packages"] == {"mujoco": "4.0.1", "torch": "2.15.0"}


def test_resolve_follows_json_pointers_and_names_the_missing_step() -> None:
    document = {"a": [{"b/c": 1, "d~e": 2}]}
    assert ce.resolve(document, "/a/0/b~1c") == 1
    assert ce.resolve(document, "/a/0/d~0e") == 2
    with pytest.raises(ce.EvidenceError, match="has no 'x'"):
        ce.resolve(document, "/a/0/x")
    with pytest.raises(ce.EvidenceError, match="has no '3'"):
        ce.resolve(document, "/a/3")
    with pytest.raises(ce.EvidenceError, match="starts with '/'"):
        ce.resolve(document, "a")


def test_reference_values_must_be_numbers_in_readable_files(tmp_path: Path) -> None:
    (tmp_path / "e.json").write_text(json.dumps({"n": 3, "flag": True, "text": "x"}), encoding="utf-8")
    assert ce.reference_value("e.json#/n", tmp_path) == 3.0
    for pointer in ("/flag", "/text"):
        with pytest.raises(ce.EvidenceError, match="not a finite number"):
            ce.reference_value(f"e.json#{pointer}", tmp_path)
    with pytest.raises(ce.EvidenceError, match="cannot read evidence"):
        ce.reference_value("missing.json#/n", tmp_path)


def _threshold(**changes: Any) -> ce.Threshold:
    base = ce.Threshold(
        project="p9_test",
        id="rate",
        level="pass",
        op=">=",
        value=0.8,
        description="A rate.",
        status="calibrated",
        evidence=("e.json#/good",),
        margin=0.05,
    )
    return replace(base, **changes)


@pytest.mark.parametrize(
    ("op", "value", "margin", "expected"),
    [
        (">=", 0.85, 0.05, True),
        ("<=", 0.76, 0.05, False),
        (">=", 0.84, 0.05, False),
        (">", 0.85, 0.05, False),
        ("<", 0.74, 0.05, True),
        ("<", 0.75, 0.05, False),
        ("<=", 0.75, 0.05, True),
    ],
)
def test_meets_applies_the_margin_in_the_passing_direction(
    op: ce.Op, value: float, margin: float, expected: bool
) -> None:
    assert ce.meets(_threshold(op=op), value, margin=margin) is expected


def test_judge_backs_a_calibrated_threshold_only_with_evidence_that_clears_it(tmp_path: Path) -> None:
    (tmp_path / "e.json").write_text(json.dumps({"good": 0.9, "close": 0.82, "bad": 0.5}), encoding="utf-8")
    assert ce.judge(_threshold(rejects=("e.json#/bad",)), tmp_path).problems == ()
    close = ce.judge(_threshold(evidence=("e.json#/close",)), tmp_path)
    assert "with a margin of 0.05" in close.problems[0]
    lax = ce.judge(_threshold(rejects=("e.json#/close",)), tmp_path)
    assert "the known-bad e.json#/close = 0.82 passes" in lax.problems[0]
    assert "names no evidence" in ce.judge(_threshold(evidence=()), tmp_path).problems[0]
    provisional = _threshold(status="provisional", evidence=("e.json#/bad",))
    assert "does not say what blocks" in ce.judge(provisional, tmp_path).problems[0]
    assert ce.judge(replace(provisional, blocked_by="a policy"), tmp_path).problems == ()


def test_every_committed_threshold_stands_on_its_evidence() -> None:
    thresholds = ce.load_thresholds(CALIBRATION / "thresholds.json")
    problems = [p for t in thresholds for p in ce.judge(t, CALIBRATION).problems]
    assert problems == []
    assert {t.project for t in thresholds} == {
        "p1_kinematics",
        "p2_demonstrations",
        "p3_first_policy",
        "p4_seeing_is_believing",
        "p5_when_averaging_fails",
        "p6_language_in_the_loop",
        "p7_debugging_clinic",
    }


def test_the_calibrated_values_are_plan_s_and_the_adrs() -> None:
    """A changed threshold must change PLAN §5.3, ADR-047/ADR-048/ADR-051 and this table together."""
    values = {
        (t.project, t.id): (t.level, t.op, t.value, t.status)
        for t in ce.load_thresholds(CALIBRATION / "thresholds.json")
    }
    assert values == {
        ("p1_kinematics", "fk_max_error_mm"): ("pass", "<", 1.0, "calibrated"),
        ("p1_kinematics", "ik_median_error_mm"): ("pass", "<", 5.0, "calibrated"),
        ("p1_kinematics", "ik_within_1cm"): ("pass", ">=", 0.95, "calibrated"),
        ("p1_kinematics", "expert_nominal"): ("pass", ">=", 0.85, "calibrated"),
        ("p1_kinematics", "expert_object_mass"): ("merit", ">=", 0.70, "calibrated"),
        ("p1_kinematics", "expert_friction"): ("merit", ">=", 0.70, "calibrated"),
        ("p2_demonstrations", "doctor_score"): ("pass", ">=", 90, "calibrated"),
        ("p2_demonstrations", "doctor_errors"): ("pass", "<=", 0, "calibrated"),
        ("p2_demonstrations", "workspace_coverage"): ("pass", ">=", 0.80, "calibrated"),
        ("p3_first_policy", "cpu_policy_nominal"): ("pass", ">=", 0.30, "calibrated"),
        ("p3_first_policy", "act_state_gpu_nominal"): ("pass", ">=", 0.60, "provisional"),
        ("p3_first_policy", "act_state_gpu_distinction"): ("distinction", ">=", 0.80, "provisional"),
        ("p4_seeing_is_believing", "vision_nominal"): ("pass", ">=", 0.60, "provisional"),
        ("p4_seeing_is_believing", "vision_robustness_mean"): ("merit", ">=", 0.40, "provisional"),
        ("p5_when_averaging_fails", "diffusion_nominal"): ("pass", ">=", 0.60, "provisional"),
        ("p5_when_averaging_fails", "route_share_min"): ("merit", ">=", 0.25, "provisional"),
        ("p5_when_averaging_fails", "route_share_max"): ("merit", "<=", 0.75, "provisional"),
        ("p6_language_in_the_loop", "smolvla_nominal"): ("pass", ">=", 0.50, "provisional"),
        ("p6_language_in_the_loop", "instruction_success_min"): ("merit", ">=", 0.40, "provisional"),
        ("p6_language_in_the_loop", "wrong_object_rate"): ("merit", "<=", 0.10, "provisional"),
        ("p7_debugging_clinic", "fix_restores_within"): ("merit", "<=", 0.10, "provisional"),
    }


def test_every_gpu_threshold_names_its_measurement_and_what_blocks_it() -> None:
    """ADR-051: without D2 the GPU bars stay provisional, each tied to the rubric criterion measuring it."""
    gpu = [
        t
        for t in ce.load_thresholds(CALIBRATION / "thresholds.json")
        if t.project.startswith(("p4_", "p5_", "p6_")) or t.id == "act_state_gpu_nominal"
    ]
    assert len(gpu) == 9
    for threshold in gpu:
        assert threshold.rubric.startswith(f"rubrics/p{threshold.project[1]}-exam100.yaml#/grades/")
        assert "D2" in threshold.blocked_by
        assert "help wanted" in threshold.blocked_by
        assert ce.rubric_problems(threshold, CALIBRATION) == []
    assert all(t.margin > 0 for t in gpu if t.project != "p3_first_policy")


def _rubric_threshold(rubric: str, **changes: Any) -> ce.Threshold:
    base = ce.Threshold("p4_x", "bar", "pass", ">=", 0.6, "d", "provisional", blocked_by="D2", rubric=rubric)
    return replace(base, **changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"value": 0.5}, ">= 0.5 here, >= 0.6 in"),
        ({"op": ">"}, "> 0.6 here, >= 0.6 in"),
        ({"level": "merit"}, "is a merit threshold but"),
    ],
)
def test_a_threshold_that_disagrees_with_its_rubric_criterion_is_reported(
    changes: dict[str, Any], message: str
) -> None:
    pointer = "rubrics/p4-exam100.yaml#/grades/pass/0"
    assert ce.rubric_problems(_rubric_threshold(pointer), CALIBRATION) == []
    problems = ce.judge(_rubric_threshold(pointer, **changes), CALIBRATION).problems
    assert len(problems) == 1
    assert message in problems[0]


@pytest.mark.parametrize(
    ("rubric", "match"),
    [
        ("rubrics/p4-exam100.yaml", "expected rubrics/FILE.yaml"),
        ("rubrics/missing.yaml#/grades/pass/0", "cannot read rubric"),
        ("rubrics/p4-exam100.yaml#/grades/pass/7", "has no '7'"),
        ("rubrics/p4-exam100.yaml#/suites/0", "is not a criterion"),
    ],
)
def test_a_rubric_pointer_that_leads_nowhere_is_an_evidence_error(rubric: str, match: str) -> None:
    with pytest.raises(ce.EvidenceError, match=match):
        ce.rubric_problems(_rubric_threshold(rubric), CALIBRATION)


def test_a_thresholds_file_of_another_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"version": 2, "projects": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown thresholds format 2"):
        ce.load_thresholds(path)


def test_the_measurement_rubrics_are_valid_rubrics() -> None:
    rubrics = sorted((CALIBRATION / "rubrics").glob("*.yaml"))
    assert [path.name for path in rubrics] == [
        "p1-expert.yaml",
        "p3-exam100.yaml",
        "p3-val30.yaml",
        "p4-exam100.yaml",
        "p5-exam100.yaml",
        "p6-exam100.yaml",
    ]
    loaded = [load_rubric(path) for path in rubrics]
    assert all(isinstance(rubric, Rubric) for rubric in loaded)
    assert [suite.episodes for suite in loaded[0].suites] == [100] * 7


def test_p3_s_cpu_pass_bar_needs_39_of_100_and_only_the_noise_injected_reference_clears_it() -> None:
    """ADR-048: LB >= 0.30 on 100 exam episodes is 39 successes; the clean-demonstration recipes fail it."""
    assert wilson_interval(39, 100).low >= 0.30 > wilson_interval(38, 100).low
    exam = json.loads((CALIBRATION / "p3-exam.json").read_text(encoding="utf-8"))
    suites = {name: run["policies"]["policy"]["suites"]["nominal"] for name, run in exam["runs"].items()}
    assert all(suite["episodes"] == 100 and suite["split"] == "exam" for suite in suites.values())
    passing = {name for name, suite in suites.items() if suite["lb95"] >= 0.30}
    assert passing == {"r5_mlp_abs_c30_dart10"}
    assert exam["runs"]["r5_mlp_abs_c30_dart10"]["dart_noise_deg"] == 1.0
    for name, suite in suites.items():
        assert suite["lb95"] == pytest.approx(wilson_interval(suite["successes"], 100).low, abs=1e-4), name
    # The same recipe on clean demonstrations, with 2.5x as many of them, stays below the bar.
    clean = {name for name, run in exam["runs"].items() if run["dart_noise_deg"] == 0.0}
    assert clean >= {"mlp_m3", "r6_mlp_abs_c30_1000"}
    assert all(suites[name]["lb95"] < 0.30 for name in clean)


def test_the_resumed_p3_runs_record_their_setup() -> None:
    record = json.loads((CALIBRATION / "p3-resume.json").read_text(encoding="utf-8"))
    for name, run in record["runs"].items():
        assert run["setup"], name
        assert run["demonstrations"] in {100, 400, 1000}, name
        assert run["policies"]["policy"]["suites"]["nominal"]["split"] == "val", name
    best = max(
        record["runs"],
        key=lambda n: record["runs"][n]["policies"]["policy"]["suites"]["nominal"]["successes"],
    )
    assert best == "r5_mlp_abs_c30_dart10"


def test_the_p3_tuning_log_names_its_best_run_honestly() -> None:
    record = json.loads((CALIBRATION / "p3-tuning.json").read_text(encoding="utf-8"))
    practice = {name: run for name, run in record["runs"].items() if name != "mlp_m1_train"}
    counts = {
        name: run["policies"]["policy"]["suites"]["nominal"]["successes"] for name, run in practice.items()
    }
    assert record["best"]["run"] == max(counts, key=counts.__getitem__)
    assert record["best"]["successes"] == max(counts.values())
    assert all(run["setup"] and run["demonstrations"] in (100, 400, 1000) for run in record["runs"].values())


def test_summarise_command_writes_an_evidence_file(tmp_path: Path) -> None:
    results = tmp_path / "results.json"
    results.write_text(json.dumps(_results()), encoding="utf-8")
    out = tmp_path / "evidence.json"
    assert ce.main(["summarise", str(out), "--description", "d", "--command", "c", f"run={results}"]) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["runs"]["run"]["policies"]["policy"]["suites"]["mass2"]["successes"] == 7
    with pytest.raises(SystemExit, match="NAME=RESULTS_JSON"):
        ce.main(["summarise", str(out), "--description", "d", "--command", "c", str(results)])


def test_check_command_exits_nonzero_when_a_threshold_is_unbacked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "e.json").write_text(json.dumps({"v": 0.5}), encoding="utf-8")
    entry = {
        "id": "rate",
        "level": "pass",
        "op": ">=",
        "value": 0.8,
        "description": "A rate.",
        "status": "calibrated",
        "evidence": ["e.json#/v"],
    }
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"version": 1, "projects": {"p9_x": [entry]}}), encoding="utf-8")
    assert ce.main(["check", "--thresholds", str(path)]) == 1
    assert "BAD  p9_x" in capsys.readouterr().out
    assert ce.main(["check", "--thresholds", str(CALIBRATION / "thresholds.json")]) == 0


def test_error_summaries_are_in_millimetres_to_four_significant_figures() -> None:
    summary = ck.summarise(np.array([0.001, 0.002, 0.02, 2.871e-16]))
    assert (summary.count, summary.max_mm, summary.within_1cm) == (4, 20.0, 0.75)
    assert ck.summarise(np.array([2.871234e-16])).max_mm == 2.871e-13
    for bad in (np.array([]), np.array([np.nan])):
        with pytest.raises(ValueError, match="at least one finite error"):
            ck.summarise(bad)


def test_the_kinematics_protocol_tells_the_reference_from_the_missing_tool_offset() -> None:
    record = ck.measure(seed=5, fk_count=20, ik_count=4)
    fk: Any = record["fk"]
    ik: Any = record["ik"]
    assert fk["errors"]["max_mm"] < 1e-6
    assert fk["bug_missing_tool_offset"]["median_mm"] == pytest.approx(98.86, abs=0.01)
    assert set(ik["solvers"]) == {"dls", "mink", "dls_one_attempt"}
    for name in ("dls", "mink"):
        assert ik["solvers"][name]["converged"] == 4
        assert ik["solvers"][name]["max_mm"] <= 0.1


def test_the_committed_kinematics_record_matches_a_fresh_measurement() -> None:
    """The record is deterministic for its seed: a fresh full measurement equals it (timings aside)."""

    def without_timings(record: Any) -> Any:
        record = json.loads(json.dumps(record))
        for solver in record["ik"]["solvers"].values():
            del solver["seconds"]
        del record["versions"]
        return record

    committed = json.loads((CALIBRATION / "p1-kinematics.json").read_text(encoding="utf-8"))
    assert without_timings(ck.measure()) == without_timings(committed)


def test_the_p1_pass_note_counts_the_successes_the_wilson_bound_needs() -> None:
    """0.85 on 100 episodes needs 92 successes (91 gives 0.838): the note in thresholds.json must say so."""
    from benchtop_core.stats.intervals import wilson_interval

    needed = next(k for k in range(101) if wilson_interval(k, 100).low >= 0.85)
    assert needed == 92
    (expert,) = [t for t in ce.load_thresholds(CALIBRATION / "thresholds.json") if t.id == "expert_nominal"]
    assert f"at least {needed}/100" in expert.notes[0]
    assert f"room for {['eight', 'nine'][needed == 91]} failures" in expert.notes[0]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"op": "=="}, "op must be one of"),
        ({"status": "measured"}, "status must be one of"),
        ({"level": "gold"}, "level must be one of"),
        ({"colour": "red"}, "unknown keys \\['colour'\\]"),
        ({"value": "0.8"}, "value must be a finite number"),
        ({"margin": -0.1}, "margin must be zero or more"),
    ],
)
def test_a_malformed_threshold_is_refused_with_its_name(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    entry = {
        "id": "rate",
        "level": "pass",
        "op": ">=",
        "value": 0.8,
        "description": "A rate.",
        "status": "calibrated",
    }
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"version": 1, "projects": {"p9_x": [{**entry, **change}]}}), encoding="utf-8")
    with pytest.raises(ValueError, match=f"p9_x.rate: {message}"):
        ce.load_thresholds(path)
    missing = {key: value for key, value in entry.items() if key != "op"}
    path.write_text(json.dumps({"version": 1, "projects": {"p9_x": [missing]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys \\['op'\\]"):
        ce.load_thresholds(path)


def test_non_finite_evidence_is_refused(tmp_path: Path) -> None:
    (tmp_path / "e.json").write_text('{"v": NaN}', encoding="utf-8")
    with pytest.raises(ce.EvidenceError, match="not a finite number"):
        ce.reference_value("e.json#/v", tmp_path)


def test_check_reports_missing_evidence_instead_of_crashing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = {
        "id": "rate",
        "level": "pass",
        "op": ">=",
        "value": 0.8,
        "description": "A rate.",
        "status": "calibrated",
        "evidence": ["missing.json#/v"],
    }
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"version": 1, "projects": {"p9_x": [entry]}}), encoding="utf-8")
    assert ce.main(["check", "--thresholds", str(path)]) == 1
    assert "BAD  p9_x.rate: cannot read evidence" in capsys.readouterr().out


def test_the_dataset_calibration_refuses_a_folder_without_a_recording_log(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no recorded workspace region"):
        cd.coverage(tmp_path)


# --- adopt: a GPU notebook's record as evidence (ADR-051) ---


def _record(**changes: Any) -> dict[str, Any]:
    """A full P5 run on a T4 whose exam graded the committed rubric officially."""
    rubric = CALIBRATION / "rubrics" / "p5-exam100.yaml"
    criteria = [
        {"level": level, "criterion": {}, "met": True, "observed": value, "detail": "d"}
        for level, value in (("pass", 0.71), ("merit", 0.42), ("merit", 0.58))
    ]
    exam = {
        "grade": {"level": "merit", "criteria": criteria},
        "suites": {"nominal": {"episodes": 100, "successes": 80, "rate": 0.8, "lb95": 0.7112}},
        "official": True,
        "rubric_sha256": hashlib.sha256(rubric.read_bytes()).hexdigest(),
        "seed_list_sha256": "b" * 64,
        "exam_salt": "p5_when_averaging_fails",
    }
    record: dict[str, Any] = {
        "schema_version": 1,
        "recipe": "p5_diffusion",
        "dry_run": False,
        "platform": "kaggle",
        "created": "2026-12-06T10:00:00+00:00",
        "accelerator": {"device": "cuda", "name": "Tesla T4"},
        "exam": exam,
    }
    for key, value in changes.items():
        target, _, field_name = key.rpartition(".")
        (record[target] if target else record)[field_name] = value
    return record


def test_a_full_official_run_on_the_committed_rubric_can_calibrate() -> None:
    assert ce.record_problems(_record(), ROOT) == []
    references = dict(ce.evidence_references(_record(), "../gpu/runs/r.json"))
    assert references["nominal: lower bound"] == "../gpu/runs/r.json#/exam/suites/nominal/lb95"
    assert references["merit criterion 2: observed"] == "../gpu/runs/r.json#/exam/grade/criteria/2/observed"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dry_run": True}, "CPU dry run"),
        ({"accelerator": {"device": "cpu"}}, "CUDA GPU"),
        ({"exam.official": False}, "practice, not official"),
        ({"exam.rubric_sha256": "0" * 64}, "different rubric"),
        ({"exam.exam_salt": "p3_first_policy"}, "exam seeds were not p5_when_averaging_fails's"),
        ({"exam.suites": {"nominal": {"episodes": 30}}}, "30 episodes graded, the rubric asks for 100"),
        ({"exam.grade": {"criteria": []}}, "0 criteria, the rubric 3"),
        ({"exam": None}, "MEASURE = True"),
        ({"recipe": "p9_x"}, "has no reference measurement"),
        ({"schema_version": 2}, "not notebook-run.json version 1"),
    ],
)
def test_a_record_that_cannot_calibrate_says_why(changes: dict[str, Any], message: str) -> None:
    problems = ce.record_problems(_record(**changes), ROOT)
    assert any(message in problem for problem in problems), problems


def test_adopt_keeps_a_good_record_and_refuses_a_bad_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)  # the committed rubrics are found from the repository root
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(_record()), encoding="utf-8")
    bad.write_text(json.dumps(_record(dry_run=True)), encoding="utf-8")
    out = tmp_path / "runs" / "p5.json"
    assert ce.main(["adopt", str(good), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == _record()
    assert "#/exam/suites/nominal/lb95" in capsys.readouterr().out
    assert ce.main(["adopt", str(good), "--out", str(out)]) == 1, "never overwrite adopted evidence"
    assert "exists already" in capsys.readouterr().out
    assert ce.main(["adopt", str(bad), "--out", str(tmp_path / "b.json")]) == 1
    assert "CPU dry run" in capsys.readouterr().out
    assert not (tmp_path / "b.json").exists()


@pytest.mark.parametrize(
    ("draft", "rubric"),
    [
        ("help-wanted-gpu-p3-act-state.md", "p3-exam100.yaml"),
        ("help-wanted-gpu-p4.md", "p4-exam100.yaml"),
        ("help-wanted-gpu-p5.md", "p5-exam100.yaml"),
        ("help-wanted-gpu-p6.md", "p6-exam100.yaml"),
    ],
)
def test_each_gpu_bar_has_a_help_wanted_draft_that_is_not_posted(draft: str, rubric: str) -> None:
    """ADR-051: the help-wanted issues are drafts the owner opens; agents never post (CLAUDE.md)."""
    text = (ROOT / "docs" / "launch" / "drafts" / draft).read_text(encoding="utf-8")
    assert "DRAFT, NOT POSTED" in text
    title = text.split("\n# ", 1)[1].split("\n", 1)[0]
    assert (
        f'gh issue create --title "{title}" --label "help wanted" --body-file docs/launch/drafts/{draft}'
        in text
    )
    assert f"baselines/calibration/rubrics/{rubric}" in text
    assert (CALIBRATION / "rubrics" / rubric).is_file()
    assert draft in (ROOT / "docs" / "launch" / "drafts" / "README.md").read_text(encoding="utf-8")
