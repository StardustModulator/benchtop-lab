# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P2's checker (benchtop_lab.checkers.p2_demonstrations): each check measured from a hand-in, and what it
says when a file is missing, forged or wrong (ADR-058)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from benchtop_data import DoctorConfig, Severity, diagnose
from benchtop_data.broken import PROBLEMS, broken_dataset
from benchtop_data.checks.workspace import start_positions
from benchtop_data.coverage import grid_coverage
from benchtop_data.dataset import load_dataset
from benchtop_data.writer import write_dataset
from benchtop_grade.documents import load_rubric
from benchtop_lab.checkers import Measured, checker_for
from benchtop_lab.checkers.p2_demonstrations import (
    DIAGNOSIS,
    EXPERT,
    TELEOP,
    measure,
    measure_diagnosis,
    measure_expert,
    measure_teleop,
    read_diagnosis,
)
from benchtop_lab.checkers.p2_exam import EXAM_FILE, ExamSpec, draw_problems, exam_pool, load_exam
from benchtop_lab.data.commands import with_recorded_area
from benchtop_lab.data.workspace import RECORDING_LOG, recorded_area

if TYPE_CHECKING:
    from collections.abc import Iterator

PROJECT = Path(__file__).resolve().parents[3] / "projects" / "p2_demonstrations"
EPISODES = 10
KINDS = {EXPERT: "benchtop-demo", TELEOP: "benchtop-teleop"}


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _log(folder: str, frames: list[int], **config: Any) -> dict[str, Any]:
    settings = {"kind": KINDS[folder], "task": "pick_place", "region": "in_distribution"} | config
    episodes = [
        {"seed": k, "task": "Put the red cube in the box.", "success": True, "frames": n}
        for k, n in enumerate(frames)
    ]
    return {"schema_version": 1, "config": settings, "episodes": episodes}


def _write(root: Path, folder: str, *problems: str, **config: Any) -> Path:
    """A dataset with cube positions and a simulator recording log, at `root / folder`."""
    built = broken_dataset(*problems, n_episodes=EPISODES, needs=("positions",))
    path = write_dataset(built.dataset, root / folder).root
    frames = [episode.length for episode in built.dataset.episodes]
    (path / RECORDING_LOG).write_text(json.dumps(_log(folder, frames, **config)), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A hand-in folder with a clean expert and teleoperated dataset (copy it before changing anything)."""
    root = tmp_path_factory.mktemp("p2")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        _write(root, EXPERT)
        _write(root, TELEOP)
        yield root


@pytest.fixture
def hand_in(clean: Path, tmp_path: Path) -> Path:
    shutil.copytree(clean, tmp_path / "hand-in")
    return tmp_path / "hand-in"


def _by_id(measured: tuple[Measured, ...]) -> dict[str, Measured]:
    return {item.check: item for item in measured}


def _diagnosis(hand_in: Path, *names: str) -> None:
    entries = "".join(f"  - problem: {name}\n    check: D0\n    episodes: []\n" for name in names)
    (hand_in / DIAGNOSIS).write_text("problems:\n" + entries, encoding="utf-8")


# ------------------------------------------------------------------------------------------------- registry


def test_the_checker_is_registered_and_measures_every_rubric_check_in_order(hand_in: Path) -> None:
    checker = checker_for("p2_demonstrations")
    assert checker is not None
    rubric = load_rubric(PROJECT / "rubric.yaml")
    measured = checker(PROJECT, hand_in)
    assert [item.check for item in measured.checks] == [check.id for check in rubric.checks]
    assert measured is not None
    assert measure(PROJECT, hand_in).values == measured.values


def test_an_empty_hand_in_measures_nothing_and_says_what_to_run(tmp_path: Path) -> None:
    measured = measure(PROJECT, tmp_path)
    assert measured.values == {}
    notes = measured.notes
    assert "uv run benchtop demo pick_place --episodes 100 --cameras none" in notes["dataset_episodes"]
    assert "uv run benchtop teleop pick_place --episodes 10 --cameras none" in notes["teleop_episodes"]
    assert f"no `{DIAGNOSIS}`" in notes["diagnosis_correct"]


# --------------------------------------------------------------------------------------------- the expert


def test_the_expert_dataset_is_measured_by_running_the_doctor(hand_in: Path) -> None:
    root = hand_in / EXPERT
    config, notes = with_recorded_area(DoctorConfig(), str(root), None, None)
    assert notes, "D11 should judge the recorded region"
    report = diagnose(load_dataset(root), config=config)
    measured = _by_id(measure_expert(hand_in))
    assert measured["dataset_episodes"].value == EPISODES
    errors = sum(f.severity is Severity.ERROR for f in report.findings)
    assert measured["doctor_errors"].value == errors == 0
    assert measured["doctor_score"].value == report.score
    assert f"scored {report.score}/100" in measured["doctor_score"].detail


def test_coverage_is_the_share_of_d11_cells_over_the_recorded_region(hand_in: Path) -> None:
    root = hand_in / EXPERT
    area = recorded_area(root)
    assert area is not None
    assert area.area is not None
    positions = start_positions(load_dataset(root))
    assert positions is not None
    _, cube = positions.points("cube")
    settings = DoctorConfig().coverage
    grid = grid_coverage(cube, area.area, rows=settings.rows, cols=settings.cols, margin=settings.margin_m)
    measured = _by_id(measure_expert(hand_in))["workspace_coverage"]
    assert grid.cells == 9
    assert measured.value == pytest.approx(grid.occupied / grid.cells, abs=1e-4)
    assert f"{grid.occupied} of the 9 cells" in measured.detail
    assert 0.0 <= (measured.value or 0.0) <= 1.0


def test_a_forged_doctor_report_does_not_hide_an_error(hand_in: Path) -> None:
    shutil.rmtree(hand_in / EXPERT)
    _write(hand_in, EXPERT, "renamed-joints")  # D1: an error-level finding
    forged = hand_in / "outputs" / "pick_place-expert-doctor"
    forged.mkdir(parents=True)
    (forged / "doctor-report.json").write_text(json.dumps({"score": 100, "findings": []}), encoding="utf-8")
    measured = _by_id(measure_expert(hand_in))
    assert (measured["doctor_errors"].value or 0) >= 1
    assert "D1" in measured["doctor_errors"].detail
    assert (measured["doctor_score"].value or 100) < 100


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"kind": "benchtop-teleop"}, "kind `benchtop-teleop`"),
        ({"task": "reach"}, "task `reach`"),
        ({"region": "out_of_distribution"}, "region `out_of_distribution`"),
    ],
    ids=["teleop-as-expert", "other-task", "other-region"],
)
def test_a_dataset_whose_log_is_not_pick_place_expert_in_the_training_region_is_refused(
    hand_in: Path, change: dict[str, str], said: str
) -> None:
    log_path = hand_in / EXPERT / RECORDING_LOG
    log = json.loads(log_path.read_text(encoding="utf-8"))
    log["config"] |= change
    log_path.write_text(json.dumps(log), encoding="utf-8")
    measured = measure_expert(hand_in)
    assert [item.value for item in measured] == [None] * 4
    assert all(said in item.detail and "record it again" in item.detail for item in measured)


@pytest.mark.parametrize("broken", ["missing", "not-json", "no-config"])
def test_a_dataset_without_a_readable_recording_log_is_refused(hand_in: Path, broken: str) -> None:
    log_path = hand_in / EXPERT / RECORDING_LOG
    if broken == "missing":
        log_path.unlink()
    else:
        log_path.write_text("{" if broken == "not-json" else "[]", encoding="utf-8")
    measured = measure_expert(hand_in)
    assert [item.value for item in measured] == [None] * 4
    expected = {"missing": "no recording log", "not-json": "not readable JSON", "no-config": "no config"}
    assert expected[broken] in measured[0].detail


def test_a_folder_the_doctor_cannot_read_is_refused_with_its_message(hand_in: Path) -> None:
    (hand_in / EXPERT / "meta" / "info.json").write_text("{", encoding="utf-8")
    measured = measure_expert(hand_in)
    assert [item.value for item in measured] == [None] * 4
    assert "could not read it" in measured[0].detail


def test_a_dataset_without_cube_positions_has_no_coverage(hand_in: Path) -> None:
    shutil.rmtree(hand_in / EXPERT)
    built = broken_dataset(n_episodes=EPISODES)  # no observation.environment_state
    path = write_dataset(built.dataset, hand_in / EXPERT).root
    frames = [episode.length for episode in built.dataset.episodes]
    (path / RECORDING_LOG).write_text(json.dumps(_log(EXPERT, frames)), encoding="utf-8")
    measured = _by_id(measure_expert(hand_in))
    assert measured["dataset_episodes"].value == EPISODES
    assert measured["workspace_coverage"].value is None
    assert "no cube positions" in measured["workspace_coverage"].detail


# --------------------------------------------------------------------------------------------- the teleop


def test_the_teleoperated_dataset_counts_successes_from_its_recording_log(hand_in: Path) -> None:
    log_path = hand_in / TELEOP / RECORDING_LOG
    log = json.loads(log_path.read_text(encoding="utf-8"))
    log["episodes"][3]["success"] = False
    log_path.write_text(json.dumps(log), encoding="utf-8")
    measured = _by_id(measure_teleop(hand_in))
    assert measured["teleop_episodes"].value == EPISODES - 1
    assert measured["teleop_errors"].value == 0
    assert measured["teleop_idle_episodes"].value == 0
    assert "D4 names no episode" in measured["teleop_idle_episodes"].detail


def test_a_recording_log_out_of_step_with_the_data_counts_no_successes(hand_in: Path) -> None:
    log_path = hand_in / TELEOP / RECORDING_LOG
    log = json.loads(log_path.read_text(encoding="utf-8"))
    log["episodes"].append(dict(log["episodes"][0]))
    log_path.write_text(json.dumps(log), encoding="utf-8")
    measured = _by_id(measure_teleop(hand_in))
    assert measured["teleop_episodes"].value == 0
    assert f"lists {EPISODES + 1} episodes" in measured["teleop_episodes"].detail


def test_idle_starts_are_counted_from_d4(hand_in: Path) -> None:
    shutil.rmtree(hand_in / TELEOP)
    _write(hand_in, TELEOP, "idle-start")
    named = broken_dataset("idle-start", n_episodes=EPISODES, needs=("positions",)).planted[0].episodes
    measured = _by_id(measure_teleop(hand_in))
    assert measured["teleop_idle_episodes"].value == len(named) > 0
    assert ", ".join(str(k) for k in named) in measured["teleop_idle_episodes"].detail
    assert measured["teleop_episodes"].value == EPISODES


def test_an_expert_dataset_handed_in_as_teleoperated_is_refused(hand_in: Path) -> None:
    shutil.rmtree(hand_in / TELEOP)
    shutil.copytree(hand_in / EXPERT, hand_in / TELEOP)
    measured = measure_teleop(hand_in)
    assert [item.value for item in measured] == [None] * 4
    assert "kind `benchtop-demo`" in measured[0].detail


# ------------------------------------------------------------------------------------------- the diagnosis


def _planted() -> list[str]:
    return sorted(draw_problems(load_exam(PROJECT / EXAM_FILE)))


def test_naming_the_three_planted_problems_is_three_right_none_wrong(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    _diagnosis(tmp_path, *_planted())
    correct, wrong = measure_diagnosis(PROJECT, tmp_path)
    assert (correct.value, wrong.value) == (3, 0)
    assert "3 of the 3 planted problems" in correct.detail


def test_listing_every_problem_does_not_pass(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    _diagnosis(tmp_path, *PROBLEMS)
    correct, wrong = measure_diagnosis(PROJECT, tmp_path)
    assert correct.value == 3
    assert wrong.value == len(PROBLEMS) - 3
    assert not any(name in wrong.detail for name in PROBLEMS)  # the report card must not give the key away


def test_an_unknown_name_is_wrong_and_a_repeated_name_counts_once(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    first, second, _ = _planted()
    _diagnosis(tmp_path, first, first, second, "gripper chatter")
    correct, wrong = measure_diagnosis(PROJECT, tmp_path)
    assert (correct.value, wrong.value) == (2, 1)
    assert "counts once" in correct.detail
    assert "not problem names: gripper chatter" in wrong.detail


def test_a_check_id_is_not_a_problem_name(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    checks = sorted({PROBLEMS[name].check_id for name in _planted()})
    _diagnosis(tmp_path, *checks)
    correct, wrong = measure_diagnosis(PROJECT, tmp_path)
    assert (correct.value, wrong.value) == (0, 3)
    assert f"not problem names: {', '.join(checks)}" in wrong.detail
    assert "benchtop data broken --list" in wrong.detail


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("problems: [\n", "not YAML"),
        ("- idle-start\n", "no `problems:` list"),
        ("problems:\n  - check: D4\n", "entry 1 of `problems:` has no `problem:` name"),
        ("problems:\n  - idle-start\n", "entry 1"),
    ],
    ids=["not-yaml", "no-list", "no-name", "bare-string"],
)
def test_a_diagnosis_not_in_the_answer_format_is_not_graded(tmp_path: Path, text: str, said: str) -> None:
    (tmp_path / "outputs").mkdir()
    (tmp_path / DIAGNOSIS).write_text(text, encoding="utf-8")
    correct, wrong = measure_diagnosis(PROJECT, tmp_path)
    assert (correct.value, wrong.value) == (None, None)
    assert said in correct.detail
    assert "chapter 7" in correct.detail


def test_an_oversized_diagnosis_is_not_read(tmp_path: Path) -> None:
    path = tmp_path / "diagnosis.yaml"
    path.write_text("problems: []\n" + "#" * 70_000, encoding="utf-8")
    with pytest.raises(ValueError, match="more than"):
        read_diagnosis(path)


def test_without_the_exam_file_the_answer_key_cannot_be_drawn(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    _diagnosis(tmp_path, "idle-start")
    correct, wrong = measure_diagnosis(tmp_path, tmp_path)  # a "project" folder with no exam.yaml
    assert (correct.value, wrong.value) == (None, None)
    assert "answer key cannot be drawn" in correct.detail


def test_an_instructor_seed_changes_the_answer_key(tmp_path: Path) -> None:
    default = draw_problems(load_exam(PROJECT / EXAM_FILE))
    other = next(
        seed for seed in range(1, 50) if draw_problems(ExamSpec(seed)) != default
    )  # a private variant
    (tmp_path / EXAM_FILE).write_text(f"seed: {other}\n", encoding="utf-8")
    (tmp_path / "outputs").mkdir()
    _diagnosis(tmp_path, *sorted(default))
    correct, _ = measure_diagnosis(tmp_path, tmp_path)
    assert (correct.value or 0) < 3
    assert set(draw_problems(ExamSpec(other))) <= set(exam_pool())
