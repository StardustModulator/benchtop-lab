# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P2's starter files leave exactly the learner's work undone, and the reference solution does it: the trim
removes idle starts and keeps the recording log, and the diagnosis names any exam's problems."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from benchtop_data import diagnose
from benchtop_data.broken import broken_dataset
from benchtop_data.dataset import load_dataset
from benchtop_data.writer import write_dataset
from benchtop_grade.documents import load_rubric
from benchtop_grade.models import ReflectionCriterion
from benchtop_grade.scoring import count_words
from benchtop_grade.submission import parse_reflections
from benchtop_lab.checkers.p2_demonstrations import TELEOP, measure_teleop, read_diagnosis
from benchtop_lab.checkers.p2_exam import EXAM_FILE, ExamSpec, build_exam, draw_problems, load_exam
from benchtop_lab.data.workspace import RECORDING_LOG

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

PROJECT = Path(__file__).resolve().parents[1]
STARTER = PROJECT / "starter"
SOLUTION = PROJECT / "solution"
EPISODES = 10


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"p2_{path.parent.name}_{path.stem}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _code_lines(path: Path) -> list[str]:
    """The script's code lines: no comments, blank lines, licence header or module docstring."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lines = path.read_text(encoding="utf-8").splitlines()
    first = tree.body[1].lineno if ast.get_docstring(tree) else tree.body[0].lineno
    return [
        line.split("  # noqa")[0]
        for line in lines[first - 1 :]
        if line.strip() and not line.lstrip().startswith("#")
    ]


@pytest.fixture(scope="module")
def idle(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, tuple[int, ...]]]:
    """A 'teleoperated' dataset with idle starts planted in some episodes, and its recording log."""
    root = tmp_path_factory.mktemp("p2-trim") / "teleop"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        built = broken_dataset("idle-start", n_episodes=EPISODES, needs=("positions",))
        write_dataset(built.dataset, root)
        episodes = [
            {"seed": k, "task": "Put the red cube in the box.", "success": True, "frames": e.length}
            for k, e in enumerate(built.dataset.episodes)
        ]
        config = {"kind": "benchtop-teleop", "task": "pick_place", "region": "in_distribution"}
        log = {
            "schema_version": 1,
            "repo_id": "local/pick_place-teleop",
            "config": config,
            "episodes": episodes,
        }
        (root / RECORDING_LOG).write_text(json.dumps(log), encoding="utf-8")
        yield root, built.planted[0].episodes


def test_the_folders_hold_the_expected_files() -> None:
    assert {p.name for p in STARTER.iterdir() if p.is_file()} == {
        "trim.py",
        "diagnosis.yaml",
        "reflections.md",
    }
    assert {p.name for p in SOLUTION.iterdir() if p.is_file()} == {"trim.py", "diagnose.py", "reflections.md"}


def test_the_starter_trim_has_three_numbered_todos_and_nothing_the_solution_lacks() -> None:
    text = (STARTER / "trim.py").read_text(encoding="utf-8")
    assert re.findall(r"# TODO (\d):", text) == ["1", "2", "3"]
    solution = set(_code_lines(SOLUTION / "trim.py"))
    undone = [line for line in _code_lines(STARTER / "trim.py") if "NotImplementedError" not in line]
    assert set(undone) <= solution
    assert "TODO" not in (SOLUTION / "trim.py").read_text(encoding="utf-8").split('"""', 2)[2]


@pytest.mark.parametrize(
    ("call", "todo"), [("still_frames", "TODO 1"), ("cut_start", "TODO 2"), ("trim", "TODO 3")]
)
def test_each_starter_function_stops_at_its_todo(
    call: str, todo: str, idle: tuple[Path, tuple[int, ...]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    starter, solution = _module(STARTER / "trim.py"), _module(SOLUTION / "trim.py")
    episode = load_dataset(idle[0]).episodes[0]
    if call == "trim":  # TODOs 1 and 2 done, as a learner would have them by then
        monkeypatch.setattr(starter, "still_frames", solution.still_frames)
        monkeypatch.setattr(starter, "cut_start", solution.cut_start)
    calls = {
        "still_frames": lambda: starter.still_frames(episode, 1.0),
        "cut_start": lambda: starter.cut_start(episode, 3),
        "trim": lambda: starter.trim(idle[0], tmp_path / "out"),
    }
    with pytest.raises(NotImplementedError, match=todo):
        calls[call]()


def test_the_solution_trim_removes_idle_starts_and_keeps_the_recording_log(
    idle: tuple[Path, tuple[int, ...]], tmp_path: Path
) -> None:
    source, planted = idle
    before = diagnose(load_dataset(source))
    assert {k for f in before.findings if f.check_id == "D4" for k in f.episodes} == set(planted)
    out = tmp_path / "pick_place-teleop"
    cuts = _module(SOLUTION / "trim.py").trim(source, out)
    assert [k for k, cut in enumerate(cuts) if cut] == list(planted)
    after = load_dataset(out)
    assert [e.length for e in after.episodes] == [
        e.length - cut for e, cut in zip(load_dataset(source).episodes, cuts, strict=True)
    ]
    assert all(e.timestamp is not None and e.timestamp[0] == 0.0 for e in after.episodes)
    log = json.loads((out / RECORDING_LOG).read_text(encoding="utf-8"))
    assert log["config"]["kind"] == "benchtop-teleop"
    assert [entry["frames"] for entry in log["episodes"]] == [e.length for e in after.episodes]
    report = diagnose(after)
    assert not [f for f in report.findings if f.check_id == "D4"]
    assert report.score == 100
    (tmp_path / "outputs").mkdir()
    out.rename(tmp_path / TELEOP)
    measured = {m.check: m.value for m in measure_teleop(tmp_path)}
    score = measured.pop("teleop_score")
    assert measured == {"teleop_episodes": EPISODES, "teleop_errors": 0, "teleop_idle_episodes": 0}
    assert score is not None
    assert score >= 90  # D11 now judges the synthetic starts against pick_place's region


def test_trimming_keeps_about_one_second_of_the_start_pose(
    idle: tuple[Path, tuple[int, ...]], tmp_path: Path
) -> None:
    from benchtop_data import DoctorConfig

    solution = _module(SOLUTION / "trim.py")
    source, planted = idle
    out = tmp_path / "trimmed"
    solution.trim(source, out)
    tolerance = DoctorConfig().idle.tolerance_deg
    for episode in load_dataset(out).episodes:
        if episode.index in planted:
            assert solution.still_frames(episode, tolerance) == pytest.approx(30, abs=2)


def _report_json(seed: int) -> dict[str, Any]:
    built = build_exam(ExamSpec(seed))
    report = diagnose(built.dataset, config=built.config)
    loaded: dict[str, Any] = json.loads(report.model_dump_json())  # what doctor-report.json holds
    return loaded


@pytest.mark.parametrize("seed", [None, 0, 1, 2, 3, 4, 5])
def test_the_reference_diagnosis_names_any_exam_s_problems(seed: int | None, tmp_path: Path) -> None:
    spec = load_exam(PROJECT / EXAM_FILE) if seed is None else ExamSpec(seed)
    entries = _module(SOLUTION / "diagnose.py").diagnose(_report_json(spec.seed))
    path = tmp_path / "diagnosis.yaml"
    path.write_text(yaml.safe_dump({"problems": entries}), encoding="utf-8")
    assert set(read_diagnosis(path)) == draw_problems(spec)


def test_the_reference_diagnosis_reads_the_title_not_only_the_check() -> None:
    diagnose_report = _module(SOLUTION / "diagnose.py").diagnose
    idle_end = {
        "check_id": "D4",
        "severity": "warning",
        "title": "Idle frames at the end of episodes",
        "episodes": [1],
    }
    idle_start = idle_end | {"title": "Idle frames at the start of episodes"}
    info = idle_start | {"severity": "info"}
    assert diagnose_report({"findings": [idle_end, info]}) == []
    assert [e["problem"] for e in diagnose_report({"findings": [idle_start]})] == ["idle-start"]


def test_the_starter_diagnosis_is_an_empty_answer_in_the_format() -> None:
    assert read_diagnosis(STARTER / "diagnosis.yaml") == ()


@pytest.mark.parametrize(
    ("folder", "answered"), [(STARTER, False), (SOLUTION, True)], ids=["starter", "solution"]
)
def test_reflections_have_every_heading_and_only_the_solution_answers(folder: Path, answered: bool) -> None:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    answers = parse_reflections((folder / "reflections.md").read_text(encoding="utf-8"))
    assert list(answers) == [reflection.id for reflection in rubric.reflections]
    minimum = {
        criterion.reflection: criterion.min_words
        for _, criterion in rubric.grades.by_level()
        if isinstance(criterion, ReflectionCriterion)
    }
    for reflection, text in answers.items():
        assert (count_words(text) >= minimum[reflection]) is answered, reflection


def test_the_solution_costs_answer_is_about_the_project_exam() -> None:
    answers = parse_reflections((SOLUTION / "reflections.md").read_text(encoding="utf-8"))
    for name in draw_problems(load_exam(PROJECT / EXAM_FILE)):
        assert f"**{name} (" in answers["costs"]


def test_the_solution_costs_answer_quotes_the_project_exam_s_report() -> None:
    answers = parse_reflections((SOLUTION / "reflections.md").read_text(encoding="utf-8"))
    built = build_exam(load_exam(PROJECT / EXAM_FILE))
    details = " ".join(f.detail for f in diagnose(built.dataset, config=built.config).findings)
    quoted = [
        "In 20 of 20 stretches where the gripper is held still against something, the command is more open "
        "than the measured opening",
        "move 4 frames before the commands",
        "the widest is cube at 0.4",
    ]
    costs = " ".join(answers["costs"].split())
    for fragment in quoted:
        assert fragment in " ".join(details.split()), fragment
        assert fragment in costs, fragment


def test_the_solution_consistency_answer_quotes_the_reference_runs() -> None:
    record = json.loads((PROJECT / "reference" / "runs.json").read_text(encoding="utf-8"))
    kept = [a["frames"] for a in record["teleop"]["attempts"] if a["kept"]]
    answer = " ".join(parse_reflections((SOLUTION / "reflections.md").read_text())["consistency"].split())
    assert f"run from {min(kept)} to {max(kept)} frames ({sum(kept):,} in all" in answer
    assert f"({record['trim']['frames']:,} frames left, score {record['trim']['doctor']['score']}" in answer
    assert f"cut {sorted(set(record['trim']['cuts']))[-1]} frames from each paused episode" in answer
