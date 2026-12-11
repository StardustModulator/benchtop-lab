# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P2's exam dataset (benchtop_lab.checkers.p2_exam): drawn from a seed, found whole by the doctor, and
written with the same side files whatever is planted (ADR-058)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from benchtop_data import Severity, diagnose
from benchtop_data.broken import PROBLEMS
from benchtop_data.dataset import load_dataset
from benchtop_lab.checkers.p2_exam import (
    EPISODES,
    EXAM_FILE,
    PLANTED,
    TEXT_IDENTIFIED,
    ExamSpec,
    build_exam,
    draw_problems,
    exam_pool,
    load_exam,
    main,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

PROJECT = Path(__file__).resolve().parents[3] / "projects" / "p2_demonstrations"
SEEDS = range(6)


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def test_the_pool_is_every_writable_problem_that_can_be_combined() -> None:
    pool = exam_pool()
    assert set(pool) == {
        name for name, p in PROBLEMS.items() if p.writable and name not in {"renamed-joints", "wrong-fps"}
    }
    assert set(pool) >= TEXT_IDENTIFIED
    assert "same-place" in pool  # every draw carries positions, so D11 running names nothing


@pytest.mark.parametrize("seed", SEEDS)
def test_a_draw_is_three_pool_problems_one_named_only_by_its_text(seed: int) -> None:
    names = draw_problems(ExamSpec(seed))
    assert len(names) == PLANTED
    assert names <= set(exam_pool())
    assert len(names & TEXT_IDENTIFIED) == 1
    assert len({PROBLEMS[name].check_id for name in names}) == PLANTED


def test_the_same_seed_draws_the_same_exam_and_seeds_differ() -> None:
    first = build_exam(ExamSpec(7))
    again = build_exam(ExamSpec(7))
    assert [p.problem.name for p in first.planted] == [p.problem.name for p in again.planted]
    assert first.seed == again.seed
    assert len({draw_problems(ExamSpec(seed)) for seed in SEEDS}) > 1


@pytest.mark.parametrize("seed", SEEDS)
def test_the_doctor_finds_exactly_the_planted_problems(seed: int) -> None:
    built = build_exam(ExamSpec(seed))
    report = diagnose(built.dataset, config=built.config)
    flagged = sorted(f.check_id for f in report.findings if f.severity is not Severity.INFO)
    assert flagged == sorted(p.problem.check_id for p in built.planted)
    assert built.config.coverage.area is not None  # D11 always has its area
    assert built.dataset.calibration_reference is not None  # D17 always has its reference


def test_the_project_exam_file_holds_only_a_seed() -> None:
    text = (PROJECT / EXAM_FILE).read_text(encoding="utf-8")
    assert load_exam(PROJECT / EXAM_FILE).episodes == EPISODES
    assert not any(name in text for name in PROBLEMS)  # it names no problem


@pytest.mark.parametrize(
    ("text", "said"),
    [("seed: -1\n", "no seed"), ("seed: true\n", "no seed"), ("seed: [\n", "not readable"), ("", "no seed")],
    ids=["negative", "bool", "not-yaml", "empty"],
)
def test_a_bad_exam_file_says_how_to_restore_it(tmp_path: Path, text: str, said: str) -> None:
    from benchtop_core.errors import BenchtopError

    path = tmp_path / EXAM_FILE
    path.write_text(text, encoding="utf-8")
    with pytest.raises(BenchtopError, match=said) as error:
        load_exam(path)
    assert "git checkout" in error.value.fix


@pytest.fixture(scope="module")
def two_exams(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Path]]:
    """Two short exams of seeds that plant different problems."""
    from benchtop_lab.checkers.p2_exam import write_exam

    root = tmp_path_factory.mktemp("p2-exams")
    first, second = ExamSpec(0, episodes=10), ExamSpec(2, episodes=10)
    assert draw_problems(first) != draw_problems(second)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        write_exam(first, root / "exam-a")
        write_exam(second, root / "exam-b")
        yield root / "exam-a", root / "exam-b"


def test_writing_two_exams_gives_the_same_side_files(two_exams: tuple[Path, Path]) -> None:
    def side_files(root: Path) -> set[str]:
        return {p.relative_to(root).as_posix() for p in (root / "meta").rglob("*") if p.is_file()}

    first, second = two_exams
    assert side_files(first) == side_files(second)
    assert (first / "meta" / "benchtop" / "annotations.json").is_file()
    assert (first / "meta" / "benchtop" / "calibration-reference.json").is_file()
    assert len(load_dataset(first).episodes) == 10


@pytest.mark.parametrize("which", [0, 1])
def test_no_file_of_a_written_exam_names_a_planted_problem(which: int, two_exams: tuple[Path, Path]) -> None:
    names = [name.encode() for name in PROBLEMS]
    for path in two_exams[which].rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"broken=" not in data, path
            assert not [name for name in names if name in data], path


def test_the_lesson_shows_what_the_command_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "300")
    shutil.copy(PROJECT / EXAM_FILE, tmp_path / EXAM_FILE)
    assert main([]) == 0
    printed = capsys.readouterr().out
    page = (PROJECT / "lesson" / "07-find-the-planted-problems.md").read_text(encoding="utf-8")
    for line in printed.strip().splitlines():
        assert line in page, line
    assert len(load_dataset(tmp_path / "outputs" / "exam").episodes) == EPISODES


def test_main_refuses_an_existing_folder_and_a_negative_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "taken").mkdir()
    assert main(["--out", "taken", "--seed", "1"]) == 2
    assert "already exists" in capsys.readouterr().err
    assert main(["--out", "new", "--seed", "-3"]) == 2
    assert "not a seed" in capsys.readouterr().err
    assert main(["--out", "new"]) == 2  # no exam.yaml here
    error = capsys.readouterr().err
    assert "There is no exam file" in error
    assert "projects/p2_demonstrations" in error
    assert "Next:" in error
    assert not (tmp_path / "new").exists()
