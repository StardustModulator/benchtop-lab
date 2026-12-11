# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P2's exam dataset (benchtop_lab.checkers.p2_exam): drawn from a seed, found whole by the doctor, and
written with the same side files whatever is planted (ADR-058)."""

from __future__ import annotations

from pathlib import Path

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


def test_writing_two_exams_gives_the_same_side_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / EXAM_FILE).write_text("seed: 0\n", encoding="utf-8")
    other = next(s for s in SEEDS if draw_problems(ExamSpec(s)) != draw_problems(ExamSpec(0)))
    assert main(["--out", "exam-a"]) == 0
    assert main(["--out", "exam-b", "--seed", str(other)]) == 0
    printed = capsys.readouterr().out
    assert "three problems planted" in printed
    assert "--calibration-reference exam-a/meta/benchtop/calibration-reference.json" in printed

    def side_files(root: Path) -> set[str]:
        return {p.relative_to(root).as_posix() for p in (root / "meta").rglob("*") if p.is_file()}

    assert side_files(tmp_path / "exam-a") == side_files(tmp_path / "exam-b")
    assert (tmp_path / "exam-a" / "meta" / "benchtop" / "annotations.json").is_file()
    written = load_dataset(tmp_path / "exam-a")
    assert len(written.episodes) == EPISODES
    assert not any(name in (tmp_path / "exam-a" / "meta" / "info.json").read_text() for name in PROBLEMS)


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
    assert "not readable" in error
    assert "Next:" in error
    assert not (tmp_path / "new").exists()
