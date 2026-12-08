# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P3's starter code and reference solution: what a learner copies, and what the instructor's answer holds.

The starter `reflections.md` must name every reflection the rubric grades and earn none of them as handed
out; its prediction lines are placeholders the scaling script refuses. `starter/scaling.py` is run here as
a learner would (`--help`, `--dry-run`, refusals); the full experiment runs in `test_p3_end_to_end.py`.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import ReflectionCriterion
from benchtop_grade.scoring import count_words
from benchtop_grade.submission import parse_reflections
from benchtop_lab.scaling import DEFAULT_SIZES, PRACTICE_EPISODES, parse_predictions

if TYPE_CHECKING:
    from collections.abc import Callable

    from benchtop_grade.models import Rubric

PROJECT: Final = Path(__file__).resolve().parents[1]
STARTER: Final = PROJECT / "starter"
SOLUTION: Final = PROJECT / "solution"


@pytest.fixture(scope="module")
def rubric() -> Rubric:
    return load_rubric(PROJECT / "rubric.yaml")


def _minimums(rubric: Rubric) -> dict[str, int]:
    return {
        criterion.reflection: criterion.min_words
        for _, criterion in rubric.grades.by_level()
        if isinstance(criterion, ReflectionCriterion)
    }


@pytest.fixture(scope="module")
def script_main() -> Callable[[list[str]], int]:
    """`starter/scaling.py`'s `main`, imported from the file as `python starter/scaling.py` would run it."""
    spec = importlib.util.spec_from_file_location("p3_starter_scaling", STARTER / "scaling.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    main: Callable[[list[str]], int] = module.main
    return main


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A learner's project folder: the rubric and the solution's reflections, nothing run yet."""
    folder = tmp_path / "p3_first_policy"
    folder.mkdir()
    shutil.copy(PROJECT / "rubric.yaml", folder / "rubric.yaml")
    shutil.copy(SOLUTION / "reflections.md", folder / "reflections.md")
    return folder


def test_the_starter_and_solution_hold_what_the_lesson_names() -> None:
    def files(folder: Path) -> list[str]:
        return sorted(path.name for path in folder.iterdir() if path.name != "__pycache__")

    assert files(STARTER) == ["reflections.md", "scaling.py"]
    assert files(SOLUTION) == ["reflections.md"]


@pytest.mark.parametrize("folder", [STARTER, SOLUTION], ids=["starter", "solution"])
def test_reflections_have_exactly_the_graded_headings(folder: Path, rubric: Rubric) -> None:
    answers = parse_reflections((folder / "reflections.md").read_text(encoding="utf-8"))
    assert sorted(answers) == sorted(reflection.id for reflection in rubric.reflections)
    assert set(_minimums(rubric)) == set(answers)


def test_the_starter_reflections_earn_no_reflection_criterion(rubric: Rubric) -> None:
    """Adversarial: the instructions are comments, so a learner who hands in the starter earns nothing."""
    answers = parse_reflections((STARTER / "reflections.md").read_text(encoding="utf-8"))
    for reflection, minimum in _minimums(rubric).items():
        assert count_words(answers[reflection]) < minimum, reflection


def test_the_starter_prediction_lines_are_placeholders_not_predictions() -> None:
    text = (STARTER / "reflections.md").read_text(encoding="utf-8")
    assert parse_predictions(text, episodes=PRACTICE_EPISODES) == {}
    for size in DEFAULT_SIZES:
        assert f"- {size} demonstrations: ? of {PRACTICE_EPISODES}" in text


def test_the_solution_meets_every_word_count_and_predicts_every_size(rubric: Rubric) -> None:
    text = (SOLUTION / "reflections.md").read_text(encoding="utf-8")
    answers = parse_reflections(text)
    for reflection, minimum in _minimums(rubric).items():
        assert count_words(answers[reflection]) >= minimum, reflection
    assert set(parse_predictions(text, episodes=PRACTICE_EPISODES)) == set(DEFAULT_SIZES)


def test_help_names_every_option(
    script_main: Callable[[list[str]], int], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        script_main(["--help"])
    assert raised.value.code == 0
    out = capsys.readouterr().out
    for option in ("--sizes", "--no-baseline", "--workers", "--dry-run", "--project"):
        assert option in out


def test_dry_run_prints_every_command_and_writes_nothing(
    script_main: Callable[[list[str]], int], project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script_main(["--dry-run", "--project", str(project)]) == 0
    out = capsys.readouterr().out
    for size in DEFAULT_SIZES:
        assert f"--episodes {size} --noise 1.0" in out
        assert f"--output_dir=outputs/scaling/mlp-{size}" in out
        assert f"--suites practice --no-videos --out outputs/scaling/grade-{size}" in out
    assert "Dry run: nothing was run or written." in out
    assert sorted(path.name for path in project.iterdir()) == ["reflections.md", "rubric.yaml"]


def test_refuses_the_starter_reflections_before_running_anything(
    script_main: Callable[[list[str]], int], project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.copy(STARTER / "reflections.md", project / "reflections.md")
    assert script_main(["--project", str(project)]) == 1
    err = capsys.readouterr().err
    assert "has no prediction for 25 demonstrations" in err
    assert "Likely cause:" in err
    assert "Next step:" in err
    assert not (project / "outputs").exists()


def test_refuses_a_folder_without_the_rubric(
    script_main: Callable[[list[str]], int], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script_main(["--project", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "There is no rubric.yaml" in err
    assert "cd projects/p3_first_policy" in err


def test_the_script_is_run_from_the_project_folder() -> None:
    """The docstring's commands are the ones chapter 7 shows, and the file runs as a script."""
    source = (STARTER / "scaling.py").read_text(encoding="utf-8")
    chapter = (PROJECT / "lesson" / "07-scaling-experiment.md").read_text(encoding="utf-8")
    for command in ("uv run python starter/scaling.py --dry-run", "uv run python starter/scaling.py"):
        assert command in source
        assert command in chapter
    assert 'if __name__ == "__main__":' in source
