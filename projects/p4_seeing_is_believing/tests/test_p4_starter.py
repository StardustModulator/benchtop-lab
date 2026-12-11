# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P4's starter files leave exactly the learner's work undone, and the reference solution does it.

These check the repository as shipped: once you fill in `starter/`, the tests that expect an unfinished
starter fail, which is expected. To check your own work, run `P4_CHECK=starter uv run pytest
tests/test_p4_see.py -q` instead.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import ReflectionCriterion
from benchtop_grade.scoring import count_words
from benchtop_grade.submission import parse_reflections

if TYPE_CHECKING:
    from types import ModuleType

PROJECT: Final = Path(__file__).resolve().parents[1]
STARTER: Final = PROJECT / "starter"
SOLUTION: Final = PROJECT / "solution"
SCRIPT: Final = "see_by_hand.py"
TODOS: Final = ("to_unit", "normalise", "conv_output_size", "adjust_contrast", "pixel_change")
RECORD: Final = PROJECT / "reference" / "see-by-hand.txt"


def _functions(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _load(folder: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"p4_see_shape_{folder.name}", folder / SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fake_render(seed: int, camera: str, perturbation: str | None = None) -> npt.NDArray[np.uint8]:
    """A stand-in for the simulator: a fixed frame, brighter under a perturbation (no OpenGL needed)."""
    del camera
    frame = np.random.default_rng(seed).integers(40, 200, size=(128, 128, 3), dtype=np.uint8)
    return frame + np.uint8(50) if perturbation else frame


def test_both_folders_hold_the_same_files() -> None:
    names = {SCRIPT, "reflections.md"}
    assert {p.name for p in STARTER.iterdir() if p.name != "__pycache__"} == names
    assert {p.name for p in SOLUTION.iterdir() if p.name != "__pycache__"} == names


def test_the_starter_differs_from_the_solution_only_inside_the_todos() -> None:
    def outside(path: Path) -> list[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        return [ast.dump(node) for node in tree.body if getattr(node, "name", None) not in TODOS]

    assert outside(STARTER / SCRIPT) == outside(SOLUTION / SCRIPT)
    starter, solution = _functions(STARTER / SCRIPT), _functions(SOLUTION / SCRIPT)
    for name in TODOS:  # same signature and docstring: the learner implements what the docstring says
        assert ast.dump(starter[name].args) == ast.dump(solution[name].args), name
        assert ast.get_docstring(starter[name]) == ast.get_docstring(solution[name]), name


@pytest.mark.parametrize(("number", "name"), list(enumerate(TODOS, start=1)))
def test_each_starter_todo_stops_with_its_numbered_hint(number: int, name: str) -> None:
    body = _functions(STARTER / SCRIPT)[name].body
    raised = [node for node in ast.walk(body[-1]) if isinstance(node, ast.Raise)]
    assert len(body) == 2, f"{name} should hold only its docstring and the hint"
    assert raised, f"{name} should raise NotImplementedError with its hint"
    hint = ast.unparse(body[-1])
    assert "NotImplementedError" in hint
    assert f"TODO {number} ({name})" in hint
    comment = f"# TODO {number} -"
    assert comment in (STARTER / SCRIPT).read_text(encoding="utf-8")


def test_the_unfinished_starter_prints_the_first_hint_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _load(STARTER)
    monkeypatch.setattr(module, "render", _fake_render)
    assert module.main([]) == 1
    err = capsys.readouterr().err
    assert err.startswith("Not done yet: TODO 1 (to_unit)")
    assert "P4_CHECK=starter uv run pytest tests/test_p4_see.py -q" in err  # the next command to run


def test_the_solution_walks_all_five_steps(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _load(SOLUTION)
    monkeypatch.setattr(module, "render", _fake_render)
    assert module.main(["--seed", "2", "--camera", "wrist"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "seed 2, wrist camera, 128 x 128 pixels"
    assert [line.split()[1] for line in out if line.startswith("step")] == ["1", "2", "3", "4", "4", "5"]
    assert "a 4 x 4 grid = 16 tokens per camera" in out[4]
    assert "(96 px -> 9, 224 px -> 49 tokens)" in out[5]
    assert "mean change 50.0 levels, visibly changed 100.0 %" in out[-1]  # +50 on every channel


def test_a_negative_seed_is_refused_with_a_usage_error() -> None:
    module = _load(SOLUTION)
    with pytest.raises(SystemExit) as stopped:
        module.main(["--seed", "-1"])
    assert stopped.value.code == 2


def _numbers(line: str) -> list[float]:
    return [float(value) for value in re.findall(r"[-+]?\d+(?:\.\d+)?", line)]


@pytest.mark.render
def test_the_solution_still_prints_the_recorded_walk() -> None:
    env = {**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}
    done = subprocess.run(
        [sys.executable, str(SOLUTION / SCRIPT)],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    printed, recorded = done.stdout.splitlines(), RECORD.read_text(encoding="utf-8").splitlines()
    assert len(printed) == len(recorded)
    for now, then in zip(printed, recorded, strict=True):
        # Text exactly; numbers within a rendering tolerance: GL drivers differ in the last few levels, which
        # moves a mean by a fraction of a level and a visibly-changed share by under one percentage point.
        assert re.sub(r"[-+]?\d+(?:\.\d+)?", "#", now) == re.sub(r"[-+]?\d+(?:\.\d+)?", "#", then)
        np.testing.assert_allclose(_numbers(now), _numbers(then), atol=1.0)


def _reflection_ids() -> list[str]:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    return [r.id for r in rubric.reflections]


def test_the_starter_reflections_template_has_every_heading_and_no_answers() -> None:
    answers = parse_reflections((STARTER / "reflections.md").read_text(encoding="utf-8"))
    assert list(answers) == _reflection_ids()
    assert all(count_words(answer) == 0 for answer in answers.values())  # only comments, so nothing graded


def test_the_solution_reflections_meet_every_word_count() -> None:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    answers = parse_reflections((SOLUTION / "reflections.md").read_text(encoding="utf-8"))
    minimums = {
        criterion.reflection: criterion.min_words
        for criteria in (rubric.grades.merit, rubric.grades.distinction)
        for criterion in criteria
        if isinstance(criterion, ReflectionCriterion)
    }
    assert set(minimums) == set(_reflection_ids())
    for reflection, words in minimums.items():
        assert count_words(answers[reflection]) >= words, reflection


def test_chapter_6_shows_the_starter_templates_instructions() -> None:
    chapter = (PROJECT / "lesson" / "06-grade-and-hand-in.md").read_text(encoding="utf-8")
    template = (STARTER / "reflections.md").read_text(encoding="utf-8")
    for heading in _reflection_ids():
        shown = re.search(rf"## {heading}\n\n\((.*?)\)\n", chapter, re.S)
        kept = re.search(rf"## {heading}\n\n<!--\n(.*?)\n-->", template, re.S)
        assert shown is not None
        assert kept is not None
        assert " ".join(shown[1].split()) == " ".join(kept[1].split()), heading
