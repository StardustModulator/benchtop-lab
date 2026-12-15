# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P7's starter leaves exactly the learner's work undone, and the reference solution does it.

These check the repository as shipped: once you fill in `starter/`, the tests that expect an unfinished
starter fail, which is expected. To check your own work, run `P7_CHECK=starter uv run pytest
tests/test_p7_fix.py -q` instead.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pytest

from benchtop_data.synthetic import synthetic_dataset

if TYPE_CHECKING:
    from types import ModuleType

PROJECT: Final = Path(__file__).resolve().parents[1]
STARTER: Final = PROJECT / "starter"
SOLUTION: Final = PROJECT / "solution"
SCRIPT: Final = "fix_case.py"
TODOS: Final = (
    "undo_calibration_offset",
    "realign_actions",
    "trim_idle_start",
    "resample_to_30fps",
    "unflip_gripper",
    "park_tracker",
)


def _functions(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _load(folder: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"p7_fix_shape_{folder.name}", folder / SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_both_folders_hold_the_fix_script_and_the_reflections() -> None:
    assert {p.name for p in STARTER.iterdir() if p.name != "__pycache__"} == {SCRIPT, "reflections.md"}
    assert {p.name for p in SOLUTION.iterdir() if p.name != "__pycache__"} == {
        SCRIPT,
        "reflections.md",
        "new-case.patch",
    }


def test_the_starter_differs_from_the_solution_only_inside_the_todos() -> None:
    starter_text = (STARTER / SCRIPT).read_text(encoding="utf-8")
    solution_text = (SOLUTION / SCRIPT).read_text(encoding="utf-8")
    starter, solution = _functions(STARTER / SCRIPT), _functions(SOLUTION / SCRIPT)
    assert starter.keys() == solution.keys()
    for name, node in starter.items():
        assert ast.dump(node.args) == ast.dump(solution[name].args), name
        assert ast.get_docstring(node) == ast.get_docstring(solution[name]), name
        if name not in TODOS:
            assert ast.dump(node) == ast.dump(solution[name]), f"{name} is scaffolding: keep it identical"
    tail = "# Everything below is done for you"
    assert starter_text[starter_text.index(tail) :] == solution_text[solution_text.index(tail) :]


@pytest.mark.parametrize(("number", "name"), list(enumerate(TODOS, start=1)))
def test_each_starter_todo_stops_with_its_numbered_hint(number: int, name: str) -> None:
    body = _functions(STARTER / SCRIPT)[name].body
    assert len(body) == 2, f"{name} should hold only its docstring and the hint"
    hint = ast.unparse(body[-1])
    assert hint.startswith("raise NotImplementedError(")
    assert f"TODO {number} ({name}):" in hint
    assert f"# TODO {number} -" in (STARTER / SCRIPT).read_text(encoding="utf-8")


def test_an_unfinished_todo_stops_the_fix_with_its_hint() -> None:
    module = _load(STARTER)
    with pytest.raises(NotImplementedError, match=r"TODO 5 \(unflip_gripper\)"):
        module.fix_dataset(synthetic_dataset(2), module.unflip_gripper, [])


def test_the_solution_fixes_every_episode_drops_some_and_forgets_the_stale_statistics() -> None:
    module = _load(SOLUTION)
    dataset = synthetic_dataset(4, success_labels=True, stats=True)
    fixed = module.fix_dataset(dataset, module.unflip_gripper, [1, 3])
    assert [e.index for e in fixed.episodes] == [0, 1]  # renumbered
    assert fixed.stats is None  # LeRobot computes them again when the copy is written
    assert fixed.declared_episodes == 2
    assert fixed.declared_frames == fixed.n_frames
    for kept, source in zip(fixed.episodes, (dataset.episodes[0], dataset.episodes[2]), strict=True):
        state = kept.values["observation.state"]
        np.testing.assert_allclose(state[:, 5], 100.0 - source.values["observation.state"][:, 5])
        assert kept.timestamp is not None
        np.testing.assert_allclose(kept.timestamp, np.arange(kept.length) / 30.0)
        success = kept.values["next.success"][:, 0]
        assert success[-1] == 1.0
        assert success[:-1].sum() == 0.0


def test_a_fix_that_shortens_an_episode_moves_the_success_to_its_new_last_frame() -> None:
    module = _load(SOLUTION)
    dataset = synthetic_dataset(1, success_labels=True)
    fixed = module.fix_dataset(dataset, lambda columns: module.realign_actions(columns, 6), [])
    (episode,) = fixed.episodes
    assert episode.length == dataset.episodes[0].length - 6
    assert episode.values["next.success"][-1, 0] == 1.0


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["case", "--fix", "camera-moved", "--out", "x"], "fixed in training"),
        (["case", "--fix", "mixed-strategies", "--drop", "1, three", "--out", "x"], "--drop takes episode"),
        (["case", "--fix", "stale-stats", "--out", "case"], "never over the case"),
    ],
)
def test_the_command_line_refuses_what_it_cannot_fix(
    argv: list[str],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "case").mkdir()
    assert _load(SOLUTION).main(argv) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"fix": "calibration-offset", "joint": "gripper", "offset": 3.0}, r"--joint \(an arm joint\)"),
        ({"fix": "calibration-offset", "joint": "elbow_flex", "offset": None}, "--offset"),
        ({"fix": "action-lag", "lag": None}, "--lag"),
        ({"fix": "action-lag", "lag": 0}, "--lag"),
        ({"fix": "leader-in-view"}, "no tracker"),
    ],
)
def test_a_fix_that_needs_a_parameter_says_which(options: dict[str, object], message: str) -> None:
    module = _load(SOLUTION)
    args = argparse.Namespace(**({"joint": None, "offset": None, "lag": None} | options))
    with pytest.raises(SystemExit, match=message):
        module._episode_fix(args, synthetic_dataset(1))


def test_the_model_contribution_applies_to_this_tree_and_leaves_the_draw_alone() -> None:
    patch = SOLUTION / "new-case.patch"
    text = patch.read_text(encoding="utf-8")
    assert text.startswith("From "), "save it with git format-patch"
    assert "assigned=False" in text  # a contributed fault never changes a learner's six cases
    assert "packages/benchtop-lab/tests/" in text  # and it comes with a test
    root = PROJECT.parents[1]
    git = shutil.which("git")
    if git is None or not (root / ".git").exists():
        pytest.skip("needs a git checkout of the repository")
    result = subprocess.run(
        [git, "apply", "--check", str(patch)], cwd=root, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, (
        f"{result.stderr}\nThe files it changes have moved on: apply it on a branch by hand, re-run the "
        "clinic tests, commit, and save it again with git format-patch -1 --stdout > solution/new-case.patch"
    )
