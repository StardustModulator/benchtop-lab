# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P1's starter leaves exactly the learner's work undone, the solution does it, and both keep the contract."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from benchtop_grade.documents import load_results, load_rubric
from benchtop_grade.scoring import count_words
from benchtop_grade.submission import parse_reflections
from benchtop_lab.checkers.p1_kinematics import load_learner

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
STARTER = PROJECT / "starter"
SOLUTION = PROJECT / "solution"
MODULES = ("__init__.py", "kinematics.py", "ik.py", "expert.py")
# Chapter of each TODO, in the order a learner meets them.
TODOS = {"1": ("kinematics.py", 2), "2": ("kinematics.py", 3), "3": ("ik.py", 4), "4": ("kinematics.py", 5)}
TODOS |= {"5": ("ik.py", 5), "6": ("expert.py", 5)}
HONOUR_RULE = re.compile(r"benchtop_sim\.(kinematics|ik|experts)")


def _public(path: Path) -> dict[str, str]:
    """Public module-level names → their signature (functions, classes with methods) or `constant`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            names[node.name] = (
                ast.unparse(node.args) + " -> " + ast.unparse(node.returns or ast.Constant(None))
            )
        elif isinstance(node, ast.ClassDef):
            methods = [
                f"{item.name}({ast.unparse(item.args)})"
                for item in node.body
                if isinstance(item, ast.FunctionDef)
                and (item.name == "__init__" or not item.name.startswith("_"))
            ]
            names[node.name] = ", ".join(sorted(methods))
        elif isinstance(node, ast.AnnAssign | ast.Assign):
            targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            for target in targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    names[target.id] = "constant"
    return names


def test_both_packages_hold_the_same_modules() -> None:
    for folder in (STARTER / "p1", SOLUTION / "p1"):
        assert sorted(p.name for p in folder.glob("*.py")) == sorted(MODULES)


@pytest.mark.parametrize("module", MODULES)
def test_the_starter_has_the_solutions_public_interface(module: str) -> None:
    starter, solution = _public(STARTER / "p1" / module), _public(SOLUTION / "p1" / module)
    assert set(starter) == set(solution)
    for name, signature in solution.items():
        if signature != "constant":
            assert starter[name] == signature, name


def test_the_learner_contract_of_adr_054() -> None:
    kinematics = _public(SOLUTION / "p1" / "kinematics.py")
    assert kinematics["fk"].startswith("q_deg: npt.ArrayLike -> Array")
    assert kinematics["jacobian"].startswith("q_deg: npt.ArrayLike, h: float=1e-06")
    assert _public(SOLUTION / "p1" / "ik.py")["ik"].startswith(
        "target_m: npt.ArrayLike, start_deg: npt.ArrayLike, rotation: npt.ArrayLike | None=None"
    )
    assert _public(SOLUTION / "p1" / "expert.py")["PickLiftFSM"] == (
        "__init__(self), act(self, obs, info), bind(self, env), reset(self, obs, info)"
    ).replace("obs, info", "obs: Mapping[str, object], info: Mapping[str, object]").replace(
        "env", "env: object"
    )


def test_each_todo_appears_once_in_its_module_and_names_its_chapter() -> None:
    found: dict[str, tuple[str, int]] = {}
    for module in MODULES:
        text = (STARTER / "p1" / module).read_text(encoding="utf-8")
        for number, chapter in re.findall(r"# TODO (\d) \(chapter (\d)\)", text):
            assert found.get(number, (module, int(chapter))) == (module, int(chapter)), f"TODO {number}"
            found[number] = (module, int(chapter))
    assert found == TODOS
    for number, (module, chapter) in TODOS.items():
        if module != "expert.py" and number != "5":  # TODO 5 extends ik(), whose error is TODO 3's
            text = (STARTER / "p1" / module).read_text(encoding="utf-8")
            assert f'NotImplementedError("TODO {number}: ' in text
            assert f"(lesson chapter {chapter})" in text


def test_the_solution_leaves_no_todo() -> None:
    for module in MODULES:
        text = (SOLUTION / "p1" / module).read_text(encoding="utf-8")
        assert "TODO" not in text
        assert "NotImplementedError" not in text


def test_neither_package_uses_benchtop_labs_own_kinematics_ik_or_experts() -> None:
    for path in [*STARTER.rglob("*.py"), *SOLUTION.rglob("*.py")]:
        assert not HONOUR_RULE.search(path.read_text(encoding="utf-8")), path


def test_the_starter_fails_with_a_pointer_to_the_lesson() -> None:
    learner = load_learner(STARTER)
    with pytest.raises(NotImplementedError, match=r"TODO 1: complete fk\(\).*chapter 2"):
        learner.fk([0.0] * 5)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match=r"TODO 3: complete ik\(\).*chapter 4"):
        learner.ik([0.2, 0.0, 0.1], [0.0] * 5)  # type: ignore[arg-type]


def test_the_starter_expert_runs_and_holds_still() -> None:
    import numpy as np

    load_learner(STARTER)  # puts the starter's p1 in sys.modules
    from p1.expert import PickLiftFSM  # type: ignore[import-not-found]

    expert = PickLiftFSM()
    pose = np.array([1.0, -61.5, 60.7, 34.5, 1.9, 31.6], dtype=np.float32)
    action = expert.act({"agent_pos": pose, "environment_state": np.zeros(7)}, {})
    np.testing.assert_allclose(action, pose)


def test_the_learner_tests_pass_on_the_solution() -> None:
    env = {**os.environ, "P1_PACKAGE_DIR": str(SOLUTION), "NO_COLOR": "1"}
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(STARTER / "tests"),
            "-q",
            "--no-header",
            "-p",
            "no:cacheprovider",
        ],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]
    assert re.search(r"\b16 passed\b", done.stdout), done.stdout[-500:]


def test_the_repository_run_does_not_collect_the_learner_tests() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "pytest", str(PROJECT), "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert "starter/tests" not in done.stdout
    assert "test_p1_starter.py" in done.stdout


def test_the_solution_hand_in_is_complete() -> None:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    checks = json.loads((SOLUTION / "checks.json").read_text(encoding="utf-8"))
    assert set(checks) == {check.id for check in rubric.checks}
    answers = parse_reflections((SOLUTION / "reflections.md").read_text(encoding="utf-8"))
    assert count_words(answers["failure_modes"]) >= 200


def test_the_recorded_grade_is_distinction_and_matches_the_reflection() -> None:
    results = load_results(PROJECT / "reference" / "results.json")
    assert results.official
    assert results.grade.level == "distinction"
    assert all(result.met for result in results.grade.criteria)
    suites = {suite.suite_id: suite for suite in results.policies[0].suites}
    assert [suites[s].successes for s in ("nominal", "mass", "friction")] == [100, 100, 100]
    noise = suites["noise"]
    reflection = " ".join((SOLUTION / "reflections.md").read_text(encoding="utf-8").split())
    assert f"{noise.successes} of 100 `noise` episodes" in reflection
    assert f"from {noise.lb95:.2f} to {noise.ub95:.2f}" in reflection
    for category, count in noise.taxonomy_counts.items():
        assert f"{count} in `{category}`" in reflection or f"{count} failures in `{category}`" in reflection
    grade = (PROJECT / "reference" / "grade.txt").read_text(encoding="utf-8")
    assert f"noise         {noise.successes}/100" in grade
    assert "Grade: ✓ Distinction" in grade


def test_the_recorded_practice_run_is_the_one_the_reflection_quotes() -> None:
    practice = (PROJECT / "reference" / "practice.txt").read_text(encoding="utf-8")
    noise2 = re.search(r"noise2\s+(\d+)/30", practice)
    noise3 = re.search(r"noise3\s+(\d+)/30", practice)
    assert noise2
    assert noise3
    reflection = (SOLUTION / "reflections.md").read_text(encoding="utf-8")
    assert f"scores {noise2[1]} and {noise3[1]} of 30" in reflection


def test_the_recorded_checks_are_the_solutions() -> None:
    record = (PROJECT / "reference" / "check.txt").read_text(encoding="utf-8")
    checks = json.loads((SOLUTION / "checks.json").read_text(encoding="utf-8"))
    assert f"{checks['fk_max_error_mm']:g} mm" in record
    assert f"{checks['ik_median_error_mm']:g} mm" in record
    assert record.count("✓ met") == 3


@pytest.mark.slow
def test_the_recorded_distinction_reproduces() -> None:
    """End to end: re-run a sample of the recorded episodes with the solution and confirm the grade stands."""
    env = {**os.environ, "PYTHONPATH": str(SOLUTION), "NO_COLOR": "1", "COLUMNS": "110"}
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchtop_lab",
            "grade",
            "rubric.yaml",
            "--verify",
            "reference/results.json",
            "-p",
            "p1.expert:PickLiftFSM",
            "--submission",
            "solution",
            "--sample",
            "3",
        ],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]
    assert "the recorded grade Distinction stands" in done.stdout
