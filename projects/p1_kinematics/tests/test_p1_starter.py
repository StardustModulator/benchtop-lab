# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P1's starter leaves exactly the learner's work undone, the solution does it, and both keep the contract."""

from __future__ import annotations

import ast
import itertools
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
from benchtop_lab.checkers.p1_kinematics import load_learner, measure

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
STARTER = PROJECT / "starter"
SOLUTION = PROJECT / "solution"
MODULES = ("__init__.py", "kinematics.py", "ik.py", "expert.py")
# Chapter of each TODO, in the order a learner meets them.
TODOS = {"1": ("kinematics.py", 2), "2": ("kinematics.py", 3), "3": ("ik.py", 4), "4": ("kinematics.py", 5)}
TODOS |= {"5": ("ik.py", 5), "6": ("expert.py", 5)}
HONOUR_RULE = re.compile(r"benchtop_sim\.(kinematics|ik|experts)")
# MuJoCo functions that compute the frames or Jacobians the p1 package must derive itself (the tests may).
MUJOCO_ANSWERS = re.compile(r"mj_(kinematics|forward|fwdPosition|comPos|jac[A-Za-z]*)")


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


def _breaks_honour_rule(source: str) -> bool:
    """Whether code imports benchtop_sim's kinematics, IK or experts, however the import is written."""
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported |= {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
    names = " ".join(imported)
    return bool(HONOUR_RULE.search(names) or HONOUR_RULE.search(source))


def _asks_mujoco_for_the_answers(source: str) -> bool:
    """Whether code names a MuJoCo function that computes frames or Jacobians (comments do not count)."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute):
            name = node.attr
        elif isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.alias):
            name = node.name
        else:
            continue
        if MUJOCO_ANSWERS.fullmatch(name):
            return True
    return False


@pytest.mark.parametrize(
    "source",
    [
        "mujoco.mj_kinematics(MODEL, data)",
        "mujoco.mj_jacSite(MODEL, data, jacp, None, site)",
        "from mujoco import mj_forward",
    ],
)
def test_the_mujoco_rule_catches_functions_that_compute_the_answers(source: str) -> None:
    assert _asks_mujoco_for_the_answers(source)


def test_the_mujoco_rule_allows_helpers_and_comments() -> None:
    assert not _asks_mujoco_for_the_answers(
        "# Do not call mj_kinematics.\nmujoco.mju_quat2Mat(r, q)\nMODEL = mujoco.MjModel.from_xml_path(p)"
    )


@pytest.mark.parametrize(
    "source",
    [
        "from benchtop_sim import kinematics",
        "from benchtop_sim import so101, ik",
        "import benchtop_sim.ik as solver",
        "from benchtop_sim.experts import PickLiftExpert",
        "import importlib\nimportlib.import_module('benchtop_sim.kinematics')",
    ],
)
def test_the_honour_rule_catches_every_way_to_import_the_answers(source: str) -> None:
    assert _breaks_honour_rule(source)


def test_the_honour_rule_allows_the_simulator_itself() -> None:
    assert not _breaks_honour_rule(
        "from benchtop_sim import BenchtopEnv\nfrom benchtop_sim.so101 import HOME"
    )


def test_neither_package_uses_benchtop_labs_own_kinematics_ik_or_experts() -> None:
    for path in [*STARTER.rglob("*.py"), *SOLUTION.rglob("*.py")]:
        assert not _breaks_honour_rule(path.read_text(encoding="utf-8")), path
    for path in [*(STARTER / "p1").glob("*.py"), *(SOLUTION / "p1").glob("*.py")]:
        assert not _asks_mujoco_for_the_answers(path.read_text(encoding="utf-8")), path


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


@pytest.mark.slow  # the full protocol / a pytest subprocess: over 5 s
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


def test_the_rotation_test_waits_for_chapter_5_on_the_starter() -> None:
    """Chapter 4 runs test_ik.py before frames() exists: its rotation test must skip, not fail."""
    env = {**os.environ, "P1_PACKAGE_DIR": str(STARTER), "NO_COLOR": "1"}
    rotation = "test_ik_points_the_gripper_straight_down_with_a_rotation_target"
    test = f"{STARTER / 'tests' / 'test_ik.py'}::{rotation}"
    done = subprocess.run(
        [sys.executable, "-m", "pytest", test, "-q", "--no-header", "-rs", "-p", "no:cacheprovider"],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert re.search(r"\b1 skipped\b", done.stdout), done.stdout[-1500:] + done.stderr[-1000:]
    assert "complete frames() (TODO 4)" in done.stdout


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
    reflection = " ".join((SOLUTION / "reflections.md").read_text(encoding="utf-8").split())
    assert f"scores {noise2[1]} and {noise3[1]} of 30" in reflection
    record = load_results(PROJECT / "reference" / "practice-results.json")
    suites = {suite.suite_id: suite for suite in record.policies[0].suites}
    assert (suites["noise2"].successes, suites["noise3"].successes) == (int(noise2[1]), int(noise3[1]))
    assert suites["nominal"].successes == suites["nominal"].n == 30
    assert f"interval up to {suites['noise3'].ub95:.2f}" in reflection


def _evidence() -> str:
    return (PROJECT / "reference" / "failure-evidence.txt").read_text(encoding="utf-8")


def _trace(seed: int) -> list[str]:
    """The recorded trace lines of one replayed seed."""
    lines = _evidence().splitlines()
    start = lines.index(f"seed {seed}") + 1
    return list(itertools.takewhile(lambda line: line.startswith("  "), lines[start:]))


def test_every_failed_noise_episode_replays_exactly_as_graded() -> None:
    results = load_results(PROJECT / "reference" / "results.json")
    noise = next(suite for suite in results.policies[0].suites if suite.suite_id == "noise")
    failed = {episode.seed: episode.failure_category for episode in noise.episodes if not episode.success}
    rows = re.findall(
        r"^\s+(\d+)\s+(\w+)\s+replay matches the grade: (\w+)\s+cube moved\s+([\d.]+) mm", _evidence(), re.M
    )
    assert {int(seed): category for seed, category, _, _ in rows} == failed
    assert all(same == "True" for _, _, same, _ in rows)
    moved = sorted(float(row[3]) for row in rows)
    reflection = " ".join((SOLUTION / "reflections.md").read_text(encoding="utf-8").split())
    assert (
        f"in {len(moved) - 1} of the {len(moved)} failures the cube had been pushed at least "
        f"{moved[1]:.1f} mm" in reflection
    )
    assert moved[0] < moved[1]  # exactly one failure had the cube pushed less


def test_the_reflections_numbers_come_from_the_recorded_evidence() -> None:
    evidence = _evidence()
    reflection = " ".join((SOLUTION / "reflections.md").read_text(encoding="utf-8").split())
    per_degree = re.findall(r"^\s+(\w+)\s+([\d.]+) mm per degree", evidence, re.M)
    first_four = [value for _, value in per_degree[:4]]
    assert f"gives {', '.join(first_four[:3])} and {first_four[3]} mm at the TCP per degree" in reflection
    rss = re.search(r"root-sum-square\): ([\d.]+) mm", evidence)
    assert rss
    assert f"{rss[1]} mm root-sum-square" in reflection
    clearance = re.search(r"fixed jaw ([\d.]+) mm from the cube, moving jaw ([\d.]+) mm", evidence)
    assert clearance
    fixed, moving = float(clearance[1]), float(clearance[2])
    assert f"the fixed jaw is {fixed} mm from the cube and the moving jaw {moving} mm" in reflection
    assert (
        f"move the grasp point {(moving - fixed) / 2:.1f} mm (half of {moving} minus {fixed})" in reflection
    )
    assert f"about {(moving + fixed) / 2:.0f} mm on each side" in reflection

    missed = _trace(6171956578112714468)  # missed_grasp
    assert "descend  attempt 1  gripper  50.6  TCP to grasp point  61.9 mm  cube moved   0.1 mm" in missed[1]
    assert "close    attempt 1  gripper  50.0  TCP to grasp point   1.3 mm  cube moved  26.6 mm" in missed[2]
    assert "reopen   attempt 1  gripper   0.0" in missed[3]
    assert "step 288  close    attempt 3" in missed[-2]
    assert "stage 'reach', success False" in missed[-1]
    for phrase in ("moved 0.1 mm when the descent began and 26.6 mm", "1.3 mm from the grasp point"):
        assert phrase in reflection
    assert "settled at 0.0" in reflection
    assert "the third close at step 288" in reflection

    dropped = _trace(5384452776497663855)  # dropped_in_transport
    assert "close    attempt 1  gripper  49.5  TCP to grasp point   2.6 mm  cube moved   4.6 mm" in dropped[2]
    assert "step  93  lift     attempt 1  gripper  14.9" in dropped[3]
    assert "step 102  gripper reading fell to 3.9" in dropped[4]
    assert (
        "already pushed 4.6 mm, read 14.9 and lifted, but nine steps later the reading fell to 3.9"
        in reflection
    )

    timeout = _trace(5812285623445564188)  # timeout_hesitation
    assert "step  98  lift" in timeout[3]
    assert "step 105  gripper reading fell" in timeout[4]
    assert "stage 'grasp', success False" in timeout[-1]
    assert "slipped out seven steps into the lift" in reflection


@pytest.mark.slow
def test_the_failure_evidence_reproduces() -> None:
    """The evidence script, run on the solution, prints exactly reference/failure-evidence.txt."""
    done = subprocess.run(
        [sys.executable, "tools/failure_evidence.py"],
        cwd=PROJECT,
        env={**os.environ, "PYTHONPATH": str(SOLUTION)},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout == _evidence()


@pytest.mark.slow
def test_the_solutions_checks_json_is_what_the_checker_measures() -> None:
    measured = measure(load_learner(SOLUTION)).values
    recorded = json.loads((SOLUTION / "checks.json").read_text(encoding="utf-8"))
    assert measured == pytest.approx(recorded, rel=1e-6)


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
