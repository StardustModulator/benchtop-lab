# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""S38: golden grading outcomes of tiny CI checkpoints and the scripted expert on calibrated suites (slow).

The thresholds in `baselines/calibration/thresholds.json` only mean something while grading a given policy on
a given seed gives the same episode. These tests pin that: tiny `benchtop_mlp` and ACT checkpoints (written by
the test, never committed: `tests/plugins/benchtop_tiny_policies.py`) on P3's task and the scripted expert on
P1's suites (nominal, `object_mass:2`, `friction:2`) are graded through `SuiteRunner` on exam seeds, and each
episode's seed, success, furthest stage, failure category and length must equal
`baselines/calibration/golden/outcomes.json`. A change in the simulator, the grader or the compat layer that
moves an outcome fails here first; if the change is intended, regenerate the file with
`BENCHTOP_UPDATE_GOLDEN=1 uv run pytest tests/test_calibration_golden.py -m slow` and say why in the commit.
The dataset half of the calibration (`tools/calibrate_dataset.py`) runs on a freshly recorded dataset.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from benchtop_grade.adapters import ExpertAdapter, LeRobotCheckpointAdapter
from benchtop_grade.models import Suite
from benchtop_grade.runner import SuiteRunner
from benchtop_sim.env import EnvConfig

if TYPE_CHECKING:
    from benchtop_grade.adapters import PolicyAdapter

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "baselines" / "calibration" / "golden" / "outcomes.json"
SALT = "s38-golden"
PICK_PLACE_STATE = 14
"""Width of `pick_place`'s `environment_state` (the cube's and the box's position and quaternion)."""
TINY_EPISODE_LENGTH = 60
"""A random tiny policy never succeeds, so its episodes run this long: short keeps the job quick."""


def _outcomes(adapter: PolicyAdapter, suite: Suite, **config: Any) -> list[dict[str, Any]]:
    runner = SuiteRunner(SALT, env_config=EnvConfig(cameras=(), **config), workers=1, progress=False)
    run = runner.run(suite, adapter)
    assert run.complete
    return [
        {
            "seed": record.seed,
            "success": record.success,
            "stage_reached": record.stage_reached,
            "failure_category": record.failure_category,
            "steps": record.steps,
            "metrics": _rounded(record.metrics.model_dump(mode="json")),
        }
        for record in run.episodes
    ]


METRIC_TOLERANCE = 0.05
"""Relative tolerance of the float metrics across machines (see `_check`)."""


def _rounded(metrics: dict[str, Any]) -> dict[str, Any]:
    """Metrics to four significant figures: any change to the actions moves the path, jerk or force."""
    return {
        name: float(f"{value:.4g}") if isinstance(value, float) else value
        for name, value in sorted(metrics.items())
    }


def _check(name: str, outcomes: list[dict[str, Any]]) -> None:
    golden: dict[str, Any] = {"version": 1, "runs": {}}
    if GOLDEN.exists():
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    if os.environ.get("BENCHTOP_UPDATE_GOLDEN") == "1":
        golden["runs"][name] = outcomes
        golden["runs"] = dict(sorted(golden["runs"].items()))
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    assert name in golden["runs"], f"no golden outcomes for {name}: run with BENCHTOP_UPDATE_GOLDEN=1"
    expected = golden["runs"][name]
    # Seeds, outcomes, stages, failure categories and lengths are exact. The float metrics get a 5% relative
    # tolerance: a failing (jittering) episode amplifies last-bit differences between CPUs (CI's runners
    # moved a tiny policy's path length by 0.7%), while a real change to the actions moves them by far more.
    assert [_discrete(o) for o in outcomes] == [_discrete(o) for o in expected]
    for got, want in zip(outcomes, expected, strict=True):
        assert got["metrics"].keys() == want["metrics"].keys()
        for metric, value in want["metrics"].items():
            if isinstance(value, float):
                assert got["metrics"][metric] == pytest.approx(value, rel=METRIC_TOLERANCE), (
                    got["seed"],
                    metric,
                )
            else:
                assert got["metrics"][metric] == value, (got["seed"], metric)


def _discrete(outcome: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in outcome.items() if key != "metrics"}


def _checkpoint_adapter(path: Path) -> LeRobotCheckpointAdapter:
    return LeRobotCheckpointAdapter(path, policy_inputs=["state", "environment_state"], ref="tiny")


@pytest.mark.parametrize("policy", ["tiny_mlp", "tiny_act"])
def test_tiny_checkpoints_grade_to_their_golden_outcomes_on_p3_s_task(policy: str, tmp_path: Path) -> None:
    from benchtop_tiny_policies import save_tiny_act, save_tiny_mlp

    out = tmp_path / "pretrained_model"
    if policy == "tiny_mlp":
        path = save_tiny_mlp(out, environment_state=PICK_PLACE_STATE, chunk_size=5)
    else:
        path = save_tiny_act(out, environment_state=PICK_PLACE_STATE)
    suite = Suite(id="nominal", task="pick_place", split="exam", episodes=3)
    first = _outcomes(_checkpoint_adapter(path), suite, episode_length=TINY_EPISODE_LENGTH)
    again = _outcomes(_checkpoint_adapter(path), suite, episode_length=TINY_EPISODE_LENGTH)
    assert first == again  # deterministic before it is golden
    assert not any(outcome["success"] for outcome in first)
    assert [outcome["steps"] for outcome in first] == [TINY_EPISODE_LENGTH] * 3
    _check(f"{policy}/pick_place/nominal", first)


@pytest.mark.parametrize("perturbation", [None, "object_mass:2", "friction:2"])
def test_the_expert_grades_to_its_golden_outcomes_on_p1_s_suites(perturbation: str | None) -> None:
    family, _, severity = (perturbation or "").partition(":")
    spec = {"family": family, "severity": int(severity)} if perturbation else None
    suite = Suite.model_validate(
        {"id": "suite", "task": "pick_lift", "split": "exam", "episodes": 3, "perturbation": spec}
    )
    outcomes = _outcomes(ExpertAdapter("pick_lift"), suite)
    assert all(outcome["success"] for outcome in outcomes)  # the P1 reference: 100/100 on every suite
    _check(f"expert/pick_lift/{perturbation or 'nominal'}", outcomes)


def test_the_dataset_calibration_measures_a_recorded_dataset(tmp_path: Path) -> None:
    import calibrate_dataset as cd
    import train_baselines as tb

    root = tmp_path / "pick_place-state-6"
    assert tb.record_data(root, 6, "local/pick_place-state-6") == 0
    coverage = cd.coverage(root, prefixes=(3, 6, 50))
    assert (coverage["task"], coverage["region"], coverage["grid"]) == (
        "pick_place",
        "in_distribution",
        [3, 3],
    )
    for rows in coverage["objects"].values():
        assert [row["episodes"] for row in rows] == [3, 6]  # 50 is more than the dataset has: skipped
        assert all(1 <= row["occupied"] <= 9 and row["outside"] == 0 for row in rows)
    doctor = cd.doctor(root)
    assert doctor["errors"] == 0
    assert doctor["score"] is not None
    assert doctor["score"] >= 90
    out = tmp_path / "p2.json"
    assert cd.main(["--dataset", str(root), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["doctor"] == doctor
