# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Small, valid example documents: the ARCHITECTURE §5.1 rubric and a matching `results.json`.

They show what complete documents look like and give tests, report templates and the docs a fixed input. The
numbers are made up but consistent: every summary matches its episodes, and the intervals are the 95% Wilson
(and, for the comparison, Newcombe) intervals of the counts, rounded to four decimals.
"""

from collections import Counter
from datetime import UTC, datetime
from typing import Final

from benchtop_core.fingerprint import EnvironmentFingerprint
from benchtop_grade.models import (
    ArtifactCriterion,
    Comparison,
    CriterionResult,
    EpisodeMetrics,
    EpisodeRecord,
    FailureCategory,
    Grade,
    PerturbationSpec,
    PolicyRecord,
    ReflectionCriterion,
    Results,
    Rubric,
    StageCount,
    SuiteResult,
    achieved_level,
)

__all__ = ["example_results", "example_rubric"]

_STAGES: Final = ("reach", "grasp", "transport", "place", "release")
"""Stages of `pick_place` (PLAN §6.2), in order."""

_WILSON_95: Final = {(18, 20): (0.699, 0.9721), (11, 20): (0.3421, 0.7418), (7, 10): (0.3968, 0.8922)} | {
    (4, 10): (0.1682, 0.6873)
}
"""95% Wilson interval (lower, upper) for (successes, episodes), rounded to four decimals."""

_FAILURES: Final[tuple[tuple[str, FailureCategory], ...]] = (
    ("grasp", "missed_grasp"),
    ("transport", "dropped_in_transport"),
    ("place", "misplaced"),
    ("release", "not_released"),
    ("reach", "never_reached"),
)
"""Stage reached and failure category assigned to the example's failed episodes, in turn."""

_SHA_RUBRIC: Final = "3f1c9a5e0b7d2468ace13579bdf02468ace13579bdf02468ace13579bdf02468"
_SHA_SEEDS: Final = "9b8a7c6d5e4f30211203f4e5d6c7b8a99a8b7c6d5e4f30211203f4e5d6c7b8a9"
_SHA_ACT: Final = "c0ffee00c0ffee00c0ffee00c0ffee00c0ffee00c0ffee00c0ffee00c0ffee00"
_SHA_MLP: Final = "beefcafebeefcafebeefcafebeefcafebeefcafebeefcafebeefcafebeefcafe"


def example_rubric() -> Rubric:
    """Return the `p3_first_policy` rubric of ARCHITECTURE §5.1, with its two compared policies declared."""
    return Rubric.model_validate(
        {
            "schema_version": 1,
            "project": "p3_first_policy",
            "title": "Your first policy",
            "task": "pick_place",
            "policies": ["act_state", "mlp_bc"],
            "policy_inputs": ["state", "environment_state"],
            "image_size": [128, 128],
            "suites": [
                {"id": "nominal", "split": "exam", "episodes": 20},
                {
                    "id": "mass",
                    "split": "exam",
                    "episodes": 10,
                    "perturbation": {"family": "object_mass", "severity": 2},
                },
            ],
            "grades": {
                "pass": [{"suite": "nominal", "metric": "success_lb95", "op": ">=", "value": 0.60}],
                "merit": [{"artifact": "scaling_plot"}, {"artifact": "comparison"}],
                "distinction": [
                    {"suite": "nominal", "metric": "success_lb95", "op": ">=", "value": 0.80},
                    {"reflection": "scaling_explanation", "min_words": 150},
                ],
            },
            "artifacts": [
                {"id": "scaling_plot", "kind": "image", "path": "outputs/scaling.png"},
                {
                    "id": "comparison",
                    "kind": "comparison",
                    "policies": ["act_state", "mlp_bc"],
                    "suites": ["nominal"],
                },
            ],
            "reflections": [
                {
                    "id": "scaling_explanation",
                    "prompt": "Explain why success changed with the number of demos.",
                }
            ],
        }
    )


def _episodes(seeds: range, successes: int) -> list[EpisodeRecord]:
    episodes = []
    for index, seed in enumerate(seeds):
        if index < successes:
            metrics = EpisodeMetrics(
                time_to_success=round(5.0 + 0.1 * index, 2),
                path_length_m=round(0.9 + 0.01 * index, 3),
                joint_jerk=120.0,
                drops=0,
                final_object_error_m=0.012,
            )
            episodes.append(
                EpisodeRecord(seed=seed, success=True, stage_reached="release", steps=150, metrics=metrics)
            )
        else:
            stage, category = _FAILURES[(index - successes) % len(_FAILURES)]
            metrics = EpisodeMetrics(
                path_length_m=0.7, joint_jerk=150.0, drops=int(category == "dropped_in_transport")
            )
            episodes.append(
                EpisodeRecord(
                    seed=seed,
                    success=False,
                    stage_reached=stage,
                    failure_category=category,
                    steps=450,
                    metrics=metrics,
                    video=f"artifacts/videos/{seed}.mp4",
                )
            )
    return episodes


def _suite(suite_id: str, seeds: range, successes: int, perturbation: PerturbationSpec | None) -> SuiteResult:
    episodes = _episodes(seeds, successes)
    n = len(episodes)
    order = {stage: i for i, stage in enumerate(_STAGES)}
    reached = [order[e.stage_reached] for e in episodes if e.stage_reached is not None]
    lb95, ub95 = _WILSON_95[successes, n]
    return SuiteResult(
        suite_id=suite_id,
        task="pick_place",
        split="exam",
        perturbation=perturbation,
        n=n,
        successes=successes,
        rate=successes / n,
        lb95=lb95,
        ub95=ub95,
        stage_funnel=[
            StageCount(stage=stage, entered=sum(r >= i for r in reached)) for i, stage in enumerate(_STAGES)
        ],
        taxonomy_counts=dict(Counter(e.failure_category for e in episodes if e.failure_category is not None)),
        episodes=episodes,
    )


def example_results() -> Results:
    """Return a consistent `results.json` for [example_rubric][benchtop_grade.examples.example_rubric].

    `act_state` succeeds on 18 of 20 nominal episodes (Wilson lower bound 0.699, so Pass), both artifacts
    are present (Merit), and the Distinction threshold of 0.80 is not reached: the grade is Merit. `mlp_bc`
    ran the same seeds and is 0.35 lower, with a Newcombe interval [0.0721, 0.5701] that excludes zero.
    """
    mass = PerturbationSpec(family="object_mass", severity=2)
    nominal_seeds, mass_seeds = range(1000, 1020), range(2000, 2010)
    act = PolicyRecord(
        id="act_state",
        kind="lerobot_checkpoint",
        ref="outputs/train/act_state/checkpoints/last/pretrained_model",
        checkpoint_sha256=_SHA_ACT,
        config_summary={"type": "act", "chunk_size": 100, "n_action_steps": 100, "inputs": ["state"]},
        suites=[_suite("nominal", nominal_seeds, 18, None), _suite("mass", mass_seeds, 7, mass)],
    )
    mlp = PolicyRecord(
        id="mlp_bc",
        kind="lerobot_checkpoint",
        ref="outputs/train/mlp_bc/checkpoints/last/pretrained_model",
        checkpoint_sha256=_SHA_MLP,
        config_summary={"type": "mlp_bc", "hidden_dims": [256, 256], "inputs": ["state"]},
        suites=[_suite("nominal", nominal_seeds, 11, None), _suite("mass", mass_seeds, 4, mass)],
    )
    rubric = example_rubric()
    pass_, distinction = rubric.grades.pass_[0], rubric.grades.distinction[0]
    criteria = [
        CriterionResult(
            level="pass", criterion=pass_, met=True, observed=0.699, detail="lower bound 0.70 ≥ 0.60"
        ),
        CriterionResult(
            level="merit", criterion=ArtifactCriterion(artifact="scaling_plot"), met=True, observed=1.0
        ),
        CriterionResult(
            level="merit", criterion=ArtifactCriterion(artifact="comparison"), met=True, observed=1.0
        ),
        CriterionResult(
            level="distinction",
            criterion=distinction,
            met=False,
            observed=0.699,
            detail="lower bound 0.70 < 0.80",
        ),
        CriterionResult(
            level="distinction",
            criterion=ReflectionCriterion(reflection="scaling_explanation", min_words=150),
            met=True,
            observed=212,
            detail="212 words (at least 150)",
        ),
    ]
    return Results(
        project="p3_first_policy",
        official=True,
        rubric_sha256=_SHA_RUBRIC,
        created_at_utc=datetime(2026, 11, 29, 16, 30, tzinfo=UTC),
        benchtop_version="0.1.0",
        sim_version="0.1.0",
        task_versions={"pick_place": 1},
        exam_salt="p3_first_policy",
        seed_list_sha256=_SHA_SEEDS,
        fingerprint=EnvironmentFingerprint(
            os="Linux",
            os_release="6.12.0",
            machine="x86_64",
            python="3.12.8",
            python_implementation="CPython",
            cpu="x86_64",
            cpu_count=8,
            ram_gb=31.3,
            torch_device="cpu",
            gpu=None,
            mujoco_gl="egl",
            packages={
                "benchtop-grade": "0.1.0",
                "benchtop-sim": "0.1.0",
                "lerobot": "0.7.0",
                "mujoco": "4.0.0",
            },
            git_commit=None,
        ),
        policies=[act, mlp],
        comparisons=[
            Comparison(
                suite_id="nominal",
                policy_a="act_state",
                policy_b="mlp_bc",
                rate_a=0.9,
                rate_b=0.55,
                diff=0.9 - 0.55,
                diff_lb95=0.0721,
                diff_ub95=0.5701,
            )
        ],
        grade=Grade(level=achieved_level(criteria), criteria=criteria),
    )
