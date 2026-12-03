# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/reference_card.py: the reference datasets' cards, manifest entries and docs table."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING

import pytest

from benchtop_data import diagnose
from benchtop_data.broken import broken_dataset
from benchtop_data.synthetic import synthetic_dataset
from reference_card import (
    MIN_SCORE,
    NBSP,
    DatasetFacts,
    Feature,
    ReferenceManifest,
    docs_table,
    manifest_entry,
    render_card,
    size_category,
)

if TYPE_CHECKING:
    from benchtop_data.models import DoctorReport

JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
POSE = ("cube.x", "cube.y", "cube.z", "cube.qw", "cube.qx", "cube.qy", "cube.qz")

FACTS = DatasetFacts(
    task="obstacle_place",
    repo_id="local/obstacle_place-reference",
    path="outputs/benchtop/reference/obstacle_place",
    summary="Carry a cube around a wall to the goal circle on its far side.",
    stages=("reach", "grasp", "route", "place"),
    episode_limit=450,
    instructions=("Carry the cube around the wall to the green circle.",),
    seeds=(0, 1, 3),
    tried=4,
    left_out=((2, "timed_out"),),
    frames=870,
    fps=30,
    cameras=("front", "wrist"),
    image_size=(128, 128),
    region="in_distribution",
    routes=(("left", 2), ("right", 1)),
    features=(
        Feature("observation.state", "float32", (6,), JOINTS),
        Feature("observation.environment_state", "float32", (7,), POSE),
        Feature("observation.images.front", "video", (128, 128, 3), ("height", "width", "channels"), "av1"),
        Feature("observation.images.wrist", "image", (128, 128, 3), ("height", "width", "channels")),
        Feature("action", "float32", (6,), JOINTS),
        Feature("timestamp", "float32", (1,)),
        Feature("custom.extra", "float32", (2,)),
    ),
    data_sha256="ab" * 32,
    benchtop_sim="0.1.0",
)


@cache
def _report() -> DoctorReport:
    return diagnose(synthetic_dataset(12, seed=0))


def _card(facts: DatasetFacts = FACTS, report: DoctorReport | None = None) -> str:
    return render_card(facts, report or _report(), build="BUILD-COMMAND", check="CHECK-COMMAND")


@pytest.mark.parametrize(
    ("frames", "label"),
    [(1, "n<1K"), (999, "n<1K"), (1_000, "1K<n<10K"), (99_999, "10K<n<100K"), (100_000, "100K<n<1M")],
)
def test_size_category_uses_the_hub_buckets(frames: int, label: str) -> None:
    assert size_category(frames) == label


def test_card_starts_with_hub_front_matter_licensed_cc_by() -> None:
    card = _card()
    front, body = card.removeprefix("---\n").split("\n---\n", 1)
    assert "license: cc-by-4.0" in front
    assert "  - robotics" in front
    assert "  - obstacle_place" in front
    assert "data_files: data/*/*.parquet" in front
    assert "  - n<1K" in front
    assert body.count("\n# ") == 1  # one title; sections are level two
    assert card.endswith("\n")


def test_card_states_what_how_and_the_doctor_score() -> None:
    card = _card()
    report = _report()
    assert f"| Doctor score | {report.score}/100 |" in card
    assert f"**Score {report.score}/100**" in card
    assert "BUILD-COMMAND" in card
    assert "CHECK-COMMAND" in card
    assert f"at least {MIN_SCORE}" in card
    assert "`train` seeds 0–3" in card
    assert "seed 2 (timed out)" in card
    assert "left 2, right 1 episodes" in card
    assert "local/obstacle_place-reference" in card
    assert "(local; not on the Hugging Face Hub)" in card
    assert "CC BY 4.0" in card


def test_card_lists_every_feature_with_units_and_storage() -> None:
    card = _card()
    for feature in FACTS.features:
        assert f"| `{feature.name}` |" in card
    assert "stored as MP4 video (AV1)" in card
    assert "stored as PNG images" in card
    assert f"128{NBSP}×{NBSP}128 RGB" in card
    assert "`cube.qw`" in card  # object-pose components are named
    assert "Joint order: `shoulder_pan.pos`" in card
    assert "| `custom.extra` | float32 | 2 |  |" in card  # unknown features keep an empty meaning


def test_card_puts_non_breaking_spaces_between_numbers_and_units() -> None:
    card = _card()
    assert f"30{NBSP}fps" in card
    assert f"15{NBSP}s)" in card
    assert " fps" not in card.replace(f"{NBSP}fps", "")


def test_card_with_every_seed_saved_and_one_route_and_many_instructions() -> None:
    facts = replace(
        FACTS,
        left_out=(),
        tried=3,
        routes=(),
        instructions=("Put the red cube in the box.", "Put the blue cube in the box."),
        seeds=(7,),
    )
    card = _card(facts)
    assert "Every seed tried was saved." in card
    assert "Routes around the wall" not in card
    assert "2 instructions, e.g. “Put the red cube in the box.”" in card
    assert "`train` seeds 7 |" in card


def test_card_lists_findings_and_skipped_checks() -> None:
    report = diagnose(synthetic_dataset(12, seed=0), only=["D1", "D9"])
    card = _card(report=report)
    assert "Skipped: D9 (" in card
    no_findings = report.model_copy(update={"findings": ()})
    assert "No findings." in _card(report=no_findings)


def test_manifest_entry_counts_findings_and_spans_every_seed_tried() -> None:
    entry = manifest_entry(FACTS, _report(), card="baselines/x/README.md", report_path="baselines/x/r.json")
    assert entry.seeds == (0, 3)
    assert entry.left_out == 1
    assert entry.episodes == 3
    assert entry.score == _report().score
    assert entry.errors + entry.warnings + entry.infos == len(_report().findings)


def test_manifest_entry_refuses_a_report_without_a_score() -> None:
    with pytest.raises(ValueError, match="no score"):
        manifest_entry(FACTS, _report().model_copy(update={"score": None}), card="c", report_path="r")


def test_docs_table_has_a_row_per_dataset_and_totals() -> None:
    entry = manifest_entry(FACTS, _report(), card="baselines/datasets/a/README.md", report_path="b/r.json")
    other = entry.model_copy(update={"task": "reach", "frames": 1_800, "episodes": 30})
    table = docs_table(ReferenceManifest(command="build", datasets=(entry, other)))
    lines = table.strip().splitlines()
    assert len(lines) == 2 + 2 + 1
    assert "| `reach` | 30 | 1,800 |" in table
    assert f"| **All** | **33** | **2,670** | **1.5{NBSP}min** |" in table
    assert "/blob/main/b/r.md" in table  # the report link points at the Markdown report


def test_card_counts_the_checks_that_ran_and_links_findings_to_their_meaning() -> None:
    report = diagnose(synthetic_dataset(12, seed=0), only=["D1", "D9"])
    card = _card(report=report)
    assert "1 of 2 checks ran" in card
    clean = report.model_copy(update={"findings": ()})
    assert "What these findings mean" not in _card(report=clean)


def test_card_counts_findings_in_the_singular_and_plural() -> None:
    report = diagnose(broken_dataset("gripper-chatter", n_episodes=12).dataset)
    one = report.model_copy(update={"findings": report.findings[:1]})
    assert one.findings[0].severity.value == "warning"
    card = _card(report=one)
    assert "0 errors, 1 warning, 0 info" in card


def test_state_only_card_mentions_no_images() -> None:
    card = _card(replace(FACTS, cameras=()))
    assert "| Cameras | none |" in card
    assert "two camera views" not in card
    assert "The images are" not in card
    assert "object poses, the expert's actions" in card
