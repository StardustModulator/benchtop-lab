# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Task cards for the docs site: sections, typography and the task index."""

from __future__ import annotations

import dataclasses
import re

import pytest

from benchtop_sim import TASKS
from benchtop_sim.describe import describe_task
from benchtop_sim.taskdocs import INDEX_MARKER, card_marker, task_card_markdown, task_index_markdown

SECTIONS = ("## At a glance", "## The task", "## Observations", "## Actions", "## Metrics", "## Try it")


@pytest.mark.parametrize("name", sorted(TASKS))
def test_every_task_card_has_every_section_and_every_metric(name: str) -> None:
    info = describe_task(name)
    card = task_card_markdown(info)
    positions = [card.index(section) for section in SECTIONS]
    assert positions == sorted(positions)
    assert card.startswith(info.summary)
    assert "{ .lead }" in card
    for metric in info.metrics:
        assert f"| `{metric.name}` |" in card
        assert "Not documented yet." not in card
    for stage in info.stages:
        assert f"`{stage}`" in card
    assert f"benchtop envs show {name}" in card
    assert f'make_task("{name}")' in card


def test_cards_use_real_minus_signs_en_dashes_and_non_breaking_spaces() -> None:
    card = task_card_markdown(describe_task("push"))
    nbsp, minus, dash = "\N{NO-BREAK SPACE}", "\N{MINUS SIGN}", "\N{EN DASH}"
    assert f"300{nbsp}steps (10{nbsp}s at 30{nbsp}fps)" in card
    assert f"{minus}110 to 110" in card  # shoulder_pan, a true minus sign
    assert f"0.19{dash}0.26{nbsp}m" in card  # in-distribution distance, an en dash
    assert f"{minus}35\N{DEGREE SIGN} to 35\N{DEGREE SIGN}" in card  # signed ranges read "to"
    body = card.split("## Try it")[0]
    assert re.search(r"(?<![A-Za-z])-\d", body) is None  # no hyphen-minus before a digit


def test_tasks_without_regions_skip_the_region_section() -> None:
    info = describe_task("push")
    card = task_card_markdown(dataclasses.replace(info, regions=()))
    assert "## Workspace regions" not in card
    assert "## The task" in card


def test_the_index_links_every_task_to_its_card() -> None:
    infos = [describe_task(name) for name in TASKS]
    index = task_index_markdown(infos)
    for info in infos:
        assert f"| [`{info.name}`]({info.name}.md) | {info.summary} |" in index
    assert index.count("\n") == len(infos) + 2


def test_markers() -> None:
    assert card_marker("push") == "<!-- benchtop:task-card push -->"
    assert INDEX_MARKER == "<!-- benchtop:task-index -->"


def test_card_regions_match_the_workspaces_to_the_millimetre() -> None:
    from benchtop_sim.tasks.pick_lift import PICK_LIFT_WORKSPACE
    from benchtop_sim.tasks.push import PUSH_WORKSPACE

    dash, nbsp = "\N{EN DASH}", "\N{NO-BREAK SPACE}"
    for name, workspace in (("push", PUSH_WORKSPACE), ("pick_lift", PICK_LIFT_WORKSPACE)):
        card = task_card_markdown(describe_task(name))
        for sector in (workspace.in_distribution, workspace.outer):
            low, high = (f"{v:.3f}".rstrip("0").rstrip(".") for v in sector.radius)
            assert f"{low}{dash}{high}{nbsp}m" in card, (name, sector.radius)


def test_the_card_drops_the_metrics_paragraph_the_table_replaces() -> None:
    card = task_card_markdown(describe_task("push"))
    assert "**Metrics**" not in card
    assert "**Success.**" in card
    assert "| Property | Value |" in card
