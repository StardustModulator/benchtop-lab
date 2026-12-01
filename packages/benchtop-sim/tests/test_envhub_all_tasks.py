# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop_sim.envhub.export_all` and the task card of every task (S16).

One `export_all` is shared by the read-only tests; the refusal tests use their own folders.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest

from benchtop_sim import TASKS, make_task
from benchtop_sim.describe import describe_task, task_summary
from benchtop_sim.envhub import MANIFEST_NAME, ExportResult, export, export_all, verify

if TYPE_CHECKING:
    from pathlib import Path

# Words that point into the repository's planning docs; a card is read on its own, so none may appear.
_PLANNING = re.compile(
    r"\bPLAN\b|\bADR-\d|\bARCHITECTURE\b|\bMILESTONES\b|\bPROGRESS\b|\bDECISIONS\b|§|(?<!/)docs/"
)


@pytest.fixture(scope="module")
def exports(tmp_path_factory: pytest.TempPathFactory) -> tuple[ExportResult, ...]:
    return export_all(tmp_path_factory.mktemp("envhub"))


@pytest.fixture(scope="module")
def cards(exports: tuple[ExportResult, ...]) -> dict[str, str]:
    return {result.task: (result.path / "README.md").read_text(encoding="utf-8") for result in exports}


def test_every_task_is_exported_in_registry_order(exports: tuple[ExportResult, ...]) -> None:
    assert [result.task for result in exports] == list(TASKS)
    root = exports[0].path.parent
    assert sorted(path.name for path in root.iterdir()) == sorted(TASKS)
    for result in exports:
        assert result.path == root / result.task
        assert verify(result.path) == []
        manifest = json.loads((result.path / MANIFEST_NAME).read_text(encoding="utf-8"))
        assert manifest["task"] == result.task


def test_exports_differ_only_in_their_card_and_manifest(exports: tuple[ExportResult, ...]) -> None:
    first = exports[0]
    for result in exports[1:]:
        assert result.files == first.files
        differing = {
            name
            for name in first.files
            if (first.path / name).read_bytes() != (result.path / name).read_bytes()
        }
        assert differing == {"README.md", MANIFEST_NAME}, result.task


def test_export_all_matches_single_exports_byte_for_byte(
    exports: tuple[ExportResult, ...], tmp_path: Path
) -> None:
    single = export("stack", tmp_path / "stack")
    together = next(result for result in exports if result.task == "stack")
    for name in single.files:
        assert (single.path / name).read_bytes() == (together.path / name).read_bytes(), name


@pytest.mark.parametrize("task", list(TASKS))
def test_card_describes_its_own_task(cards: dict[str, str], task: str) -> None:
    card = cards[task]
    assert card.startswith(f"---\ntitle: Benchtop Lab {task} (SO-101, MuJoCo)\nlicense: apache-2.0\n")
    for heading in (
        f"# Benchtop Lab · `{task}`",
        "## At a glance",
        "## The task",
        "## What LeRobot sees",
        "### Action and state",
        "## Metrics",
        "## Options",
        "## Use it",
        "## Requirements",
        "## Licences",
    ):
        assert f"\n{heading}\n" in card, heading
    definition = make_task(task)
    lead, _ = task_summary(definition)
    assert lead in card
    assert "| Stages | " + ", ".join(f"`{stage}`" for stage in definition.stages) + " |" in card
    assert f"| Episode limit | {definition.episode_length} steps" in card
    for metric in describe_task(task).metrics:
        assert metric.description, f"{task}: metric {metric.name} has no help text"
        assert f"| `{metric.name}` |" in card
    assert f"--env.hub_path=./envhub/{task} --env.trust_remote_code=true" in card
    assert f"--dataset.repo_id=<user>/{task}-demos" in card
    assert "--dataset.push_to_hub=false" in card


@pytest.mark.parametrize("task", list(TASKS))
def test_card_names_the_licences_of_the_code_and_the_model(cards: dict[str, str], task: str) -> None:
    licences = cards[task].split("## Licences\n", 1)[1]
    assert "Apache-2.0 (`LICENSE`)" in licences
    assert "MuJoCo Menagerie" in licences
    assert "_vendor/benchtop_sim/assets/robotstudio_so101/" in licences
    assert "`NOTICE`" in licences


@pytest.mark.parametrize("task", list(TASKS))
def test_card_has_no_references_into_the_planning_docs(cards: dict[str, str], task: str) -> None:
    leaks = [match.group(0) for match in _PLANNING.finditer(cards[task])]
    assert not leaks, f"{task}'s card points at the repository's planning docs: {leaks}"


@pytest.mark.parametrize("task", list(TASKS))
def test_card_tables_have_a_constant_column_count(cards: dict[str, str], task: str) -> None:
    """A stray `|` in a task's text would break a Markdown table on the Hub."""
    in_code = False
    table: list[int] = []
    for line in [*cards[task].splitlines(), ""]:
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("|"):
            table.append(len(re.findall(r"(?<!\\)\|", line.replace("`|`", ""))))
        elif table:
            assert len(set(table)) == 1, f"{task}: a table has rows of {sorted(set(table))} pipes"
            table = []


def test_a_blocked_task_folder_stops_the_run_before_anything_is_written(tmp_path: Path) -> None:
    (tmp_path / "sort").mkdir()
    (tmp_path / "sort" / "notes.txt").write_text("precious\n")
    with pytest.raises(FileExistsError, match="not an earlier export"):
        export_all(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["sort"]
    assert (tmp_path / "sort" / "notes.txt").read_text() == "precious\n"


def test_earlier_exports_are_kept_unless_overwrite(tmp_path: Path) -> None:
    export_all(tmp_path)
    readme = tmp_path / "push" / "README.md"
    before = readme.stat().st_mtime_ns
    with pytest.raises(FileExistsError, match="overwrite"):
        export_all(tmp_path)
    assert readme.stat().st_mtime_ns == before
    again = export_all(tmp_path, overwrite=True)
    assert [result.task for result in again] == list(TASKS)
    assert all(verify(result.path) == [] for result in again)


def test_a_file_in_place_of_the_root_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "envhub"
    target.write_text("not a folder\n")
    with pytest.raises(NotADirectoryError, match="is a file"):
        export_all(target)


def test_the_file_system_root_is_refused() -> None:
    with pytest.raises(ValueError, match="file-system root"):
        export_all("/")
