# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`instructions.py coverage`: counts only training wordings as training instructions."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pyarrow as pa  # type: ignore[import-untyped]  # (LeRobot's own dependency, untyped)
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from benchtop_sim.tasks.sort import SORT_HELD_OUT_INSTRUCTIONS, SORT_INSTRUCTIONS

if TYPE_CHECKING:
    import pytest

PROJECT: Final = Path(__file__).resolve().parents[1]


def test_held_out_wordings_are_not_counted_as_training_instructions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: one training and two held-out red wordings printed "3 of the 16 training instructions".
    monkeypatch.syspath_prepend(str(PROJECT))
    instructions = importlib.import_module("instructions")
    tasks = [SORT_INSTRUCTIONS[0], SORT_HELD_OUT_INSTRUCTIONS[0], SORT_HELD_OUT_INSTRUCTIONS[1]]
    folder = tmp_path / "meta" / "episodes" / "chunk-000"
    folder.mkdir(parents=True)
    table = pa.table({"tasks": [[task.format(colour="red")] for task in tasks]})
    pq.write_table(table, folder / "file-000.parquet")
    instructions.coverage(tmp_path)
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert lines[0].endswith("3 episodes, 1 of the 16 training instructions")
    red = next(line for line in lines if line.startswith("red"))
    assert red.split()[1:] == ["3", "1", "of", "4"]
    assert "never demonstrated: 15" in lines
