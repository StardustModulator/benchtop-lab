# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure what P2's dataset thresholds are calibrated against (S38, ADR-045).

    uv run python tools/train_baselines.py data                 # 100 state-only pick_place demos (~1 min)
    uv run python tools/calibrate_dataset.py                    # writes baselines/calibration/p2-dataset.json

P2 asks for a 100-episode `pick_place` dataset with a doctor score of at least 90 and no errors, whose objects
start in at least 80% of the training region's grid cells (PLAN §5.3). This script runs the dataset doctor on
the scripted expert's 100 demonstrations (the dataset P3 trains on) and counts, for its first 3, 25, 50 and
100 episodes, how many cells of D11's grid over the recorded region each object's start positions fall in. The
rendered reference datasets (ADR-042) give the doctor's score with cameras; their reports are committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Final

from benchtop_data import diagnose
from benchtop_data.checks.workspace import start_positions
from benchtop_data.config import CoverageConfig, DoctorConfig
from benchtop_data.coverage import grid_coverage
from benchtop_data.dataset import load_dataset
from benchtop_lab.data.workspace import recorded_area

RECORD: Final = Path("baselines/calibration/p2-dataset.json")
DATASET: Final = Path("outputs/benchtop/baselines/data/pick_place-state-100")
PREFIXES: Final = (3, 25, 50, 100)
"""Episode counts measured; 3 is a known-bad dataset (too few starts to cover the region)."""


def coverage(root: Path, prefixes: tuple[int, ...] = PREFIXES) -> dict[str, Any]:
    """D11's grid coverage of each object's start positions for the first `n` episodes, per `n`.

    Args:
        root: A dataset folder recorded by `benchtop demo` (its recording log names the region).
        prefixes: Episode counts to measure.

    Returns:
        The area, the grid and, per object and prefix, the occupied cells.

    Raises:
        ValueError: If the dataset has no recorded region or no object start positions.
    """
    recorded = recorded_area(root)
    if recorded is None or recorded.area is None:
        raise ValueError(f"{root} has no recorded workspace region; record it with `benchtop demo`")
    positions = start_positions(load_dataset(root))
    if positions is None:
        raise ValueError(f"{root} has no object start positions in observation.environment_state")
    settings = DoctorConfig().coverage
    objects: dict[str, Any] = {}
    for name in sorted(positions.objects):
        episodes, points = positions.points(name)
        rows = []
        for count in prefixes:
            if count > len(episodes):
                continue
            grid = grid_coverage(
                points[:count],
                recorded.area,
                rows=settings.rows,
                cols=settings.cols,
                margin=settings.margin_m,
            )
            rows.append(
                {
                    "episodes": count,
                    "occupied": grid.occupied,
                    "cells": grid.cells,
                    "fraction": round(grid.occupied / grid.cells, 4),
                    "outside": len(grid.outside),
                }
            )
        objects[name] = rows
    return {
        "task": recorded.task,
        "region": recorded.region,
        "area": recorded.area.describe(),
        "grid": [settings.rows, settings.cols],
        "objects": objects,
    }


def doctor(root: Path) -> dict[str, Any]:
    """The doctor's score, error count and checks that did not pass, judged as `benchtop data check` does.

    D11 judges coverage of the recorded region, as the CLI arranges for a simulated recording.
    """
    recorded = recorded_area(root)
    config = DoctorConfig()
    if recorded is not None and recorded.area is not None:
        coverage_config = CoverageConfig.model_validate(
            {**config.coverage.model_dump(), "area": recorded.area}
        )
        config = config.model_copy(update={"coverage": coverage_config})
    report = diagnose(root, config=config)
    not_passed = {str(c.check_id): str(c.status) for c in report.checks if str(c.status) != "passed"}
    errors = sum(1 for f in report.findings if str(f.severity) == "error")
    return {"score": report.score, "errors": errors, "checks_not_passed": dict(sorted(not_passed.items()))}


def main(argv: list[str] | None = None) -> int:
    """Measure and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=RECORD)
    args = parser.parse_args(argv)
    record = {
        "version": 1,
        "description": (
            "P2 calibration (S38): the dataset doctor and D11's grid coverage on the scripted expert's 100 "
            "state-only pick_place demonstrations (tools/train_baselines.py data, seeds of the train split)."
        ),
        "command": "uv run python tools/calibrate_dataset.py",
        "dataset": str(args.dataset),
        "doctor": doctor(args.dataset),
        "coverage": coverage(args.dataset),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
