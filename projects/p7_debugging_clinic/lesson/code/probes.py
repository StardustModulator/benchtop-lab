# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Probes for what the dataset doctor does not measure: one row of numbers per clinic case (P7, chapter 4).

Run it on the folder that holds your six cases and compare the rows; a case that stands out on one probe is
a lead, not a verdict:

```bash
uv run python lesson/code/probes.py outputs/cases
```

| Probe | What it measures |
| --- | --- |
| frames | median frames in an episode |
| seconds | the same, in seconds, using the frame rate in `meta/info.json` |
| peak speed | 99th percentile of the fastest arm joint's speed, in degrees a second, at that frame rate |
| wide grasps | % of episodes whose wrist is rolled more than 60° when the gripper starts to close |
| tracker travel | how far the `tracker.*` reading moves during an episode (median over episodes), in mm |

It reads the dataset with the dataset doctor's reader (`benchtop_data.load_dataset`) and computes with
NumPy; it never changes a file.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from benchtop_data import load_dataset

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

ARM = slice(0, 5)  # the five arm joints of observation.state; index 5 is the gripper
ROLL, GRIPPER = 4, 5
WIDE = 60.0  # degrees of wrist roll at the grasp that count as a wide grasp


@dataclass(frozen=True)
class Probe:
    """The probes of one dataset (see the module's table)."""

    name: str
    episodes: int
    frames: float
    seconds: float
    peak_speed: float
    wide_grasps: float
    tracker_travel_mm: float | None


def _grasp_frame(gripper: NDArray[np.float64]) -> int:
    """The first frame the gripper command has moved half its range away from where it started."""
    start = gripper[0]
    half = (gripper.max() - gripper.min()) / 2
    moved = np.flatnonzero(np.abs(gripper - start) > half)
    return int(moved[0]) if moved.size else 0


def probe(dataset: Path, name: str | None = None) -> Probe:
    """Probe one LeRobot dataset folder (the `dataset/` inside a clinic case).

    Args:
        dataset: The dataset folder, holding `meta/info.json` and `data/`.
        name: The label to print; by default the case folder's name.

    Returns:
        The probes.
    """
    data = load_dataset(dataset)
    fps = data.fps
    spec = data.features.get("observation.environment_state")
    names = list(spec.names or []) if spec else []
    tracker = [i for i, column in enumerate(names) if column.startswith("tracker.")]
    episodes = [
        {key: np.asarray(value, dtype=np.float64) for key, value in episode.values.items()}
        for episode in data.episodes
    ]
    lengths = np.array([len(e["action"]) for e in episodes], dtype=np.float64)
    speeds = np.concatenate(
        [np.abs(np.diff(e["observation.state"][:, ARM], axis=0)).max(axis=1) * fps for e in episodes]
    )
    rolls = np.array([e["observation.state"][_grasp_frame(e["action"][:, GRIPPER]), ROLL] for e in episodes])
    travel = None
    if tracker:
        extents = [
            np.linalg.norm(np.ptp(e["observation.environment_state"][:, tracker], axis=0)) * 1000
            for e in episodes
        ]
        travel = float(np.median(extents))
    return Probe(
        name=name or dataset.parent.name,
        episodes=len(episodes),
        frames=float(np.median(lengths)),
        seconds=float(np.median(lengths) / fps),
        peak_speed=float(np.percentile(speeds, 99)),
        wide_grasps=float(np.mean(np.abs(rolls) > WIDE)),
        tracker_travel_mm=travel,
    )


def format_table(probes: Sequence[Probe]) -> str:
    """The probes as a plain-text table, one row per case."""
    widths = (8, 8, 7, 8, 11, 12, 15)
    header = ("case", "episodes", "frames", "seconds", "peak speed", "wide grasps", "tracker travel")
    units = ("", "", "median", "median", "°/s", "%", "mm")
    rows = [header, units]
    for p in probes:
        travel = "–" if p.tracker_travel_mm is None else f"{p.tracker_travel_mm:.0f}"
        rows.append(
            (
                p.name,
                str(p.episodes),
                f"{p.frames:.0f}",
                f"{p.seconds:.1f}",
                f"{p.peak_speed:.0f}",
                f"{100 * p.wide_grasps:.0f}",
                travel,
            )
        )
    return "\n".join(
        " ".join(
            cell.ljust(w) if k == 0 else cell.rjust(w)
            for k, (cell, w) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in rows
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Probe every case folder (one holding `dataset/`) in a folder, or one dataset; print the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="a folder of clinic cases (outputs/cases), or one case")
    args = parser.parse_args(argv)
    folder: Path = args.folder
    datasets = [folder / "dataset"] if (folder / "dataset").is_dir() else sorted(folder.glob("*/dataset"))
    if not datasets:
        print(
            f"No case folders with a dataset/ in {folder}. Generate your cases first: "
            "uv run benchtop clinic generate --seed N --out outputs/cases",
            file=sys.stderr,
        )
        return 2
    print(format_table([probe(path) for path in datasets]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
