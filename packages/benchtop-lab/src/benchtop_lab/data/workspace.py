# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The area a simulated dataset's objects should cover (D11), from its recording log.

`benchtop demo` and `benchtop teleop` store the task and the workspace region in
`meta/benchtop/recording.json`. When the region is the task's demonstration region (`in_distribution`), its
sector is the area D11 should see covered; `benchtop_data` cannot import the simulator, so this lives here.

D11 applies one area to every object in `observation.environment_state`, so the sector is used only when it
holds every object's start: a task whose region places one object and puts the others around it
(`obstacle_place` places the wall; the cube and goal start either side of it) gets no area, and a note.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from benchtop_data.coverage import Sector
    from benchtop_sim.regions import Sector as SimSector
    from benchtop_sim.task import Task

__all__ = ["RecordedArea", "recorded_area"]

RECORDING_LOG = Path("meta") / "benchtop" / "recording.json"

SAMPLED_STARTS: Final = 64
"""Initial states drawn to probe whether the region holds every object's start (generator seeds 0, 1, …;
not the task's `train` seeds). D11's default margin counts as inside."""


@dataclass(frozen=True, slots=True)
class RecordedArea:
    """Where a simulated recording placed its objects.

    Attributes:
        task: The task the recording log names.
        region: The workspace region it names.
        area: The region as a coverage area, or `None` when D11 cannot use it (see `note`).
        note: Why there is no area, for the user.
    """

    task: str
    region: str
    area: Sector | None
    note: str = ""


def recorded_area(root: Path) -> RecordedArea | None:
    """Read the recorded task and region of a dataset folder, or `None` if it has no simulator recording log.

    Args:
        root: The dataset folder.

    Returns:
        The task, the region and, for the demonstration region of a task with a workspace, its sector.
    """
    path = root / RECORDING_LOG
    try:
        log = json.loads(path.read_text(encoding="utf-8"))
        config = log["config"]
        task, region = str(config["task"]), str(config.get("region", "in_distribution"))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    from benchtop_data.coverage import Sector  # noqa: PLC0415
    from benchtop_sim.regions import Workspace  # noqa: PLC0415
    from benchtop_sim.tasks import make_task  # noqa: PLC0415

    try:
        made = make_task(task)
        workspace = getattr(made, "workspace", None)
    except (KeyError, ValueError):
        return RecordedArea(task, region, None, f"the recorded task {task!r} is not one this version knows")
    if not isinstance(workspace, Workspace):
        return RecordedArea(task, region, None, f"{task} has no object workspace")
    if region != "in_distribution":
        return RecordedArea(
            task,
            region,
            None,
            f"the episodes started in the {region} region, a ring D11's grid does not cover",
        )
    sector = workspace.in_distribution
    placed, outside = _objects_by_containment(made, sector)
    if outside:
        held = f"the {' and the '.join(placed)}" if placed else "no object"
        verb = "starts" if len(outside) == 1 else "start"
        return RecordedArea(
            task,
            region,
            None,
            f"the {task} region places {held}, while the {' and the '.join(outside)} {verb} outside it, "
            "and D11 applies one area to every object",
        )
    area = Sector(radius=sector.radius, yaw_deg=sector.yaw_deg, origin=sector.origin)
    return RecordedArea(task, region, area)


def _objects_by_containment(task: Task, sector: SimSector) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split the objects a task places into those whose sampled starts stay in `sector` and the others.

    A start counts as inside within D11's default margin, as the check itself counts it.
    """
    import numpy as np  # noqa: PLC0415

    from benchtop_data.config import CoverageConfig  # noqa: PLC0415

    margin = CoverageConfig().margin_m
    names: dict[str, bool] = {}
    for seed in range(SAMPLED_STARTS):
        start = task.sample_init(np.random.default_rng(seed), "in_distribution")
        for name, pose in start.objects.items():
            inside = sector.distance(pose.pos[:2]) <= margin
            names[name] = names.get(name, True) and inside
    return (
        tuple(name for name, inside in names.items() if inside),
        tuple(name for name, inside in names.items() if not inside),
    )
