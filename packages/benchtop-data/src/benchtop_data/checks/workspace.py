# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D11 · Workspace coverage: where objects start, and which parts of the workspace the episodes never show.

A policy learns where to reach from where the objects were in its demonstrations. If the cube always started
in the same spot, or never in the left third of the table, the policy has no example of what to do there. The
doctor reads each object's position at the start of every episode, from one of two places:

- **simulation**: the first frame of `observation.environment_state`, whose components are named
  `<object>.x`, `<object>.y`, ... (Benchtop's recorder writes them so, in metres in the arm's frame);
- **real robots**: the `start_positions` of an annotations file, measured by a person on the first frame.

It then counts the starts on a grid over the area they should cover (`benchtop_data.coverage`), given by
`DoctorConfig.coverage.area` or the annotations file's `workspace`. Without one, it reports the area the
starts span, which cannot show that part of the intended area is missing.
"""

from dataclasses import dataclass
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._text import episode_list, number, plural
from benchtop_data.config import CoverageConfig, DoctorConfig
from benchtop_data.coverage import GridCoverage, Part, Rectangle, grid_coverage
from benchtop_data.dataset import ENVIRONMENT_STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["StartPositions", "WorkspaceCheck", "start_positions"]

type FloatArray = npt.NDArray[np.float64]

_ANNOTATIONS: Final = "the annotations file"
_WHOLE: Final = {"cell": "", "row": " (a whole row)", "column": " (a whole column)"}
_MM: Final = 1000.0


@dataclass(frozen=True, slots=True)
class StartPositions:
    """Where each object was at the start of each episode.

    Attributes:
        source: Where the positions came from (`observation.environment_state` or the annotations file).
        objects: Object name → episode index → `(x, y)` in metres.
    """

    source: str
    objects: dict[str, dict[int, tuple[float, float]]]

    def points(self, name: str) -> tuple[list[int], FloatArray]:
        """One object's episodes (ascending) and their `(n, 2)` positions."""
        episodes = sorted(self.objects[name])
        return episodes, np.asarray([self.objects[name][e] for e in episodes], np.float64).reshape(-1, 2)


def start_positions(dataset: DoctorDataset) -> StartPositions | None:
    """Read each object's start position: from the annotations file if it has any, else from the simulator.

    Args:
        dataset: The dataset.

    Returns:
        The positions, or `None` when neither source has any.
    """
    if dataset.annotations is not None and (recorded := dataset.annotations.start_positions()):
        present = {episode.index for episode in dataset.episodes}
        objects: dict[str, dict[int, tuple[float, float]]] = {}
        for index, positions in recorded.items():
            if index in present:
                for name, xy in positions.items():
                    objects.setdefault(name, {})[index] = (float(xy[0]), float(xy[1]))
        return StartPositions(_ANNOTATIONS, objects) if objects else None
    columns = _sim_columns(dataset)
    if not columns:
        return None
    objects = {name: {} for name in columns}
    for episode in dataset.episodes:
        values = episode.get(ENVIRONMENT_STATE)
        if values is None:
            continue
        for name, (cx, cy) in columns.items():
            finite = np.flatnonzero(np.isfinite(values[:, cx]) & np.isfinite(values[:, cy]))
            if len(finite):
                objects[name][episode.index] = (float(values[finite[0], cx]), float(values[finite[0], cy]))
    objects = {name: found for name, found in objects.items() if found}
    return StartPositions(ENVIRONMENT_STATE, objects) if objects else None


def _sim_columns(dataset: DoctorDataset) -> dict[str, tuple[int, int]]:
    """Object → column indices of its `.x` and `.y` in `observation.environment_state`, in feature order."""
    spec = dataset.features.get(ENVIRONMENT_STATE)
    if spec is None or len(spec.shape) != 1 or not spec.names or len(spec.names) != spec.shape[0]:
        return {}
    where = {name: index for index, name in enumerate(spec.names)}
    return {
        name[: -len(".x")]: (index, where[name[: -len(".x")] + ".y"])
        for index, name in enumerate(spec.names)
        if name.endswith(".x") and len(name) > len(".x") and name[: -len(".x")] + ".y" in where
    }


class WorkspaceCheck(Check):
    """D11: the objects start in varied places that cover the workspace."""

    id = "D11"
    title = "Workspace coverage"
    catches = "Objects that start in the same place every episode, or never in part of the workspace"
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        positions = start_positions(dataset)
        if positions is None:
            annotated = sorted(dataset.annotations.start_positions()) if dataset.annotations else []
            if annotated:
                return (
                    "the annotations give start positions only for episodes the dataset does not have "
                    f"({episode_list(annotated)}); were episodes deleted and the rest renumbered?"
                )
            if dataset.has(ENVIRONMENT_STATE) and not _sim_columns(dataset):
                return (
                    f"{ENVIRONMENT_STATE} does not name its components <object>.x and <object>.y, so the "
                    "objects' positions are unknown"
                )
            return (
                "no object start positions: record observation.environment_state in simulation, or add "
                "start_positions to an annotations file"
            )
        most = max(len(found) for found in positions.objects.values())
        if most < config.coverage.min_episodes:
            return (
                "coverage needs start positions in at least "
                f"{plural(config.coverage.min_episodes, 'episode')} "
                f"(from {positions.source}: {most})"
            )
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        settings = config.coverage
        positions = start_positions(dataset)
        if positions is None:  # pragma: no cover - skip_reason rules this out
            return []
        judged = {
            name: positions.points(name)
            for name in positions.objects
            if len(positions.objects[name]) >= settings.min_episodes
        }
        spread = {name: float(points.std(axis=0).max()) for name, (_, points) in judged.items()}
        moving = [name for name in judged if spread[name] >= settings.same_place_m]
        if not moving:
            return [self._same_place(positions, judged, spread, settings)]
        area = settings.area
        if area is None and positions.source == _ANNOTATIONS and dataset.annotations is not None:
            area = dataset.annotations.workspace
        findings: list[Finding] = []
        for name in moving:
            episodes, points = judged[name]
            if area is None:
                findings.append(self._spanned(name, points, positions.source, settings))
                continue
            grid = grid_coverage(
                points, area, rows=settings.rows, cols=settings.cols, margin=settings.margin_m
            )
            if grid.outside:
                findings.append(self._outside(name, [episodes[i] for i in grid.outside], grid, settings))
            if grid.inside:
                gaps = grid.under_covered(settings.significance)
                if gaps:
                    findings.append(self._gaps(name, grid, gaps, settings))
        return findings

    def _same_place(
        self,
        positions: StartPositions,
        judged: dict[str, tuple[list[int], FloatArray]],
        spread: dict[str, float],
        settings: CoverageConfig,
    ) -> Finding:
        names = sorted(judged)
        most = max(len(judged[name][0]) for name in names)
        widest = max(names, key=lambda name: spread[name])
        objects = f"the {names[0]}" if len(names) == 1 else f"all {len(names)} objects ({', '.join(names)})"
        return self.finding(
            Severity.WARNING,
            "Every episode starts with the objects in the same place",
            detail=f"In {plural(most, 'episode')}, the start position of {objects} varies by less than "
            f"{number(settings.same_place_m * _MM)}\u00a0mm (standard deviation, from {positions.source}; "
            f"the widest is {widest} at {number(spread[widest] * _MM, 1)}\u00a0mm). A policy trained on them "
            "has only seen this layout, and may fail as soon as an object is somewhere else.",
            fix="place the objects somewhere different in each episode, spread over the area the policy "
            "should handle: in Benchtop's simulator every task randomises them on reset unless a fixed seed "
            "is reused; on a real table, move them between recordings.",
        )

    def _spanned(self, name: str, points: FloatArray, source: str, settings: CoverageConfig) -> Finding:
        low = points.min(axis=0)
        high = points.max(axis=0)
        pad = np.maximum((settings.same_place_m - (high - low)) / 2, 0.0)  # a line of starts still gets a box
        box = Rectangle(x=(low[0] - pad[0], high[0] + pad[0]), y=(low[1] - pad[1], high[1] + pad[1]))
        grid = grid_coverage(points, box, rows=settings.rows, cols=settings.cols)
        return self.finding(
            Severity.INFO,
            f"Where the {name} starts",
            detail=f"The {name}'s {len(points)} start positions (from {source}) span {box.describe()}, and "
            f"fall in {grid.occupied} of the {grid.cells} cells of a {grid.rows}×{grid.cols} grid over that "
            f"rectangle ({_rows(grid)}). Without the area the starts should cover, the doctor cannot tell "
            "whether part of it is missing.",
            fix="give the intended area to check for gaps: DoctorConfig.coverage.area (a Rectangle, or a "
            "Sector like the simulated tasks' workspaces), or the workspace field of the annotations file.",
        )

    def _outside(
        self, name: str, episodes: list[int], grid: GridCoverage, settings: CoverageConfig
    ) -> Finding:
        return self.finding(
            Severity.WARNING,
            f"The {name} starts outside the workspace",
            detail=f"In {episode_list(episodes)} the {name} starts more than "
            f"{number(settings.margin_m * _MM)}\u00a0mm outside the declared area ({grid.area.describe()}). "
            "Either the area is too small, or those positions are in another frame or unit (centimetres "
            "instead of metres, say).",
            fix="check that the positions and the area use the same frame and metres; widen the area if "
            "those starts are intended.",
            episodes=episodes,
        )

    def _gaps(self, name: str, grid: GridCoverage, gaps: list[Part], settings: CoverageConfig) -> Finding:
        listed = "; ".join(
            f"{grid.area.part(part, grid.rows, grid.cols)}{_WHOLE[part.kind]}: "
            f"{plural(grid.count(part), 'start')}, about {number(grid.share(part) * grid.inside, 1)} expected"
            for part in gaps
        )
        never = all(grid.count(part) == 0 for part in gaps)
        return self.finding(
            Severity.WARNING,
            f"The {name} {'never' if never else 'rarely or never'} starts in part of the workspace",
            detail=f"Over the declared area ({grid.area.describe()}), a {grid.rows}\u00d7{grid.cols} grid "
            f"holds the {name}'s {plural(grid.inside, 'start')} in {grid.occupied} of its {grid.cells} cells "
            f"({_rows(grid)}). {_and_parts(len(gaps))} fewer than an even spread makes plausible (a chance "
            f"below {number(settings.significance, 3)} for the whole grid): {listed}. A policy has few or no "
            "examples of what to do there.",
            fix=f"record more episodes with the {name} in those places, or declare a smaller area if they "
            "are not meant to be covered.",
        )


def _and_parts(count: int) -> str:
    return "This part holds" if count == 1 else f"These {count} parts hold"


def _rows(grid: GridCoverage) -> str:
    """`starts per row: 3 0 1 | 2 4 0 | ...`, rows from the low end of the first coordinate."""
    first = "x" if isinstance(grid.area, Rectangle) else "radius"
    cells = " | ".join(" ".join(str(int(c)) for c in row) for row in grid.counts)
    return f"starts per cell, rows by increasing {first}: {cells}"
