# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D11 · Workspace coverage: same-place starts, gaps in a declared area, and both position sources."""

import json
import math
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_core.compat import FeatureSpec
from benchtop_core.errors import BenchtopError
from benchtop_data import (
    DatasetAnnotations,
    DoctorConfig,
    DoctorDataset,
    EpisodeAnnotation,
    Finding,
    Severity,
    run_checks,
)
from benchtop_data.annotations import load_annotations
from benchtop_data.checks.workspace import start_positions
from benchtop_data.config import CoverageConfig
from benchtop_data.coverage import Rectangle, Sector
from benchtop_data.synthetic import synthetic_dataset

ENV = "observation.environment_state"
POSE = ("x", "y", "z", "qw", "qx", "qy", "qz")
WORKSPACE = Sector(radius=(0.17, 0.27), yaw_deg=(-45.0, 45.0))  # pick_place's in-distribution region

type Positions = dict[str, npt.NDArray[np.float64]]


def _uniform(n: int, seed: int, yaw: tuple[float, float] = (-45.0, 45.0)) -> npt.NDArray[np.float64]:
    """`n` positions spread evenly over `WORKSPACE` (or a narrower band of directions), as in simulation."""
    rng = np.random.default_rng(seed)
    radius = np.sqrt(rng.uniform(0.17**2, 0.27**2, n))
    angle = np.radians(rng.uniform(*yaw, n))
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def _with_objects(dataset: DoctorDataset, objects: Positions, *, named: bool = True) -> DoctorDataset:
    """Add `observation.environment_state` holding each object's pose, still for the whole episode."""
    names = tuple(f"{name}.{part}" for name in objects for part in POSE)
    episodes = []
    for i, episode in enumerate(dataset.episodes):
        row = np.concatenate([[*objects[name][i], 0.015, 1.0, 0.0, 0.0, 0.0] for name in objects])
        state = np.repeat(row[None], episode.length, axis=0)
        episodes.append(replace(episode, values=MappingProxyType({**episode.values, ENV: state})))
    spec = FeatureSpec(dtype="float32", shape=(len(names),), names=names if named else None)
    features = MappingProxyType({**dataset.features, ENV: spec})
    return replace(dataset, features=features, episodes=tuple(episodes))


def _sim(n: int = 40, seed: int = 0, **objects: npt.NDArray[np.float64]) -> DoctorDataset:
    return _with_objects(synthetic_dataset(n, seed=seed), objects or {"cube": _uniform(n, seed)})


def _declared(area: Rectangle | Sector = WORKSPACE, **settings: object) -> DoctorConfig:
    return DoctorConfig(coverage=CoverageConfig.model_validate({"area": area, **settings}))


def _findings(dataset: DoctorDataset, config: DoctorConfig | None = None) -> list[Finding]:
    return list(run_checks(dataset, config=config, only=["D11"]).findings)


@pytest.mark.parametrize("seed", range(5))
def test_an_even_spread_over_the_declared_area_passes(seed: int) -> None:
    assert _findings(_sim(40, seed), _declared()) == []


def test_every_start_in_the_same_place_is_found() -> None:
    rng = np.random.default_rng(1)
    same = np.array([0.22, 0.0]) + rng.normal(0.0, 0.001, (12, 2))  # 1 mm of placement noise
    report = run_checks(_sim(12, cube=same), config=_declared(), only=["D11"])
    (finding,) = report.findings
    assert (finding.severity, finding.title, finding.episodes) == (
        Severity.WARNING,
        "Every episode starts with the objects in the same place",
        (),
    )
    assert (
        "In 12 episodes, the start position of the cube varies by less than 5\N{NO-BREAK SPACE}mm"
        in finding.detail
    )
    assert "from observation.environment_state" in finding.detail
    assert report.checks[0].penalty == pytest.approx(0.2)


def test_several_objects_that_never_move() -> None:
    fixed = np.tile([0.2, 0.05], (6, 1))
    (finding,) = _findings(_sim(6, cube=fixed, box=fixed + 0.05))
    assert "all 2 objects (box, cube)" in finding.detail


def test_a_fixture_that_never_moves_is_fine_when_another_object_does() -> None:
    assert _findings(_sim(40, cube=_uniform(40, 0), wall=np.tile([0.22, 0.0], (40, 1))), _declared()) == []


def test_a_side_of_the_workspace_never_used_is_found() -> None:
    """Twenty starts, none to the left (yaw above 15°): the left third of the sector is missing."""
    dataset = _sim(20, cube=_uniform(20, 3, yaw=(-45.0, 15.0)))
    report = run_checks(dataset, config=_declared(), only=["D11"])
    (finding,) = report.findings
    assert (finding.severity, finding.title, finding.episodes) == (
        Severity.WARNING,
        "The cube never starts in part of the workspace",
        (),
    )
    assert "yaw 15\N{EN DASH}45° (a whole column): 0 starts, about 6.7 expected" in finding.detail
    assert "This part holds fewer than an even spread makes plausible" in finding.detail
    assert "radius 0.17\N{EN DASH}0.27\N{NO-BREAK SPACE}m, yaw \N{MINUS SIGN}45 to 45°" in finding.detail
    assert report.checks[0].penalty == pytest.approx(0.2)


def test_the_counts_in_the_detail_are_the_grid() -> None:
    dataset = _sim(20, cube=_uniform(20, 3, yaw=(-45.0, 15.0)))
    (finding,) = _findings(dataset, _declared())
    points = _uniform(20, 3, yaw=(-45.0, 15.0))
    radius = np.hypot(points[:, 0], points[:, 1])
    yaw = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    ring_edges = np.linspace(0.17, 0.27, 4)
    rows = np.clip(np.searchsorted(ring_edges, radius, side="right") - 1, 0, 2)
    cols = np.clip(((yaw + 45.0) // 30.0).astype(int), 0, 2)
    counts = np.zeros((3, 3), int)
    np.add.at(counts, (rows, cols), 1)
    shown = " | ".join(" ".join(str(c) for c in row) for row in counts)
    assert f"rows by increasing radius: {shown}" in finding.detail
    assert f"in {int((counts > 0).sum())} of its 9 cells" in finding.detail


def test_with_few_episodes_a_missing_side_could_be_chance() -> None:
    assert _findings(_sim(10, cube=_uniform(10, 3, yaw=(-45.0, 15.0))), _declared()) == []


def test_a_sparse_ring_is_found_with_its_count() -> None:
    points = _uniform(60, 4)
    near = np.hypot(points[:, 0], points[:, 1]) < 0.17 + 0.1 / 3
    keep = np.flatnonzero(near)[:1]  # one start left in the inner ring, where an even spread puts ~16
    moved = points.copy()
    moved[near] *= 0.24 / np.hypot(points[near, 0], points[near, 1])[:, None]  # out to the 0.24 m ring
    moved[keep] = points[keep]
    (finding,) = _findings(_sim(60, cube=moved), _declared())
    assert finding.title == "The cube rarely or never starts in part of the workspace"
    assert "(a whole row): 1 start, about" in finding.detail


def test_starts_outside_the_declared_area_are_named() -> None:
    points = _uniform(40, 5)
    points[[3, 17]] = [[0.40, 0.0], [0.0, -0.30]]
    findings = _findings(_sim(40, cube=points), _declared())
    (outside,) = [f for f in findings if f.title == "The cube starts outside the workspace"]
    assert outside.episodes == (3, 17)
    assert "In episodes 3 and 17 the cube starts more than 10\N{NO-BREAK SPACE}mm outside" in outside.detail


def test_centimetres_instead_of_metres_put_every_start_outside() -> None:
    (finding,) = [
        f for f in _findings(_sim(20, cube=_uniform(20, 6) * 100), _declared()) if "outside" in f.title
    ]
    assert len(finding.episodes) == 20
    assert "centimetres instead of metres" in finding.detail


def test_without_a_declared_area_the_spanned_area_is_reported() -> None:
    xs, ys = np.meshgrid([0.15, 0.2, 0.25], [-0.05, 0.0, 0.05], indexing="ij")
    points = np.stack([xs.ravel(), ys.ravel()], axis=1)  # one start at the centre of each cell
    (finding,) = _findings(_sim(9, cube=points))
    assert (finding.severity, finding.title) == (Severity.INFO, "Where the cube starts")
    assert (
        "span x 0.15\N{EN DASH}0.25\N{NO-BREAK SPACE}m, y \N{MINUS SIGN}0.05 to 0.05\N{NO-BREAK SPACE}m"
        in (finding.detail)
    )
    assert "fall in 9 of the 9 cells of a 3×3 grid" in finding.detail
    assert "rows by increasing x: 1 1 1 | 1 1 1 | 1 1 1" in finding.detail
    assert "DoctorConfig.coverage.area" in finding.fix


def test_a_line_of_starts_still_gets_a_box() -> None:
    points = np.stack([np.linspace(0.15, 0.25, 9), np.zeros(9)], axis=1)
    (finding,) = _findings(_sim(9, cube=points))
    assert "fall in 3 of the 9 cells" in finding.detail


def test_grid_size_is_configurable() -> None:
    config = DoctorConfig(coverage=CoverageConfig(rows=2, cols=4))
    (finding,) = _findings(_sim(40), config)
    assert "of a 2×4 grid" in finding.detail


def _annotated(
    positions: npt.NDArray[np.float64], workspace: Rectangle | Sector | None, **extra: object
) -> DatasetAnnotations:
    return DatasetAnnotations(
        workspace=workspace,
        episodes=tuple(
            EpisodeAnnotation(episode_index=i, start_positions={"cube": (float(x), float(y))}, **extra)  # type: ignore[arg-type]
            for i, (x, y) in enumerate(positions)
        ),
    )


MAT = Rectangle(x=(0.0, 0.3), y=(0.0, 0.3))


def test_annotated_real_starts_are_checked_against_the_mat() -> None:
    rng = np.random.default_rng(7)
    points = rng.uniform(0.0, 0.3, (24, 2))
    points[:, 0] = np.minimum(points[:, 0], 0.199)  # never in the far third of the mat
    dataset = replace(synthetic_dataset(24, seed=0), annotations=_annotated(points, MAT))
    (finding,) = _findings(dataset)
    assert finding.title == "The cube never starts in part of the workspace"
    assert (
        "x 0.2\N{EN DASH}0.3\N{NO-BREAK SPACE}m (a whole row): 0 starts, about 8 expected" in finding.detail
    )
    assert start_positions(dataset) is not None


def test_annotations_win_over_the_simulator() -> None:
    sim = _sim(12, cube=np.tile([0.2, 0.0], (12, 1)))  # the simulator says: always the same place
    annotations = _annotated(np.random.default_rng(8).uniform(0.0, 0.3, (12, 2)), MAT)
    positions = start_positions(replace(sim, annotations=annotations))
    assert positions is not None
    assert positions.source == "the annotations file"
    assert _findings(replace(sim, annotations=annotations)) == []


def test_annotations_without_positions_leave_the_simulator_in_charge() -> None:
    sim = _sim(12, cube=np.tile([0.2, 0.0], (12, 1)))
    labels = DatasetAnnotations(episodes=(EpisodeAnnotation(episode_index=0, success=True),))
    (finding,) = _findings(replace(sim, annotations=labels))
    assert "from observation.environment_state" in finding.detail


def test_the_configured_area_wins_over_the_annotations_workspace() -> None:
    points = np.random.default_rng(9).uniform(0.0, 0.3, (30, 2))
    dataset = replace(synthetic_dataset(30, seed=0), annotations=_annotated(points, MAT))
    assert _findings(dataset) == []
    bigger = Rectangle(x=(0.0, 0.6), y=(0.0, 0.3))
    (finding,) = _findings(dataset, _declared(bigger))
    assert "x 0.4\N{EN DASH}0.6\N{NO-BREAK SPACE}m (a whole row): 0 starts" in finding.detail


def test_annotated_episodes_missing_from_the_dataset_are_ignored() -> None:
    points = np.random.default_rng(10).uniform(0.0, 0.3, (12, 2))
    dataset = replace(synthetic_dataset(10, seed=0), annotations=_annotated(points, MAT))
    positions = start_positions(dataset)
    assert positions is not None
    assert sorted(positions.objects["cube"]) == list(range(10))


def test_annotations_only_for_missing_episodes_count_as_none() -> None:
    annotations = DatasetAnnotations(
        episodes=(EpisodeAnnotation(episode_index=50, start_positions={"cube": (0.1, 0.1)}),)
    )
    dataset = replace(synthetic_dataset(6, seed=0), annotations=annotations)
    assert start_positions(dataset) is None
    report = run_checks(dataset, only=["D11"])
    assert report.checks[0].skipped_reason == (
        "the annotations give start positions only for episodes the dataset does not have (episode 50); "
        "were episodes deleted and the rest renumbered?"
    )


def test_the_first_finite_frame_is_the_start() -> None:
    dataset = _sim(12)
    episode = dataset.episodes[2]
    state = episode.values[ENV].copy()
    state[:3] = np.nan
    state[3, :2] = [0.9, 0.9]
    patched = replace(episode, values=MappingProxyType({**episode.values, ENV: state}))
    dataset = replace(dataset, episodes=(*dataset.episodes[:2], patched, *dataset.episodes[3:]))
    positions = start_positions(dataset)
    assert positions is not None
    assert positions.objects["cube"][2] == (0.9, 0.9)


def test_skipped_without_positions() -> None:
    report = run_checks(synthetic_dataset(6, seed=0), only=["D11"])
    assert report.checks[0].skipped_reason == (
        "no object start positions: record observation.environment_state in simulation, or add "
        "start_positions to an annotations file"
    )


def test_skipped_when_the_environment_state_is_unnamed() -> None:
    dataset = _with_objects(synthetic_dataset(6, seed=0), {"cube": _uniform(6, 0)}, named=False)
    report = run_checks(dataset, only=["D11"])
    assert report.checks[0].skipped_reason is not None
    assert "does not name its components <object>.x and <object>.y" in report.checks[0].skipped_reason


def test_skipped_with_too_few_episodes() -> None:
    report = run_checks(_sim(2), only=["D11"])
    assert report.checks[0].skipped_reason == (
        "coverage needs start positions in at least 3 episodes (from observation.environment_state: 2)"
    )


def test_annotations_file_round_trip_with_a_workspace(tmp_path: Path) -> None:
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "workspace": {"kind": "sector", "radius": [0.17, 0.27], "yaw_deg": [-45, 45]},
                "episodes": [{"episode_index": 0, "success": True, "start_positions": {"cube": [0.2, 0.01]}}],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_annotations(path)
    assert loaded.workspace == WORKSPACE
    assert loaded.start_positions() == {0: {"cube": (0.2, 0.01)}}


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"workspace": {"kind": "circle", "r": 1}}, "kind"),
        ({"workspace": {"kind": "rectangle", "x": [0.3, 0.0], "y": [0, 1]}}, "min < max"),
        ({"episodes": [{"episode_index": 0, "start_positions": {" ": [0, 0]}}]}, "needs a name"),
        ({"episodes": [{"episode_index": 0, "start_positions": {"cube": [0, 0, 0]}}]}, "start_positions"),
    ],
)
def test_bad_annotations_are_explained(tmp_path: Path, patch: dict[str, object], message: str) -> None:
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps({"schema_version": 1, **patch}), encoding="utf-8")
    with pytest.raises(BenchtopError, match=message):
        load_annotations(path)


def test_sector_yaw_is_measured_counter_clockwise_from_x() -> None:
    """A cube at +y (to the arm's left) is at yaw +90°: it lands in the last column."""
    area = Sector(radius=(0.1, 0.3), yaw_deg=(-90.0, 90.0))
    left = np.tile([0.1, 0.173], (30, 1)) + np.random.default_rng(0).normal(0, 0.01, (30, 2))  # yaw 60°
    (finding,) = _findings(_sim(30, cube=left), _declared(area))
    assert "yaw \N{MINUS SIGN}90 to \N{MINUS SIGN}30° (a whole column): 0 starts" in finding.detail
    assert math.isclose(float(np.degrees(np.arctan2(0.2, 0.0))), 90.0)
