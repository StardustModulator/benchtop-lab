# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The grid mat's geometry: zones as ADR-046 names them, reachable spots, the base from the sim's model."""

from __future__ import annotations

import itertools
import json
import math

import mujoco
import numpy as np
import pytest

from benchtop_real.evaluation import MAT_ID, ZONE_IDS
from benchtop_real.evaluation.protocol import zone
from benchtop_real.mat import FIDUCIALS, TOUCH_POINTS, mat_spec, zone_spots
from benchtop_real.mat.files import spec_json
from benchtop_real.mat.geometry import (
    BASE_FRONT_MM,
    BASE_HALF_WIDTH_MM,
    BASE_REAR_MM,
    CUBE_MM,
    FIDUCIAL_GAP_MM,
    FIDUCIAL_MM,
    GRID_FAR_MM,
    GRID_HALF_WIDTH_MM,
    GRID_NEAR_MM,
    ZONE_MM,
)
from benchtop_sim.scene import SceneSpec
from benchtop_sim.so101 import so101_model_path
from benchtop_sim.tasks.pick_lift import PICK_LIFT_WORKSPACE


def test_zones_are_the_protocols_zones_in_its_order() -> None:
    assert tuple(spot.id for spot in zone_spots()) == ZONE_IDS
    assert all(spot.name == zone(spot.id).name for spot in zone_spots())


def test_row_a_is_nearest_the_robot_and_column_1_on_its_left() -> None:
    spots = {spot.id: spot for spot in zone_spots()}
    # Rows move away from the base (x grows); columns move to the robot's right (y falls).
    assert spots["A2"].x_mm < spots["B2"].x_mm < spots["C2"].x_mm
    assert spots["B1"].y_mm > spots["B2"].y_mm > spots["B3"].y_mm
    assert spots["B1"].y_mm > 0 > spots["B3"].y_mm
    assert spots["B2"].y_mm == 0


def test_zone_centres_form_a_regular_60_mm_grid_inside_the_grid_outline() -> None:
    spots = zone_spots()
    xs = sorted({spot.x_mm for spot in spots})
    ys = sorted({spot.y_mm for spot in spots})
    assert np.allclose(np.diff(xs), ZONE_MM)
    assert np.allclose(np.diff(ys), ZONE_MM)
    assert xs[0] - ZONE_MM / 2 == GRID_NEAR_MM
    assert xs[-1] + ZONE_MM / 2 == GRID_FAR_MM
    assert ys[-1] + ZONE_MM / 2 == GRID_HALF_WIDTH_MM
    assert CUBE_MM < ZONE_MM


def test_every_zone_centre_is_a_spot_the_simulators_pick_tasks_use() -> None:
    """Every zone centre is in the pick tasks' workspace; the middle zone is in-distribution."""
    for spot in zone_spots():
        point = (spot.x_mm / 1000, spot.y_mm / 1000, PICK_LIFT_WORKSPACE.outer.height[0])
        assert PICK_LIFT_WORKSPACE.outer.contains(point), spot
    middle = (zone_spots()[4].x_mm / 1000, 0.0, PICK_LIFT_WORKSPACE.in_distribution.height[0])
    assert PICK_LIFT_WORKSPACE.in_distribution.contains(middle)


def test_touch_points_are_grid_intersections_between_their_zones_and_reachable() -> None:
    spots = {spot.id: spot for spot in zone_spots()}
    assert [point.id for point in TOUCH_POINTS] == ["T1", "T2"]
    for point in TOUCH_POINTS:
        corners = [spots[zone_id] for zone_id in point.between]
        assert math.isclose(point.x_mm, sum(s.x_mm for s in corners) / 4)
        assert math.isclose(point.y_mm, sum(s.y_mm for s in corners) / 4)
        reach = (point.x_mm / 1000, point.y_mm / 1000, PICK_LIFT_WORKSPACE.in_distribution.height[0])
        assert PICK_LIFT_WORKSPACE.in_distribution.contains(reach)
    first, second = TOUCH_POINTS
    assert first.x_mm != second.x_mm
    assert first.y_mm != second.y_mm


def test_fiducials_sit_beyond_the_four_grid_corners_without_touching_it() -> None:
    assert sorted(f.id for f in FIDUCIALS) == [0, 1, 2, 3]
    half = FIDUCIAL_MM / 2
    for fid in FIDUCIALS:
        beyond_x = (
            fid.x_mm - half >= GRID_FAR_MM + FIDUCIAL_GAP_MM
            or fid.x_mm + half <= GRID_NEAR_MM - FIDUCIAL_GAP_MM
        )
        beyond_y = abs(fid.y_mm) - half >= GRID_HALF_WIDTH_MM + FIDUCIAL_GAP_MM
        assert beyond_x, fid
        assert beyond_y, fid
    corners = {(fid.x_mm > GRID_FAR_MM, fid.y_mm > 0) for fid in FIDUCIALS}
    assert len(corners) == 4
    # Every marker clears the base plate and the other markers.
    for a, b in itertools.combinations(FIDUCIALS, 2):
        assert max(abs(a.x_mm - b.x_mm), abs(a.y_mm - b.y_mm)) > FIDUCIAL_MM
    assert min(f.x_mm - half for f in FIDUCIALS) > BASE_FRONT_MM


def test_base_footprint_matches_the_simulators_so101_model() -> None:
    """The printed base edge comes from the model the simulator uses, at table height."""
    model = mujoco.MjModel.from_xml_path(str(so101_model_path()))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = model.body("base").id
    points = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != base or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start : start + count] @ data.geom_xmat[geom].reshape(3, 3).T
        points.append(vertices + data.geom_xpos[geom])
    cloud = np.concatenate(points)
    floor = cloud[cloud[:, 2] < 0.002] * 1000  # millimetres, the plate's underside
    assert floor[:, 0].max() == pytest.approx(BASE_FRONT_MM, abs=0.1)
    assert floor[:, 0].min() == pytest.approx(BASE_REAR_MM, abs=0.1)
    assert np.abs(floor[:, 1]).max() == pytest.approx(BASE_HALF_WIDTH_MM, abs=0.1)


def test_spec_lists_the_geometry_and_round_trips_through_json() -> None:
    spec = mat_spec()
    assert spec["mat"] == MAT_ID
    assert json.loads(spec_json()) == spec
    zones = spec["zones"]
    assert isinstance(zones, list)
    assert [item["id"] for item in zones] == list(ZONE_IDS)
    assert spec_json().endswith("}\n")


def test_in_distribution_zones_are_the_ones_the_guide_names() -> None:
    """grid-mat.md: A1, A3, B1, B2 and B3 are in-distribution; A2 and row C are in the outer band."""
    inside = {
        spot.id
        for spot in zone_spots()
        if PICK_LIFT_WORKSPACE.in_distribution.contains((spot.x_mm / 1000, spot.y_mm / 1000))
    }
    assert inside == {"A1", "A3", "B1", "B2", "B3"}


def test_front_camera_at_the_simulators_pose_sees_every_marker_and_zone() -> None:
    """camera-and-lighting.md: from the sim's `front` pose a 640 × 480 image holds the whole mat."""
    camera = SceneSpec().cameras["front"]
    position = np.asarray(camera.pos)
    forward = np.asarray(camera.lookat) - position
    forward /= np.linalg.norm(forward)
    right, up = (np.asarray(axis) for axis in camera.xyaxes())
    width, height = 640, 480
    focal = (height / 2) / math.tan(math.radians(camera.fovy_deg) / 2)

    def pixel(x_mm: float, y_mm: float) -> tuple[float, float]:
        ray = np.array([x_mm / 1000, y_mm / 1000, 0.0]) - position
        depth = ray @ forward
        return width / 2 + focal * (ray @ right) / depth, height / 2 - focal * (ray @ up) / depth

    half = FIDUCIAL_MM / 2
    for fid in FIDUCIALS:
        corners = [pixel(fid.x_mm + sx * half, fid.y_mm + sy * half) for sx in (-1, 1) for sy in (-1, 1)]
        us, vs = [c[0] for c in corners], [c[1] for c in corners]
        assert 0 < min(us) < max(us) < width, fid
        assert 0 < min(vs) < max(vs) < height, fid
        assert max(us) - min(us) >= 24, fid  # at least 4 px per marker cell
    for spot in zone_spots():
        u, v = pixel(spot.x_mm, spot.y_mm)
        assert 0 < u < width, spot
        assert 0 < v < height, spot
