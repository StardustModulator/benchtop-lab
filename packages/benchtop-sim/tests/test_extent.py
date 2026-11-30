# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Heights and extents of geoms at arbitrary orientations, checked against densely sampled surfaces."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim.builder import build_spec
from benchtop_sim.constructed import CONTACT_SCENE, CUBE_HALF_EDGE, RESTING_SINK, set_object_pose
from benchtop_sim.contacts import TABLE, geom
from benchtop_sim.extent import (
    geom_extent,
    geom_z_range,
    lowest_point_z,
    object_extents,
    object_geoms,
    surface_top_z,
    table_top_z,
)

HALF = CUBE_HALF_EDGE
ROLL_45 = (math.cos(math.pi / 8), math.sin(math.pi / 8), 0.0, 0.0)
SHAPES = {
    "sphere": (mujoco.mjtGeom.mjGEOM_SPHERE, (0.02, 0.0, 0.0)),
    "capsule": (mujoco.mjtGeom.mjGEOM_CAPSULE, (0.015, 0.03, 0.0)),
    "cylinder": (mujoco.mjtGeom.mjGEOM_CYLINDER, (0.02, 0.01, 0.0)),
    "ellipsoid": (mujoco.mjtGeom.mjGEOM_ELLIPSOID, (0.03, 0.01, 0.02)),
    "box": (mujoco.mjtGeom.mjGEOM_BOX, (0.03, 0.01, 0.02)),
}
TETRA = np.array([[0.0, 0.0, 0.0], [0.04, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.02]])


def _shapes_model() -> mujoco.MjModel:
    spec = build_spec(CONTACT_SCENE)
    spec.add_mesh(name="tetra", uservert=TETRA.ravel().tolist())
    for index, (name, (kind, size)) in enumerate(SHAPES.items()):
        body = spec.worldbody.add_body(name=f"s_{name}", pos=(-0.3, 0.1 * index, 0.3))
        body.add_freejoint(name=f"s_{name}")
        body.add_geom(name=f"s_{name}", type=kind, size=size)
    body = spec.worldbody.add_body(name="s_mesh", pos=(-0.3, -0.1, 0.3))
    body.add_freejoint(name="s_mesh")
    body.add_geom(name="s_mesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="tetra")
    return spec.compile()


@pytest.fixture(scope="module")
def shapes() -> mujoco.MjModel:
    return _shapes_model()


def _surface_samples(kind: int, size: npt.NDArray[np.float64], count: int = 4000) -> npt.NDArray[np.float64]:
    """Points on the surface of a primitive in its own frame (dense enough for 0.1 mm accuracy)."""
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return np.asarray(directions * size[0], dtype=np.float64)
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return directions * size[:3]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        caps = np.asarray(directions * size[0], dtype=np.float64)
        caps[:, 2] += np.sign(caps[:, 2]) * size[1]
        return caps
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        angle = rng.uniform(0, 2 * math.pi, count)
        rim = np.stack(
            [np.cos(angle) * size[0], np.sin(angle) * size[0], rng.choice([-1, 1], count) * size[1]]
        )
        return rim.T
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    return corners * size[:3]


def _random_quats(count: int) -> npt.NDArray[np.float64]:
    quats = np.random.default_rng(42).normal(size=(count, 4))
    return np.asarray(quats / np.linalg.norm(quats, axis=1, keepdims=True), dtype=np.float64)


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_heights_are_exact_at_any_orientation(shapes: mujoco.MjModel, name: str) -> None:
    data = mujoco.MjData(shapes)
    kind, size = SHAPES[name]
    local = _surface_samples(int(kind), np.asarray(size, dtype=float))
    for quat in _random_quats(25):
        set_object_pose(shapes, data, f"s_{name}", (-0.3, 0.0, 0.3), quat)
        g = shapes.geom(f"s_{name}").id
        rot = data.geom_xmat[g].reshape(3, 3)
        z = (local @ rot.T + data.geom_xpos[g])[:, 2]
        low, high = geom_z_range(shapes, data, g)
        # Never higher than a real surface point, and within sampling accuracy of the true extreme.
        assert low <= z.min() + 1e-12
        assert high >= z.max() - 1e-12
        assert z.min() - low < 2e-4
        assert high - z.max() < 2e-4
        assert lowest_point_z(shapes, data, f"s_{name}") == low


# How much further than the shape an extent may reach in any direction, metres (sampling accuracy included).
OVERREACH = {
    "sphere": 2e-4,
    "capsule": 2e-4,
    "box": 1e-12,
    "cylinder": 0.02 * (1 / math.cos(math.pi / 32) - 1) + 2e-4,  # the 32-gon's corners
    "ellipsoid": math.inf,  # its bounding box: tight only along its own axes (checked below)
}


def _support(points: npt.NDArray[np.float64], radius: float, u: npt.NDArray[np.float64]) -> float:
    return float((points @ u).max()) + radius


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_extents_enclose_the_shape_with_the_stated_room(shapes: mujoco.MjModel, name: str) -> None:
    # Convex sets: A contains B exactly when A's support function dominates B's in every direction.
    data = mujoco.MjData(shapes)
    kind, size = SHAPES[name]
    local = _surface_samples(int(kind), np.asarray(size, dtype=float))
    directions = np.random.default_rng(7).normal(size=(200, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    for quat in _random_quats(10):
        set_object_pose(shapes, data, f"s_{name}", (-0.3, 0.0, 0.3), quat)
        (extent,) = object_extents(shapes, data, f"s_{name}")
        g = shapes.geom(f"s_{name}").id
        rot = data.geom_xmat[g].reshape(3, 3)
        world = local @ rot.T + data.geom_xpos[g]
        for u in [*directions, *rot.T, *(-rot.T)]:
            shape_reach = float((world @ u).max())
            extent_reach = _support(extent.points, extent.radius, u)
            assert extent_reach >= shape_reach - 1e-12
            assert extent_reach - shape_reach <= OVERREACH[name]
        for axis in [*rot.T, *(-rot.T)]:  # along the geom's own axes every extent is tight
            assert _support(extent.points, extent.radius, axis) - float((world @ axis).max()) < 2e-4
    expected_exact = {"sphere": True, "capsule": True, "box": True, "cylinder": False, "ellipsoid": False}
    assert extent.exact is expected_exact[name]


def test_meshes_fall_back_to_their_bounding_box(shapes: mujoco.MjModel) -> None:
    data = mujoco.MjData(shapes)
    set_object_pose(shapes, data, "s_mesh", (-0.3, -0.1, 0.3), ROLL_45)
    g = shapes.geom("s_mesh").id
    (extent,) = object_extents(shapes, data, "s_mesh")
    assert (extent.points.shape, extent.radius, extent.exact) == ((8, 3), 0.0, False)
    low, high = geom_z_range(shapes, data, g)
    # The real vertices (MuJoCo recentres a mesh on its centroid in the geom frame) lie inside the range.
    vertices = shapes.mesh_vert[shapes.mesh_vertadr[0] : shapes.mesh_vertadr[0] + shapes.mesh_vertnum[0]]
    z = (vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])[:, 2]
    assert low <= z.min() + 1e-12
    assert high >= z.max() - 1e-12
    assert np.isclose(extent.points[:, 2].min(), low)


def test_a_tilted_cube_reaches_down_by_half_its_face_diagonal() -> None:
    model = CONTACT_SCENE.build()
    data = mujoco.MjData(model)
    set_object_pose(model, data, "cube", (0.25, 0.0, 0.10), ROLL_45)
    (extent,) = object_extents(model, data, "cube")
    assert (extent.points.shape, extent.radius, extent.exact) == ((8, 3), 0.0, True)
    np.testing.assert_allclose(np.linalg.norm(extent.points - (0.25, 0.0, 0.10), axis=1), HALF * math.sqrt(3))
    assert lowest_point_z(model, data, "cube") == pytest.approx(0.10 - HALF * math.sqrt(2))


def test_a_rolled_ball_reaches_down_by_its_radius() -> None:
    model = CONTACT_SCENE.build()
    data = mujoco.MjData(model)
    set_object_pose(model, data, "ball", (0.30, 0.12, 0.025), (0.888, 0.325, 0.325, 0.0))
    assert lowest_point_z(model, data, "ball") == pytest.approx(0.010)


def test_surface_and_table_heights() -> None:
    model = CONTACT_SCENE.build()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert table_top_z(model, data) == pytest.approx(0.0, abs=1e-12)
    assert surface_top_z(model, data, TABLE) == table_top_z(model, data)
    assert surface_top_z(model, data, "ball") == pytest.approx(2 * HALF - RESTING_SINK)
    with pytest.raises(ValueError, match="No geom named 'shelf'"):
        surface_top_z(model, data, geom("shelf"))
    spec = build_spec(CONTACT_SCENE)
    spec.geom("table").pos = (0.22, 0.0, 0.05)
    raised = spec.compile()
    raised_data = mujoco.MjData(raised)
    mujoco.mj_forward(raised, raised_data)
    assert table_top_z(raised, raised_data) == pytest.approx(0.05 + 0.015)
    bare = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom size='1 1 0.1' type='box'/></worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="no table geom"):
        table_top_z(bare, mujoco.MjData(bare))


def test_objects_are_named_in_errors() -> None:
    model = CONTACT_SCENE.build()
    with pytest.raises(ValueError, match=r"No object \(body\) named 'cubes'"):
        object_geoms(model, "cubes")
    assert object_geoms(model, "goal").size == 1  # visual-only geoms still have an extent
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert geom_extent(model, data, int(object_geoms(model, "goal")[0])).exact
