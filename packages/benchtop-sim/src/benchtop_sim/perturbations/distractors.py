# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`distractors`: put one to three unrelated objects on the table, in view of the cameras.

Distractors are **visual only**: they have no joints and no collisions, so they never block the arm or
nudge a task object, and an episode's physics is identical with or without them. (Physical clutter would
also change what the arm can reach; that is a different question from "does the policy look at the
right thing?".) Each episode places them in front of the arm, 13–36 cm from its base and within ±75° of
its reach direction, wholly on the table and well inside the `front` camera's view, at least 3 cm clear
of every task object (cube, goal marker, bin) and 2 cm clear of each other, and turns them to a random yaw.

| Severity | Objects | Colours |
| --- | --- | --- |
| 1 | a cylinder | muted: off-white, grey, beige, charcoal or taupe |
| 2 | a cylinder and a sphere | saturated, ≥ 45° of hue from every task object and each other |
| 3 | a look-alike of a task object, a cylinder, a sphere | look-alike: hue 6–15° off; others as 2 |

The look-alike copies the shape, size and (turned) colour of the first movable task object, such as the
cube to pick; in a scene without one, the first task object if it is a box, sphere or cylinder.

Distractors change only the added bodies' poses and colours; existing geometry, lights, cameras and
physics are untouched.
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, Literal

import mujoco
import numpy as np

from benchtop_sim.builder import MOUNT_SITE, TABLE_GEOM
from benchtop_sim.perturbations._rotation import axis_angle_quat
from benchtop_sim.perturbations.base import NAME_PREFIX, Perturbation
from benchtop_sim.perturbations.textures import free_object_geoms, hex_colour
from benchtop_sim.scene import FRONT_CAMERA

if TYPE_CHECKING:
    from benchtop_sim.geometry import FloatArray
    from benchtop_sim.scene import ObjectSpec, SceneSpec

__all__ = ["DISTRACTOR_LEVELS", "Distractors", "distractor_name"]

Slot = Literal["lookalike", "cylinder", "sphere"]
Palette = Literal["muted", "saturated"]

DISTRACTOR_LEVELS: Final[dict[int, tuple[tuple[Slot, ...], Palette]]] = {
    1: (("cylinder",), "muted"),
    2: (("cylinder", "sphere"), "saturated"),
    3: (("lookalike", "cylinder", "sphere"), "saturated"),
}
"""Per severity: the distractor slots, and the palette of the slots that are not look-alikes."""

RADIUS_M: Final[tuple[float, float]] = (0.13, 0.36)
"""Distance of a distractor's centre from the arm's base, metres."""
ANGLE_DEG: Final[float] = 75.0
"""Largest angle of a distractor from the arm's reach direction, degrees."""
OBJECT_CLEARANCE_M: Final[float] = 0.03
"""Smallest gap between a distractor and a task object (between bounding circles), metres."""
DISTRACTOR_CLEARANCE_M: Final[float] = 0.02
"""Smallest gap between two distractors, metres."""
_TABLE_MARGIN_M: Final[float] = 0.02
_CANDIDATES: Final[int] = 200
_CYLINDER: Final[tuple[float, float]] = (0.02, 0.03)  # radius, half-height
_SPHERE: Final[float] = 0.02
_MUTED: Final[tuple[tuple[float, float, float], ...]] = (
    (0.92, 0.91, 0.88),  # off-white
    (0.62, 0.62, 0.60),  # grey
    (0.80, 0.72, 0.58),  # beige
    (0.30, 0.30, 0.32),  # charcoal
    (0.55, 0.47, 0.40),  # taupe
)
_HUE_GAP: Final[float] = 45.0 / 360.0
_LOOKALIKE_SHIFT: Final[tuple[float, float]] = (6.0 / 360.0, 15.0 / 360.0)
_VIEW_MARGIN: Final[float] = 0.8  # keep distractors inside the central 80% of the front camera's view
_SATURATED_ENOUGH: Final[float] = 0.3


def distractor_name(index: int) -> str:
    """Name the body and geom of a distractor.

    Args:
        index: The distractor's slot, from 0.

    Returns:
        The name, e.g. `perturbation_distractor_0`.
    """
    return f"{NAME_PREFIX}distractor_{index}"


@dataclass(frozen=True, slots=True)
class _Circle:
    xy: FloatArray
    radius: float


class Distractors(Perturbation):
    """Place visual-only distractor objects on the table (see the module docstring).

    `params` after a reset: `count`, and per distractor `k`: `distractor_k.x`, `distractor_k.y` (metres)
    and `distractor_k.colour` (`#rrggbb`).

    Examples:
        >>> Distractors(severity=3).variant_key
        ('distractors', 3)
    """

    family: ClassVar[str] = "distractors"
    model_fields: ClassVar[tuple[str, ...]] = ("body_pos", "body_quat", "geom_rgba")
    builds_variant: ClassVar[bool] = True

    @property
    def slots(self) -> tuple[Slot, ...]:
        """The distractor shapes of this severity, in body order."""
        return DISTRACTOR_LEVELS[self.severity][0]

    def edit_spec(self, spec: mujoco.MjSpec, scene: SceneSpec) -> None:
        """Add one fixed, non-colliding body per slot (posed and coloured at every reset)."""
        source = _lookalike_source(scene)
        for index, slot in enumerate(self.slots):
            if slot == "lookalike" and source is not None:
                shape, size = source.shape, list(source.size)
            elif slot == "sphere":
                shape, size = "sphere", [_SPHERE]
            else:
                shape, size = "cylinder", list(_CYLINDER)
            name = distractor_name(index)
            height = size[2] if shape == "box" else size[1] if shape == "cylinder" else size[0]
            body = spec.worldbody.add_body(name=name, pos=(0.0, 0.0, height))
            geom = body.add_geom(
                name=name,
                type=_GEOM_TYPES[shape],
                size=[*size, 0.0, 0.0][:3],
                rgba=(0.5, 0.5, 0.5, 1.0),
            )
            geom.contype = 0
            geom.conaffinity = 0
            geom.density = 0.0  # massless, so not even the world's subtree mass changes

    def apply_model(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        """Place, turn and colour every distractor, clear of the task objects."""
        bodies = [self._body(model, index) for index in range(len(self.slots))]
        objects = _task_objects(model, data)
        task_rgbs = [rgb for _, rgb in objects]
        layout = _Layout.of(model, data)
        placed: list[_Circle] = []
        hues = [h for h, s, _ in map(_hsv, task_rgbs) if s >= _SATURATED_ENOUGH]
        palette = DISTRACTOR_LEVELS[self.severity][1]
        for index, (slot, body) in enumerate(zip(self.slots, bodies, strict=True)):
            geom = int(model.body_geomadr[body])
            radius = (
                float(np.hypot(*model.geom_size[geom][:2]))
                if model.geom_type[geom] == _BOX
                else float(model.geom_size[geom][0])
            )
            height = float(model.body_pos[body][2])
            xy = layout.place(rng, radius, height=height, objects=[c for c, _ in objects], placed=placed)
            placed.append(_Circle(xy, radius))
            yaw = float(rng.uniform(-math.pi, math.pi))
            model.body_pos[body][:2] = xy
            model.body_quat[body] = axis_angle_quat(np.array([0.0, 0.0, 1.0]), yaw)
            reference = _lookalike_reference(model, objects)
            if slot == "lookalike" and reference is not None:
                rgb = _lookalike(reference, rng)
            elif palette == "muted":
                rgb = np.asarray(_MUTED[int(rng.integers(len(_MUTED)))]) * rng.uniform(0.95, 1.05, size=3)
            else:
                rgb = _saturated(hues, rng)
                hues.append(_hsv(rgb)[0])
            rgb = np.clip(rgb, 0.0, 1.0)
            model.geom_rgba[geom] = (*rgb, 1.0)
            self._params.update(
                {
                    f"distractor_{index}.x": float(xy[0]),
                    f"distractor_{index}.y": float(xy[1]),
                    f"distractor_{index}.colour": hex_colour(rgb),
                }
            )
        self._params["count"] = len(self.slots)

    def _body(self, model: mujoco.MjModel, index: int) -> int:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, distractor_name(index))
        if body < 0:
            raise RuntimeError(
                f"{self!r}: the model has no body {distractor_name(index)!r}; build it with "
                "benchtop_sim.perturbations.compile_scene(scene, perturbation), as BenchtopEnv does."
            )
        return int(body)


_GEOM_TYPES: Final[dict[str, mujoco.mjtGeom]] = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
}
_BOX: Final[int] = int(mujoco.mjtGeom.mjGEOM_BOX)


def _task_objects(model: mujoco.MjModel, data: mujoco.MjData) -> list[tuple[_Circle, FloatArray]]:
    """Footprint and colour of each task object: top-level bodies other than the arm and distractors."""
    arm_root = int(model.body_rootid[model.jnt_bodyid[0]])
    found: list[tuple[_Circle, FloatArray]] = []
    for body in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        if int(model.body_rootid[body]) == arm_root or int(model.body_parentid[body]) != 0:
            continue
        if name.startswith(NAME_PREFIX) or model.body_geomnum[body] == 0:
            continue
        geoms = range(int(model.body_geomadr[body]), int(model.body_geomadr[body] + model.body_geomnum[body]))
        # Each geom's bounding sphere, measured from the body's origin (bodies may hold several geoms).
        radius = max(
            float(np.linalg.norm(model.geom_pos[g][:2])) + float(model.geom_rbound[g]) for g in geoms
        )
        first = int(model.body_geomadr[body])
        rgb = np.asarray(model.geom_rgba[first][:3], dtype=np.float64).copy()
        found.append((_Circle(np.asarray(data.xpos[body][:2], dtype=np.float64).copy(), radius), rgb))
    return found


@dataclass(frozen=True, slots=True)
class _Layout:
    """Where distractors may go this episode: the arm's base and heading, the table, the front camera."""

    base: FloatArray
    heading: float
    table_centre: FloatArray
    table_half: FloatArray
    camera_pos: FloatArray
    camera_mat: FloatArray
    view_tan: float

    @classmethod
    def of(cls, model: mujoco.MjModel, data: mujoco.MjData) -> _Layout:
        mount = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MOUNT_SITE)
        forward = data.site_xmat[mount].reshape(3, 3)[:2, 0]
        table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TABLE_GEOM)
        camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, FRONT_CAMERA)  # every scene has one
        return cls(
            base=np.array(data.site_xpos[mount][:2], dtype=np.float64),
            heading=math.atan2(float(forward[1]), float(forward[0])),
            table_centre=np.array(model.geom_pos[table][:2], dtype=np.float64),
            table_half=np.array(model.geom_size[table][:2], dtype=np.float64) - _TABLE_MARGIN_M,
            camera_pos=np.array(data.cam_xpos[camera], dtype=np.float64),
            camera_mat=np.array(data.cam_xmat[camera].reshape(3, 3), dtype=np.float64),
            view_tan=_VIEW_MARGIN * math.tan(math.radians(float(model.cam_fovy[camera]) / 2)),
        )

    def place(
        self,
        rng: np.random.Generator,
        radius: float,
        *,
        height: float,
        objects: list[_Circle],
        placed: list[_Circle],
    ) -> FloatArray:
        """Draw a position; the first that keeps every clearance, else the one that breaks them least."""
        best, best_slack = self.base, -math.inf
        for _ in range(_CANDIDATES):
            distance = math.sqrt(rng.uniform(RADIUS_M[0] ** 2, RADIUS_M[1] ** 2))  # uniform over the area
            angle = self.heading + math.radians(rng.uniform(-ANGLE_DEG, ANGLE_DEG))
            xy = self.base + distance * np.array([math.cos(angle), math.sin(angle)])
            slack = min(
                float(np.min(self.table_half - radius - np.abs(xy - self.table_centre))),
                self._view_slack(np.array([xy[0], xy[1], height])),
            )
            for other, clearance in [(o, OBJECT_CLEARANCE_M) for o in objects] + [
                (o, DISTRACTOR_CLEARANCE_M) for o in placed
            ]:
                gap = float(np.linalg.norm(xy - other.xy)) - other.radius - radius - clearance
                slack = min(slack, gap)
            if slack >= 0.0:
                return xy
            if slack > best_slack:
                best, best_slack = xy, slack
        return best

    def _view_slack(self, point: FloatArray) -> float:
        """How far (metres, at the point's depth) `point` is inside the camera's central view; < 0 outside."""
        local = self.camera_mat.T @ (point - self.camera_pos)  # camera frame: x right, y up, looking along -z
        depth = -float(local[2])
        if depth <= 0.0:
            return -math.inf
        return min(self.view_tan * depth - abs(float(local[0])), self.view_tan * depth - abs(float(local[1])))


def _lookalike_source(scene: SceneSpec) -> ObjectSpec | None:
    """The object a look-alike copies: the first movable one, else the first if it is a primitive."""
    movable = [obj for obj in scene.objects if obj.movable]
    if movable:
        return movable[0]
    if scene.objects and scene.objects[0].shape in _GEOM_TYPES:
        return scene.objects[0]
    return None


def _lookalike_reference(
    model: mujoco.MjModel, objects: list[tuple[_Circle, FloatArray]]
) -> FloatArray | None:
    """Colour of the object `_lookalike_source` picked, found in the compiled model (same order rules)."""
    movable = free_object_geoms(model)
    if movable:
        return np.asarray(model.geom_rgba[movable[0]][:3], dtype=np.float64)
    return objects[0][1] if objects else None


def _hsv(rgb: FloatArray) -> tuple[float, float, float]:
    r, g, b = (float(v) for v in rgb[:3])
    return colorsys.rgb_to_hsv(r, g, b)


def _hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def _saturated(taken: list[float], rng: np.random.Generator) -> FloatArray:
    """A vivid colour whose hue is at least 45° from every hue in `taken` (if 200 draws can find one)."""
    hue = float(rng.uniform(0.0, 1.0))
    for _ in range(_CANDIDATES):
        if all(_hue_distance(hue, other) >= _HUE_GAP for other in taken):
            break
        hue = float(rng.uniform(0.0, 1.0))
    saturation, value = rng.uniform(0.6, 0.9), rng.uniform(0.6, 0.9)
    return np.asarray(colorsys.hsv_to_rgb(hue, saturation, value), dtype=np.float64)


def _lookalike(rgb: FloatArray, rng: np.random.Generator) -> FloatArray:
    """The task object's colour with its hue turned 6–15° either way."""
    hue, saturation, value = _hsv(rgb)
    shift = rng.uniform(*_LOOKALIKE_SHIFT) * (1.0 if rng.random() < 0.5 else -1.0)  # noqa: PLR2004
    return np.asarray(colorsys.hsv_to_rgb((hue + shift) % 1.0, saturation, value), dtype=np.float64)
