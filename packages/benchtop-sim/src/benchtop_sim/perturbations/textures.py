# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`textures`: dress the table, and at higher severities the task's movable objects, in new surfaces.

The variant adds a few procedural textures (see `benchtop_sim.perturbations.procedural`; drawn from a
fixed seed when the variant is built, so every run sees the same pixels) and a material for each. Each
episode then picks one table material and gives it a colour, and picks one pattern for every movable
object. Object patterns only darken the object's own colour in places, so a red cube stays a red cube:
instructions that name colours stay true. They are drawn large (half a pattern per face, with MuJoCo's
default shine) so that they still show on a cube a few pixels wide in a 96 px image.

| Severity | Table patterns (contrast) | Table colour | Object patterns (contrast) |
| --- | --- | --- | --- |
| 1 | wood, noise (12%) | the usual table colour, ±6% per channel | none |
| 2 | wood, noise, weave, speckle (25%) | one of six common work surfaces, ±5% | noise, speckle (18%) |
| 3 | checker, stripes, marble, speckle (45%) | any colour | stripes, checker, noise (35%) |

Textures change only which material the table and objects are drawn with, and the colour of the added
table materials: geometry, lights, cameras and physics are untouched.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final

import mujoco
import numpy as np

from benchtop_sim.builder import TABLE_GEOM
from benchtop_sim.perturbations.base import NAME_PREFIX, Perturbation
from benchtop_sim.perturbations.procedural import PatternKind, pattern, pattern_rgb

if TYPE_CHECKING:
    from benchtop_sim.geometry import FloatArray
    from benchtop_sim.scene import SceneSpec

__all__ = ["TEXTURE_LEVELS", "TextureLevel", "Textures", "free_object_geoms", "hex_colour"]

TEXTURE_SEED: Final[int] = 20261201
"""Seed of every procedural texture (fixed, so a variant always has the same pixels)."""
_TABLE_SIZE: Final[int] = 256
_OBJECT_SIZE: Final[int] = 64
_TABLE_REPEAT: Final[tuple[float, float]] = (2.5, 2.5)  # tiles per metre of table
_OBJECT_REPEAT: Final[tuple[float, float]] = (0.5, 0.5)  # half a texture per face: coarse enough to show
_NOMINAL_GREY: Final[tuple[float, float, float, float]] = (0.5, 0.5, 0.5, 1.0)  # MuJoCo's default rgba

_SURFACES: Final[tuple[tuple[float, float, float], ...]] = (
    (0.78, 0.64, 0.46),  # light oak
    (0.45, 0.33, 0.24),  # walnut
    (0.62, 0.63, 0.64),  # grey laminate
    (0.90, 0.90, 0.87),  # white melamine
    (0.30, 0.33, 0.36),  # slate
    (0.27, 0.45, 0.36),  # green cutting mat
)


@dataclass(frozen=True, slots=True)
class TextureLevel:
    """What one severity of `textures` draws.

    Attributes:
        table_patterns: Patterns of the table materials (one material each).
        table_contrast: Brightness range of the table patterns, `[0, 1]`.
        table_colour: `"nominal"` (the scene's table colour, jittered), `"surfaces"` (common work
            surfaces) or `"any"` (any hue, saturation and value).
        object_patterns: Patterns of the object materials; empty leaves objects alone.
        object_contrast: Brightness range of the object patterns.
    """

    table_patterns: tuple[PatternKind, ...]
    table_contrast: float
    table_colour: str
    object_patterns: tuple[PatternKind, ...] = ()
    object_contrast: float = 0.0


TEXTURE_LEVELS: Final[dict[int, TextureLevel]] = {
    1: TextureLevel(("wood", "noise"), 0.12, "nominal"),
    2: TextureLevel(("wood", "noise", "weave", "speckle"), 0.25, "surfaces", ("noise", "speckle"), 0.18),
    3: TextureLevel(
        ("checker", "stripes", "marble", "speckle"), 0.45, "any", ("stripes", "checker", "noise"), 0.35
    ),
}
"""The patterns, contrasts and colours of each severity."""


def free_object_geoms(model: mujoco.MjModel) -> tuple[int, ...]:
    """Find the geoms of the task's movable objects: the bodies with a free joint (the arm has hinges only).

    Args:
        model: A compiled scene.

    Returns:
        Their geom ids, in model order.
    """
    bodies = {int(model.jnt_bodyid[j]) for j in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)}
    return tuple(int(g) for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies)


def hex_colour(rgb: FloatArray | tuple[float, ...]) -> str:
    """Format a colour for `params`.

    Args:
        rgb: Red, green and blue in `[0, 1]` (values outside are clipped; a fourth value is ignored).

    Returns:
        The colour as `#rrggbb`.

    Examples:
        >>> hex_colour((1.0, 0.5, 0.0))
        '#ff8000'
    """
    values = np.clip(np.asarray(rgb, dtype=np.float64)[:3], 0.0, 1.0)
    return "#" + "".join(f"{round(float(v) * 255):02x}" for v in values)


def _name(kind: str, index: int) -> str:
    return f"{NAME_PREFIX}{kind}_{index}"


class Textures(Perturbation):
    """Put procedural textures on the table and movable objects (see the module docstring).

    `params` after a reset: `table_pattern`, `table_colour` (`#rrggbb`) and `<object>.pattern` for each
    movable object (from severity 2).

    Examples:
        >>> Textures(severity=1).variant_key
        ('textures', 1)
    """

    family: ClassVar[str] = "textures"
    model_fields: ClassVar[tuple[str, ...]] = ("geom_matid", "mat_rgba")
    builds_variant: ClassVar[bool] = True

    @property
    def level(self) -> TextureLevel:
        """This severity's patterns, contrasts and colours."""
        return TEXTURE_LEVELS[self.severity]

    def edit_spec(self, spec: mujoco.MjSpec, scene: SceneSpec) -> None:
        """Add one textured material per table pattern and per object pattern."""
        del scene
        level = self.level
        for stream, (kind, patterns, size, contrast) in enumerate(
            (
                ("table", level.table_patterns, _TABLE_SIZE, level.table_contrast),
                ("object", level.object_patterns, _OBJECT_SIZE, level.object_contrast),
            )
        ):
            for index, pattern_kind in enumerate(patterns):
                rng = np.random.default_rng([TEXTURE_SEED, self.severity, stream, index])
                texture = spec.add_texture(
                    name=_name(f"{kind}_texture", index),
                    type=mujoco.mjtTexture.mjTEXTURE_2D,
                    width=size,
                    height=size,
                    nchannel=3,
                )
                texture.data = pattern_rgb(pattern(pattern_kind, size, rng), contrast).tobytes()
                material = spec.add_material(
                    name=_name(kind, index),
                    rgba=_NOMINAL_GREY,
                    # The table keeps its own matte finish; objects keep MuJoCo's default shine.
                    specular=0.1 if kind == "table" else 0.5,
                    shininess=0.1 if kind == "table" else 0.5,
                    reflectance=0.0,
                    texuniform=kind == "table",
                    texrepeat=_TABLE_REPEAT if kind == "table" else _OBJECT_REPEAT,
                )
                material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name

    def apply_model(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        """Pick and colour this episode's table material, and pick each movable object's pattern."""
        del data
        level = self.level
        table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TABLE_GEOM)
        choice = int(rng.integers(len(level.table_patterns)))
        material = self._material(model, "table", choice)
        colour = self._table_colour(model.mat_rgba[model.geom_matid[table]][:3], rng)
        model.mat_rgba[material] = (*colour, 1.0)
        model.geom_matid[table] = material
        self._params.update(table_pattern=level.table_patterns[choice], table_colour=hex_colour(colour))
        if not level.object_patterns:
            return
        for geom in free_object_geoms(model):
            choice = int(rng.integers(len(level.object_patterns)))
            model.geom_matid[geom] = self._material(model, "object", choice)
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
            self._params[f"{name}.pattern"] = level.object_patterns[choice]

    def _material(self, model: mujoco.MjModel, kind: str, index: int) -> int:
        material = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, _name(kind, index))
        if material < 0:
            raise RuntimeError(
                f"{self!r}: the model has no material {_name(kind, index)!r}; build it with "
                "benchtop_sim.perturbations.compile_scene(scene, perturbation), as BenchtopEnv does."
            )
        return int(material)

    def _table_colour(self, nominal: FloatArray, rng: np.random.Generator) -> FloatArray:
        mode = self.level.table_colour
        if mode == "nominal":
            colour = np.asarray(nominal, dtype=np.float64) * rng.uniform(0.94, 1.06, size=3)
        elif mode == "surfaces":
            base = np.asarray(_SURFACES[int(rng.integers(len(_SURFACES)))])
            colour = base * rng.uniform(0.95, 1.05, size=3)
        else:
            hue, saturation, value = rng.uniform(0.0, 1.0), rng.uniform(0.25, 0.85), rng.uniform(0.35, 0.95)
            colour = np.asarray(colorsys.hsv_to_rgb(hue, saturation, value), dtype=np.float64)
        return np.clip(colour, 0.0, 1.0)
