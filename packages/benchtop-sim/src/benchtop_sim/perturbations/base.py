# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `Perturbation` base class, severities, and the cache of compiled scene variants.

A perturbation belongs to a *family* (`lighting`, `camera_pose`, ...) and has a *severity*: 1 (mild), 2
(moderate) or 3 (strong). `BenchtopEnv` applies it at three points:

1. **Build** (`edit_spec`): families that add geometry, textures or materials (`textures`, `distractors`)
   edit the scene's `mujoco.MjSpec` once. `compile_scene` caches the compiled variant per (scene, family,
   severity), so the compile cost is paid once per process and never inside `reset()`.
2. **Reset** (`restore_model`, `reset`, `apply_model`): before every episode each `MjModel` field the family
   lists in `model_fields` is copied back from a snapshot taken when the environment was built; then
   `apply_model` draws this episode's parameters from the episode's own `perturbation` random stream and
   edits those fields in place. Nothing leaks from one episode into the next, and since the stream is
   separate, a seed's object placement, joint noise, camera jitter and instruction are the same with or
   without a perturbation.
3. **Step** (`apply_step`): step-level families (`action_noise`, `latency`) transform each action.

`model_fields` is a contract: a family writes those fields and nothing else, and tests compare every
`MjModel` array before and after `apply_model` to hold it to that.
"""

from __future__ import annotations

import copy
import math
from abc import ABC
from collections import OrderedDict
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

import numpy as np
import numpy.typing as npt

from benchtop_sim.builder import _explain_mujoco_errors as explain_mujoco_errors
from benchtop_sim.builder import build_spec

if TYPE_CHECKING:
    from collections.abc import Mapping

    import mujoco

    from benchtop_sim.scene import SceneSpec

__all__ = [
    "NAME_PREFIX",
    "SEVERITIES",
    "Band",
    "ParamValue",
    "Perturbation",
    "clear_variant_cache",
    "compile_scene",
    "model_field",
    "signed_gain",
]

SEVERITIES: Final[tuple[int, ...]] = (1, 2, 3)
"""Valid severities, mild to strong."""

NAME_PREFIX: Final[str] = "perturbation_"
"""Prefix of every body, geom, texture and material a perturbation adds, so names never collide."""

ParamValue = float | int | str
"""Type of one recorded episode parameter (see `Perturbation.params`)."""

_VARIANT_CACHE_SIZE: Final[int] = 3  # a compiled SO-101 scene holds ~45 MB
_VARIANTS: OrderedDict[tuple[SceneSpec, type[Perturbation], tuple[object, ...]], mujoco.MjModel] = (
    OrderedDict()
)


@dataclass(frozen=True, slots=True)
class Band:
    """A closed interval `[low, high]` that one severity draws a magnitude from.

    Severities use adjacent, non-overlapping bands, so a stronger severity always perturbs more.

    Attributes:
        low: Smallest magnitude.
        high: Largest magnitude.

    Examples:
        >>> Band(0.02, 0.035).draw(np.random.default_rng(0)) <= 0.035
        True
    """

    low: float
    high: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.low) and np.isfinite(self.high) and 0 <= self.low <= self.high):
            raise ValueError(f"Band: need finite 0 <= low <= high, got ({self.low!r}, {self.high!r}).")

    def draw(self, rng: np.random.Generator) -> float:
        """Draw a magnitude uniformly from the band."""
        return float(rng.uniform(self.low, self.high))


def signed_gain(band: Band, rng: np.random.Generator) -> float:
    """Draw `exp(±m)` with `m` from `band` and either sign equally likely (a gain above or below 1).

    Args:
        band: The severity's band of `m`.
        rng: The episode's `perturbation` stream.

    Returns:
        The gain, e.g. 1.3 or 0.77.
    """
    magnitude = band.draw(rng)
    return math.exp(magnitude if rng.random() < 0.5 else -magnitude)  # noqa: PLR2004


class Perturbation(ABC):
    """One perturbation family at one severity, applied by `BenchtopEnv`.

    Subclasses set `family`, list the `MjModel` fields they write in `model_fields`, and override the hooks
    they need: `edit_spec` (with `builds_variant = True`), `apply_model`, `reset` and `apply_step`. A
    perturbation object belongs to one environment at a time; it remembers the current episode's
    parameters in `params`.

    Args:
        severity: 1 (mild), 2 (moderate) or 3 (strong).

    Raises:
        ValueError: If `severity` is not 1, 2 or 3.
    """

    family: ClassVar[str]
    """Family name used in suites and reports, e.g. `"lighting"`."""
    model_fields: ClassVar[tuple[str, ...]] = ()
    """`MjModel` fields `apply_model` writes; dotted names reach nested structs (`vis.headlight.diffuse`) and
    their scalar settings (`stat.meaninertia`)."""
    builds_variant: ClassVar[bool] = False
    """Whether `edit_spec` changes the compiled model (adds geoms, textures or materials)."""

    def __init__(self, severity: int = 1) -> None:
        if not isinstance(getattr(type(self), "family", None), str):
            raise TypeError(
                f"{type(self).__name__} has no `family`; instantiate a family such as Lighting(severity=1), "
                "or set the `family` class attribute in your subclass."
            )
        value: object = severity  # checked at run time too: callers may pass anything
        if isinstance(value, bool) or not isinstance(value, int | np.integer) or value not in SEVERITIES:
            raise ValueError(
                f"{type(self).__name__}: `severity` must be 1, 2 or 3 (mild, moderate, strong), "
                f"got {severity!r}; e.g. {type(self).__name__}(severity=2)."
            )
        self._severity = int(severity)
        self._params: dict[str, ParamValue] = {}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(severity={self._severity})"

    @property
    def severity(self) -> int:
        """1 (mild), 2 (moderate) or 3 (strong)."""
        return self._severity

    @property
    def spec(self) -> str:
        """The `family:severity` string suites and reports use, e.g. `"lighting:2"`."""
        return f"{self.family}:{self._severity}"

    @property
    def params(self) -> Mapping[str, ParamValue]:
        """Parameters drawn for the current episode (read-only; empty before the first reset)."""
        return MappingProxyType(dict(self._params))

    @property
    def variant_key(self) -> tuple[object, ...] | None:
        """Cache key of the compiled variant, or `None` if the family does not edit the spec.

        `edit_spec` must depend only on this key and the scene; the default `(family, severity)` suits
        families whose only option is the severity.
        """
        return (self.family, self._severity) if self.builds_variant else None

    def edit_spec(self, spec: mujoco.MjSpec, scene: SceneSpec) -> None:  # noqa: B027  (optional hook)
        """Add this variant's bodies, geoms, textures or materials to a freshly built scene spec.

        Called once per (scene, `variant_key`) by `compile_scene`. Added names must start with `NAME_PREFIX`,
        and added bodies must not have joints, so `qpos`, `qvel` and `ctrl` keep their layout.

        Args:
            spec: The scene's spec, already holding the arm, table, lights, cameras and task objects.
            scene: The scene description the spec was built from.
        """

    def reset(self, rng: np.random.Generator) -> None:
        """Start an episode: forget the last episode's parameters and clear step-level buffers.

        Families that act only per step (no model fields, e.g. `action_noise`) draw their episode parameters
        here rather than in `apply_model`.

        Args:
            rng: The episode's `perturbation` random stream (shared with `apply_model`, called next).
        """
        del rng
        self._params.clear()

    def apply_model(  # noqa: B027  (optional hook)
        self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator
    ) -> None:
        """Draw this episode's parameters and write them into `model` in place.

        Called after the task has placed its objects and `mj_forward` has run, so `data` holds the
        episode's initial state (read it, do not change it). Write only the fields in `model_fields`; they
        were just restored from the snapshot.

        Args:
            model: The environment's model.
            data: The environment's state at the start of the episode.
            rng: The episode's `perturbation` random stream.
        """

    def snapshot(self, model: mujoco.MjModel) -> dict[str, npt.NDArray[np.generic]]:
        """Copy the fields in `model_fields` (taken once, from the untouched model, to restore from later).

        Only the declared fields are copied: a whole `MjModel` of the SO-101 scene is tens of megabytes.
        A scalar setting (`stat.meaninertia`) is copied as a 0-d array.

        Args:
            model: A model no perturbation has touched yet.

        Returns:
            `{field name: copy of the array}`.
        """
        return {name: np.array(_read_field(model, name), copy=True) for name in self.model_fields}

    def restore_model(self, model: mujoco.MjModel, snapshot: Mapping[str, npt.NDArray[np.generic]]) -> None:
        """Write every field in `model_fields` back from `snapshot`, undoing the last `apply_model`.

        Args:
            model: The environment's model.
            snapshot: What `snapshot` returned for the untouched model.
        """
        for name in self.model_fields:
            _write_field(model, name, snapshot[name])

    def apply_step(self, action: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Transform one action (six joint targets in LeRobot units) before the arm receives it.

        The default returns the action unchanged; visual families never change actions.
        """
        return action


def model_field(model: mujoco.MjModel, name: str) -> npt.NDArray[np.generic]:
    """Return the `MjModel` array called `name` (dotted names reach nested structs).

    Args:
        model: A compiled model.
        name: A field such as `"light_diffuse"` or `"vis.headlight.ambient"`.

    Returns:
        A writable view of the field.

    Raises:
        ValueError: If `name` is not an array field of `MjModel`.

    Examples:
        >>> from benchtop_sim.scene import SceneSpec
        >>> model_field(SceneSpec().build(), "vis.headlight.ambient").shape
        (3,)
    """
    value: object = model
    for part in name.split("."):
        value = getattr(value, part, None)
    if not isinstance(value, np.ndarray):
        raise ValueError(f"{name!r} is not an array field of mujoco.MjModel; check `model_fields`.")
    return value


def _parent_and_attr(model: mujoco.MjModel, name: str) -> tuple[object, str]:
    owner: object = model
    *path, attr = name.split(".")
    for part in path:
        owner = getattr(owner, part, None)
    return owner, attr


def _read_field(model: mujoco.MjModel, name: str) -> npt.NDArray[np.generic] | float | int:
    """An array field (as `model_field`) or a scalar setting such as `stat.meaninertia`."""
    owner, attr = _parent_and_attr(model, name)
    value = getattr(owner, attr, None)
    if isinstance(value, float | int) and not isinstance(value, bool) and "." in name:
        return value
    return model_field(model, name)


def _write_field(model: mujoco.MjModel, name: str, value: npt.NDArray[np.generic]) -> None:
    current = _read_field(model, name)
    if isinstance(current, np.ndarray):
        current[...] = value
    else:
        owner, attr = _parent_and_attr(model, name)
        setattr(owner, attr, type(current)(value))


def compile_scene(scene: SceneSpec, perturbation: Perturbation | None = None) -> mujoco.MjModel:
    """Compile `scene`, including the perturbation's spec edits when its family builds a variant.

    Variants are compiled once and cached per `(scene, perturbation class, perturbation.variant_key)` (the
    3 most recently used, ~45 MB each); every call returns a fresh copy, so callers may edit their model in
    place.

    Args:
        scene: The task's scene.
        perturbation: The perturbation to build in, or `None` for the nominal scene.

    Returns:
        A compiled model the caller owns.
    """
    key = None if perturbation is None else perturbation.variant_key
    if perturbation is None or key is None:
        return scene.build()
    cache_key = (scene, type(perturbation), key)
    model = _VARIANTS.get(cache_key)
    if model is None:
        spec = build_spec(scene)
        perturbation.edit_spec(spec, scene)
        with explain_mujoco_errors():
            model = spec.compile()
        _VARIANTS[cache_key] = model
        while len(_VARIANTS) > _VARIANT_CACHE_SIZE:
            _VARIANTS.popitem(last=False)
    else:
        _VARIANTS.move_to_end(cache_key)
    return copy.copy(model)


def clear_variant_cache() -> None:
    """Forget every cached variant (tests use it to time or count compiles)."""
    _VARIANTS.clear()
