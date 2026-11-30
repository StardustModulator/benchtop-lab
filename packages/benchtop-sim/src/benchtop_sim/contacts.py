# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Contact queries between named geoms, bodies and body subtrees.

Success checks ask questions such as "is the cube touching the table?" or "does any part of the arm touch
the cube?". This module answers them from the contacts MuJoCo computed for the current state, so call
them after `mujoco.mj_forward` or `mujoco.mj_step` (`BenchtopEnv.step` runs `mj_forward` after its
substeps, so `env.data` is always ready).

**What counts as touching.** A pair of geoms touches when MuJoCo reports a contact between them with a
signed distance of zero or less (surfaces meeting or interpenetrating). Contacts MuJoCo reports only
because the geoms are within a positive `margin` are ignored, so a check never fires before the surfaces
meet. Geoms that cannot collide (`contype` and `conaffinity` both 0, such as visual meshes and reach
markers) are never part of a query.

**Naming geoms.** A query side is a `Selector` (`geom("table")`, `body("cube")`, `subtree("gripper")`), a
plain string (the name of a body: task objects are bodies whose single geom has the same name) or an
already resolved `GeomSet`. Resolving a selector is cached per compiled model (and recomputed if the
model's collision flags change), so checks may pass names on every step.

Examples:
    >>> import mujoco
    >>> from benchtop_sim.scene import ObjectSpec, SceneSpec
    >>> cube = ObjectSpec("cube", "box", (0.015, 0.015, 0.015), pos=(0.25, 0.0, 0.0149))
    >>> model = SceneSpec(objects=(cube,)).build()
    >>> data = mujoco.MjData(model)
    >>> mujoco.mj_forward(model, data)
    >>> touching(model, data, "cube", TABLE), touching(model, data, "cube", ROBOT)
    (True, False)
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import mujoco
import numpy as np

from benchtop_sim.builder import TABLE_GEOM

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = [
    "FIXED_JAW",
    "GRIPPER",
    "MOVING_JAW",
    "ROBOT",
    "TABLE",
    "GeomSet",
    "Selector",
    "body",
    "contact_indices",
    "geom",
    "normal_force",
    "resolve",
    "subtree",
    "touching",
    "touching_geoms",
]

type SelectorKind = Literal["geom", "body", "subtree"]

_OBJ_TYPE: Final[dict[str, mujoco.mjtObj]] = {
    "geom": mujoco.mjtObj.mjOBJ_GEOM,
    "body": mujoco.mjtObj.mjOBJ_BODY,
    "subtree": mujoco.mjtObj.mjOBJ_BODY,
}


@dataclass(frozen=True, slots=True)
class Selector:
    """Names the geoms on one side of a contact query.

    Build one with `geom`, `body` or `subtree` rather than directly.

    Attributes:
        kind: `"geom"` (one geom), `"body"` (the geoms attached to one body) or `"subtree"` (the geoms of a
            body and of every body below it in the kinematic tree).
        name: The MuJoCo name of the geom or body.
    """

    kind: SelectorKind
    name: str

    def __post_init__(self) -> None:
        if self.kind not in _OBJ_TYPE:
            raise ValueError(f"Selector: unknown kind {self.kind!r}; use 'geom', 'body' or 'subtree'.")
        if not self.name:
            raise ValueError("Selector: `name` must be a non-empty MuJoCo geom or body name.")

    def __str__(self) -> str:
        return f"{self.kind}({self.name!r})"


def geom(name: str) -> Selector:
    """Select one geom by name, e.g. `geom("table")`."""
    return Selector("geom", name)


def body(name: str) -> Selector:
    """Select the geoms attached directly to one body, e.g. `body("cube")`."""
    return Selector("body", name)


def subtree(name: str) -> Selector:
    """Select the geoms of a body and of all its descendants, e.g. `subtree("gripper")` for both jaws."""
    return Selector("subtree", name)


TABLE: Final[Selector] = geom(TABLE_GEOM)
"""The table top."""
FIXED_JAW: Final[Selector] = body("gripper")
"""The SO-101's fixed jaw: the Menagerie `gripper` body (wrist-roll follower with the static finger)."""
MOVING_JAW: Final[Selector] = body("moving_jaw_so101_v1")
"""The SO-101's moving jaw, driven by the `gripper` joint."""
GRIPPER: Final[Selector] = subtree("gripper")
"""Both jaws and the wrist-camera mount: everything that moves with the wrist roll."""
ROBOT: Final[Selector] = subtree("base")
"""Every collision geom of the arm, from the base to the fingertips."""


class GeomSet:
    """A resolved set of collision geoms of one compiled model.

    Attributes:
        label: Human-readable description used in error messages, e.g. `"body('cube')"`.
        ids: The geom ids, sorted.
        mask: Boolean array over all geoms of the model, `True` for members.
    """

    __slots__ = ("ids", "label", "mask")

    def __init__(self, label: str, ids: npt.ArrayLike, ngeom: int) -> None:
        self.label = label
        self.ids: npt.NDArray[np.intp] = np.unique(np.asarray(ids, dtype=np.intp))
        self.mask: npt.NDArray[np.bool_] = np.zeros(ngeom, dtype=bool)
        self.mask[self.ids] = True
        self.mask.setflags(write=False)
        self.ids.setflags(write=False)

    def __len__(self) -> int:
        return int(self.ids.size)

    def __contains__(self, geom_id: object) -> bool:
        if not isinstance(geom_id, int | np.integer):
            return False
        index = int(geom_id)
        return 0 <= index < self.mask.size and bool(self.mask[index])

    def __or__(self, other: GeomSet) -> GeomSet:
        if other.mask.size != self.mask.size:
            raise ValueError(f"GeomSet: {self.label} and {other.label} belong to different models.")
        return GeomSet(f"{self.label} | {other.label}", np.concatenate([self.ids, other.ids]), self.mask.size)

    def __repr__(self) -> str:
        return f"GeomSet({self.label}, {len(self)} geoms)"


type GeomQuery = GeomSet | Selector | str


def resolve(model: mujoco.MjModel, *queries: GeomQuery) -> GeomSet:
    """Resolve selectors (or body names) into one `GeomSet` of collision geoms.

    Args:
        model: The compiled model the set belongs to.
        *queries: One or more selectors, body names or sets; the result is their union.

    Returns:
        The union of the collision geoms they name.

    Raises:
        ValueError: If a name does not exist in the model, or the selection contains no geom that can
            collide (so no contact with it is possible, e.g. a visual reach marker).
    """
    if not queries:
        raise ValueError("resolve: name at least one geom, body or subtree.")
    sets = [_resolve_one(model, query) for query in queries]
    result = sets[0]
    for other in sets[1:]:
        result = result | other
    return result


# Resolved sets per model and selector, with the collision flags they were computed from.
_CACHE: weakref.WeakKeyDictionary[mujoco.MjModel, dict[Selector, tuple[bytes, GeomSet]]] = (
    weakref.WeakKeyDictionary()
)


def _resolve_one(model: mujoco.MjModel, query: GeomQuery) -> GeomSet:
    if isinstance(query, GeomSet):
        if query.mask.size != model.ngeom:
            raise ValueError(f"{query.label} was resolved for a different model; resolve it again.")
        return query
    selector = body(query) if isinstance(query, str) else query
    flags = model.geom_contype.tobytes() + model.geom_conaffinity.tobytes()
    per_model = _CACHE.setdefault(model, {})
    cached = per_model.get(selector)
    if cached is not None and cached[0] == flags:
        return cached[1]
    result = _compute(model, selector)
    per_model[selector] = (flags, result)
    return result


def _compute(model: mujoco.MjModel, selector: Selector) -> GeomSet:
    index = int(mujoco.mj_name2id(model, _OBJ_TYPE[selector.kind], selector.name))
    if index < 0:
        kind = "geom" if selector.kind == "geom" else "body"
        raise ValueError(
            f"No {kind} named {selector.name!r} in this model, so {selector} cannot be resolved. Check the "
            "object names in the task's SceneSpec (a task object's body and geom share its name)."
        )
    if selector.kind == "geom":
        candidates = np.array([index])
    elif selector.kind == "body":
        candidates = np.flatnonzero(model.geom_bodyid == index)
    else:
        bodies = _subtree_bodies(model, index)
        candidates = np.flatnonzero(np.isin(model.geom_bodyid, bodies))
    collides = (model.geom_contype[candidates] != 0) | (model.geom_conaffinity[candidates] != 0)
    ids = candidates[collides]
    if ids.size == 0:
        raise ValueError(
            f"{selector} has no geom that can collide (contype and conaffinity are 0), so it can never "
            "be in contact. Query a solid object instead, or make the object collide in its ObjectSpec."
        )
    return GeomSet(str(selector), ids, model.ngeom)


def _subtree_bodies(model: mujoco.MjModel, root: int) -> npt.NDArray[np.intp]:
    # Parents always have smaller ids than their children in a compiled model, so one pass suffices.
    inside = np.zeros(model.nbody, dtype=bool)
    inside[root] = True
    for child in range(root + 1, model.nbody):
        inside[child] = inside[model.body_parentid[child]]
    return np.flatnonzero(inside)


def contact_indices(
    model: mujoco.MjModel, data: mujoco.MjData, a: GeomQuery, b: GeomQuery
) -> npt.NDArray[np.intp]:
    """Indices into `data.contact` of the touching contacts between `a` and `b` (either order).

    A geom that belongs to both sides (overlapping selections) never counts as touching itself.

    Args:
        model: The compiled model.
        data: The current state, after `mj_forward` or `mj_step`.
        a: One side of the query.
        b: The other side.

    Returns:
        Contact indices, ascending; empty when nothing touches.
    """
    side_a = _resolve_one(model, a)
    side_b = _resolve_one(model, b)
    ncon = int(data.ncon)
    if ncon == 0:
        return np.empty(0, dtype=np.intp)
    contacts = data.contact
    g1 = np.asarray(contacts.geom1[:ncon], dtype=np.intp)
    g2 = np.asarray(contacts.geom2[:ncon], dtype=np.intp)
    dist = np.asarray(contacts.dist[:ncon])
    # A contact with geom == -1 involves a flex, not a geom: never part of a geom query.
    valid = (g1 >= 0) & (g2 >= 0)
    g1c = np.where(valid, g1, 0)
    g2c = np.where(valid, g2, 0)
    pair = (side_a.mask[g1c] & side_b.mask[g2c]) | (side_a.mask[g2c] & side_b.mask[g1c])
    return np.flatnonzero(valid & pair & (dist <= 0.0))


def touching_geoms(model: mujoco.MjModel, data: mujoco.MjData, a: GeomQuery) -> npt.NDArray[np.intp]:
    """The geoms outside `a` that touch any geom of `a` in the current state.

    Args:
        model: The compiled model.
        data: The current state, after `mj_forward` or `mj_step`.
        a: The side to look at, e.g. `"cube"`.

    Returns:
        Geom ids, ascending and without repeats; empty when nothing touches `a`.
    """
    side = _resolve_one(model, a)
    ncon = int(data.ncon)
    if ncon == 0:
        return np.empty(0, dtype=np.intp)
    g1 = np.asarray(data.contact.geom1[:ncon], dtype=np.intp)
    g2 = np.asarray(data.contact.geom2[:ncon], dtype=np.intp)
    keep = (g1 >= 0) & (g2 >= 0) & (np.asarray(data.contact.dist[:ncon]) <= 0.0)
    g1, g2 = g1[keep], g2[keep]
    in1, in2 = side.mask[g1], side.mask[g2]
    return np.asarray(np.unique(np.concatenate([g2[in1 & ~in2], g1[in2 & ~in1]])), dtype=np.intp)


def touching(model: mujoco.MjModel, data: mujoco.MjData, a: GeomQuery, b: GeomQuery) -> bool:
    """Whether any geom of `a` touches any geom of `b` in the current state.

    Args:
        model: The compiled model.
        data: The current state, after `mj_forward` or `mj_step`.
        a: One side, e.g. `"cube"` (a body name) or `TABLE`.
        b: The other side.
    """
    return bool(contact_indices(model, data, a, b).size)


def normal_force(model: mujoco.MjModel, data: mujoco.MjData, a: GeomQuery, b: GeomQuery) -> float:
    """Total normal contact force between `a` and `b`, newtons (0.0 when they do not touch).

    The force is summed over all touching contacts between the two sides. A cube of mass `m` resting on the
    table gives about `m * 9.81` N once it has settled.

    Args:
        model: The compiled model.
        data: The current state, after `mj_forward` or `mj_step`.
        a: One side.
        b: The other side.
    """
    total = 0.0
    wrench = np.zeros(6)
    for index in contact_indices(model, data, a, b):
        if data.contact.efc_address[index] < 0:  # excluded from the constraint solver: carries no force
            continue
        mujoco.mj_contactForce(model, data, int(index), wrench)
        total += abs(float(wrench[0]))
    return total
