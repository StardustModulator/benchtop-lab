# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Build MuJoCo states by hand, for testing success checks and experts.

Success checks are tested on *constructed* states (PLAN §6.3): put the arm and the objects exactly where
a scenario needs them, run `mujoco.mj_forward`, and assert what the check says. These helpers do the
fiddly parts: posing an object (optionally with a velocity), posing the arm, stepping in whole control
steps, producing a physically real two-jaw grasp by closing the gripper on an object, and saving a
state to restore it later (`Snapshot`). `CONTACT_SCENE` is a small scene to try them on.

They write to `data` (and `grasp_in_air` briefly to `model.opt.gravity`, which it restores); use them on a
model and data of your own, not on a running environment's.

Examples:
    >>> import mujoco
    >>> model = CONTACT_SCENE.build()
    >>> data = mujoco.MjData(model)
    >>> set_object_pose(model, data, "cube", (0.3, 0.1, 0.2))
    >>> data.xpos[model.body("cube").id].round(3).tolist()
    [0.3, 0.1, 0.2]
    >>> saved = Snapshot.of(model, data)
    >>> set_object_pose(model, data, "cube", (0.2, 0.0, 0.2))
    >>> saved.restore(model).xpos[model.body("cube").id].round(3).tolist()
    [0.3, 0.1, 0.2]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import mujoco
import numpy as np

from benchtop_sim.contacts import FIXED_JAW, MOVING_JAW, touching
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.so101 import HOME, NUM_JOINTS
from benchtop_sim.units import lerobot_to_ctrl

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = [
    "CONTACT_SCENE",
    "CONTROL_DT",
    "CUBE_HALF_EDGE",
    "RESTING_SINK",
    "TOOL_SITE",
    "Snapshot",
    "control_steps",
    "grasp_in_air",
    "set_arm",
    "set_object_pose",
]

CONTROL_DT: Final[float] = 1.0 / 30.0
"""Duration of one control step at 30 fps, seconds."""
TOOL_SITE: Final[str] = "gripperframe"
"""The Menagerie SO-101 tool-centre site, between the fingertips."""

_OPEN: Final[float] = 100.0
_CLOSED: Final[float] = 0.0

CUBE_HALF_EDGE: Final[float] = 0.015
"""Half the edge of `CONTACT_SCENE`'s cube (a 3 cm cube) and the radius of its ball, metres."""
RESTING_SINK: Final[float] = 1e-4
"""How far `CONTACT_SCENE`'s cube and ball start sunk into the table (0.1 mm), so the contact is reported."""

CONTACT_SCENE: Final[SceneSpec] = SceneSpec(
    objects=(
        ObjectSpec(
            "cube",
            "box",
            (CUBE_HALF_EDGE,) * 3,
            pos=(0.25, 0.0, CUBE_HALF_EDGE - RESTING_SINK),
            rgba=(0.0, 0.447, 0.698, 1.0),
        ),
        ObjectSpec(
            "ball",
            "sphere",
            (CUBE_HALF_EDGE,),
            pos=(0.30, 0.12, CUBE_HALF_EDGE - RESTING_SINK),
            rgba=(0.902, 0.624, 0.0, 1.0),
        ),
        ObjectSpec(
            "goal",
            "box",
            (0.01, 0.01, 0.001),
            pos=(0.30, -0.10, 0.001),
            rgba=(0.0, 0.620, 0.451, 1.0),
            movable=False,
            collide=False,
            mocap=True,
        ),
    )
)
"""A scene for trying the success primitives: a 3 cm cube in front of the arm and a 3 cm ball beside it,
both resting on the table, and a flat goal marker (mocap, collides with nothing) to anchor regions to."""


_STATE: Final[int] = int(mujoco.mjtState.mjSTATE_INTEGRATION)


@dataclass(frozen=True, eq=False)
class Snapshot:
    """A saved simulation state, to restore into fresh `MjData`.

    It holds MuJoCo's full integration state (`mjSTATE_INTEGRATION`: time, positions, velocities,
    actuator activations, the solver's warm start, controls, mocap poses and more), so stepping a restored
    state reproduces the original trajectory bit for bit.

    Attributes:
        state: The state vector from `mujoco.mj_getState`.
    """

    state: npt.NDArray[np.float64]

    @classmethod
    def of(cls, model: mujoco.MjModel, data: mujoco.MjData) -> Snapshot:
        """Copy the state out of `data`."""
        state = np.empty(mujoco.mj_stateSize(model, _STATE))
        mujoco.mj_getState(model, data, state, _STATE)
        state.setflags(write=False)
        return cls(state)

    def restore(self, model: mujoco.MjModel) -> mujoco.MjData:
        """New `MjData` for `model` in the saved state, after `mj_forward`.

        `model` must have the same layout (joints, actuators, mocap bodies) as the one the snapshot was
        taken from; it may differ in other respects, e.g. a table moved by recompiling the scene.

        Raises:
            ValueError: If the state does not fit the model.
        """
        size = int(mujoco.mj_stateSize(model, _STATE))
        if self.state.size != size:
            raise ValueError(
                f"Snapshot.restore: the saved state has {self.state.size} numbers but this model needs "
                f"{size}; restore it into a model built from the same SceneSpec."
            )
        data = mujoco.MjData(model)
        mujoco.mj_setState(model, data, self.state, _STATE)
        mujoco.mj_forward(model, data)
        return data


def set_object_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj: str,
    pos: npt.ArrayLike,
    quat: npt.ArrayLike = (1.0, 0.0, 0.0, 0.0),
    *,
    linvel: npt.ArrayLike = (0.0, 0.0, 0.0),
    angvel: npt.ArrayLike = (0.0, 0.0, 0.0),
) -> None:
    """Place a movable object (one with a free joint) and set its velocity, then run `mj_forward`.

    Args:
        model: The compiled model.
        data: The state to change.
        obj: Name of the object; its free joint has the same name (as `benchtop_sim.builder` makes it).
        pos: Centre position in the world frame, metres.
        quat: Orientation `(w, x, y, z)`; normalised here.
        linvel: Linear velocity in the world frame, metres per second.
        angvel: Angular velocity in the object's own frame, radians per second (MuJoCo's free-joint
            convention).

    Raises:
        ValueError: If `obj` has no free joint, or `quat` is zero.
    """
    joint = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, obj))
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"set_object_pose: {obj!r} is not a movable object (no free joint of that name).")
    rotation = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(rotation))
    if not norm > 0:
        raise ValueError(f"set_object_pose: `quat` must be a non-zero quaternion (w, x, y, z), got {quat!r}.")
    qpos = int(model.jnt_qposadr[joint])
    dof = int(model.jnt_dofadr[joint])
    data.qpos[qpos : qpos + 3] = np.asarray(pos, dtype=np.float64)
    data.qpos[qpos + 3 : qpos + 7] = rotation / norm
    data.qvel[dof : dof + 3] = np.asarray(linvel, dtype=np.float64)
    data.qvel[dof + 3 : dof + 6] = np.asarray(angvel, dtype=np.float64)
    mujoco.mj_forward(model, data)


def set_arm(model: mujoco.MjModel, data: mujoco.MjData, joints: Sequence[float] = HOME) -> None:
    """Pose the arm at `joints` (LeRobot units), at rest and commanded to stay there; then `mj_forward`.

    Args:
        model: The compiled model (the arm's six joints come first in `qpos` and `ctrl`).
        data: The state to change.
        joints: Six joint values in LeRobot units (degrees; gripper 0 to 100).
    """
    ctrl = lerobot_to_ctrl(joints)
    data.qpos[:NUM_JOINTS] = ctrl
    data.qvel[:NUM_JOINTS] = 0.0
    data.ctrl[:NUM_JOINTS] = ctrl
    mujoco.mj_forward(model, data)


def control_steps(model: mujoco.MjModel, data: mujoco.MjData, count: int = 1) -> None:
    """Advance `count` control steps with the current controls, as `BenchtopEnv.step` does.

    Each control step runs `max(1, round(CONTROL_DT / timestep))` physics steps, then `mj_forward` so
    contacts and positions describe the final state. A control step lasts exactly `CONTROL_DT` once the
    timestep has been adjusted as `BenchtopEnv` does (ADR-012); with a raw scene model it is close to it.
    """
    substeps = max(1, round(CONTROL_DT / model.opt.timestep))
    for _ in range(count):
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)


def _other_free_qpos(model: mujoco.MjModel, obj: str) -> list[int]:
    """The `qpos` addresses of the free joints of every body except `obj`'s."""
    body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj))
    return [
        int(model.jnt_qposadr[j])
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and model.jnt_bodyid[j] != body_id
    ]


def grasp_in_air(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj: str,
    arm: Sequence[float] = HOME,
    *,
    offset: Sequence[float] = (0.0, 0.0, 0.0),
    seconds: float = 1.5,
) -> None:
    """Close the gripper on an object held between the open jaws, producing a real two-jaw grasp.

    The arm is posed at `arm` with the gripper open, the object is placed at the tool-centre point with the
    tool's orientation, and the gripper is commanded closed while gravity is off, so the moving jaw pushes
    the object against the fixed jaw and the solver settles the contact. Gravity is then restored and all
    velocities are zeroed, leaving a static state in which both jaws touch the object. Every other movable
    object is put back where it was before (gravity being off would otherwise let resting objects drift).

    Args:
        model: The compiled model; `model.opt.gravity` is changed while closing and then restored.
        data: The state to change.
        obj: Name of a movable object small enough to fit between the jaws (a 3 cm cube does).
        arm: Arm pose in LeRobot units; the gripper value is ignored.
        offset: Where to put the object relative to the tool-centre point, in the tool frame, metres;
            `+x` points out between the fingertips, so `(0.015, 0, 0)` makes a fingertip grasp.
        seconds: Simulated time to close the gripper over.

    Raises:
        RuntimeError: If the object does not end up touching both jaws (too large or too small, or the
            pose puts it into the table).
    """
    joints = [float(v) for v in arm]
    joints[NUM_JOINTS - 1] = _OPEN
    set_arm(model, data, joints)
    site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE))
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site])
    rotation = data.site_xmat[site].reshape(3, 3)
    position = data.site_xpos[site] + rotation @ np.asarray(offset, dtype=np.float64)
    set_object_pose(model, data, obj, position, quat)
    joints[NUM_JOINTS - 1] = _CLOSED
    data.ctrl[:NUM_JOINTS] = lerobot_to_ctrl(joints)
    others = _other_free_qpos(model, obj)
    saved = [data.qpos[adr : adr + 7].copy() for adr in others]
    gravity = model.opt.gravity.copy()
    try:
        model.opt.gravity[:] = 0.0
        for _ in range(max(1, math.ceil(seconds / model.opt.timestep))):
            mujoco.mj_step(model, data)
    finally:
        model.opt.gravity[:] = gravity
    # Without gravity, resting objects would drift off the table: put them back where they were.
    for adr, pose in zip(others, saved, strict=True):
        data.qpos[adr : adr + 7] = pose
    data.qvel[:] = 0.0
    data.qacc_warmstart[:] = 0.0
    mujoco.mj_forward(model, data)
    if not (touching(model, data, obj, FIXED_JAW) and touching(model, data, obj, MOVING_JAW)):
        raise RuntimeError(
            f"grasp_in_air: {obj!r} does not touch both jaws after closing the gripper. Use an object about "
            "2 to 4 cm across, and an arm pose that keeps the jaws clear of the table."
        )
