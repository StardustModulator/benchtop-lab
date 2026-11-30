# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Forward kinematics and Jacobians of the SO-101, computed from the MuJoCo model's own frames.

`KinematicChain.from_model` reads the chain of bodies from the world down to a site (by default the
gripper's tool-centre point, `gripperframe`): each body's fixed offset from its parent and each hinge joint's
axis and anchor. Forward kinematics is then a product of rigid transforms, evaluated with numpy alone, so it
runs on a batch of configurations at once and never touches a `mujoco.MjData`. Tests compare it with
`mujoco.mj_kinematics` and `mujoco.mj_jacSite` on thousands of random configurations.

Units: joint angles in **radians** in the chain's joint order (for the SO-101, the five arm joints of
`benchtop_sim.so101.ARM_JOINTS`; the gripper does not move the tool frame). Positions in metres in the world
frame of the model, so a chain read from a built scene includes the arm's mount pose. Convert to and from
LeRobot units only with `arm_radians` and `arm_lerobot`, which use `benchtop_sim.units`.

Examples:
    >>> chain = so101_chain()
    >>> chain.joint_names
    ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
    >>> chain.fk([0, 0, 0, 0, 0]).position.round(3).tolist()
    [0.391, -0.001, 0.246]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import mujoco
import numpy as np
import numpy.typing as npt

from benchtop_sim.geometry import FloatArray, Pose, quat_to_matrix, readonly
from benchtop_sim.so101 import ARM_JOINTS, NUM_JOINTS
from benchtop_sim.units import CTRL_MIN, ctrl_to_lerobot, lerobot_to_ctrl

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "APPROACH_AXIS",
    "TCP_SITE",
    "KinematicChain",
    "arm_lerobot",
    "arm_radians",
    "so101_chain",
]

TCP_SITE: Final[str] = "gripperframe"
"""The SO-101 tool-centre-point site of the vendored model: between the fingertips, on the gripper body."""

APPROACH_AXIS: Final[tuple[float, float, float]] = (1.0, 0.0, 0.0)
"""The `gripperframe` axis that points out of the gripper between the fingertips (the approach direction).
Align it with `(0, 0, -1)` for a top-down grasp."""

_ARM_DOF: Final[int] = len(ARM_JOINTS)
_GRIPPER_OPEN: Final[float] = 100.0


@dataclass(frozen=True, slots=True)
class _Joint:
    index: int  # position of this joint in the chain's configuration vector
    axis: FloatArray  # unit axis in the body frame
    anchor: FloatArray  # point on the axis in the body frame
    ref: float  # joint angle at which the body sits at its modelled offset (MuJoCo qpos0)
    skew: FloatArray  # cross-product matrix of `axis`, for Rodrigues' formula
    skew2: FloatArray  # its square


@dataclass(frozen=True, slots=True)
class _Link:
    offset: FloatArray  # body origin in the parent frame
    rotation: FloatArray  # body orientation in the parent frame
    joints: tuple[_Joint, ...]


def _apply(rotation: FloatArray, vector: FloatArray) -> FloatArray:
    """Rotate vectors by a batch of rotation matrices: `(..., 3, 3)` times `(..., 3)`."""
    return np.asarray(np.einsum("...ij,...j->...i", rotation, vector), dtype=np.float64)


def _skew(axis: FloatArray) -> FloatArray:
    x, y, z = axis
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


_EYE3: Final[FloatArray] = np.eye(3)


def _axis_rotations(joint: _Joint, angles: FloatArray) -> FloatArray:
    """Rodrigues' formula for a batch of angles about the joint axis: shape `(..., 3, 3)`."""
    sin = np.sin(angles)[..., None, None]
    cos = np.cos(angles)[..., None, None]
    return np.asarray(_EYE3 + sin * joint.skew + (1.0 - cos) * joint.skew2, dtype=np.float64)


class KinematicChain:
    """A serial chain of hinge joints from the world to one site of a MuJoCo model.

    Build one with `KinematicChain.from_model` (or `so101_chain` for the SO-101 tool frame). The chain keeps
    only numbers copied from the model, so it is cheap to evaluate, safe to share between threads and
    independent of any simulation state.

    Attributes:
        site: Name of the site whose pose the chain computes.
        joint_names: Joints of the chain from the base outwards; configurations use this order.
        qpos_indices: Index of each joint in the model's `qpos`.
        dof_indices: Index of each joint in the model's `qvel` (and Jacobian columns).
        lower: Lower joint limits in radians (read-only; `-inf` for an unlimited joint).
        upper: Upper joint limits in radians (read-only; `+inf` for an unlimited joint).
    """

    def __init__(
        self,
        *,
        site: str,
        joint_names: Sequence[str],
        qpos_indices: Sequence[int],
        dof_indices: Sequence[int],
        lower: FloatArray,
        upper: FloatArray,
        links: Sequence[_Link],
        site_offset: FloatArray,
        site_rotation: FloatArray,
    ) -> None:
        self.site = site
        self.joint_names = tuple(joint_names)
        self.qpos_indices = tuple(qpos_indices)
        self.dof_indices = tuple(dof_indices)
        self.lower = readonly(np.array(lower, dtype=np.float64))
        self.upper = readonly(np.array(upper, dtype=np.float64))
        self._links = tuple(links)
        self._site_offset = site_offset
        self._site_rotation = site_rotation

    @classmethod
    def from_model(cls, model: mujoco.MjModel, site: str = TCP_SITE) -> KinematicChain:
        """Read the chain from the world body to `site` out of a compiled model.

        Args:
            model: A compiled MuJoCo model, for example `SceneSpec().build()`.
            site: Name of the end site.

        Returns:
            The chain, with joints ordered from the base outwards.

        Raises:
            ValueError: If the site does not exist, or a joint on the way is not a hinge (a free, ball or
                slide joint has no place in an arm chain; the site is probably on the wrong body).
        """
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        if site_id < 0:
            sites = sorted(model.site(i).name for i in range(model.nsite))
            raise ValueError(
                f"The model has no site named {site!r}. Sites in this model: {', '.join(sites)}."
            )
        bodies: list[int] = []
        body = int(model.site_bodyid[site_id])
        while body != 0:
            bodies.append(body)
            body = int(model.body_parentid[body])
        links: list[_Link] = []
        names: list[str] = []
        qpos: list[int] = []
        dofs: list[int] = []
        lower: list[float] = []
        upper: list[float] = []
        for body in reversed(bodies):
            joints: list[_Joint] = []
            start, count = int(model.body_jntadr[body]), int(model.body_jntnum[body])
            for jnt in range(start, start + count):
                if model.jnt_type[jnt] != mujoco.mjtJoint.mjJNT_HINGE:
                    raise ValueError(
                        f"Joint {model.joint(jnt).name!r} on body {model.body(body).name!r} is not a hinge, "
                        f"so it cannot be part of the arm chain to site {site!r}. Pick a site on the arm."
                    )
                adr = int(model.jnt_qposadr[jnt])
                axis = np.array(model.jnt_axis[jnt], dtype=np.float64)
                joints.append(
                    _Joint(
                        index=len(names),
                        axis=axis,
                        anchor=np.array(model.jnt_pos[jnt], dtype=np.float64),
                        ref=float(model.qpos0[adr]),
                        skew=_skew(axis),
                        skew2=_skew(axis) @ _skew(axis),
                    )
                )
                names.append(model.joint(jnt).name)
                qpos.append(adr)
                dofs.append(int(model.jnt_dofadr[jnt]))
                limited = bool(model.jnt_limited[jnt])
                lower.append(float(model.jnt_range[jnt][0]) if limited else -math.inf)
                upper.append(float(model.jnt_range[jnt][1]) if limited else math.inf)
            links.append(
                _Link(
                    offset=np.array(model.body_pos[body], dtype=np.float64),
                    rotation=quat_to_matrix(model.body_quat[body]),
                    joints=tuple(joints),
                )
            )
        return cls(
            site=site,
            joint_names=names,
            qpos_indices=qpos,
            dof_indices=dofs,
            lower=np.array(lower),
            upper=np.array(upper),
            links=links,
            site_offset=np.array(model.site_pos[site_id], dtype=np.float64),
            site_rotation=quat_to_matrix(model.site_quat[site_id]),
        )

    @property
    def base_position(self) -> FloatArray:
        """World position of the chain's first body (the arm base), metres (a copy)."""
        return self._links[0].offset.copy() if self._links else np.zeros(3)

    @property
    def dof(self) -> int:
        """Number of joints in the chain."""
        return len(self.joint_names)

    def _configuration(self, q: npt.ArrayLike) -> FloatArray:
        array = np.asarray(q, dtype=np.float64)
        if array.ndim == 0 or array.shape[-1] != self.dof:
            raise ValueError(
                f"A configuration of this chain needs {self.dof} joint angles in radians on its last axis "
                f"({', '.join(self.joint_names)}); got shape {array.shape}."
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("A configuration contains NaN or infinity; joint angles must be finite radians.")
        return array

    def _forward(self, q: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Site positions `(..., 3)` and rotations `(..., 3, 3)` for a batch of configurations."""
        batch = q.shape[:-1]
        rotation = np.broadcast_to(_EYE3, (*batch, 3, 3)).copy()
        position = np.zeros((*batch, 3))
        for link in self._links:
            position = position + rotation @ link.offset
            rotation = rotation @ link.rotation
            for joint in link.joints:
                turn = _axis_rotations(joint, q[..., joint.index] - joint.ref)
                position = position + _apply(rotation, joint.anchor - _apply(turn, joint.anchor))
                rotation = rotation @ turn
        return position + rotation @ self._site_offset, rotation @ self._site_rotation

    def _forward_one(self, q: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """One configuration, unbatched (faster): site position, rotation, joint world axes and anchors."""
        rotation: FloatArray = _EYE3
        position: FloatArray = np.zeros(3)
        axes = np.empty((self.dof, 3))
        anchors = np.empty((self.dof, 3))
        for link in self._links:
            position = position + rotation @ link.offset
            rotation = rotation @ link.rotation
            for joint in link.joints:
                axes[joint.index] = rotation @ joint.axis
                anchors[joint.index] = position + rotation @ joint.anchor
                angle = float(q[joint.index]) - joint.ref
                turn = _EYE3 + math.sin(angle) * joint.skew + (1.0 - math.cos(angle)) * joint.skew2
                position = position + rotation @ (joint.anchor - turn @ joint.anchor)
                rotation = rotation @ turn
        return position + rotation @ self._site_offset, rotation @ self._site_rotation, axes, anchors

    def fk(self, q: npt.ArrayLike) -> Pose:
        """Return the site's pose for one configuration.

        Args:
            q: Joint angles in radians, shape `(dof,)`.

        Returns:
            The site pose in the world frame.

        Raises:
            ValueError: If `q` has the wrong length or is not finite.
        """
        array = self._configuration(q)
        if array.ndim != 1:
            raise ValueError(
                f"`fk` takes one configuration of shape ({self.dof},); use `fk_batch` for {array.shape}."
            )
        position, rotation, _, _ = self._forward_one(array)
        return Pose(position, rotation)

    def fk_batch(self, q: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Return site positions and rotations for a batch of configurations, vectorised.

        Args:
            q: Joint angles in radians, shape `(..., dof)`.

        Returns:
            Positions of shape `(..., 3)` and rotation matrices of shape `(..., 3, 3)`.

        Raises:
            ValueError: If the last axis of `q` has the wrong length or `q` is not finite.
        """
        return self._forward(self._configuration(q))

    def jacobian(self, q: npt.ArrayLike) -> FloatArray:
        """Return the site's geometric Jacobian in the world frame.

        Rows 0 to 2 map joint velocities to the site's linear velocity, rows 3 to 5 to its angular velocity,
        the same layout and frame as `mujoco.mj_jacSite` restricted to the chain's columns.

        Args:
            q: Joint angles in radians, shape `(dof,)`.

        Returns:
            An array of shape `(6, dof)`.

        Raises:
            ValueError: If `q` has the wrong shape or is not finite.
        """
        array = self._configuration(q)
        if array.ndim != 1:
            raise ValueError(f"`jacobian` takes one configuration of shape ({self.dof},); got {array.shape}.")
        return self.pose_and_jacobian(array)[2]

    def pose_and_jacobian(self, q: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return the site position, rotation and Jacobian in one pass, without validating `q`.

        This is the inner loop of the IK solvers: `q` must already be a finite `float64` array of shape
        `(dof,)`. Prefer `fk` and `jacobian` everywhere else.

        Args:
            q: Joint angles in radians, shape `(dof,)`, finite.

        Returns:
            Position `(3,)`, rotation `(3, 3)` and the world-frame Jacobian `(6, dof)`.
        """
        position, rotation, axes, anchors = self._forward_one(q)
        jac = np.empty((6, self.dof))
        jac[:3] = np.cross(axes, position - anchors).T
        jac[3:] = axes.T
        return position, rotation, jac

    def site_pose(self, q: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return the site position and rotation without validating `q` (see `pose_and_jacobian`)."""
        position, rotation, _, _ = self._forward_one(q)
        return position, rotation

    def clip(self, q: npt.ArrayLike) -> FloatArray:
        """Return `q` clipped to the joint limits (a copy)."""
        return np.clip(self._configuration(q), self.lower, self.upper)

    def within_limits(self, q: npt.ArrayLike, tolerance: float = 1e-9) -> bool:
        """Return whether every joint angle of `q` lies inside its limits (up to `tolerance` radians)."""
        array = self._configuration(q)
        return bool(np.all(array >= self.lower - tolerance) and np.all(array <= self.upper + tolerance))

    def random_configurations(self, rng: np.random.Generator, count: int) -> FloatArray:
        """Draw configurations uniformly inside the joint limits.

        Args:
            rng: The generator to draw from (derive it from an explicit seed).
            count: How many configurations to draw.

        Returns:
            An array of shape `(count, dof)` in radians.

        Raises:
            ValueError: If `count` is negative or a joint of the chain has no limits.
        """
        if count < 0:
            raise ValueError(f"`count` must be zero or more, got {count}.")
        if not (np.all(np.isfinite(self.lower)) and np.all(np.isfinite(self.upper))):
            raise ValueError("Uniform sampling needs every joint of the chain to have limits.")
        return rng.uniform(self.lower, self.upper, size=(count, self.dof))

    def __repr__(self) -> str:
        return f"KinematicChain(site={self.site!r}, joints={self.joint_names!r})"


def so101_chain(model: mujoco.MjModel | None = None) -> KinematicChain:
    """Return the chain from the world to the SO-101 tool-centre point.

    Args:
        model: A compiled scene or stand-alone arm. `None` builds the default scene (`SceneSpec()`), whose arm
            base sits at the world origin. Pass the environment's model when the mount pose differs.

    Returns:
        The chain over the five arm joints in `ARM_JOINTS` order.

    Raises:
        ValueError: If the model's chain to `gripperframe` is not the five SO-101 arm joints.
    """
    if model is None:
        from benchtop_sim.scene import SceneSpec  # noqa: PLC0415 - the scene builder is only needed here

        model = SceneSpec().build()
    chain = KinematicChain.from_model(model, TCP_SITE)
    if chain.joint_names != ARM_JOINTS:
        raise ValueError(
            f"The chain to {TCP_SITE!r} has joints {chain.joint_names}, not the SO-101 arm joints "
            f"{ARM_JOINTS}. Is this model built from the vendored SO-101?"
        )
    return chain


def arm_radians(values: npt.ArrayLike) -> FloatArray:
    """Convert six LeRobot joint values (degrees, gripper 0 to 100) to the five arm angles in radians.

    The conversion is `benchtop_sim.units.lerobot_to_ctrl`, so out-of-range values are clipped to the limits.

    Args:
        values: Shape `(..., 6)` in LeRobot units, for example an observation's `agent_pos`.

    Returns:
        Shape `(..., 5)`: the arm joints in radians.
    """
    return lerobot_to_ctrl(values)[..., :_ARM_DOF]


def arm_lerobot(q: npt.ArrayLike, gripper: float) -> FloatArray:
    """Convert five arm angles in radians plus a gripper opening to a six-value LeRobot action.

    Args:
        q: Shape `(5,)`: arm joint angles in radians, in `ARM_JOINTS` order.
        gripper: Gripper opening in LeRobot units, 0 (closed) to 100 (open).

    Returns:
        Shape `(6,)`: degrees for the arm joints and the gripper opening, ready for `env.step`.

    Raises:
        ValueError: If `q` is not five finite values or `gripper` is outside 0 to 100.

    Examples:
        >>> arm_lerobot([0.0, -math.pi / 3, math.pi / 3, 0.0, 0.0], gripper=30).round(6).tolist()
        [0.0, -60.0, 60.0, 0.0, 0.0, 30.0]
    """
    arm = np.asarray(q, dtype=np.float64)
    if arm.shape != (_ARM_DOF,):
        raise ValueError(
            f"`q` must hold the {_ARM_DOF} arm angles in radians ({', '.join(ARM_JOINTS)}); got {arm.shape}."
        )
    if not (math.isfinite(gripper) and 0.0 <= gripper <= _GRIPPER_OPEN):
        raise ValueError(f"`gripper` is an opening from 0 (closed) to 100 (open); got {gripper!r}.")
    action = ctrl_to_lerobot(np.append(arm, CTRL_MIN[NUM_JOINTS - 1]))
    action[NUM_JOINTS - 1] = gripper
    return action
