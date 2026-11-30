# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Forward kinematics and Jacobians agree with MuJoCo; poses, conversions and errors behave."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchtop_sim import SceneSpec
from benchtop_sim.geometry import FloatArray, Pose, rotation_angle, rotation_log
from benchtop_sim.kinematics import (
    APPROACH_AXIS,
    TCP_SITE,
    KinematicChain,
    arm_lerobot,
    arm_radians,
    so101_chain,
)
from benchtop_sim.scene import ObjectSpec, RobotSpec
from benchtop_sim.so101 import ARM_JOINTS, HOME, JOINT_LIMITS, so101_model_path

deterministic = settings(derandomize=True, max_examples=200, deadline=None)

MOUNTED = SceneSpec(robot=RobotSpec(mount_pos=(0.1, -0.2, 0.05), mount_yaw_deg=37.0))


def _mujoco_site(model: mujoco.MjModel, q: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    data = mujoco.MjData(model)
    data.qpos[:5] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    site = model.site(TCP_SITE).id
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site)
    rotation = data.site_xmat[site].reshape(3, 3).copy()
    return data.site_xpos[site].copy(), rotation, np.vstack((jacp, jacr))[:, :5]


@pytest.mark.parametrize("scene", [SceneSpec(), MOUNTED], ids=["default-mount", "moved-and-yawed-mount"])
def test_fk_matches_mujoco_on_1000_random_configurations(scene: SceneSpec) -> None:
    model = scene.build()
    chain = so101_chain(model)
    q = chain.random_configurations(np.random.default_rng(17), 1000)
    positions, rotations = chain.fk_batch(q)
    worst_position = worst_rotation = 0.0
    for qi, position, rotation in zip(q, positions, rotations, strict=True):
        expected_position, expected_rotation, _ = _mujoco_site(model, qi)
        worst_position = max(worst_position, float(np.linalg.norm(position - expected_position)))
        worst_rotation = max(worst_rotation, rotation_angle(rotation, expected_rotation))
    assert worst_position < 1e-9  # acceptance: < 1 mm; in practice exact to rounding
    assert worst_rotation < 1e-9


@pytest.mark.parametrize("scene", [SceneSpec(), MOUNTED], ids=["default-mount", "moved-and-yawed-mount"])
def test_jacobian_matches_mj_jac_site(scene: SceneSpec) -> None:
    model = scene.build()
    chain = so101_chain(model)
    for q in chain.random_configurations(np.random.default_rng(3), 200):
        _, _, expected = _mujoco_site(model, q)
        np.testing.assert_allclose(chain.jacobian(q), expected, atol=1e-12)


def test_jacobian_matches_finite_differences_of_fk() -> None:
    chain = so101_chain()
    q = np.radians([20.0, -35.0, 50.0, 10.0, -70.0])
    jac = chain.jacobian(q)
    base = chain.fk(q)
    step = 1e-7
    for joint in range(chain.dof):
        moved = q.copy()
        moved[joint] += step
        pose = chain.fk(moved)
        np.testing.assert_allclose((pose.position - base.position) / step, jac[:3, joint], atol=1e-6)
        omega = rotation_log(pose.rotation @ base.rotation.T) / step
        np.testing.assert_allclose(omega, jac[3:, joint], atol=1e-6)


def test_batch_fk_equals_single_fk_and_keeps_batch_shape() -> None:
    chain = so101_chain()
    q = chain.random_configurations(np.random.default_rng(5), 12).reshape(3, 4, 5)
    positions, rotations = chain.fk_batch(q)
    assert positions.shape == (3, 4, 3)
    assert rotations.shape == (3, 4, 3, 3)
    pose = chain.fk(q[2, 1])
    np.testing.assert_allclose(positions[2, 1], pose.position, atol=1e-15)
    np.testing.assert_allclose(rotations[2, 1], pose.rotation, atol=1e-15)


def test_chain_reads_the_so101_joints_limits_and_mount() -> None:
    chain = so101_chain(MOUNTED.build())
    assert chain.joint_names == ARM_JOINTS
    assert chain.site == TCP_SITE
    assert chain.qpos_indices == (0, 1, 2, 3, 4)
    assert chain.dof_indices == (0, 1, 2, 3, 4)
    np.testing.assert_allclose(chain.lower, [limit.ctrl_min for limit in JOINT_LIMITS[:5]], atol=1e-5)
    np.testing.assert_allclose(chain.upper, [limit.ctrl_max for limit in JOINT_LIMITS[:5]], atol=1e-5)
    np.testing.assert_allclose(chain.base_position, (0.1, -0.2, 0.05), atol=1e-12)
    assert "gripperframe" in repr(chain)
    with pytest.raises(ValueError, match="read-only"):
        chain.lower[0] = 0.0


def test_default_chain_matches_the_stand_alone_arm_model() -> None:
    arm = so101_chain(mujoco.MjModel.from_xml_path(str(so101_model_path())))
    scene = so101_chain()
    for q in arm.random_configurations(np.random.default_rng(8), 50):
        assert arm.fk(q).distance_to(scene.fk(q))[0] < 1e-12


def test_chain_ignores_free_objects_in_the_scene() -> None:
    cube = ObjectSpec(name="cube", shape="box", size=(0.015, 0.015, 0.015), pos=(0.25, 0.0, 0.015))
    model = SceneSpec(objects=(cube,)).build()
    chain = so101_chain(model)
    assert chain.dof == 5
    q = np.radians([10.0, -20.0, 30.0, 40.0, 50.0])
    assert chain.fk(q).distance_to(so101_chain().fk(q))[0] < 1e-12


def test_approach_axis_points_from_the_wrist_to_the_fingertips() -> None:
    model = SceneSpec().build()
    data = mujoco.MjData(model)
    for q in so101_chain(model).random_configurations(np.random.default_rng(2), 20):
        data.qpos[:5] = q
        mujoco.mj_kinematics(model, data)
        site = model.site(TCP_SITE).id
        to_tips = data.site_xpos[site] - data.xpos[model.body("gripper").id]
        approach = data.site_xmat[site].reshape(3, 3) @ np.array(APPROACH_AXIS)
        cosine = float(approach @ to_tips / np.linalg.norm(to_tips))
        assert cosine > math.cos(math.radians(10.0))


def test_zero_pose_reaches_forward_along_plus_x() -> None:
    pose = so101_chain().fk(np.zeros(5))
    assert pose.position[0] > 0.35
    assert abs(pose.position[1]) < 0.01


@pytest.mark.parametrize(
    ("q", "match"),
    [
        (np.zeros(4), "needs 5 joint angles"),
        (np.zeros(6), "needs 5 joint angles"),
        (5.0, "needs 5 joint angles"),
        ([0.0, 0.0, math.nan, 0.0, 0.0], "NaN or infinity"),
        ([0.0, 0.0, math.inf, 0.0, 0.0], "NaN or infinity"),
    ],
)
def test_fk_refuses_bad_configurations(q: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        so101_chain().fk(q)  # type: ignore[arg-type]


def test_fk_and_jacobian_take_one_configuration_only() -> None:
    chain = so101_chain()
    with pytest.raises(ValueError, match="fk_batch"):
        chain.fk(np.zeros((2, 5)))
    with pytest.raises(ValueError, match="one configuration"):
        chain.jacobian(np.zeros((2, 5)))


def test_unknown_site_lists_the_sites() -> None:
    with pytest.raises(ValueError, match=r"no site named 'nope'.*gripperframe"):
        KinematicChain.from_model(SceneSpec().build(), "nope")


SLIDER = """
<mujoco>
  <worldbody>
    <body name="cart">
      <joint name="rail" type="slide" axis="1 0 0"/>
      <geom size="0.01"/>
      <body name="link" pos="0 0 0.1">
        <joint name="hinge" axis="0 1 0"/>
        <geom size="0.01"/>
        <site name="tip" pos="0 0 0.1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

FREE_HINGE = """
<mujoco>
  <worldbody>
    <body name="link" pos="0 0 0.1">
      <joint name="spin" axis="0 0 1" ref="0.3"/>
      <geom size="0.01"/>
      <site name="gripperframe" pos="0.1 0 0"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_non_hinge_joints_are_refused() -> None:
    with pytest.raises(ValueError, match="'rail' on body 'cart' is not a hinge"):
        KinematicChain.from_model(mujoco.MjModel.from_xml_string(SLIDER), "tip")


def test_unlimited_joints_and_joint_ref_are_handled() -> None:
    model = mujoco.MjModel.from_xml_string(FREE_HINGE)
    chain = KinematicChain.from_model(model, "gripperframe")
    assert chain.lower[0] == -math.inf
    assert chain.upper[0] == math.inf
    with pytest.raises(ValueError, match="needs every joint of the chain to have limits"):
        chain.random_configurations(np.random.default_rng(0), 1)
    data = mujoco.MjData(model)
    data.qpos[0] = 1.1
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(chain.fk([1.1]).position, data.site_xpos[0], atol=1e-12)
    with pytest.raises(ValueError, match="not the SO-101 arm joints"):
        so101_chain(model)


def test_random_configurations_lie_inside_the_limits_and_follow_the_seed() -> None:
    chain = so101_chain()
    q = chain.random_configurations(np.random.default_rng(4), 500)
    assert q.shape == (500, 5)
    assert all(chain.within_limits(row) for row in q)
    np.testing.assert_array_equal(q, chain.random_configurations(np.random.default_rng(4), 500))
    assert chain.random_configurations(np.random.default_rng(4), 0).shape == (0, 5)
    with pytest.raises(ValueError, match="zero or more"):
        chain.random_configurations(np.random.default_rng(4), -1)


def test_clip_and_within_limits() -> None:
    chain = so101_chain()
    outside = chain.upper + 0.5
    assert not chain.within_limits(outside)
    clipped = chain.clip(outside)
    np.testing.assert_array_equal(clipped, chain.upper)
    assert chain.within_limits(clipped)
    assert chain.within_limits(chain.lower - 1e-12)


# --- Pose and rotation helpers -------------------------------------------------------------------------


def _rotation(axis: FloatArray, angle: float) -> FloatArray:
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis), angle)
    return Pose.from_quat(np.zeros(3), quat).rotation


axes = st.tuples(*[st.floats(-1.0, 1.0)] * 3).filter(lambda v: np.linalg.norm(v) > 0.1)


@deterministic
@given(axis=axes, angle=st.floats(0.0, math.pi - 1e-6))
def test_rotation_log_inverts_axis_angle(axis: tuple[float, float, float], angle: float) -> None:
    direction = np.array(axis) / np.linalg.norm(axis)
    vector = rotation_log(_rotation(direction, angle))
    np.testing.assert_allclose(vector, direction * angle, atol=1e-7)
    assert rotation_angle(np.eye(3), _rotation(direction, angle)) == pytest.approx(angle, abs=1e-7)


def test_rotation_log_at_half_a_turn_and_identity() -> None:
    assert np.linalg.norm(rotation_log(np.diag([1.0, -1.0, -1.0]))) == pytest.approx(math.pi)
    np.testing.assert_array_equal(rotation_log(np.eye(3)), np.zeros(3))


def test_pose_round_trips_and_is_read_only() -> None:
    pose = Pose.from_quat((0.1, 0.2, 0.3), (2.0, 0.0, 0.0, 2.0))  # normalised: 90 degrees about +z
    np.testing.assert_allclose(pose.rotation @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(pose.quat, np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2.0), atol=1e-12)
    flipped = Pose.from_quat((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0, -1.0))
    assert flipped.quat[0] > 0.0
    matrix = pose.matrix()
    np.testing.assert_allclose(matrix[:3, 3], (0.1, 0.2, 0.3))
    np.testing.assert_allclose(matrix[3], (0.0, 0.0, 0.0, 1.0))
    assert pose.distance_to(pose) == (0.0, 0.0)
    with pytest.raises(ValueError, match="read-only"):
        pose.position[0] = 1.0


@pytest.mark.parametrize(
    ("position", "rotation", "match"),
    [
        (np.zeros(2), np.eye(3), "shape"),
        (np.zeros(3), np.eye(4), "shape"),
        (np.array([0.0, math.nan, 0.0]), np.eye(3), "finite"),
        (np.zeros(3), 2.0 * np.eye(3), "orthonormal"),
        (np.zeros(3), np.diag([1.0, 1.0, -1.0]), "orthonormal"),
    ],
)
def test_pose_refuses_invalid_input(position: FloatArray, rotation: FloatArray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Pose(position, rotation)


@pytest.mark.parametrize("quat", [(0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (math.nan, 0.0, 0.0, 1.0)])
def test_from_quat_refuses_invalid_quaternions(quat: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="quaternion"):
        Pose.from_quat(np.zeros(3), quat)


# --- LeRobot unit helpers ------------------------------------------------------------------------------


def test_arm_radians_and_arm_lerobot_round_trip_home() -> None:
    q = arm_radians(HOME)
    np.testing.assert_allclose(q, np.radians(HOME[:5]))
    np.testing.assert_allclose(arm_lerobot(q, gripper=HOME[5]), HOME, atol=1e-9)
    batch = arm_radians(np.array([HOME, HOME]))
    assert batch.shape == (2, 5)


def test_arm_radians_clips_like_the_actuators() -> None:
    q = arm_radians([500.0, 0.0, 0.0, 0.0, 0.0, 50.0])
    assert q[0] == pytest.approx(JOINT_LIMITS[0].ctrl_max)


@pytest.mark.parametrize(
    ("q", "gripper", "match"),
    [
        (np.zeros(4), 50.0, "5 arm angles"),
        (np.zeros(5), -1.0, "0 \\(closed\\) to 100"),
        (np.zeros(5), 100.5, "0 \\(closed\\) to 100"),
        (np.zeros(5), math.nan, "0 \\(closed\\) to 100"),
        ([0.0, 0.0, math.nan, 0.0, 0.0], 50.0, "NaN or infinity"),
    ],
)
def test_arm_lerobot_refuses_bad_input(q: object, gripper: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        arm_lerobot(q, gripper)  # type: ignore[arg-type]


# Joint anchors away from the body origin, non-zero `ref`, two hinges on one body, rotated bodies and a
# rotated site: none of these occur in the SO-101, so this model guards the general chain reader.
TWISTED = """
<mujoco>
  <worldbody>
    <body name="base" pos="0.1 -0.2 0.3" quat="0.9 0.1 0.3 -0.2">
      <joint name="a" axis="0 0 1" pos="0.02 0.01 0" ref="0.4" range="-2 2"/>
      <geom size="0.01"/>
      <body name="arm" pos="0.15 0 0.05" euler="0.3 -0.2 0.7">
        <joint name="b" axis="0 1 0" pos="-0.03 0 0.02" range="-2 2"/>
        <joint name="c" axis="1 1 0" pos="0 0.04 0" ref="-0.7" range="-2 2"/>
        <geom size="0.01"/>
        <body name="tip" pos="0.12 0.02 -0.01" quat="0.5 0.5 0.5 0.5">
          <joint name="d" axis="0.3 -0.2 1" pos="0.01 0.01 0.01" range="-2 2"/>
          <geom size="0.01"/>
          <site name="tool" pos="0.05 -0.01 0.02" euler="0.1 0.9 -0.4"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_general_chains_match_mujoco() -> None:
    model = mujoco.MjModel.from_xml_string(TWISTED)
    chain = KinematicChain.from_model(model, "tool")
    assert chain.joint_names == ("a", "b", "c", "d")
    data = mujoco.MjData(model)
    site = model.site("tool").id
    for q in chain.random_configurations(np.random.default_rng(9), 100):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        pose = chain.fk(q)
        np.testing.assert_allclose(pose.position, data.site_xpos[site], atol=1e-12)
        np.testing.assert_allclose(pose.rotation, data.site_xmat[site].reshape(3, 3), atol=1e-12)
        jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        np.testing.assert_allclose(chain.jacobian(q), np.vstack((jacp, jacr)), atol=1e-12)
