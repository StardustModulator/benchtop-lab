# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Your fk(), jacobian() and frames() against MuJoCo (chapters 2, 3 and 5).

Run from projects/p1_kinematics:  uv run pytest starter/tests -q
"""

import mujoco
import numpy as np
import pytest
from p1.kinematics import LOWER_DEG, MODEL, TCP_SITE, UPPER_DEG, fk, frames, jacobian

DATA = mujoco.MjData(MODEL)
SITE = MODEL.site(TCP_SITE).id
POSES = np.random.default_rng(2026).uniform(LOWER_DEG, UPPER_DEG, size=(50, 5))


def mujoco_site(q_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo's TCP position and rotation for the five arm angles."""
    DATA.qpos[:5] = np.radians(q_deg)
    mujoco.mj_kinematics(MODEL, DATA)
    return DATA.site_xpos[SITE].copy(), DATA.site_xmat[SITE].reshape(3, 3).copy()


@pytest.mark.parametrize(
    ("q_deg", "expected_mm"),
    [
        ([0, 0, 0, 0, 0], (391.4, -1.0, 246.3)),
        ([0, -60, 60, 35, 0], (257.9, -1.0, 120.8)),
        ([90, 0, 0, 0, 0], (37.9, -352.5, 246.3)),
    ],
    ids=["zero", "home", "pan 90"],
)
def test_fk_matches_chapter_1s_three_poses(q_deg: list[float], expected_mm: tuple[float, ...]) -> None:
    position = fk(np.array(q_deg, dtype=float))
    assert position.shape == (3,)
    np.testing.assert_allclose(position * 1000, expected_mm, atol=0.1)


def test_fk_is_within_1_mm_of_mujoco_on_random_poses() -> None:
    worst_mm = max(float(np.linalg.norm(fk(q) - mujoco_site(q)[0])) * 1000 for q in POSES)
    assert worst_mm < 1.0, f"fk() is {worst_mm:.3g} mm from MuJoCo at worst (Pass needs < 1 mm)"


def test_jacobian_matches_mujoco() -> None:
    for q in POSES[:20]:
        mujoco_site(q)
        mujoco.mj_comPos(MODEL, DATA)  # the Jacobian needs the frames mj_kinematics computed, plus these
        expected = np.zeros((3, MODEL.nv))
        mujoco.mj_jacSite(MODEL, DATA, expected, None, SITE)
        mine = jacobian(q)
        assert mine.shape == (3, 5)
        np.testing.assert_allclose(mine, expected[:, :5], atol=1e-6, err_msg="metres per radian?")


def test_frames_gives_the_tcp_transform_and_five_joint_frames() -> None:
    for q in POSES[:10]:
        tcp, joints = frames(q)
        position, rotation = mujoco_site(q)
        np.testing.assert_allclose(tcp[:3, 3], position, atol=1e-9)
        np.testing.assert_allclose(tcp[:3, :3], rotation, atol=1e-9)
        assert len(joints) == 5
        np.testing.assert_allclose(fk(q), tcp[:3, 3], atol=1e-12)


def test_fk_refuses_the_wrong_number_of_angles() -> None:
    with pytest.raises(ValueError, match="five"):
        fk(np.zeros(6))
