# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The active check's paths clear the table and the arm itself in the simulated SO-101 (official model)."""

from __future__ import annotations

import itertools

import mujoco
import numpy as np
import pytest

from benchtop_real.calib import REFERENCE_POSES, ramp
from benchtop_real.calib.rehearsal import REST_POSE
from benchtop_sim import SceneSpec
from benchtop_sim.builder import TABLE_GEOM
from benchtop_sim.constructed import set_arm
from benchtop_sim.contacts import ROBOT, resolve

CLEARANCE = 0.005
"""Metres between the arm and the table top at every waypoint (the folded rest pose sits about 9 mm above)."""


@pytest.fixture(scope="module")
def scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = SceneSpec().build()
    return model, mujoco.MjData(model)


def _clearance(model: mujoco.MjModel, data: mujoco.MjData, joints: tuple[float, ...]) -> float:
    set_arm(model, data, joints)
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TABLE_GEOM)
    robot = resolve(model, ROBOT)
    return min(float(mujoco.mj_geomDistance(model, data, int(g), table, 0.5, np.zeros(6))) for g in robot.ids)


def test_the_clearance_measure_sees_a_pose_through_the_table(
    scene: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    assert _clearance(*scene, (0.0, 100.0, 0.0, 0.0, 0.0, 50.0)) < 0


def test_every_path_of_the_active_check_clears_the_table(scene: tuple[mujoco.MjModel, mujoco.MjData]) -> None:
    sequence = [REST_POSE, *(pose.target for pose in REFERENCE_POSES), REST_POSE]
    for start, target in itertools.pairwise(sequence):
        for waypoint in [start, *ramp(start, target, 2.0)]:
            gap = _clearance(*scene, waypoint)
            assert gap >= CLEARANCE, f"{start} → {target}: {gap * 1000:.1f} mm at {waypoint}"
            model, data = scene
            robot = resolve(model, ROBOT)
            touching = [
                i
                for i in range(data.ncon)
                if data.contact[i].geom1 in robot and data.contact[i].geom2 in robot
            ]
            assert not touching, f"the arm touches itself at {waypoint}"
