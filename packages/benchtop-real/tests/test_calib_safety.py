# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The active check's paths clear the table and the arm itself in the simulated SO-101 (official model)."""

from __future__ import annotations

import itertools

import mujoco
import numpy as np
import pytest

from benchtop_real.calib import REFERENCE_POSES, ramp
from benchtop_real.calib.procedure import FOLDED_ELBOW_MIN, FOLDED_LIFT_MAX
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


def _touches_itself(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    robot = resolve(model, ROBOT)
    return any(data.contact[i].geom1 in robot and data.contact[i].geom2 in robot for i in range(data.ncon))


@pytest.mark.slow  # ~6 s: about a hundred starts, eight paths each
def test_every_folded_start_reaches_the_first_pose_and_every_pose_parks_back(
    scene: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """The active check starts only from a folded follower (`FOLDED_LIFT_MAX`, `FOLDED_ELBOW_MIN`); from every
    folded start the arm can physically rest in, the way to the first pose and the park back from each pose
    keep `CLEARANCE` from the table."""
    model, data = scene
    starts = []
    for pan, lift, elbow, flex, roll, gripper in itertools.product(
        (-90.0, 0.0, 90.0),
        (-100.0, -80.0, FOLDED_LIFT_MAX),
        (FOLDED_ELBOW_MIN, 80.0, 96.0),
        (-90.0, -45.0, 0.0, 40.0, 80.0),
        (-150.0, 0.0),
        (0.0, 100.0),
    ):
        start = (pan, lift, elbow, flex, roll, gripper)
        if _clearance(model, data, start) >= 0.002 and not _touches_itself(model, data):
            starts.append(start)  # a pose the real arm can rest in
    assert len(starts) >= 50
    for start in starts:
        paths = [(start, REFERENCE_POSES[0].target)] + [(pose.target, start) for pose in REFERENCE_POSES]
        for begin, end in paths:
            for waypoint in ramp(begin, end, 3.0):
                gap = _clearance(model, data, waypoint)
                assert gap >= CLEARANCE, f"{begin} → {end}: {gap * 1000:.1f} mm at {waypoint}"


def test_a_park_from_anywhere_along_a_path_clears_the_table(
    scene: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """Ctrl-C mid-drive parks from the last goal sent, a point partway along a path."""
    model, data = scene
    sequence = [REST_POSE, *(pose.target for pose in REFERENCE_POSES)]
    for begin, end in itertools.pairwise(sequence):
        for stop in ramp(begin, end, 5.0):
            for waypoint in ramp(stop, REST_POSE, 3.0):
                gap = _clearance(model, data, waypoint)
                assert gap >= CLEARANCE, f"park from {stop}: {gap * 1000:.1f} mm at {waypoint}"
