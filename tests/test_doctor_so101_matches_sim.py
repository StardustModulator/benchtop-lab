# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The doctor's SO-101 table agrees with the simulator (`benchtop_data` may not import `benchtop_sim`)."""

import benchtop_sim
from benchtop_data import so101


def test_joint_names_match() -> None:
    assert so101.JOINT_NAMES == benchtop_sim.JOINT_NAMES


def test_robot_type_is_recognised() -> None:
    assert so101.is_so101(str(benchtop_sim.LEROBOT_SIM["robot_type"]))


def test_every_doctor_range_contains_the_simulators_limits() -> None:
    for doctor, sim in zip(so101.JOINT_RANGES, benchtop_sim.JOINT_LIMITS, strict=True):
        assert doctor.name == f"{sim.name}.pos"
        assert doctor.unit == sim.unit
        assert doctor.low <= sim.lerobot_min
        assert doctor.high >= sim.lerobot_max
        # and no wider than rounding, except the wrist roll's full turn
        if sim.name != "wrist_roll":
            assert sim.lerobot_min - doctor.low < 0.011
            assert doctor.high - sim.lerobot_max < 0.011
