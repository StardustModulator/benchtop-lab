# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Real-device checks (marker `hardware`): never run in CI, read-only, need two calibrated arms plugged in.

Run them on a machine with an SO-101 leader and follower:

```bash
BENCHTOP_FOLLOWER_PORT=/dev/ttyACM0 BENCHTOP_FOLLOWER_ID=my_follower \\
BENCHTOP_LEADER_PORT=/dev/ttyACM1 BENCHTOP_LEADER_ID=my_leader \\
uv run pytest -m hardware packages/benchtop-real
```

Nothing here moves an arm or writes to a motor.
"""

from __future__ import annotations

import os

import pytest

from benchtop_core.compat import SO101_MOTORS, connect_so101

pytestmark = pytest.mark.hardware


def _arm_settings(role: str) -> tuple[str, str]:
    port = os.environ.get(f"BENCHTOP_{role.upper()}_PORT")
    arm_id = os.environ.get(f"BENCHTOP_{role.upper()}_ID")
    if not port or not arm_id:
        pytest.skip(f"set BENCHTOP_{role.upper()}_PORT and BENCHTOP_{role.upper()}_ID to test a real {role}")
    return port, arm_id


@pytest.mark.parametrize("role", ["follower", "leader"])
def test_real_arm_reads_plausible_positions_read_only(role: str) -> None:
    port, arm_id = _arm_settings(role)
    with connect_so101(role, port, arm_id) as arm:  # type: ignore[arg-type]
        assert not arm.allow_motion
        assert arm.calibration_matches(), "recalibrate with lerobot-calibrate"
        reading = arm.read_positions()
        assert list(reading) == [f"{motor}.pos" for motor in SO101_MOTORS]
        assert all(-180.0 <= value <= 180.0 for value in reading.values())
        assert 0.0 <= reading["gripper.pos"] <= 100.0
        assert set(arm.torque_enabled()) == set(SO101_MOTORS)
