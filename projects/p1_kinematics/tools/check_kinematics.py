# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P1's checker: measure your fk() and ik() against MuJoCo and write checks.json (lesson chapter 6).

Run it from the project folder, projects/p1_kinematics:

    uv run python tools/check_kinematics.py                      # measures starter/p1, writes checks.json
    uv run python tools/check_kinematics.py --package-dir solution --out outputs/solution-checks.json

It compares fk() with MuJoCo on 1,000 random configurations and solves 200 reachable targets with ik(), on
the protocol P1's thresholds were calibrated on. The work is done by benchtop_lab.checkers.p1_kinematics.
"""

import sys
from pathlib import Path

from benchtop_lab.checkers.p1_kinematics import main

if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parents[1]))
