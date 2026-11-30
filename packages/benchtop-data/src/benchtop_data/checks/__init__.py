# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The doctor's checks (PLAN §8), registered in `benchtop_data.registry.REGISTRY` when imported."""

from benchtop_data.checks.idle import IdleCheck
from benchtop_data.checks.joints import JointCheck
from benchtop_data.checks.lengths import LengthCheck
from benchtop_data.checks.schema import SchemaCheck
from benchtop_data.checks.timing import TimingCheck
from benchtop_data.registry import REGISTRY

__all__ = ["IdleCheck", "JointCheck", "LengthCheck", "SchemaCheck", "TimingCheck"]

for _check in (SchemaCheck(), TimingCheck(), LengthCheck(), IdleCheck(), JointCheck()):
    if _check.id not in REGISTRY:
        REGISTRY.add(_check)
