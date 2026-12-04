# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""LeRobot policy plugins that ship with Benchtop Lab (ADR-007).

With `benchtop_core.compat`, this is the only package allowed to import `lerobot` and `torch`. Importing it is
cheap; each plugin (for example `benchtop_core.policies.mlp`) imports LeRobot and registers its policy type
with LeRobot only when it is imported itself.
"""
