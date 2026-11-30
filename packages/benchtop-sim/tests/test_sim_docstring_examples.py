# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `Examples:` blocks in benchtop_sim docstrings run and print what they claim."""

from __future__ import annotations

import doctest
import importlib
import pkgutil

import pytest

import benchtop_sim

# The EnvHub `env.py` template reads the `benchtop_export.json` beside it at import time, and that file exists
# only in an exported folder; it is tested from exported copies in `test_envhub_entry_point.py` (ADR-020).
TEMPLATES_RUN_ONLY_WHEN_EXPORTED = frozenset({"benchtop_sim.envhub.hub_env"})
ALL_MODULES = sorted(info.name for info in pkgutil.walk_packages(benchtop_sim.__path__, "benchtop_sim."))
MODULES = [name for name in ALL_MODULES if name not in TEMPLATES_RUN_ONLY_WHEN_EXPORTED]


def test_the_documented_modules_are_covered() -> None:
    assert {"benchtop_sim.scene", "benchtop_sim.units", "benchtop_sim.envhub"} <= set(MODULES)


def test_only_existing_templates_are_skipped() -> None:
    assert set(ALL_MODULES) >= TEMPLATES_RUN_ONLY_WHEN_EXPORTED


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples_run(name: str) -> None:
    result = doctest.testmod(importlib.import_module(name), optionflags=doctest.ELLIPSIS, verbose=False)
    assert result.failed == 0, f"{result.failed} docstring example(s) failed in {name}"
