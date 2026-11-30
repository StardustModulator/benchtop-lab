# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `Examples:` blocks in benchtop_sim docstrings run and print what they claim."""

from __future__ import annotations

import doctest
import importlib
import pkgutil

import pytest

import benchtop_sim

# `envhub.hub_env` is the `env.py` of an export: it reads the manifest beside it on import, so it runs
# only from an exported folder (tested there, in test_envhub_entry_point.py).
NOT_IMPORTABLE_IN_PLACE = {"benchtop_sim.envhub.hub_env"}
MODULES = sorted(
    info.name
    for info in pkgutil.walk_packages(benchtop_sim.__path__, "benchtop_sim.")
    if info.name not in NOT_IMPORTABLE_IN_PLACE
)


def test_the_documented_modules_are_covered() -> None:
    assert {"benchtop_sim.scene", "benchtop_sim.units"} <= set(MODULES)


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples_run(name: str) -> None:
    result = doctest.testmod(importlib.import_module(name), optionflags=doctest.ELLIPSIS, verbose=False)
    assert result.failed == 0, f"{result.failed} docstring example(s) failed in {name}"
