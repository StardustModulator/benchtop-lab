# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Every example in the statistics docstrings and concept pages runs and prints what the page shows."""

import doctest
import re
from pathlib import Path
from types import ModuleType

import pytest

import benchtop_core.stats
from benchtop_core.stats import interpret, intervals, planning

CONCEPTS = Path(__file__).resolve().parents[4] / "docs" / "concepts"
PAGES = ["wilson-interval.md", "comparing-policies.md"]
PYCON_BLOCK = re.compile(r"^```pycon\n(.*?)^```$", re.MULTILINE | re.DOTALL)
ANY_PYCON_FENCE = re.compile(r"^\s*```pycon", re.MULTILINE)


def _run(test: doctest.DocTest) -> None:
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
    output: list[str] = []
    runner.run(test, out=output.append)
    assert runner.failures == 0, "".join(output)


@pytest.mark.parametrize("page", PAGES)
def test_concept_page_examples_print_what_the_page_shows(page: str) -> None:
    text = (CONCEPTS / page).read_text(encoding="utf-8")
    blocks = PYCON_BLOCK.findall(text)
    assert blocks, f"{page} has no pycon examples"
    # Blocks indented inside an admonition would be skipped by the pattern above; keep them at the margin.
    assert len(blocks) == len(ANY_PYCON_FENCE.findall(text)), f"{page} has a pycon block the test cannot see"
    parser = doctest.DocTestParser()
    test = parser.get_doctest("\n".join(blocks), {}, page, str(CONCEPTS / page), 0)
    assert test.examples
    _run(test)


@pytest.mark.parametrize("module", [benchtop_core.stats, intervals, planning, interpret])
def test_docstring_examples_run(module: ModuleType) -> None:
    tests = [test for test in doctest.DocTestFinder().find(module) if test.examples]
    assert tests, f"{module.__name__} has no docstring examples"
    for test in tests:
        _run(test)
