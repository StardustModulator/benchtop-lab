# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The examples on the dataset-doctor reference page and in docstrings run and print what they show."""

import doctest
import re
from pathlib import Path

import benchtop_data.registry
from benchtop_data import REGISTRY
from benchtop_data.registry import DOCS_URL

PAGE = Path(__file__).resolve().parents[3] / "docs" / "reference" / "dataset-doctor.md"
PYCON_BLOCK = re.compile(r"^```pycon\n(.*?)^```$", re.MULTILINE | re.DOTALL)
ANY_PYCON_FENCE = re.compile(r"^\s*```pycon", re.MULTILINE)


def _run(test: doctest.DocTest) -> None:
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
    output: list[str] = []
    runner.run(test, out=output.append)
    assert runner.failures == 0, "".join(output)


def test_page_examples_print_what_the_page_shows() -> None:
    text = PAGE.read_text(encoding="utf-8")
    blocks = PYCON_BLOCK.findall(text)
    assert blocks
    assert len(blocks) == len(ANY_PYCON_FENCE.findall(text)), (
        "a pycon block is indented where the test cannot see"
    )
    test = doctest.DocTestParser().get_doctest("\n".join(blocks), {}, PAGE.name, str(PAGE), 0)
    assert test.examples
    _run(test)


def test_docstring_examples_run() -> None:
    tests = [t for t in doctest.DocTestFinder().find(benchtop_data.registry) if t.examples]
    assert tests
    for test in tests:
        _run(test)


def test_every_check_has_a_section_with_its_anchor() -> None:
    """Findings link to `DOCS_URL#d1`, so the page must have a heading with that id for every check."""
    text = PAGE.read_text(encoding="utf-8")
    assert DOCS_URL.endswith("/reference/dataset-doctor/")
    for check in REGISTRY:
        heading = f"## {check.id} · {check.title} {{ #{check.id.lower()} }}"
        assert heading in text, f"missing section: {heading}"
