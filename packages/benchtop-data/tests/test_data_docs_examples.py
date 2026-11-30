# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The examples on the dataset-doctor reference page and in docstrings run and print what they show."""

import doctest
import re
from pathlib import Path

import pytest

import benchtop_data.registry
from benchtop_data import REGISTRY, DoctorConfig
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


def test_thresholds_and_weights_on_the_page_match_the_code() -> None:
    """Review S31: every `group.name = value` on the page is the default in `DoctorConfig`."""
    text = PAGE.read_text(encoding="utf-8")
    stated = re.findall(r"`(\w+)\.(\w+)` =\s+(\N{MINUS SIGN}?[\d.]+)(%?)", text)
    config = DoctorConfig()
    assert {(group, name) for group, name, _, _ in stated} == {
        (group, name)
        for group in type(config).model_fields
        for name in type(getattr(config, group)).model_fields
    }, "every threshold is documented, and only real ones"
    for group, name, value, percent in stated:
        number = float(value.replace("\N{MINUS SIGN}", "-")) / (100 if percent else 1)
        assert getattr(getattr(config, group), name) == pytest.approx(number), f"{group}.{name}"
    weights = {check.id: check.weight for check in REGISTRY}
    assert f"(D1 and D5: {weights['D1']}, D2: {weights['D2']}, D3 and D4: {weights['D3']})" in text
    assert weights["D1"] == weights["D5"]
    assert weights["D3"] == weights["D4"]
