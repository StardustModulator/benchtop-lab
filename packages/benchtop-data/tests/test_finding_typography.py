# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Typography guard for dataset-doctor findings: a non-breaking space before units."""

import ast
import re
from pathlib import Path

import numpy as np
import numpy.typing as npt

from benchtop_data import DoctorDataset, run_checks
from benchtop_data.synthetic import replace_episode, synthetic_dataset


def _times(dataset: DoctorDataset, episode: int) -> npt.NDArray[np.float64]:
    timestamp = dataset.episodes[episode].timestamp
    assert timestamp is not None
    return timestamp.copy()


def test_no_plain_space_before_units_in_finding_text() -> None:
    dataset = synthetic_dataset(20, seed=7)
    for episode in (2, 9):
        stamps = _times(dataset, episode)
        stamps[40:] += 5 / 30
        dataset = replace_episode(dataset, episode, timestamp=stamps)
    report = run_checks(dataset)
    texts: list[str] = []
    for finding in report.findings:
        texts.extend([finding.title, finding.detail, finding.fix])
    pattern = re.compile(r"(\d|\))[ ](px|s|ms|fps)\b")
    bad = [text for text in texts if pattern.search(text)]
    assert not bad, bad
    assert any("\u00a0ms" in text for text in texts)


def _docstring_constants(tree: ast.AST) -> set[int]:
    result: set[int] = set()

    def visit(node: ast.AST) -> None:
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body:
            first = body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                result.add(id(first.value))
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return result


def test_checks_source_uses_non_breaking_space_before_units() -> None:
    checks_dir = Path(__file__).parent.parent / "src" / "benchtop_data" / "checks"
    files = sorted(checks_dir.glob("*.py"))
    assert len(files) >= 8
    nbsp_units = 0
    for path in files:
        source = path.read_text(encoding="utf-8")
        nbsp_units += len(re.findall(r"\\u00a0(px|s|ms|fps)\b", source))
        tree = ast.parse(source)
        docstrings = _docstring_constants(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                values = node.values
                for index, part in enumerate(values):
                    if (
                        isinstance(part, ast.Constant)
                        and isinstance(part.value, str)
                        and index > 0
                        and isinstance(values[index - 1], ast.FormattedValue)
                    ):
                        assert not re.match(r"^ (px|s|ms|fps)\b", part.value), (path, part.value)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                assert not re.search(r"\d (px|s|ms|fps)\b", node.value), (path, node.value)
    assert nbsp_units >= 20
