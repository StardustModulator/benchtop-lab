# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/spdx_expr.py: SPDX licence expressions and the allowlist verdict on one."""

from __future__ import annotations

import pytest

from spdx_expr import Expr, ExpressionError, blocking_ids, license_ids, parse_expression

ALLOWED = frozenset({"Apache-2.0", "MIT"})
LLVM = frozenset({"LLVM-exception"})


def test_parse_single_id() -> None:
    assert parse_expression("MIT") == Expr("id", "MIT")


def test_and_binds_tighter_than_or() -> None:
    expr = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert expr.op == "or"
    assert expr.operands[0] == Expr("id", "MIT")
    assert expr.operands[1].op == "and"


def test_parentheses_and_with() -> None:
    expr = parse_expression("(Apache-2.0 WITH LLVM-exception OR MIT) AND Zlib")
    assert expr.op == "and"
    assert expr.operands[0].op == "or"
    assert expr.operands[0].operands[0] == Expr(
        "with", operands=(Expr("id", "Apache-2.0"), Expr("id", "LLVM-exception"))
    )
    assert license_ids(expr) == {"Apache-2.0", "MIT", "Zlib"}


def test_operators_are_case_insensitive() -> None:
    assert parse_expression("MIT or Apache-2.0").op == "or"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "MIT AND",
        "(MIT",
        "MIT)",
        "AND MIT",
        "MIT / BSD",
        "MIT MIT",
        "MIT WITH",
        "MIT WITH AND",
        "MIT WITH (",
        "MIT WITH )",
    ],
)
def test_malformed_expressions_raise(text: str) -> None:
    with pytest.raises(ExpressionError):
        parse_expression(text)


def test_or_is_allowed_when_one_branch_is() -> None:
    assert blocking_ids(parse_expression("GPL-3.0-only OR MIT"), ALLOWED, LLVM) == set()


def test_or_of_two_blocked_branches_reports_the_smaller() -> None:
    expr = parse_expression("(GPL-3.0-only AND LGPL-3.0-only) OR LicenseRef-X")
    assert blocking_ids(expr, ALLOWED, LLVM) == {"LicenseRef-X"}


def test_and_blocks_on_any_refused_part() -> None:
    assert blocking_ids(parse_expression("MIT AND GPL-3.0-only"), ALLOWED, LLVM) == {"GPL-3.0-only"}


def test_unknown_with_exception_blocks() -> None:
    assert blocking_ids(parse_expression("Apache-2.0 WITH Odd-exception"), ALLOWED, LLVM) == {
        "WITH Odd-exception"
    }
    assert blocking_ids(parse_expression("Apache-2.0 WITH LLVM-exception"), ALLOWED, LLVM) == set()
