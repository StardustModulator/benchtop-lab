# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Parse SPDX licence expressions and decide whether one is allowed (used by `tools/license_audit.py`).

Supports licence ids, `WITH` exceptions, `AND`, `OR` and parentheses, with AND binding tighter than OR as in
the SPDX specification. Pure functions only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TOKEN = re.compile(r"\s*(\(|\)|[A-Za-z0-9.+:-]+)")
OPERATORS = frozenset({"AND", "OR", "WITH"})


class ExpressionError(ValueError):
    """An SPDX licence expression that cannot be parsed."""


@dataclass(frozen=True)
class Expr:
    """A parsed SPDX expression: a licence id (`op == "id"`), `A WITH exc`, or an AND/OR of operands."""

    op: str
    value: str = ""
    operands: tuple[Expr, ...] = ()


def parse_expression(text: str) -> Expr:
    """Parse an SPDX licence expression (`MIT`, `Apache-2.0 OR BSD-2-Clause`, `A WITH B AND (C OR D)`).

    AND binds tighter than OR, as in the SPDX specification. Raises `ExpressionError` on malformed input.
    """
    pos = 0
    tokens: list[str] = []
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        match = TOKEN.match(text, pos)
        if match is None:
            raise ExpressionError(f"unexpected character in licence expression {text!r} at {pos}")
        tokens.append(match.group(1))
        pos = match.end()
    if not tokens:
        raise ExpressionError("empty licence expression")
    index = 0

    def peek() -> str | None:
        return tokens[index] if index < len(tokens) else None

    def take() -> str:
        nonlocal index
        if index >= len(tokens):
            raise ExpressionError(f"licence expression {text!r} ends too early")
        index += 1
        return tokens[index - 1]

    def operand() -> Expr:
        item = take()
        if item == "(":
            inner = disjunction()
            if take() != ")":
                raise ExpressionError(f"unbalanced parentheses in {text!r}")
            return inner
        if item.upper() in OPERATORS or item == ")":
            raise ExpressionError(f"expected a licence id in {text!r}, got {item!r}")
        if (following := peek()) is not None and following.upper() == "WITH":
            take()
            exception = take()
            if exception.upper() in OPERATORS or exception in {"(", ")"}:
                raise ExpressionError(
                    f"expected a licence exception after WITH in {text!r}, got {exception!r}"
                )
            return Expr("with", operands=(Expr("id", item), Expr("id", exception)))
        return Expr("id", item)

    def conjunction() -> Expr:
        parts = [operand()]
        while (token := peek()) is not None and token.upper() == "AND":
            take()
            parts.append(operand())
        return parts[0] if len(parts) == 1 else Expr("and", operands=tuple(parts))

    def disjunction() -> Expr:
        parts = [conjunction()]
        while (token := peek()) is not None and token.upper() == "OR":
            take()
            parts.append(conjunction())
        return parts[0] if len(parts) == 1 else Expr("or", operands=tuple(parts))

    expr = disjunction()
    if index != len(tokens):
        raise ExpressionError(f"unexpected {tokens[index]!r} in licence expression {text!r}")
    return expr


def license_ids(expr: Expr) -> set[str]:
    """Every licence id an expression mentions (exceptions after WITH are not licences and are left out)."""
    if expr.op == "id":
        return {expr.value}
    if expr.op == "with":
        return {expr.operands[0].value}
    return set().union(*(license_ids(part) for part in expr.operands))


def blocking_ids(expr: Expr, allowed: frozenset[str], exceptions: frozenset[str]) -> set[str]:
    """The licence ids that stop `expr` from being allowed; empty when it is allowed.

    For `A OR B` the least blocked branch wins, so this returns the smallest blocking set among the branches.
    To ask whether an owner exception covers a package, call it again with the excepted ids added to
    `allowed`, so an exception for either branch of an OR is found.
    """
    if expr.op == "id":
        return set() if expr.value in allowed else {expr.value}
    if expr.op == "with":
        base, exception = expr.operands
        blocked = blocking_ids(base, allowed, exceptions)
        return blocked if exception.value in exceptions else blocked | {f"WITH {exception.value}"}
    branches = [blocking_ids(part, allowed, exceptions) for part in expr.operands]
    if expr.op == "and":
        return set().union(*branches)
    return min(branches, key=len)
