# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the licence of every package in `uv.lock` against the allowlist in `tools/license_policy.toml`.

The audit is driven by the lockfile, not by whatever happens to be installed: every locked package must
resolve to an SPDX licence expression, and that expression must be allowed (ADR-010, ADR-068) or covered by an
exception the owner has to decide on. A licence comes from, in order:

1. an entry in the policy's `[overrides]` table (for packages whose metadata is vague, missing, or that are
   not installed on this machine, such as the CUDA 12 wheels of the `cu` extra);
2. the installed distribution's `License-Expression` (PEP 639);
3. its `License` field, when that is an SPDX expression or a known alias ("Apache 2.0", "MIT License");
4. its trove classifiers, when they name exactly one licence ("License :: OSI Approved :: MIT License").

Anything else is unresolved and fails the audit. Policy entries that no longer match a locked package fail
too, so the policy cannot silently outlive the dependency it was written for.

Usage:
    uv run python tools/license_audit.py              # table of every package; exit 1 on any violation
    uv run python tools/license_audit.py --summary    # counts per licence, as in docs/project/audit.md

Run `uv sync --all-packages --all-groups` first so the metadata of every locked package is installed.
"""

from __future__ import annotations

import argparse
import fnmatch
import importlib.metadata
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

ROOT = Path(__file__).resolve().parents[1]
LOCKFILE = ROOT / "uv.lock"
POLICY = ROOT / "tools" / "license_policy.toml"

# Free-text `License` fields and classifiers seen in the wild, mapped to SPDX. Deliberately absent: bare "BSD"
# and "BSD License" (2- or 3-clause?), which need an override with the variant read from the licence file.
LICENSE_ALIASES: dict[str, str] = {
    "apache 2.0": "Apache-2.0",
    "apache 2.0 license": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "apache software license": "Apache-2.0",
    "bsd 2-clause license": "BSD-2-Clause",
    "bsd 3-clause license": "BSD-3-Clause",
    "isc license": "ISC",
    "isc license (iscl)": "ISC",
    "mit license": "MIT",
    "the mit license (mit)": "MIT",
    "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0",
    "python software foundation license": "PSF-2.0",
    "nvidia proprietary software": "LicenseRef-NVIDIA-Proprietary",
}
CLASSIFIER_PREFIX = "License :: "
TOKEN = re.compile(r"\s*(\(|\)|[A-Za-z0-9.+:-]+)")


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
        if item.upper() in {"AND", "OR", "WITH", ")"}:
            raise ExpressionError(f"expected a licence id in {text!r}, got {item!r}")
        if (following := peek()) is not None and following.upper() == "WITH":
            take()
            return Expr("with", operands=(Expr("id", item), Expr("id", take())))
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


@dataclass(frozen=True)
class OwnerException:
    """An owner-visible exception: listed packages may carry the listed non-allowed licences."""

    packages: tuple[str, ...]
    licenses: frozenset[str]
    decision: str
    reason: str


@dataclass(frozen=True)
class Override:
    """A licence fixed by hand for packages whose metadata is vague or not installed here."""

    pattern: str
    license: str
    evidence: str


@dataclass(frozen=True)
class Policy:
    """The allowlist, the licence ids we know to be refused, overrides and exceptions."""

    allowed: frozenset[str]
    allowed_exceptions: frozenset[str]
    refused: frozenset[str]
    overrides: tuple[Override, ...]
    exceptions: tuple[OwnerException, ...]
    first_party: frozenset[str]
    first_party_license: str

    def known(self, license_id: str) -> bool:
        """Whether an id is one the policy has an opinion on (allowed, refused, or a LicenseRef)."""
        return (
            license_id in self.allowed or license_id in self.refused or license_id.startswith("LicenseRef-")
        )


def load_policy(text: str) -> Policy:
    """Build a `Policy` from the TOML text of `tools/license_policy.toml`."""
    data = tomllib.loads(text)
    allow = data["allow"]
    return Policy(
        allowed=frozenset(allow["licenses"]),
        allowed_exceptions=frozenset(allow.get("exceptions", [])),
        refused=frozenset(data.get("refuse", {}).get("licenses", [])),
        overrides=tuple(
            Override(pattern=normalize(pattern), license=entry["license"], evidence=entry["evidence"])
            for pattern, entry in data.get("overrides", {}).items()
        ),
        exceptions=tuple(
            OwnerException(
                packages=tuple(normalize(name) for name in entry["packages"]),
                licenses=frozenset(entry["licenses"]),
                decision=entry["decision"],
                reason=entry["reason"],
            )
            for entry in data.get("exceptions", [])
        ),
        first_party=frozenset(normalize(name) for name in data["first-party"]["packages"]),
        first_party_license=data["first-party"]["license"],
    )


def normalize(name: str) -> str:
    """PEP 503 name normalisation (`Jinja2` → `jinja2`, `typing_extensions` → `typing-extensions`)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_packages(lock_text: str) -> dict[str, tuple[str, ...]]:
    """Map each package in `uv.lock` to its locked versions, leaving out the virtual workspace root."""
    packages: dict[str, set[str]] = {}
    for entry in tomllib.loads(lock_text).get("package", []):
        if "virtual" in entry.get("source", {}):
            continue
        packages.setdefault(normalize(entry["name"]), set()).add(str(entry.get("version", "")))
    return {name: tuple(sorted(versions)) for name, versions in sorted(packages.items())}


@dataclass(frozen=True)
class Declared:
    """The licence fields of one installed distribution."""

    expression: str | None = None
    license: str | None = None
    classifiers: tuple[str, ...] = ()


def installed_metadata() -> dict[str, Declared]:
    """Read the licence fields of every installed distribution (first one wins on duplicates)."""
    found: dict[str, Declared] = {}
    for dist in importlib.metadata.distributions():
        name = normalize(dist.metadata["Name"] or "")
        if not name or name in found:
            continue
        classifiers = tuple(
            value.removeprefix(CLASSIFIER_PREFIX)
            for value in dist.metadata.get_all("Classifier") or []
            if value.startswith(CLASSIFIER_PREFIX)
        )
        found[name] = Declared(
            expression=dist.metadata.get("License-Expression"),
            license=dist.metadata.get("License"),
            classifiers=classifiers,
        )
    return found


def _as_spdx(text: str | None, policy: Policy) -> str | None:
    """`text` as a validated SPDX expression of ids the policy knows, through the alias table if needed."""
    if not text or "\n" in text.strip():
        return None
    text = text.strip()
    alias = LICENSE_ALIASES.get(text.lower())
    if alias is not None:
        return alias
    try:
        expr = parse_expression(text)
    except ExpressionError:
        return None
    return text if all(policy.known(item) for item in license_ids(expr)) else None


def from_metadata(declared: Declared, policy: Policy) -> tuple[str, str] | None:
    """Resolve a distribution's own metadata to `(spdx_expression, source)`, or None when it is too vague."""
    for source, value in (("License-Expression", declared.expression), ("License", declared.license)):
        resolved = _as_spdx(value, policy)
        if resolved is not None:
            return resolved, source
    mapped = {LICENSE_ALIASES.get(item.split(" :: ")[-1].lower()) for item in declared.classifiers}
    if len(mapped) == 1 and None not in mapped:
        return next(iter(mapped)), "classifier"  # type: ignore[return-value]
    return None


@dataclass(frozen=True)
class Row:
    """The audit result for one locked package."""

    name: str
    versions: tuple[str, ...]
    license: str | None
    source: str
    status: str  # "allowed", "exception", "violation"
    note: str = ""


@dataclass
class Audit:
    """Every row, plus problems with the policy itself (stale or contradicting entries)."""

    rows: list[Row] = field(default_factory=list)
    policy_problems: list[str] = field(default_factory=list)

    @property
    def violations(self) -> list[Row]:
        """Rows that fail the allowlist and are not covered by an exception."""
        return [row for row in self.rows if row.status == "violation"]

    @property
    def ok(self) -> bool:
        """True when there is no violation and no policy problem."""
        return not self.violations and not self.policy_problems


def _override_for(name: str, policy: Policy) -> Override | None:
    matches = [item for item in policy.overrides if fnmatch.fnmatchcase(name, item.pattern)]
    return matches[0] if matches else None


def audit(locked: Mapping[str, tuple[str, ...]], installed: Mapping[str, Declared], policy: Policy) -> Audit:
    """Resolve and judge the licence of every locked package. Pure: all inputs are passed in."""
    result = Audit()
    used_overrides: set[str] = set()
    used_exceptions: set[int] = set()
    for name, versions in locked.items():
        override = _override_for(name, policy)
        declared = installed.get(name)
        metadata = from_metadata(declared, policy) if declared is not None else None
        if override is not None:
            used_overrides.add(override.pattern)
            license_text, source = override.license, "policy"
            if metadata is not None and metadata[1] != "classifier" and metadata[0] != override.license:
                result.policy_problems.append(
                    f"{name}: the policy says {override.license!r} but its {metadata[1]} says "
                    f"{metadata[0]!r}; "
                    "fix or remove the override in tools/license_policy.toml"
                )
        elif metadata is not None:
            license_text, source = metadata
        else:
            why = "not installed" if declared is None else "metadata names no single licence"
            fix = "run `uv sync --all-packages --all-groups` or add" if declared is None else "add"
            result.rows.append(
                Row(
                    name,
                    versions,
                    None,
                    "-",
                    "violation",
                    f"{why}; {fix} an override in tools/license_policy.toml",
                )
            )
            continue
        result.rows.append(_judge(name, versions, license_text, source, policy=policy, used=used_exceptions))
    for pattern in sorted({item.pattern for item in policy.overrides} - used_overrides):
        result.policy_problems.append(f"override {pattern!r} matches no package in uv.lock; remove it")
    for index, entry in enumerate(policy.exceptions):
        if index not in used_exceptions:
            result.policy_problems.append(
                f"exception for {', '.join(entry.packages)} ({entry.decision}) is no longer needed; remove it"
            )
    return result


def _judge(
    name: str, versions: tuple[str, ...], text: str, source: str, *, policy: Policy, used: set[int]
) -> Row:
    try:
        expr = parse_expression(text)
    except ExpressionError as error:
        return Row(name, versions, text, source, "violation", str(error))
    if name in policy.first_party:
        status = "allowed" if text == policy.first_party_license else "violation"
        note = "" if status == "allowed" else f"first-party packages must be {policy.first_party_license}"
        return Row(name, versions, text, source, status, note)
    blocked = blocking_ids(expr, policy.allowed, policy.allowed_exceptions)
    if not blocked:
        return Row(name, versions, text, source, "allowed")
    for index, entry in enumerate(policy.exceptions):
        if (
            any(fnmatch.fnmatchcase(name, pattern) for pattern in entry.packages)
            and blocked <= entry.licenses
        ):
            used.add(index)
            return Row(name, versions, text, source, "exception", entry.decision)
    return Row(
        name, versions, text, source, "violation", f"not on the allowlist: {', '.join(sorted(blocked))}"
    )


def summary(result: Audit) -> dict[str, list[str]]:
    """Package names grouped by resolved licence expression, most common first."""
    groups: dict[str, list[str]] = {}
    for row in result.rows:
        groups.setdefault(row.license or "unresolved", []).append(row.name)
    return dict(sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])))


def render_table(rows: Iterable[Row]) -> str:
    """A plain-text table of rows, one package per line."""
    lines = [f"{'package':32} {'status':10} {'source':18} licence"]
    for row in rows:
        extra = f"  ({row.note})" if row.note else ""
        lines.append(f"{row.name:32} {row.status:10} {row.source:18} {row.license or '-'}{extra}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--summary", action="store_true", help="print counts per licence as Markdown")
    parser.add_argument("--lock", type=Path, default=LOCKFILE, help="lockfile to audit (default: uv.lock)")
    parser.add_argument("--policy", type=Path, default=POLICY, help="policy file (default: %(default)s)")
    args = parser.parse_args(argv)
    policy = load_policy(args.policy.read_text(encoding="utf-8"))
    result = audit(locked_packages(args.lock.read_text(encoding="utf-8")), installed_metadata(), policy)
    if args.summary:
        print("| Licence (SPDX) | Packages | Names |\n| --- | ---: | --- |")
        for license_text, names in summary(result).items():
            print(f"| `{license_text}` | {len(names)} | {', '.join(names)} |")
    else:
        print(render_table(result.rows))
    counts = {status: sum(row.status == status for row in result.rows) for status in ("allowed", "exception")}
    print(
        f"\n{len(result.rows)} locked packages: {counts['allowed']} allowed, {counts['exception']} under an "
        f"owner exception, {len(result.violations)} violations, "
        f"{len(result.policy_problems)} policy problems."
    )
    for problem in result.policy_problems:
        print(f"policy problem: {problem}", file=sys.stderr)
    for row in result.violations:
        print(f"violation: {row.name} {row.license or ''}: {row.note}", file=sys.stderr)
    if not result.ok:
        print(
            "The dependency licence audit failed. Likely cause: a new or updated dependency whose licence is "
            "not on the allowlist or whose metadata is vague. Read its licence file, then add an override "
            "with evidence or ask the owner for an exception in tools/license_policy.toml, and rerun "
            "`make licenses`.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
