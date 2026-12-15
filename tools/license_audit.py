# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the licence of every package in `uv.lock` against the allowlist in `tools/license_policy.toml`.

The audit is driven by the lockfile, not by whatever happens to be installed: every locked package must
resolve to an SPDX licence expression, and that expression must be allowed (ADR-010, ADR-071) or covered by an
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
    uv run python tools/license_audit.py --summary    # the licence table in docs/project/audit.md

Run `uv sync --all-packages --all-groups` first so the metadata of every locked package is installed.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from spdx_expr import ExpressionError, blocking_ids, license_ids, parse_expression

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
    # The trove classifier carries no version; every package using it today is Apache-2.0 (checked in S68).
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
MAX_LICENSE_NAME = 100  # a longer `License` value is a pasted licence text, not a name
# `License` values that name no licence at all, so the classifiers decide (or an override must).
VAGUE_LICENSE_FIELDS = frozenset({"", "unknown", "bsd", "bsd license", "apache", "other/proprietary license"})
VAGUE_CLASSIFIERS = frozenset({"bsd license", "other/proprietary license", "osi approved"})
# Words that mark a copyleft or non-free licence wherever they appear in a package's own licence fields.
COPYLEFT = re.compile(
    r"\b(A?GPL|LGPL|SSPL|EUPL|BUSL|General Public License|Affero|Commons Clause|Non-?Commercial)",
    re.I,
)


@dataclass(frozen=True)
class OwnerException:
    """An owner-visible exception: listed packages may carry the listed non-allowed licences."""

    packages: tuple[str, ...]
    licenses: frozenset[str]
    decision: str
    reason: str


@dataclass(frozen=True)
class Override:
    """A licence fixed by hand for packages whose metadata is vague or not installed here (exact names)."""

    packages: tuple[str, ...]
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
            Override(
                packages=tuple(normalize(name) for name in entry["packages"]),
                license=entry["license"],
                evidence=entry["evidence"],
            )
            for entry in data.get("overrides", [])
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


@dataclass(frozen=True)
class Resolution:
    """What a distribution's own metadata says: an SPDX expression and its source, or why there is none."""

    expression: str | None
    source: str
    problem: str = ""


def _is_pasted_text(value: str) -> bool:
    """A `License` field holding a licence text rather than a name (NumPy, SciPy and pandas do this)."""
    return "\n" in value or value.lower().startswith("copyright") or len(value) > MAX_LICENSE_NAME


def _spdx_or_alias(text: str, policy: Policy) -> tuple[str | None, str]:
    """`text` as an SPDX expression of ids the policy knows (through the alias table), or why not."""
    alias = LICENSE_ALIASES.get(text.lower())
    if alias is not None:
        return alias, ""
    try:
        expr = parse_expression(text)
    except ExpressionError as error:
        return None, str(error)
    unknown = sorted(item for item in license_ids(expr) if not policy.known(item))
    if unknown:
        return None, f"{text!r} names licence ids the policy does not know: {', '.join(unknown)}"
    return text, ""


def from_metadata(declared: Declared, policy: Policy) -> Resolution:
    """Resolve a distribution's own metadata, never skipping a field that says something unrecognised.

    A `License-Expression` (PEP 639) is authoritative: if present it must parse to known ids. A `License`
    field that names something (not empty, `UNKNOWN`, a bare "BSD", a pasted licence text) must be SPDX or a
    known alias. Only then do the classifiers decide, and only when all map to one licence.
    """
    expression = (declared.expression or "").strip()
    if expression:
        resolved, why = _spdx_or_alias(expression, policy)
        return Resolution(resolved, "License-Expression", why and f"License-Expression {why}")
    field_value = (declared.license or "").strip()
    if field_value.lower() not in VAGUE_LICENSE_FIELDS and not _is_pasted_text(field_value):
        resolved, why = _spdx_or_alias(field_value, policy)
        return Resolution(resolved, "License", why and f"License field {why}")
    names = [item.split(" :: ")[-1] for item in declared.classifiers]
    if any(name.lower() in VAGUE_CLASSIFIERS for name in names):
        return Resolution(None, "classifier", f"a classifier names no single licence: {names}")
    mapped = {LICENSE_ALIASES.get(name.lower()) for name in names}
    if None in mapped:
        unknown = [name for name in names if name.lower() not in LICENSE_ALIASES]
        return Resolution(None, "classifier", f"unrecognised licence classifier: {', '.join(unknown)}")
    if len(mapped) == 1:
        return Resolution(next(iter(mapped)), "classifier")
    return Resolution(
        None, "-", "metadata names no single licence" if not mapped else f"classifiers disagree: {names}"
    )


def copyleft_signals(declared: Declared, policy: Policy) -> list[str]:
    """Every copyleft or refused licence a package's own fields mention, whichever field the audit used."""
    found: list[str] = []
    expression = (declared.expression or "").strip()
    if expression:
        try:
            found += [
                item
                for item in sorted(license_ids(parse_expression(expression)))
                if item in policy.refused or COPYLEFT.search(item)
            ]
        except ExpressionError:
            if COPYLEFT.search(expression):
                found.append(expression)
    field_value = (declared.license or "").strip()
    if field_value and not _is_pasted_text(field_value) and COPYLEFT.search(field_value):
        found.append(field_value)
    found += [item for item in declared.classifiers if COPYLEFT.search(item)]
    return found


def _non_free(expression: str, policy: Policy) -> bool:
    """Whether an expression names a refused or copyleft licence (so it does not hide a copyleft signal)."""
    try:
        ids = license_ids(parse_expression(expression))
    except ExpressionError:
        return False
    return any(item in policy.refused or COPYLEFT.search(item) for item in ids)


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
    matches = [item for item in policy.overrides if name in item.packages]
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
        signals = copyleft_signals(declared, policy) if declared is not None else []
        if override is not None:
            used_overrides.add(name)
            license_text, source = override.license, "policy"
            if metadata is not None and metadata.expression not in {None, override.license}:
                result.policy_problems.append(
                    f"{name}: the policy says {override.license!r} but its {metadata.source} says "
                    f"{metadata.expression!r}; fix or remove the override in tools/license_policy.toml"
                )
            names_something = metadata is not None and (
                metadata.source in {"License-Expression", "License"}
                or metadata.problem.startswith("unrecognised licence classifier")
            )
            if (
                metadata is not None
                and metadata.expression is None
                and names_something
                and not (signals and _non_free(override.license, policy))
            ):
                result.policy_problems.append(
                    f"{name}: the override {override.license!r} replaces a licence its own metadata names "
                    f"({metadata.problem}); read the package's licence and fix tools/license_policy.toml"
                )
            if signals and not _non_free(override.license, policy):
                result.policy_problems.append(
                    f"{name}: the override {override.license!r} hides what its own metadata says "
                    f"({'; '.join(signals)}); fix the override in tools/license_policy.toml"
                )
        elif metadata is not None and metadata.expression is not None:
            license_text, source = metadata.expression, metadata.source
            if signals and not _non_free(license_text, policy):
                result.rows.append(
                    Row(
                        name,
                        versions,
                        license_text,
                        source,
                        "violation",
                        f"its metadata also declares {'; '.join(signals)}",
                    )
                )
                continue
        else:
            why = "not installed" if metadata is None else metadata.problem
            fix = "run `uv sync --all-packages --all-groups` or add" if metadata is None else "add"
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
        row = _judge(name, versions, license_text, source, policy=policy, used=used_exceptions)
        if len(versions) > 1 and source != "policy":
            extra = "licence read from the installed version; other locked versions assumed the same"
            row = Row(
                row.name,
                row.versions,
                row.license,
                row.source,
                row.status,
                f"{row.note}; {extra}" if row.note else extra,
            )
        result.rows.append(row)
    stale = sorted({name for item in policy.overrides for name in item.packages} - used_overrides)
    for name in stale:
        result.policy_problems.append(f"override for {name!r} matches no package in uv.lock; remove it")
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
        widened = policy.allowed | entry.licenses
        if name in entry.packages and not blocking_ids(expr, widened, policy.allowed_exceptions):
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


def render_summary(result: Audit) -> str:
    """Markdown for docs/project/audit.md: counts and status per licence, then every name in a fold-out."""
    status_of = {"allowed": "✓ Allowed", "exception": "▲ Owner exception", "violation": "✕ Violation"}
    by_license: dict[str, list[Row]] = {}
    for row in result.rows:
        by_license.setdefault(row.license or "unresolved", []).append(row)
    lines = ["| Licence (SPDX) | Packages | Status |", "| --- | ---: | --- |"]
    for license_text, names in summary(result).items():
        rows = by_license[license_text]
        worst = max(rows, key=lambda row: ("allowed", "exception", "violation").index(row.status))
        decision = f", {worst.note.split(';')[0]}" if worst.status == "exception" else ""
        lines.append(f"| `{license_text}` | {len(names)} | {status_of[worst.status]}{decision} |")
    lines += ["", '??? note "Every locked package, by licence"', ""]
    for license_text, names in summary(result).items():
        lines.append(f"    **`{license_text}`** ({len(names)}): {', '.join(names)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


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
    parser.add_argument(
        "--summary", action="store_true", help="print the Markdown licence table of docs/project/audit.md"
    )
    parser.add_argument("--lock", type=Path, default=LOCKFILE, help="lockfile to audit (default: uv.lock)")
    parser.add_argument("--policy", type=Path, default=POLICY, help="policy file (default: %(default)s)")
    args = parser.parse_args(argv)
    policy = load_policy(args.policy.read_text(encoding="utf-8"))
    result = audit(locked_packages(args.lock.read_text(encoding="utf-8")), installed_metadata(), policy)
    if args.summary:
        print(render_summary(result), end="")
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
