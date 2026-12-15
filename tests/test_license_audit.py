# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/license_audit.py: SPDX parsing, licence resolution and the allowlist verdict per locked package."""

from __future__ import annotations

from pathlib import Path

import pytest

import license_audit as la

ROOT = Path(__file__).resolve().parents[1]

POLICY = """
[first-party]
packages = ["benchtop-core"]
license = "Apache-2.0"

[allow]
licenses = ["Apache-2.0", "MIT", "BSD-3-Clause"]
exceptions = ["LLVM-exception"]

[refuse]
licenses = ["GPL-3.0-only", "LGPL-3.0-or-later"]

[overrides]
vague = { license = "BSD-3-Clause", evidence = "LICENSE file" }
"cuda-*" = { license = "LicenseRef-Vendor", evidence = "vendor EULA" }

[[exceptions]]
packages = ["lgpl-lib"]
licenses = ["LGPL-3.0-or-later"]
decision = "D10"
reason = "optional extra"
"""


@pytest.fixture
def policy() -> la.Policy:
    return la.load_policy(POLICY)


def lock(*names: str) -> dict[str, tuple[str, ...]]:
    return dict.fromkeys(names, ("1.0",))


# --- SPDX expressions ---------------------------------------------------------------------------------------


def test_parse_single_id() -> None:
    assert la.parse_expression("MIT") == la.Expr("id", "MIT")


def test_and_binds_tighter_than_or() -> None:
    expr = la.parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert expr.op == "or"
    assert expr.operands[0] == la.Expr("id", "MIT")
    assert expr.operands[1].op == "and"


def test_parentheses_and_with() -> None:
    expr = la.parse_expression("(Apache-2.0 WITH LLVM-exception OR MIT) AND Zlib")
    assert expr.op == "and"
    assert expr.operands[0].op == "or"
    assert expr.operands[0].operands[0] == la.Expr(
        "with", operands=(la.Expr("id", "Apache-2.0"), la.Expr("id", "LLVM-exception"))
    )
    assert la.license_ids(expr) == {"Apache-2.0", "MIT", "Zlib"}


def test_operators_are_case_insensitive() -> None:
    assert la.parse_expression("MIT or Apache-2.0").op == "or"


@pytest.mark.parametrize(
    "text", ["", "   ", "MIT AND", "(MIT", "MIT)", "AND MIT", "MIT / BSD", "MIT MIT", "MIT WITH"]
)
def test_malformed_expressions_raise(text: str) -> None:
    with pytest.raises(la.ExpressionError):
        la.parse_expression(text)


def test_or_is_allowed_when_one_branch_is() -> None:
    expr = la.parse_expression("GPL-3.0-only OR MIT")
    assert la.blocking_ids(expr, frozenset({"MIT"}), frozenset()) == set()


def test_and_blocks_on_any_refused_part() -> None:
    expr = la.parse_expression("MIT AND GPL-3.0-only")
    assert la.blocking_ids(expr, frozenset({"MIT"}), frozenset()) == {"GPL-3.0-only"}


def test_unknown_with_exception_blocks() -> None:
    expr = la.parse_expression("Apache-2.0 WITH Odd-exception")
    assert la.blocking_ids(expr, frozenset({"Apache-2.0"}), frozenset({"LLVM-exception"})) == {
        "WITH Odd-exception"
    }
    allowed = la.parse_expression("Apache-2.0 WITH LLVM-exception")
    assert la.blocking_ids(allowed, frozenset({"Apache-2.0"}), frozenset({"LLVM-exception"})) == set()


# --- resolution from metadata -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        (la.Declared(expression="MIT"), ("MIT", "License-Expression")),
        (la.Declared(license="Apache 2.0"), ("Apache-2.0", "License")),
        (la.Declared(license="BSD-3-Clause"), ("BSD-3-Clause", "License")),
        (la.Declared(classifiers=("OSI Approved :: MIT License",)), ("MIT", "classifier")),
        (la.Declared(license="UNKNOWN", classifiers=("OSI Approved :: MIT License",)), ("MIT", "classifier")),
    ],
)
def test_metadata_resolves(policy: la.Policy, declared: la.Declared, expected: tuple[str, str]) -> None:
    assert la.from_metadata(declared, policy) == expected


@pytest.mark.parametrize(
    "declared",
    [
        la.Declared(),
        la.Declared(license="BSD"),  # 2- or 3-clause? needs an override
        la.Declared(classifiers=("OSI Approved :: BSD License",)),
        la.Declared(license="Copyright (c) 2005 Someone.\nRedistribution and use ..."),
        la.Declared(classifiers=("OSI Approved :: MIT License", "OSI Approved :: Apache Software License")),
        la.Declared(expression="Totally-Made-Up-1.0"),
    ],
)
def test_vague_metadata_is_unresolved(policy: la.Policy, declared: la.Declared) -> None:
    assert la.from_metadata(declared, policy) is None


# --- the audit ----------------------------------------------------------------------------------------------


def test_clean_lock_passes(policy: la.Policy) -> None:
    installed = {"a": la.Declared(expression="MIT"), "benchtop-core": la.Declared(expression="Apache-2.0")}
    result = la.audit(
        lock("a", "benchtop-core", "vague", "cuda-x"), installed | {"vague": la.Declared()}, policy
    )
    assert [row.status for row in result.rows if row.name != "cuda-x"] == ["allowed", "allowed", "allowed"]
    assert next(row for row in result.rows if row.name == "vague").source == "policy"


def test_copyleft_dependency_fails(policy: la.Policy) -> None:
    result = la.audit(lock("gpl-lib", "cuda-x"), {"gpl-lib": la.Declared(expression="GPL-3.0-only")}, policy)
    gpl = next(row for row in result.rows if row.name == "gpl-lib")
    assert gpl.status == "violation"
    assert "GPL-3.0-only" in gpl.note
    assert not result.ok


def test_exception_covers_only_its_package_and_licence(policy: la.Policy) -> None:
    installed = {
        "lgpl-lib": la.Declared(expression="LGPL-3.0-or-later"),
        "other-lgpl": la.Declared(expression="LGPL-3.0-or-later"),
    }
    result = la.audit(lock("lgpl-lib", "other-lgpl", "cuda-x"), installed, policy)
    statuses = {row.name: (row.status, row.note) for row in result.rows}
    assert statuses["lgpl-lib"] == ("exception", "D10")
    assert statuses["other-lgpl"][0] == "violation"


def test_missing_and_vague_packages_fail_with_a_next_step(policy: la.Policy) -> None:
    result = la.audit(lock("ghost", "fuzzy", "cuda-x"), {"fuzzy": la.Declared(license="BSD")}, policy)
    notes = {row.name: row.note for row in result.violations}
    assert "not installed" in notes["ghost"]
    assert "uv sync" in notes["ghost"]
    assert "no single licence" in notes["fuzzy"]


def test_unknown_vendor_licence_is_a_violation(policy: la.Policy) -> None:
    result = la.audit(lock("cuda-x"), {}, policy)
    assert result.rows[0].license == "LicenseRef-Vendor"
    assert result.rows[0].status == "violation"


def test_stale_policy_entries_are_reported(policy: la.Policy) -> None:
    result = la.audit(lock("a"), {"a": la.Declared(expression="MIT")}, policy)
    problems = "\n".join(result.policy_problems)
    assert "'vague' matches no package" in problems
    assert "'cuda-*' matches no package" in problems
    assert "lgpl-lib (D10) is no longer needed" in problems
    assert not result.ok


def test_override_contradicting_spdx_metadata_is_reported(policy: la.Policy) -> None:
    result = la.audit(lock("vague", "cuda-x"), {"vague": la.Declared(expression="MIT")}, policy)
    assert any(
        "policy says 'BSD-3-Clause' but its License-Expression says 'MIT'" in p
        for p in result.policy_problems
    )


def test_override_may_refine_a_classifier(policy: la.Policy) -> None:
    installed = {"vague": la.Declared(classifiers=("OSI Approved :: MIT License",))}
    result = la.audit(lock("vague", "cuda-x"), installed, policy)
    assert not [p for p in result.policy_problems if "vague" in p]


def test_first_party_must_be_apache(policy: la.Policy) -> None:
    result = la.audit(
        lock("benchtop-core", "cuda-x"), {"benchtop-core": la.Declared(expression="MIT")}, policy
    )
    core = next(row for row in result.rows if row.name == "benchtop-core")
    assert core.status == "violation"
    assert "Apache-2.0" in core.note


def test_locked_packages_normalises_and_skips_the_virtual_root() -> None:
    text = """
version = 1
[[package]]
name = "workspace"
version = "0.1.0"
source = { virtual = "." }
[[package]]
name = "Typing_Extensions"
version = "4.0"
source = { registry = "https://pypi.org/simple" }
[[package]]
name = "torch"
version = "2.15.0+cpu"
source = { registry = "https://download.pytorch.org/whl/cpu" }
[[package]]
name = "torch"
version = "2.15.0"
source = { registry = "https://pypi.org/simple" }
"""
    assert la.locked_packages(text) == {"torch": ("2.15.0", "2.15.0+cpu"), "typing-extensions": ("4.0",)}


def test_summary_groups_by_licence(policy: la.Policy) -> None:
    installed = {name: la.Declared(expression="MIT") for name in ("a", "b")} | {
        "c": la.Declared(license="BSD")
    }
    result = la.audit(lock("a", "b", "c", "cuda-x"), installed, policy)
    groups = la.summary(result)
    assert next(iter(groups)) == "MIT"
    assert groups["unresolved"] == ["c"]
    assert "c" in la.render_table(result.rows)


# --- the real repository ------------------------------------------------------------------------------------


def test_repository_lock_passes_the_policy(capsys: pytest.CaptureFixture[str]) -> None:
    """Every package in uv.lock is allowed or under a recorded owner exception (`make licenses`)."""
    assert la.main([]) == 0
    out = capsys.readouterr().out
    assert "0 violations, 0 policy problems" in out


def test_summary_mode_prints_a_markdown_table(capsys: pytest.CaptureFixture[str]) -> None:
    assert la.main(["--summary"]) == 0
    assert "| Licence (SPDX) | Packages | Names |" in capsys.readouterr().out


def test_main_fails_with_cause_and_next_step(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(
        'version = 1\n[[package]]\nname = "no-such-package-xyz"\nversion = "1.0"\n', encoding="utf-8"
    )
    policy_file = tmp_path / "policy.toml"
    policy_file.write_text(POLICY.split("[overrides]", maxsplit=1)[0], encoding="utf-8")
    assert la.main(["--lock", str(lockfile), "--policy", str(policy_file)]) == 1
    err = capsys.readouterr().err
    assert "no-such-package-xyz" in err
    assert "make licenses" in err


def test_policy_file_overrides_carry_evidence() -> None:
    policy = la.load_policy((ROOT / "tools" / "license_policy.toml").read_text(encoding="utf-8"))
    assert all(len(item.evidence) > 15 for item in policy.overrides)
    assert all(entry.decision and entry.reason for entry in policy.exceptions)
    assert not policy.allowed & policy.refused


def test_audit_report_covers_every_check_and_open_decision() -> None:
    """docs/project/audit.md stays in step with the policy: every exception's decision is written up."""
    report = (ROOT / "docs" / "project" / "audit.md").read_text(encoding="utf-8")
    for section in ("## File licensing", "## Dependency licences", "## Secrets", "## Known vulnerabilities"):
        assert section in report
    assert "## Software bill of materials" in report
    policy = la.load_policy((ROOT / "tools" / "license_policy.toml").read_text(encoding="utf-8"))
    for entry in policy.exceptions:
        assert entry.decision.split()[0] in report, f"{entry.decision} is not in the audit report"
