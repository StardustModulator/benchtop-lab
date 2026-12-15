# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/license_audit.py: licence resolution and the allowlist verdict per locked package."""

from __future__ import annotations

from pathlib import Path

import pytest

import license_audit as la

ROOT = Path(__file__).resolve().parents[1]
D = la.Declared
GPL3_CLASSIFIER = "OSI Approved :: GNU General Public License v3 (GPLv3)"
MIT_CLASSIFIER = "OSI Approved :: MIT License"

POLICY = """
[first-party]
packages = ["benchtop-core"]
license = "Apache-2.0"

[allow]
licenses = ["Apache-2.0", "MIT", "BSD-3-Clause"]
exceptions = ["LLVM-exception"]

[refuse]
licenses = ["GPL-3.0-only", "LGPL-3.0-or-later"]

[[overrides]]
packages = ["vague"]
license = "BSD-3-Clause"
evidence = "LICENSE file"

[[overrides]]
packages = ["vendor-a", "vendor-b"]
license = "LicenseRef-Vendor"
evidence = "vendor EULA"

[[exceptions]]
packages = ["lgpl-lib", "dual-lib"]
licenses = ["LGPL-3.0-or-later"]
decision = "D10"
reason = "optional extra"
"""


@pytest.fixture
def policy() -> la.Policy:
    return la.load_policy(POLICY)


def lock(*names: str) -> dict[str, tuple[str, ...]]:
    """A lock with the given packages plus the ones every policy entry needs, so no entry is stale."""
    return dict.fromkeys((*names, "vague", "vendor-a", "vendor-b", "lgpl-lib"), ("1.0",))


def row(result: la.Audit, name: str) -> la.Row:
    return next(item for item in result.rows if item.name == name)


BASE: dict[str, la.Declared] = {"lgpl-lib": D(expression="LGPL-3.0-or-later")}


# --- resolution from metadata -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        (D(expression="MIT"), ("MIT", "License-Expression")),
        (D(license="Apache 2.0"), ("Apache-2.0", "License")),
        (D(license="BSD-3-Clause"), ("BSD-3-Clause", "License")),
        (D(classifiers=(MIT_CLASSIFIER,)), ("MIT", "classifier")),
        (D(license="UNKNOWN", classifiers=(MIT_CLASSIFIER,)), ("MIT", "classifier")),
        (
            D(license="Copyright (c) 2005 Someone.\nRedistribution", classifiers=(MIT_CLASSIFIER,)),
            ("MIT", "classifier"),
        ),
    ],
)
def test_metadata_resolves(policy: la.Policy, declared: la.Declared, expected: tuple[str, str]) -> None:
    resolved = la.from_metadata(declared, policy)
    assert (resolved.expression, resolved.source) == expected


@pytest.mark.parametrize(
    ("declared", "problem"),
    [
        (D(), "no single licence"),
        (D(license="BSD"), "no single licence"),  # 2- or 3-clause? needs an override
        (D(classifiers=("OSI Approved :: BSD License",)), "names no single licence"),
        (D(classifiers=(MIT_CLASSIFIER, "OSI Approved :: Apache Software License")), "disagree"),
        (D(expression="Totally-Made-Up-1.0"), "does not know: Totally-Made-Up-1.0"),
        # A field that says something unrecognised is never skipped in favour of a weaker one.
        (D(expression="EPL-2.0", license="MIT"), "License-Expression 'EPL-2.0'"),
        (D(expression="GPL-2.0", classifiers=(MIT_CLASSIFIER,)), "License-Expression 'GPL-2.0'"),
        (D(license="GPLv3", classifiers=(MIT_CLASSIFIER,)), "License field 'GPLv3'"),
        (D(classifiers=("OSI Approved :: Eclipse Public License 2.0 (EPL-2.0)",)), "unrecognised"),
    ],
)
def test_vague_or_unknown_metadata_is_unresolved(
    policy: la.Policy, declared: la.Declared, problem: str
) -> None:
    resolved = la.from_metadata(declared, policy)
    assert resolved.expression is None
    assert problem in resolved.problem


# --- the audit ----------------------------------------------------------------------------------------------


def test_clean_lock_passes(policy: la.Policy) -> None:
    installed = BASE | {"a": D(expression="MIT"), "benchtop-core": D(expression="Apache-2.0"), "vague": D()}
    result = la.audit(lock("a", "benchtop-core"), installed, policy)
    for name in ("a", "benchtop-core", "vague"):
        assert row(result, name).status == "allowed"
    assert row(result, "vague").source == "policy"


def test_copyleft_dependency_fails(policy: la.Policy) -> None:
    result = la.audit(lock("gpl-lib"), BASE | {"gpl-lib": D(expression="GPL-3.0-only")}, policy)
    assert row(result, "gpl-lib").status == "violation"
    assert "GPL-3.0-only" in row(result, "gpl-lib").note
    assert not result.ok


def test_copyleft_classifier_beside_a_permissive_field_fails(policy: la.Policy) -> None:
    result = la.audit(
        lock("attrs"), BASE | {"attrs": D(license="MIT", classifiers=(GPL3_CLASSIFIER,))}, policy
    )
    assert row(result, "attrs").status == "violation"
    assert "GPLv3" in row(result, "attrs").note


def test_exception_covers_only_its_package_and_licence(policy: la.Policy) -> None:
    installed = BASE | {"other-lgpl": D(expression="LGPL-3.0-or-later")}
    result = la.audit(lock("other-lgpl"), installed, policy)
    assert (row(result, "lgpl-lib").status, row(result, "lgpl-lib").note) == ("exception", "D10")
    assert row(result, "other-lgpl").status == "violation"


def test_exception_matches_either_branch_of_an_or(policy: la.Policy) -> None:
    installed = BASE | {"dual-lib": D(expression="LicenseRef-Other OR LGPL-3.0-or-later")}
    result = la.audit(lock("dual-lib"), installed, policy)
    assert row(result, "dual-lib").status == "exception"


def test_names_are_exact_so_a_new_vendor_package_gets_no_override(policy: la.Policy) -> None:
    result = la.audit(lock("vendor-c"), BASE, policy)
    assert row(result, "vendor-c").status == "violation"
    assert "not installed" in row(result, "vendor-c").note


def test_missing_and_vague_packages_fail_with_a_next_step(policy: la.Policy) -> None:
    result = la.audit(lock("ghost", "fuzzy"), BASE | {"fuzzy": D(license="BSD")}, policy)
    notes = {item.name: item.note for item in result.violations}
    assert "not installed" in notes["ghost"]
    assert "uv sync" in notes["ghost"]
    assert "no single licence" in notes["fuzzy"]
    assert "tools/license_policy.toml" in notes["fuzzy"]


def test_a_non_allowed_override_without_an_exception_fails(policy: la.Policy) -> None:
    result = la.audit(lock(), BASE, policy)
    assert row(result, "vendor-a").license == "LicenseRef-Vendor"
    assert row(result, "vendor-a").status == "violation"


def test_stale_policy_entries_are_reported(policy: la.Policy) -> None:
    result = la.audit({"a": ("1.0",)}, {"a": D(expression="MIT")}, policy)
    problems = "\n".join(result.policy_problems)
    assert "override for 'vague' matches no package" in problems
    assert "override for 'vendor-b' matches no package" in problems
    assert "lgpl-lib, dual-lib (D10) is no longer needed" in problems
    assert not result.ok


@pytest.mark.parametrize(
    ("declared", "source"),
    [(D(expression="MIT"), "License-Expression"), (D(classifiers=(MIT_CLASSIFIER,)), "classifier")],
)
def test_override_contradicting_metadata_is_reported(
    policy: la.Policy, declared: la.Declared, source: str
) -> None:
    result = la.audit(lock(), BASE | {"vague": declared}, policy)
    assert any(f"policy says 'BSD-3-Clause' but its {source} says 'MIT'" in p for p in result.policy_problems)


@pytest.mark.parametrize(
    ("declared", "problem"),
    [
        (D(expression="BSD-3-Clause AND GPL-3.0-only"), "hides what its own metadata says"),
        (D(classifiers=(GPL3_CLASSIFIER,)), "hides what its own metadata says"),
        (D(license="GPL v2"), "hides what its own metadata says"),
        (D(expression="EPL-2.0"), "replaces a licence its own metadata names"),
        (D(license="CDDL-1.0"), "replaces a licence its own metadata names"),
        (D(classifiers=("OSI Approved :: Eclipse Public License 2.0 (EPL-2.0)",)), "replaces a licence"),
    ],
)
def test_override_may_not_hide_what_the_metadata_names(
    policy: la.Policy, declared: la.Declared, problem: str
) -> None:
    result = la.audit(lock(), BASE | {"vague": declared}, policy)
    assert any(problem in p for p in result.policy_problems)
    assert not result.ok


def test_a_non_free_override_may_sit_on_a_copyleft_classifier(policy: la.Policy) -> None:
    """qpsolvers' case: an LGPL classifier, an LGPL override, an owner exception."""
    lgpl = D(classifiers=("OSI Approved :: GNU Lesser General Public License v3 (LGPLv3)",))
    text = (
        POLICY
        + '[[overrides]]\npackages = ["lgpl-lib"]\nlicense = "LGPL-3.0-or-later"\nevidence = "header"\n'
    )
    result = la.audit(lock(), BASE | {"lgpl-lib": lgpl}, la.load_policy(text))
    assert row(result, "lgpl-lib").status == "exception"
    assert not [p for p in result.policy_problems if "lgpl-lib" in p]


def test_override_may_refine_a_vague_bsd_classifier(policy: la.Policy) -> None:
    installed = BASE | {"vague": D(license="BSD", classifiers=("OSI Approved :: BSD License",))}
    result = la.audit(lock(), installed, policy)
    assert not [p for p in result.policy_problems if "vague" in p]


def test_an_override_equal_to_the_metadata_is_accepted(policy: la.Policy) -> None:
    """Kept on purpose: CI's `cpu` sync lacks the CUDA wheels, so the override is what resolves them there."""
    result = la.audit(lock(), BASE | {"vague": D(expression="BSD-3-Clause")}, policy)
    assert not [p for p in result.policy_problems if "vague" in p]


def test_first_party_must_be_apache(policy: la.Policy) -> None:
    result = la.audit(lock("benchtop-core"), BASE | {"benchtop-core": D(expression="MIT")}, policy)
    assert row(result, "benchtop-core").status == "violation"
    assert "Apache-2.0" in row(result, "benchtop-core").note


def test_several_locked_versions_are_flagged_as_assumed(policy: la.Policy) -> None:
    result = la.audit(lock() | {"torch": ("2.14.1", "2.15.0")}, BASE | {"torch": D(expression="MIT")}, policy)
    assert "other locked versions assumed the same" in row(result, "torch").note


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


def test_summary_groups_by_licence_with_status(policy: la.Policy) -> None:
    installed = (
        BASE | {name: D(expression="MIT") for name in ("a", "b", "c")} | {"d": D(license="BSD"), "vague": D()}
    )
    result = la.audit(lock("a", "b", "c", "d"), installed, policy)
    groups = la.summary(result)
    assert next(iter(groups)) == "MIT"
    assert groups["unresolved"] == ["d"]
    markdown = la.render_summary(result)
    assert "| `MIT` | 3 | ✓ Allowed |" in markdown
    assert "| `LGPL-3.0-or-later` | 1 | ▲ Owner exception, D10 |" in markdown
    assert "| `unresolved` | 1 | ✕ Violation |" in markdown
    assert '??? note "Every locked package, by licence"' in markdown
    assert "d" in la.render_table(result.rows)


# --- the real repository ------------------------------------------------------------------------------------


def test_repository_lock_passes_the_policy(capsys: pytest.CaptureFixture[str]) -> None:
    """Every package in uv.lock is allowed or under a recorded owner exception (`make licenses`)."""
    assert la.main([]) == 0
    assert "0 violations, 0 policy problems" in capsys.readouterr().out


def test_summary_mode_prints_the_report_table(capsys: pytest.CaptureFixture[str]) -> None:
    assert la.main(["--summary"]) == 0
    assert "| Licence (SPDX) | Packages | Status |" in capsys.readouterr().out


def test_main_fails_with_cause_and_next_step(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(
        'version = 1\n[[package]]\nname = "no-such-package-xyz"\nversion = "1.0"\n', encoding="utf-8"
    )
    policy_file = tmp_path / "policy.toml"
    policy_file.write_text(POLICY.split("[[overrides]]", maxsplit=1)[0], encoding="utf-8")
    assert la.main(["--lock", str(lockfile), "--policy", str(policy_file)]) == 1
    err = capsys.readouterr().err
    assert "no-such-package-xyz" in err
    assert "make licenses" in err


def test_policy_file_is_explicit_and_carries_evidence() -> None:
    policy = la.load_policy((ROOT / "tools" / "license_policy.toml").read_text(encoding="utf-8"))
    assert all(len(item.evidence) > 15 for item in policy.overrides)
    assert all(entry.decision and entry.reason for entry in policy.exceptions)
    assert not policy.allowed & policy.refused
    names = [name for item in policy.overrides for name in item.packages]
    names += [name for entry in policy.exceptions for name in entry.packages]
    assert not [name for name in names if any(char in name for char in "*?[")], "no globs in the policy"


def test_audit_report_covers_every_check_and_open_decision() -> None:
    """docs/project/audit.md stays in step with the policy: every exception's decision is written up."""
    report = (ROOT / "docs" / "project" / "audit.md").read_text(encoding="utf-8")
    for section in ("## File licensing", "## Dependency licences", "## Secrets", "## Known vulnerabilities"):
        assert section in report
    assert "## Software bill of materials" in report
    policy = la.load_policy((ROOT / "tools" / "license_policy.toml").read_text(encoding="utf-8"))
    for entry in policy.exceptions:
        assert entry.decision.split()[0] in report, f"{entry.decision} is not in the audit report"
