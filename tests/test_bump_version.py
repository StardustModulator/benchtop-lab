# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/bump_version.py: one shared version in the root, every `__version__` and every sibling pin."""

from __future__ import annotations

from pathlib import Path

import pytest

import bump_version

ROOT = Path(__file__).resolve().parents[1]

ROOT_PYPROJECT = """\
[project]
name = "workspace"
version = "{version}"
requires-python = ">=3.12"

[tool.ruff]
target-version = "py312"
"""
PACKAGE_PYPROJECT = """\
[project]
name = "{name}"
dynamic = ["version"]
dependencies = [
{deps}
]

[project.optional-dependencies]
extra = ["benchtop-core>=0.0.1"]
"""
INIT = '"""Package."""\n\n__all__ = ["__version__"]\n\n__version__ = "{version}"\n'


def make_workspace(root: Path, version: str = "0.1.0.dev0", pin: str | None = None) -> Path:
    """Write a two-package workspace: benchtop-core and benchtop-lab, which depends on core and on rich."""
    pin = f"=={version}" if pin is None else pin
    (root / "pyproject.toml").write_text(ROOT_PYPROJECT.format(version=version), encoding="utf-8")
    for name, deps in (
        ("benchtop-core", ""),
        ("benchtop-lab", f'    "benchtop-core{pin}",\n    "rich>=13.9",'),
    ):
        package = root / "packages" / name
        (package / "src" / name.replace("-", "_")).mkdir(parents=True)
        (package / "pyproject.toml").write_text(
            PACKAGE_PYPROJECT.format(name=name, deps=deps), encoding="utf-8"
        )
        (package / "src" / name.replace("-", "_") / "__init__.py").write_text(
            INIT.format(version=version), encoding="utf-8"
        )
    return root


def test_the_repository_shares_one_version_everywhere() -> None:
    assert bump_version.check(ROOT) == []
    # Every sibling dependency of the published packages is pinned, not just the ones in the fixture.
    pins = [spot for spot in bump_version.spots(ROOT) if " pin of " in spot.what]
    assert len(pins) == 10  # grade 2, data 1, real 2, lab 5


def test_a_consistent_workspace_passes(tmp_path: Path) -> None:
    assert bump_version.check(make_workspace(tmp_path)) == []


def test_an_unpinned_sibling_is_reported(tmp_path: Path) -> None:
    problems = bump_version.check(make_workspace(tmp_path, pin=""))
    assert problems == [
        "packages/benchtop-lab/pyproject.toml: benchtop-lab pin of benchtop-core is <not pinned: any>, "
        "expected 0.1.0.dev0"
    ]


def test_a_range_pin_is_reported(tmp_path: Path) -> None:
    problems = bump_version.check(make_workspace(tmp_path, pin=">=0.1"))
    assert len(problems) == 1
    assert "<not pinned: >=0.1>" in problems[0]


def test_a_stale_package_version_is_reported(tmp_path: Path) -> None:
    root = make_workspace(tmp_path)
    init = root / "packages/benchtop-core/src/benchtop_core/__init__.py"
    init.write_text(INIT.format(version="0.0.9"), encoding="utf-8")
    assert bump_version.check(root) == [
        "packages/benchtop-core/src/benchtop_core/__init__.py: benchtop-core __version__ is 0.0.9, "
        "expected 0.1.0.dev0"
    ]


def test_a_missing_version_is_reported(tmp_path: Path) -> None:
    root = make_workspace(tmp_path)
    (root / "packages/benchtop-core/src/benchtop_core/__init__.py").unlink()
    assert "benchtop-core __version__ is <missing>" in bump_version.check(root)[0]


def test_an_invalid_workspace_version_is_reported(tmp_path: Path) -> None:
    problems = bump_version.check(make_workspace(tmp_path, version="one"))
    assert problems == [f"{tmp_path / 'pyproject.toml'}: 'one' is not a valid PEP 440 version"]


def test_bump_writes_every_spot_and_nothing_else(tmp_path: Path) -> None:
    root = make_workspace(tmp_path, pin="")
    changed = bump_version.bump(root, "0.2.0rc1")
    assert sorted(path.relative_to(root).as_posix() for path in changed) == [
        "packages/benchtop-core/src/benchtop_core/__init__.py",
        "packages/benchtop-lab/pyproject.toml",
        "packages/benchtop-lab/src/benchtop_lab/__init__.py",
        "pyproject.toml",
    ]
    assert bump_version.check(root) == []
    lab = (root / "packages/benchtop-lab/pyproject.toml").read_text(encoding="utf-8")
    assert '"benchtop-core==0.2.0rc1",\n    "rich>=13.9",' in lab
    assert 'extra = ["benchtop-core>=0.0.1"]' in lab  # only [project] dependencies are pinned
    assert 'target-version = "py312"' in (root / "pyproject.toml").read_text(encoding="utf-8")


def test_bump_leaves_files_that_need_no_change_untouched(tmp_path: Path) -> None:
    root = make_workspace(tmp_path)
    changed = bump_version.bump(root, "0.1.0")
    assert root / "packages/benchtop-core/pyproject.toml" not in changed
    assert len(changed) == 4


@pytest.mark.parametrize(
    ("version", "reason"),
    [
        ("banana", "is not a PEP 440 version"),
        ("v0.2.0", "normal form: 0.2.0"),
        ("0.2.0-rc1", "normal form: 0.2.0rc1"),
        ("0.1.0.dev0", "not newer than the current version 0.1.0.dev0"),
        ("0.0.9", "not newer"),
    ],
)
def test_bump_rejects_bad_or_backward_versions(tmp_path: Path, version: str, reason: str) -> None:
    root = make_workspace(tmp_path)
    with pytest.raises(ValueError, match=reason):
        bump_version.bump(root, version)
    assert bump_version.check(root) == []
    assert bump_version.spots(root)[0].value == "0.1.0.dev0"


def test_a_package_without_a_name_is_an_error(tmp_path: Path) -> None:
    root = make_workspace(tmp_path)
    (root / "packages/broken").mkdir()
    (root / "packages/broken/pyproject.toml").write_text("[project]\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"no `name = \.\.\.`"):
        bump_version.packages(root)


def test_main_check_passes_and_fails_with_a_next_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_workspace(tmp_path)
    assert bump_version.main(["--check"], root) == 0
    assert "✓ every package is at 0.1.0.dev0" in capsys.readouterr().out
    (root / "packages/benchtop-core/src/benchtop_core/__init__.py").write_text(
        INIT.format(version="0"), "utf-8"
    )
    assert bump_version.main(["--check"], root) == 1
    out = capsys.readouterr().out
    assert "1 place(s) disagree" in out
    assert "tools/bump_version.py <version>" in out


def test_main_bumps_and_reports_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = make_workspace(tmp_path)
    assert bump_version.main(["0.1.0"], root) == 0
    out = capsys.readouterr().out
    assert "uv lock" in out
    # Every package is reinstalled: uv would keep the old metadata of one whose pyproject.toml did not change.
    for package in bump_version.packages(root):
        assert f"--reinstall-package {package.name}" in out
    assert "--extra cpu" in out
    assert bump_version.main(["0.1.0"], root) == 2
    assert "not newer" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["--force"], ["0.2.0", "0.3.0"]])
def test_main_explains_its_usage(argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert bump_version.main(argv, make_workspace(tmp_path)) == 2
    assert "usage:" in capsys.readouterr().out


def test_extras_and_markers_are_read_and_kept(tmp_path: Path) -> None:
    root = make_workspace(tmp_path, pin="[cpu]==0.1.0.dev0; sys_platform != 'win32'")
    assert bump_version.check(root) == []
    bump_version.bump(root, "0.2.0")
    lab = (root / "packages/benchtop-lab/pyproject.toml").read_text(encoding="utf-8")
    assert "\"benchtop-core[cpu]==0.2.0; sys_platform != 'win32'\"," in lab
    assert bump_version.check(root) == []


def test_a_pin_behind_an_extra_is_still_checked(tmp_path: Path) -> None:
    problems = bump_version.check(make_workspace(tmp_path, pin="[cpu]>=0.1"))
    assert len(problems) == 1
    assert "<not pinned: >=0.1>" in problems[0]


def test_a_longer_package_name_is_not_mistaken_for_a_sibling(tmp_path: Path) -> None:
    root = make_workspace(tmp_path)
    lab = root / "packages/benchtop-lab/pyproject.toml"
    lab.write_text(
        lab.read_text(encoding="utf-8").replace('"rich>=13.9"', '"benchtop-core-extras>=1"'), "utf-8"
    )
    assert bump_version.check(root) == []
    bump_version.bump(root, "0.2.0")
    assert '"benchtop-core-extras>=1"' in lab.read_text(encoding="utf-8")
