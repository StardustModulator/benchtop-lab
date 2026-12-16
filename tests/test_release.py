# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A release version is never left without its notes, its place in the site and its changelog section (S70).

While `main` carries a development version (`1.1.0.dev0`) these checks have nothing to hold it to; as soon as
the version is a final or pre-release one, they fail until the release pull request has everything the
[release checklist](docs/contributing/releasing.md) asks for. A pre-release (`1.1.0rc1`) counts as a release
here: it gets its own notes (`v1.1.0rc1.md`) and changelog section.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
VERSION = Version(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"])
NOTES = ROOT / "docs" / "project" / "releases" / f"v{VERSION}.md"

release_only = pytest.mark.skipif(VERSION.is_devrelease, reason=f"{VERSION} is a development version")


class _Loader(yaml.SafeLoader):
    """A safe loader that reads mkdocs' `!!python/...` and `!ENV` tags as text instead of executing them."""


def _tag_as_text(loader: yaml.SafeLoader, suffix: str, node: yaml.Node) -> str:
    return suffix


_Loader.add_multi_constructor("tag:yaml.org,2002:python/", _tag_as_text)
_Loader.add_multi_constructor("!", _tag_as_text)


def _nav_pages(node: object) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, list):
        return [page for item in node for page in _nav_pages(item)]
    if isinstance(node, dict):
        return [page for value in node.values() for page in _nav_pages(value)]
    return []


def _newest_changelog_heading(text: str) -> str:
    match = re.search(r"^## (.+)$", text, re.MULTILINE)
    assert match is not None, "CHANGELOG.md has no version section"
    return match.group(1)


def _approval_recorded(progress: str, version: Version) -> bool:
    """The owner's approval, recorded in PROGRESS.md as the release checklist says, on a line of its own."""
    line = rf"^- Owner approved the v{re.escape(str(version))} release on \S.*$"
    return re.search(line, progress, re.MULTILINE) is not None


def test_approval_needs_the_exact_recorded_line() -> None:
    version = Version("1.0.0")
    assert _approval_recorded("x\n- Owner approved the v1.0.0 release on 2027-01-04.\n", version)
    assert not _approval_recorded("- Owner approved the v1.0.0 release on", version)
    assert not _approval_recorded("- Owner approved the v1.0.01 release on 2027-01-04.", version)
    assert not _approval_recorded("Asked: Owner approved the v1.0.0 release on 2027-01-04?", version)
    assert not _approval_recorded("- Owner approved the v1.1.0 release on 2027-01-04.", version)


@release_only
def test_the_install_page_shows_the_current_version() -> None:
    install = (ROOT / "docs" / "start" / "install.md").read_text(encoding="utf-8")
    assert f"benchtop {VERSION}\n" in install, "install.md shows an old `benchtop --version` output"


def test_newest_heading_finds_the_first_section() -> None:
    assert (
        _newest_changelog_heading("# Changelog\n\n## 1.0.0 (2026-12-16)\n\n## 0.1.0 (x)\n")
        == "1.0.0 (2026-12-16)"
    )
    assert _newest_changelog_heading("# Changelog\n\n## Unreleased\n\n## 1.0.0 (x)\n") == "Unreleased"


def test_nav_pages_walks_nested_sections() -> None:
    nav = [{"Project": [{"Release notes": [{"v1.0.0": "a.md"}, "b.md"]}]}, "index.md"]
    assert _nav_pages(nav) == ["a.md", "b.md", "index.md"]


@release_only
def test_the_release_has_notes_that_name_its_version() -> None:
    assert NOTES.is_file(), f"{NOTES.relative_to(ROOT)} is missing: write the release notes for {VERSION}"
    text = NOTES.read_text(encoding="utf-8")
    assert f"<dt>Version</dt><dd>{VERSION}" in text, "the notes' spec rows must give the version"
    assert text.startswith("---\ntitle:"), "the notes need front matter with a title"


@release_only
def test_the_notes_are_in_the_navigation_and_on_the_project_page() -> None:
    config = yaml.load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=_Loader)  # noqa: S506
    assert f"project/releases/v{VERSION}.md" in _nav_pages(config["nav"])
    project = (ROOT / "docs" / "project" / "index.md").read_text(encoding="utf-8")
    assert f"(releases/v{VERSION}.md)" in project


@release_only
def test_the_changelog_opens_with_this_release() -> None:
    heading = _newest_changelog_heading((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    assert re.fullmatch(rf"{re.escape(str(VERSION))} \(\d{{4}}-\d{{2}}-\d{{2}}\)", heading), (
        f"CHANGELOG.md starts with '## {heading}', not the {VERSION} release: run "
        f"`uv run git-cliff --tag v{VERSION} --output CHANGELOG.md`"
    )


@release_only
def test_readme_and_home_page_point_at_the_notes() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"docs/project/releases/v{VERSION}.md" in readme
    assert "under construction" not in readme
    home = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    assert f"project/releases/v{VERSION}.md" in home


@release_only
def test_the_notes_do_not_claim_a_publication_that_has_not_happened() -> None:
    """Tags, GitHub releases and PyPI uploads need the owner's approval (CLAUDE.md hard rules).

    The notes say "not tagged" and "not on PyPI" until then; the session that records the approval edits them.
    """
    progress = (ROOT / "docs" / "PROGRESS.md").read_text(encoding="utf-8")
    if _approval_recorded(progress, VERSION):
        pytest.skip(f"the owner's approval of v{VERSION} is recorded; the notes may say it is tagged")
    text = NOTES.read_text(encoding="utf-8")
    assert "not tagged" in text
    assert "not on PyPI" in text


def test_the_changelog_leaves_out_build_runner_bookkeeping() -> None:
    """Runner checkpoints and intern hand-offs are not project changes; their content has its own commits."""
    cliff = tomllib.loads((ROOT / "cliff.toml").read_text(encoding="utf-8"))
    parsers = cliff["git"]["commit_parsers"]
    for prefix in ("^wip", "^intern"):
        assert {"message": prefix, "skip": True} in parsers
    groups = re.findall(r"^### (.+)$", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.MULTILINE)
    assert not {"wip", "intern"} & set(groups)
