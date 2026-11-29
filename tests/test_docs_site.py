# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The docs site configuration (S04, ADR-009): features, nav, privacy rules, the CLI hook and the changelog.

The strict build itself runs as `make docs` (gate and the Docs workflow); these tests pin down the rules that
a passing build alone would not notice being dropped.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import typer
import yaml

import docs_hooks

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPO_URL = "https://github.com/StardustModulator/benchtop-lab"
PACKAGES = (
    "benchtop_core",
    "benchtop_sim",
    "benchtop_grade",
    "benchtop_data",
    "benchtop_real",
    "benchtop_lab",
)
PLANNING_DOCS = ("PLAN.md", "ARCHITECTURE.md", "MILESTONES.md", "DECISIONS.md", "PROGRESS.md")
MARKDOWN_LINK = re.compile(r"\]\((?P<target>[^)\s]+)(?:\s+\"[^\"]*\")?\)")


class _MkDocsLoader(yaml.SafeLoader):
    """SafeLoader that reads MkDocs' `!!python/...` tags as plain markers instead of executing them."""


def _python_tag(loader: yaml.SafeLoader, suffix: str, node: yaml.Node) -> str:
    return f"!!python/{suffix}"


_MkDocsLoader.add_multi_constructor("tag:yaml.org,2002:python/", _python_tag)


@pytest.fixture(scope="module")
def config() -> dict[str, Any]:
    data = yaml.load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=_MkDocsLoader)  # noqa: S506
    assert isinstance(data, dict)
    return data


def plugin(config: dict[str, Any], name: str) -> dict[str, Any]:
    for entry in config["plugins"]:
        if entry == name:
            return {}
        if isinstance(entry, dict) and name in entry:
            return dict(entry[name] or {})
    pytest.fail(f"plugin {name!r} missing from mkdocs.yml")


def extensions(config: dict[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for entry in config["markdown_extensions"]:
        found.update(entry if isinstance(entry, dict) else {entry: {}})
    return found


def nav_files(nav: list[Any]) -> list[str]:
    files: list[str] = []
    for item in nav:
        value = next(iter(item.values())) if isinstance(item, dict) else item
        files += nav_files(value) if isinstance(value, list) else [value]
    return files


# -- Features the milestone asks for -------------------------------------------------------------------------
def test_theme_is_material_with_light_dark_and_system_palettes(config: dict[str, Any]) -> None:
    theme = config["theme"]
    assert theme["name"] == "material"
    schemes = [entry.get("scheme") for entry in theme["palette"]]
    assert schemes == [None, "default", "slate"], "system, light and dark, in toggle order"
    assert all("toggle" in entry for entry in theme["palette"])


@pytest.mark.parametrize(
    "feature",
    ["content.code.copy", "content.action.edit", "content.tabs.link", "search.suggest", "navigation.tabs"],
)
def test_required_theme_features_are_on(config: dict[str, Any], feature: str) -> None:
    assert feature in config["theme"]["features"]


def test_search_and_api_reference_plugins_are_configured(config: dict[str, Any]) -> None:
    plugin(config, "search")
    python = plugin(config, "mkdocstrings")["handlers"]["python"]
    assert python["options"]["docstring_style"] == "google"
    assert {Path(p).parent.name.replace("-", "_") for p in python["paths"]} == set(PACKAGES)


def test_mermaid_admonitions_and_tabs_are_enabled(config: dict[str, Any]) -> None:
    found = extensions(config)
    assert {"admonition", "pymdownx.details", "pymdownx.tabbed"} <= set(found)
    fences = found["pymdownx.superfences"]["custom_fences"]
    assert {
        "name": "mermaid",
        "class": "mermaid",
        "format": "!!python/name:pymdownx.superfences.fence_code_format",
    } in fences


def test_edit_on_github_points_at_main(config: dict[str, Any]) -> None:
    assert config["repo_url"] == REPO_URL
    assert config["edit_uri"] == "edit/main/docs/"


def test_footer_names_both_licences(config: dict[str, Any]) -> None:
    footer = config["copyright"]
    assert "https://creativecommons.org/licenses/by/4.0/" in footer
    assert "CC&nbsp;BY&nbsp;4.0" in footer
    assert "Apache-2.0" in footer


# -- Navigation ----------------------------------------------------------------------------------------------
def test_nav_has_the_planned_sections_in_order(config: dict[str, Any]) -> None:
    sections = [next(iter(item)) for item in config["nav"]]
    assert sections == [
        "Home",
        "Start here",
        "Projects",
        "Concepts",
        "Guides",
        "Reference",
        "Contributing",
        "Project",
    ]


def test_every_nav_entry_exists_and_every_page_is_in_the_nav(config: dict[str, Any]) -> None:
    listed = nav_files(config["nav"])
    assert len(listed) == len(set(listed)), "a page is listed twice"
    for name in listed:
        assert (DOCS / name).is_file(), f"nav entry {name} has no file"
    pages = {p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md") if "assets" not in p.parts}
    assert pages == set(listed), f"pages missing from the nav: {sorted(pages - set(listed))}"


def test_planning_docs_stay_where_claude_md_expects_them(config: dict[str, Any]) -> None:
    project = next(item["Project"] for item in config["nav"] if "Project" in item)
    listed = nav_files(project)
    claude_md = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    for name in PLANNING_DOCS:
        assert name in listed, f"{name} missing from the Project section"
        assert (DOCS / name).is_file(), f"docs/{name} moved; CLAUDE.md and .claude/commands use that path"
    assert "docs/PROGRESS.md" in claude_md


def relative_links(path: Path) -> list[str]:
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    targets = [m["target"] for m in MARKDOWN_LINK.finditer(text)]
    return [t for t in targets if not re.match(r"^(?:[a-z][a-z0-9+.-]*:|#|//)", t, re.IGNORECASE)]


@pytest.mark.parametrize(
    ("target", "inside"),
    [
        ("start/install.md", True),
        ("../PLAN.md#scope", True),
        ("../../CLAUDE.md", False),
        ("../../README.md", False),
    ],
)
def test_link_resolution_detects_targets_outside_docs(target: str, inside: bool) -> None:
    resolved = (DOCS / "project" / target.split("#", maxsplit=1)[0]).resolve()
    assert resolved.is_relative_to(DOCS) is inside


@pytest.mark.parametrize(
    "path",
    sorted(DOCS.rglob("*.md")),
    ids=lambda p: p.relative_to(DOCS).as_posix() if isinstance(p, Path) else "",
)
def test_links_to_files_outside_docs_use_absolute_github_urls(path: Path) -> None:
    for target in relative_links(path):
        resolved = (path.parent / target.split("#")[0]).resolve()
        assert resolved.is_relative_to(DOCS), (
            f"{path.relative_to(ROOT)} links to {target}, outside docs/: use {REPO_URL}/blob/main/<path>"
        )


def test_api_reference_has_one_page_per_package() -> None:
    for package in PACKAGES:
        page = (DOCS / "reference/api" / f"{package}.md").read_text(encoding="utf-8")
        assert f"::: {package}" in page


# -- Privacy (ADR-001) ---------------------------------------------------------------------------------------
def test_no_cdn_fonts_analytics_or_cookie_consent(config: dict[str, Any]) -> None:
    assert config["theme"]["font"] is False, "Material would load Google Fonts; fonts are self-hosted"
    extra = config.get("extra", {})
    assert "analytics" not in extra
    assert "consent" not in extra


def test_external_assets_are_downloaded_at_build_time_and_served_locally(config: dict[str, Any]) -> None:
    privacy = plugin(config, "privacy")
    assert privacy["assets"] is True
    assert privacy["assets_fetch"] is True
    external = [url for url in config["extra_css"] + config["extra_javascript"] if "://" in url]
    assert external, "KaTeX is expected to come through the privacy plugin"
    assert all(url.startswith("https://unpkg.com/katex@") for url in external)


def test_vendored_fonts_exist_and_keep_their_licence() -> None:
    css = (DOCS / "assets/stylesheets/fonts.css").read_text(encoding="utf-8")
    urls = re.findall(r'url\("([^"]+\.woff2)"\)', css)
    assert len(urls) >= 7
    for url in urls:
        font = (DOCS / "assets/stylesheets" / url).resolve()
        assert font.is_file(), f"{url} missing"
        assert (font.parent / "OFL.txt").is_file(), f"{font.parent.name} has no OFL.txt"
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert all(name in notice for name in ("Inter", "Source Serif 4", "JetBrains Mono"))


def test_the_repository_widget_does_not_call_the_github_api() -> None:
    partial = (ROOT / "overrides/partials/source.html").read_text(encoding="utf-8")
    assert 'class="md-source"' in partial
    assert 'data-md-component="source"' not in partial.split("-#}", 1)[1]


# -- Command-line reference hook -----------------------------------------------------------------------------
def sample_app() -> typer.Typer:
    app = typer.Typer(help="Sample tool.", add_completion=False)
    data = typer.Typer(help="Data commands.")

    @app.command()
    def doctor() -> None:
        """Check the install."""

    @app.command(hidden=True)
    def secret() -> None:
        """Hidden."""

    @data.command()
    def inspect(path: str) -> None:
        """Inspect a dataset."""

    app.add_typer(data, name="data")
    return app


def test_cli_reference_documents_every_visible_command_depth_first() -> None:
    markdown = docs_hooks.render_cli_reference(sample_app(), prog_name="tool")
    headings = re.findall(r"^#+ `[^`]+`", markdown, re.MULTILINE)
    assert headings == ["### `tool`", "### `tool doctor`", "### `tool data`", "#### `tool data inspect`"]
    assert "secret" not in markdown
    assert "Inspect a dataset." in markdown
    assert "\x1b[" not in markdown, "help text must be plain, without ANSI codes"
    assert not any(line != line.rstrip() for line in markdown.splitlines())


def test_cli_reference_fails_loudly_when_help_breaks() -> None:
    app = typer.Typer(add_completion=False)

    @app.callback(invoke_without_command=True)
    def main() -> None:
        raise RuntimeError

    with pytest.raises(RuntimeError, match="exited with code"):
        docs_hooks.help_text(app, ("missing",), "tool")


def test_hook_only_touches_the_page_with_the_marker() -> None:
    assert docs_hooks.on_page_markdown("# Title\n\nNo marker.") == "# Title\n\nNo marker."
    rendered = docs_hooks.on_page_markdown(f"# CLI\n\n{docs_hooks.CLI_MARKER}\n")
    assert docs_hooks.CLI_MARKER not in rendered
    assert "### `benchtop`" in rendered
    assert "--version" in rendered


def test_cli_page_carries_the_marker() -> None:
    assert docs_hooks.CLI_MARKER in (DOCS / "reference/cli.md").read_text(encoding="utf-8")


# -- Changelog (git-cliff) -----------------------------------------------------------------------------------
def test_changelog_page_includes_the_generated_file() -> None:
    assert '--8<-- "CHANGELOG.md"' in (DOCS / "project/changelog.md").read_text(encoding="utf-8")
    assert (ROOT / "CHANGELOG.md").read_text(encoding="utf-8").startswith("# Changelog\n")


def test_cliff_config_parses_and_skips_release_commits() -> None:
    cliff = tomllib.loads((ROOT / "cliff.toml").read_text(encoding="utf-8"))
    assert cliff["git"]["conventional_commits"] is True
    assert cliff["git"]["filter_unconventional"] is True
    assert {"message": "^chore\\(release\\)", "skip": True} in cliff["git"]["commit_parsers"]


def git_cliff() -> str:
    found = shutil.which("git-cliff", path=str(Path(sys.executable).parent)) or shutil.which("git-cliff")
    if found is None:
        pytest.fail("git-cliff is missing: run `uv sync --all-packages --all-groups`")
    return found


def test_git_cliff_groups_conventional_commits(tmp_path: Path) -> None:
    git = shutil.which("git")
    assert git, "git is required"
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "PATH": "",
        "HOME": str(tmp_path),
    }

    def run(*args: str) -> str:
        result = subprocess.run(
            args, cwd=tmp_path, env=env, capture_output=True, text=True, check=True, timeout=30
        )
        return result.stdout

    run(git, "init", "-q", "-b", "main")
    shutil.copy(ROOT / "cliff.toml", tmp_path / "cliff.toml")
    for message in (
        "feat(sim): add reach task",
        "fix(grade): round the Wilson bound down",
        "wip: half-done thing",
        "chore(release): 0.1.0",
        "ci: pin actions",
    ):
        run(git, "commit", "-q", "--allow-empty", "-m", message)
    changelog = run(git_cliff(), "--config", "cliff.toml", "--tag", "v0.1.0")
    assert "## 0.1.0 (" in changelog
    assert (
        changelog.index("### Features") < changelog.index("### Fixes") < changelog.index("### Build and CI")
    )
    assert "- **sim:** Add reach task" in changelog
    assert "- **grade:** Round the Wilson bound down" in changelog
    assert "half-done" not in changelog
    assert "chore(release)" not in changelog
    assert "<!--" not in changelog


# -- Link check config ---------------------------------------------------------------------------------------
def test_lychee_config_parses_and_explains_every_exclusion() -> None:
    text = (ROOT / "lychee.toml").read_text(encoding="utf-8")
    config = tomllib.loads(text)
    assert "429" in config["accept"]
    for pattern in config["exclude"]:
        line = next(
            i for i, row in enumerate(text.splitlines()) if repr(pattern)[1:-1] in row or pattern in row
        )
        assert text.splitlines()[line - 1].strip().startswith("#"), f"say why {pattern} is excluded"
