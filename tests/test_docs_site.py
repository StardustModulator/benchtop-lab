# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The docs site configuration (S04, ADR-009): features, nav, privacy rules, the CLI hook and the changelog.

The strict build itself runs as `make docs` (gate and the Docs workflow); these tests pin down the rules that
a passing build alone would not notice being dropped.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path
from typing import Any, Self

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
    lessons = {uri for uri in docs_hooks.lesson_files() if uri.endswith(".md")}
    for name in listed:
        assert (DOCS / name).is_file() or name in lessons, f"nav entry {name} has no file"
    # `exclude_docs` keeps assets/ and launch/ out of the site, so they are not nav pages either.
    pages = {
        p.relative_to(DOCS).as_posix()
        for p in DOCS.rglob("*.md")
        if "assets" not in p.parts and p.relative_to(DOCS).parts[0] != "launch"
    }
    pages |= lessons
    assert pages == set(listed), f"pages missing from the nav: {sorted(pages - set(listed))}"


def test_launch_material_is_excluded_from_the_site_and_navigation(config: dict[str, Any]) -> None:
    """Exclude the entire launch directory, including images and any future posts."""
    excluded = [line.strip() for line in str(config["exclude_docs"]).splitlines()]
    assert "/launch/" in excluded
    assert not any(name.startswith("launch/") for name in nav_files(config["nav"]))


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


@pytest.mark.parametrize(
    "path",
    sorted(DOCS.rglob("*.md")),
    ids=lambda p: p.relative_to(DOCS).as_posix() if isinstance(p, Path) else "",
)
def test_front_matter_parses_as_a_mapping(path: Path) -> None:
    """MkDocs renders front matter that is not valid YAML as page text, and `--strict` does not notice.

    A colon followed by a space in an unquoted value (`description: The first release: seven tasks`) is the
    usual cause; quote the value.
    """
    page = path.relative_to(ROOT)
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return
    block, separator, _ = text[4:].partition("\n---\n")
    assert separator, f"{page} opens front matter with --- but never closes it"
    try:
        meta = yaml.safe_load(block)
    except yaml.YAMLError as exc:
        pytest.fail(f"{page} front matter is not valid YAML (quote values that contain ': '): {exc}")
    assert isinstance(meta, dict), f"{page} front matter is not a mapping"
    for key in ("title", "description"):
        assert meta.get(key) is None or isinstance(meta[key], str), f"{page}: {key} is not text"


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
    assert re.findall(r"url\(([^)]+)\)", css) == [f'"../fonts/{WEB_FONT}"'], "one local file, nothing remote"
    fonts = sorted((DOCS / "assets/fonts").glob("*/*.woff2"))
    assert DOCS / "assets/fonts" / WEB_FONT in fonts
    # The unused faces kept from ADR-025 too: every redistributed copy needs its licence beside it.
    for font in fonts:
        licences = [font.parent / name for name in ("OFL.txt", "License.txt")]
        texts = [path.read_text(encoding="utf-8") for path in licences if path.is_file()]
        assert any("SIL OPEN FONT LICENSE Version 1.1" in text for text in texts), f"{font} has no licence"
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "with Reserved Font Name Dune Rise" in notice
    assert all(name in notice for name in ("Instrument Serif", "Geist and Geist Mono"))


WEB_FONT = "dune-rise/Dune_Rise.woff2"
# Token -> the generic family that ends its stack, so a character Dune Rise lacks is still drawn.
FONT_TOKENS = {"--font-display": "sans-serif", "--font-sans": "sans-serif", "--font-mono": "monospace"}


def test_the_one_family_of_adr_075_is_the_only_web_font() -> None:
    css = (DOCS / "assets/stylesheets/fonts.css").read_text(encoding="utf-8")
    assert re.findall(r'font-family:\s*"([^"]+)"', css) == ["Dune Rise"]
    # Dune Rise has one weight and no italic; never let the browser fake either.
    assert re.search(r'"Dune Rise";\s*font-style: normal;\s*font-weight: 400;\s*font-display: swap;', css)
    theme = (DOCS / "assets/stylesheets/theme.css").read_text(encoding="utf-8")
    assert re.search(r"^body \{[^}]*font-synthesis: none;", theme, re.MULTILINE)


def test_each_font_token_starts_with_dune_rise_and_ends_with_a_system_fallback() -> None:
    tokens = (DOCS / "assets/stylesheets/tokens.css").read_text(encoding="utf-8")
    for token, generic in FONT_TOKENS.items():
        match = re.search(rf"{token}:\s*([^;]+);", tokens)
        assert match, f"{token} missing from tokens.css"
        stack = [family.strip() for family in match[1].split(",")]
        assert stack[0] == '"Dune Rise"', match[1]
        assert stack[-1] == generic, match[1]
        assert len(stack) > 2, f"{token} names no system font before {generic}"
    retired = (
        "Inter",
        "Source Serif",
        "JetBrains Mono",
        "Satoshi",
        "General Sans",
        "Instrument Serif",
        "Geist",
    )
    for path in (DOCS / "assets/stylesheets").glob("*.css"):
        text = path.read_text(encoding="utf-8")
        assert not any(f'"{name}' in text for name in retired), f"{path.name} still names a retired font"


def test_the_preloaded_font_is_the_one_the_style_sheet_loads() -> None:
    template = (ROOT / "overrides/main.html").read_text(encoding="utf-8")
    preloads = re.findall(r"'(assets/fonts/[^']+\.woff2)'", template)
    assert preloads == [f"assets/fonts/{WEB_FONT}"]
    assert all((DOCS / url).is_file() for url in preloads)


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


# -- Build-time fonts for self-hosted third-party stylesheets ------------------------------------------------


KATEX_CSS = (
    "@font-face{font-family:KaTeX_Main;src:url(fonts/KaTeX_Main-Regular.woff2) format('woff2'),"
    "url(fonts/KaTeX_Main-Regular.woff) format('woff')}"
    "@font-face{font-family:X;src:url('fonts/X.woff2')}.k{background:url(data:image/png;base64,AA)}"
)


def katex_site(root: Path, css: str = KATEX_CSS) -> Path:
    stylesheet = root / "site/assets/external/unpkg.com/katex@0.19.1/dist/katex.min.css"
    stylesheet.parent.mkdir(parents=True)
    stylesheet.write_text(css, encoding="utf-8")
    return root / "site"


def test_relative_fonts_lists_each_relative_woff2_once() -> None:
    css = KATEX_CSS + "@font-face{src:url(fonts/X.woff2)}@font-face{src:url(https://cdn.example/y.woff2)}"
    assert docs_hooks.relative_fonts(css) == ["fonts/KaTeX_Main-Regular.woff2", "fonts/X.woff2"]


def test_fonts_are_downloaded_once_from_the_stylesheets_origin_and_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched: list[str] = []

    def fake_download(url: str, target: Path) -> None:
        fetched.append(url)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"wOF2")

    monkeypatch.setattr(docs_hooks, "download", fake_download)
    cache = tmp_path / "cache"
    site = katex_site(tmp_path)
    written = docs_hooks.self_host_relative_fonts(site, cache)
    fonts = site / "assets/external/unpkg.com/katex@0.19.1/dist/fonts"
    assert written == [(fonts / "KaTeX_Main-Regular.woff2").resolve(), (fonts / "X.woff2").resolve()]
    assert fetched == [
        "https://unpkg.com/katex@0.19.1/dist/fonts/KaTeX_Main-Regular.woff2",
        "https://unpkg.com/katex@0.19.1/dist/fonts/X.woff2",
    ]
    # A clean rebuild copies from the cache without touching the network; an existing file is left alone.
    shutil.rmtree(fonts)
    assert len(docs_hooks.self_host_relative_fonts(site, cache)) == 2
    assert docs_hooks.self_host_relative_fonts(site, cache) == []
    assert len(fetched) == 2


def test_a_font_path_that_leaves_the_external_directory_is_refused(tmp_path: Path) -> None:
    site = katex_site(tmp_path, "@font-face{src:url(../../../../../../evil.woff2)}")
    with pytest.raises(RuntimeError, match="leaves assets/external"):
        docs_hooks.self_host_relative_fonts(site, tmp_path / "cache")


def test_download_refuses_plain_http(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="only https://"):
        docs_hooks.download("http://unpkg.com/x.woff2", tmp_path / "x.woff2")


def test_download_failure_says_what_to_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def offline(url: str, timeout: float) -> None:
        raise OSError("network is unreachable")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    with pytest.raises(RuntimeError, match="check the network and rerun `uv run mkdocs build --strict`"):
        docs_hooks.download("https://unpkg.com/x.woff2", tmp_path / "x.woff2")
    assert not (tmp_path / "x.woff2").exists()


def test_post_build_hook_uses_the_configured_site_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []

    def record(site: Path) -> list[Path]:
        seen.append(site)
        return []

    monkeypatch.setattr(docs_hooks, "self_host_relative_fonts", record)
    docs_hooks.on_post_build({"site_dir": str(tmp_path / "site")})
    assert seen == [tmp_path / "site"]


# -- Accessibility and typography fixes found by rendering the site (axe-core, screenshots) ------------------


def test_progress_bar_without_an_accessible_name_stays_off(config: dict[str, Any]) -> None:
    assert "navigation.instant.progress" not in config["theme"]["features"]


def test_wide_tables_and_code_are_keyboard_scrollable(config: dict[str, Any]) -> None:
    assert "assets/javascripts/a11y.js" in config["extra_javascript"]
    script = (DOCS / "assets/javascripts/a11y.js").read_text(encoding="utf-8")
    assert ".md-typeset__scrollwrap" in script
    assert "pre > code" in script
    assert 'tabindex: "0"' in script
    assert "document$.subscribe(update)" in script, "rerun after every instant navigation"


def test_prose_gets_typographic_quotes_and_dashes(config: dict[str, Any]) -> None:
    assert "smarty" in extensions(config)


def test_logo_is_an_inline_icon_that_follows_the_theme_colour(config: dict[str, Any]) -> None:
    assert "logo" not in config["theme"], "an <img> logo cannot follow the dark theme's text colour"
    assert config["theme"]["icon"]["logo"] == "benchtop/logo"
    svg = (ROOT / "overrides/.icons/benchtop/logo.svg").read_text(encoding="utf-8")
    assert 'stroke="currentColor"' in svg


class _FakeResponse:
    def __init__(self, url: str, body: bytes) -> None:
        self.url, self.body = url, body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def geturl(self) -> str:
        return self.url

    def read(self, size: int = -1) -> bytes:
        return self.body if size < 0 else self.body[:size]


@pytest.mark.parametrize(
    ("final_url", "body", "reason"),
    [
        ("http://unpkg.com/x.woff2", b"wOF2data", "redirected to http://"),
        ("https://unpkg.com/x.woff2", b"<html>Not found</html>", "did not return a WOFF2 font"),
        (
            "https://unpkg.com/x.woff2",
            b"wOF2" + b"0" * docs_hooks.MAX_FONT_BYTES,
            "did not return a WOFF2 font",
        ),
    ],
)
def test_download_refuses_redirects_to_http_and_non_fonts(
    final_url: str, body: bytes, reason: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: _FakeResponse(final_url, body))
    with pytest.raises(RuntimeError, match=reason):
        docs_hooks.download("https://unpkg.com/x.woff2", tmp_path / "x.woff2")
    assert not (tmp_path / "x.woff2").exists(), "nothing is cached or shipped"


def test_download_writes_a_real_font(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://unpkg.com/x.woff2"
    monkeypatch.setattr(urllib.request, "urlopen", lambda _url, timeout: _FakeResponse(url, b"wOF2font"))
    docs_hooks.download(url, tmp_path / "fonts/x.woff2")
    assert (tmp_path / "fonts/x.woff2").read_bytes() == b"wOF2font"


def test_vendored_fonts_match_their_recorded_checksums() -> None:
    records = sorted((DOCS / "assets/fonts").glob("*/UPSTREAM.md"))
    assert {r.parent.name for r in records} == {"dune-rise", "geist", "geist-mono", "instrument-serif"}
    for record in records:
        table = dict(
            re.findall(r"^\| `([^`]+\.woff2)` \| `([0-9a-f]{64})` \|$", record.read_text("utf-8"), re.M)
        )
        fonts = {p.name for p in record.parent.glob("*.woff2")}
        assert set(table) == fonts, f"{record}: checksum table and files differ"
        for name, digest in table.items():
            actual = hashlib.sha256((record.parent / name).read_bytes()).hexdigest()
            assert actual == digest, f"{record.parent.name}/{name} differs from its UPSTREAM.md record"


def test_the_report_cards_embed_the_same_font_and_licence_as_the_site() -> None:
    site = DOCS / "assets/fonts/dune-rise"
    report = ROOT / "packages/benchtop-grade/src/benchtop_grade/report/assets/fonts"
    assert (report / "Dune_Rise.woff2").read_bytes() == (site / "Dune_Rise.woff2").read_bytes()
    assert (report / "License-Dune-Rise.txt").read_bytes() == (site / "License.txt").read_bytes()


def test_print_uses_the_light_palette_whatever_the_screen_theme() -> None:
    css = (DOCS / "assets/stylesheets/tokens.css").read_text(encoding="utf-8")
    light = dict(re.findall(r"(--color-[\w-]+):\s*(#[0-9A-Fa-f]{6});", css.split("[data-md-color-scheme")[0]))
    printed = dict(re.findall(r"(--color-[\w-]+):\s*(#[0-9A-Fa-f]{6});", css.split("@media print")[1]))
    assert printed == light


def test_wide_maths_and_diagrams_are_keyboard_scrollable_too() -> None:
    script = (DOCS / "assets/javascripts/a11y.js").read_text(encoding="utf-8")
    assert ".katex-display" in script
    assert "div.arithmatex" in script, "the arithmatex wrapper scrolls too (axe, S24)"
    assert ".mermaid" in script
    assert ".tabbed-labels" in script
    assert "document.fonts.ready.then(update)" in script


OWN_FILE_LINK = re.compile(
    r"https://github\.com/StardustModulator/benchtop-lab/(?:blob|tree)/main/([^)\s\"'#>`]+)"
)
MARKDOWN_SOURCES = sorted(
    [
        *ROOT.glob("*.md"),
        *DOCS.rglob("*.md"),
        *ROOT.glob("packages/*/README.md"),
        *ROOT.glob("baselines/datasets/**/*.md"),
        *ROOT.glob(".github/**/*.md"),
    ]
)


@pytest.mark.parametrize("path", MARKDOWN_SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_to_this_repository_point_at_files_that_exist(path: Path) -> None:
    # lychee skips these (GitHub rate-limits runners on its own pages), so they are checked here, offline.
    for target in OWN_FILE_LINK.findall(path.read_text(encoding="utf-8")):
        assert (ROOT / target.rstrip("/.,")).exists(), f"{path.relative_to(ROOT)} links to missing {target}"


def test_own_file_links_are_found_in_markdown_and_angle_brackets() -> None:
    text = f"see [CLAUDE.md]({REPO_URL}/blob/main/CLAUDE.md#rules) and <{REPO_URL}/tree/main/packages/>."
    assert OWN_FILE_LINK.findall(text) == ["CLAUDE.md", "packages/"]


def test_table_cells_do_not_use_attribute_lists_on_plain_text() -> None:
    # Regression (S24): `[0.40, 0.89]{ .interval }` in a table cell rendered the braces literally, because
    # attr_list only attaches to an inline element. Tables use `<span class="interval">` instead.
    attribute_list = re.compile(r"\{:?\s*\.[\w-]+[^}]*\}")
    offenders = [
        f"{page.relative_to(DOCS)}:{number}"
        for page in sorted(DOCS.rglob("*.md"))
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), start=1)
        if line.lstrip().startswith("|") and attribute_list.search(re.sub(r"`[^`]*`", "", line))
    ]
    assert not offenders, f"attribute list on plain text in a table cell: {offenders}"


def test_a_table_inside_its_scroll_wrapper_never_scrolls_itself() -> None:
    """axe (S31): a table one pixel wider than its box made a second, unfocusable scroll region at 320 px."""
    css = (DOCS / "assets/stylesheets/theme.css").read_text(encoding="utf-8")
    rule = re.search(r"\.md-typeset \.md-typeset__scrollwrap table:not\(\[class\]\) \{([^}]*)\}", css)
    assert rule is not None
    assert "overflow: visible;" in rule.group(1)


def test_every_registered_task_has_a_card_page_in_the_nav(config: dict[str, Any]) -> None:
    from benchtop_sim import TASKS
    from benchtop_sim.taskdocs import card_marker

    nav = yaml.safe_dump(config["nav"])
    tasks_dir = DOCS / "reference" / "tasks"
    for name in TASKS:
        page = tasks_dir / f"{name}.md"
        assert page.is_file(), f"add docs/reference/tasks/{name}.md with {card_marker(name)}"
        assert card_marker(name) in page.read_text(encoding="utf-8")
        assert f"reference/tasks/{name}.md" in nav
    assert {path.stem for path in tasks_dir.glob("*.md")} - {"index"} == set(TASKS)


def test_task_markers_render_cards_and_reject_unknown_tasks() -> None:
    page = "# push\n\n<!-- benchtop:task-card push -->\n\n<!-- benchtop:task-index -->\n"
    rendered = docs_hooks.on_page_markdown(page)
    assert "<!-- benchtop:" not in rendered
    assert "## Metrics" in rendered
    assert "[`pick_lift`](pick_lift.md)" in rendered
    assert docs_hooks.on_page_markdown("plain page") == "plain page"
    with pytest.raises(RuntimeError, match="not a registered task"):
        docs_hooks.on_page_markdown("<!-- benchtop:task-card nope -->")


# -- Project lessons served from projects/<project>/lesson/ --------------------------------------------------


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_lesson_files_map_each_lesson_to_its_project_on_the_site(tmp_path: Path) -> None:
    page = _write(tmp_path / "projects/p9_demo/lesson/01-intro.md")
    image = _write(tmp_path / "projects/p9_demo/lesson/img/arm.svg")
    _write(tmp_path / "projects/p9_demo/lesson/.draft.md")
    _write(tmp_path / "projects/p9_demo/lesson/__pycache__/x.pyc")
    _write(tmp_path / "projects/p9_demo/README.md")
    assert docs_hooks.lesson_files(tmp_path) == {
        "projects/p9_demo/01-intro.md": page,
        "projects/p9_demo/img/arm.svg": image,
    }


def test_the_real_p0_lesson_is_served() -> None:
    files = docs_hooks.lesson_files()
    assert files["projects/p0_setup/index.md"] == ROOT / "projects/p0_setup/lesson/index.md"


def test_lesson_edit_links_resolve_to_the_project_folder_on_github(config: dict[str, Any]) -> None:
    from urllib.parse import urljoin

    edit = docs_hooks.lesson_edit_uri("projects/p0_setup/02-meet-the-so101.md")
    url = urljoin(f"{REPO_URL}/", config["edit_uri"] + edit)
    assert url == f"{REPO_URL}/edit/main/projects/p0_setup/lesson/02-meet-the-so101.md"


def test_a_lesson_page_that_shadows_a_docs_page_stops_the_build() -> None:
    class Files:
        def get_file_from_path(self, path: str) -> object:
            return object()

    with pytest.raises(RuntimeError, match="keep lesson pages in the project folder"):
        docs_hooks.on_files(Files(), config={})


QUIZ = """
questions:
  - id: q01
    chapter: 02-meet
    text: "Which joint
      is index 3?"
    choices: {a: "`elbow_flex`", b: "`wrist_flex`"}
"""


def test_the_quiz_marker_renders_numbered_questions_with_chapter_links(tmp_path: Path) -> None:
    _write(tmp_path / "projects/p9_demo/quiz.yaml", QUIZ)
    out = docs_hooks.render_quiz_markers("A\n<!-- benchtop:quiz projects/p9_demo/quiz.yaml -->\nB", tmp_path)
    assert '<div class="quiz" markdown>' in out
    assert "1. Which joint is index 3? " in out
    assert "`q01` · [chapter 2](02-meet.md)" in out
    assert "    - **a** · `elbow_flex`\n    - **b** · `wrist_flex`" in out
    assert out.startswith("A\n")
    assert out.endswith("\nB")


def test_a_quiz_marker_without_questions_stops_the_build(tmp_path: Path) -> None:
    _write(tmp_path / "projects/p9_demo/quiz.yaml", "title: no questions\n")
    with pytest.raises(RuntimeError, match="has no `questions`"):
        docs_hooks.render_quiz_markers("<!-- benchtop:quiz projects/p9_demo/quiz.yaml -->", tmp_path)


def test_text_without_a_quiz_marker_is_unchanged() -> None:
    assert docs_hooks.render_quiz_markers("<!-- benchtop:quiz ../../etc/passwd -->") == (
        "<!-- benchtop:quiz ../../etc/passwd -->"
    )


@pytest.mark.parametrize(
    "question",
    ['{id: q07, chapter: intro, text: "?", choices: {a: x}}', '{id: q07, chapter: 01-intro, text: "?"}'],
)
def test_a_quiz_question_without_a_numbered_chapter_or_choices_is_named(
    tmp_path: Path, question: str
) -> None:
    _write(tmp_path / "projects/p9_demo/quiz.yaml", f"questions:\n  - {question}\n")
    with pytest.raises(RuntimeError, match="question q07 needs `chapter`"):
        docs_hooks.render_quiz_markers("<!-- benchtop:quiz projects/p9_demo/quiz.yaml -->", tmp_path)
