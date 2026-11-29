# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/check_site.py: the built site makes no requests to other hosts and every page has its landmarks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import check_site

if TYPE_CHECKING:
    from pathlib import Path

ORIGIN = "https://stardustmodulator.github.io/benchtop-lab/"


def page(head: str = "", body: str = "<h1>Title</h1>", lang: str = ' lang="en"') -> str:
    """A minimal page that passes every landmark check, with `head` and `body` spliced in."""
    return (
        f'<!doctype html><html{lang}><head><meta name="viewport" content="width=device-width">'
        f"<title>Benchtop Lab</title>{head}</head>"
        f'<body><a href="#title" class="md-skip">Skip to content</a><main>{body}</main></body></html>'
    )


def messages(html: str, path: str = "index.html") -> list[str]:
    return [problem.message for problem in check_site.check_page(html, path, ORIGIN)]


def test_a_clean_page_passes() -> None:
    assert messages(page()) == []


@pytest.mark.parametrize(
    ("url", "external"),
    [
        ("https://unpkg.com/katex.js", True),
        ("http://example.org/a.png", True),
        ("//cdn.example.org/a.js", True),
        ("  HTTPS://Example.org/x", True),
        ("assets/javascripts/bundle.js", False),
        ("../assets/fonts/inter.woff2", False),
        ("/benchtop-lab/assets/x.css", False),
        ("data:image/svg+xml;base64,AAAA", False),
        (ORIGIN + "assets/external/unpkg.com/mermaid.js", False),
        ("https://stardustmodulator.github.io/other-project/x.js", True),
    ],
)
def test_external_urls_are_recognised(url: str, external: bool) -> None:
    assert check_site.is_external(url, ORIGIN) is external


def test_without_a_site_origin_every_absolute_url_is_external() -> None:
    assert check_site.is_external(ORIGIN + "x.js")


@pytest.mark.parametrize(
    "head",
    [
        '<script src="https://cdn.jsdelivr.net/npm/mermaid.js"></script>',
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">',
        '<link rel="preconnect" href="https://fonts.gstatic.com">',
        '<link rel="icon" href="//example.org/favicon.ico">',
        '<link rel="Preload Stylesheet" href="https://example.org/a.css">',
        "<style>@import url('https://fonts.googleapis.com/css2?family=Inter');</style>",
        '<style>body { background: url("https://example.org/bg.png") }</style>',
    ],
)
def test_external_requests_in_the_head_are_reported(head: str) -> None:
    found = messages(page(head=head))
    assert len(found) == 1
    assert "another host" in found[0]


@pytest.mark.parametrize(
    "body",
    [
        '<img alt="arm" src="https://example.org/arm.png">',
        '<img alt="arm" src="arm.png" srcset="arm@2x.png 2x, https://example.org/arm@3x.png 3x">',
        '<iframe title="video" src="https://www.youtube.com/embed/x"></iframe>',
        '<video src="clip.mp4" poster="https://example.org/poster.jpg"></video>',
        '<div style="background-image: url(//example.org/x.png)"></div>',
    ],
)
def test_external_requests_in_the_body_are_reported(body: str) -> None:
    assert any("another host" in message for message in messages(page(body="<h1>T</h1>" + body)))


@pytest.mark.parametrize(
    "head",
    [
        '<link rel="canonical" href="https://stardustmodulator.github.io/benchtop-lab/">',
        '<link rel="license" href="https://creativecommons.org/licenses/by/4.0/">',
        '<script src="assets/javascripts/bundle.js"></script>',
        '<link rel="stylesheet" href="assets/external/unpkg.com/katex.min.css">',
        f'<script src="{ORIGIN}assets/external/unpkg.com/katex.min.js"></script>',
    ],
)
def test_links_and_same_site_assets_are_allowed(head: str) -> None:
    body = '<h1>T</h1><a href="https://github.com/StardustModulator/benchtop-lab">Source</a>'
    assert messages(page(head=head, body=body)) == []


def test_the_github_repository_widget_is_reported() -> None:
    body = '<h1>T</h1><a href="https://github.com/x/y" class="md-source" data-md-component="source">x/y</a>'
    assert any("api.github.com" in message for message in messages(page(body=body)))


@pytest.mark.parametrize(
    ("html", "expected"),
    [
        (page(lang=""), "no `lang` on <html>"),
        (page().replace("<title>Benchtop Lab</title>", "<title> </title>"), "empty <title>"),
        (page().replace('<meta name="viewport" content="width=device-width">', ""), "no viewport <meta>"),
        (page().replace('class="md-skip"', 'class="md-header"'), "no skip link to the content"),
        (page().replace("<main>", "<div>").replace("</main>", "</div>"), "0 <main> elements, expected 1"),
        (page(body="<p>no heading</p>"), "0 <h1> headings"),
        (page(body="<h1>A</h1><h1>B</h1>"), "2 <h1> headings"),
        (page(body='<h1>A</h1><img src="a.png">'), "1 <img> without `alt`"),
    ],
)
def test_missing_landmarks_are_reported(html: str, expected: str) -> None:
    assert any(message.startswith(expected) for message in messages(html)), messages(html)


def test_the_404_page_may_omit_the_skip_link() -> None:
    html = page().replace('class="md-skip"', 'class="md-header"')
    assert messages(html, "404.html") == []


def test_an_empty_alt_marks_a_decorative_image_and_passes() -> None:
    assert messages(page(body='<h1>A</h1><img src="rule.svg" alt="">')) == []


def test_css_requests_find_imports_and_urls_but_not_local_files() -> None:
    css = """
    @import "https://example.org/a.css";
    @font-face { src: url("../fonts/inter.woff2") format("woff2"); }
    .x { background: url(https://example.org/b.png); }
    .y { mask: url('data:image/svg+xml;utf8,<svg/>'); }
    """
    assert check_site.css_requests(css) == ["https://example.org/a.css", "https://example.org/b.png"]


def test_script_requests_flag_cdn_and_analytics_hosts_only() -> None:
    script = """
    load("https://unpkg.com/mermaid@11/dist/mermaid.min.js");
    load("https://unpkg.com/resize-observer-polyfill");
    gtag("https://www.googletagmanager.com/gtag/js?id=G-1");
    open(`https://github.com/${repo}`);
    load("https://stardustmodulator.github.io/benchtop-lab/assets/external/unpkg.com/mermaid@11/x.js");
    """
    assert check_site.script_requests(script) == [
        "https://unpkg.com/mermaid@11/dist/mermaid.min.js",
        "https://www.googletagmanager.com/gtag/js?id=G-1",
    ]


def write_site(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_check_site_walks_pages_stylesheets_and_scripts(tmp_path: Path) -> None:
    site = write_site(
        tmp_path,
        {
            "index.html": page(),
            "guide/index.html": page(body="<p>no title</p>"),
            "assets/theme.css": "@import url(https://fonts.googleapis.com/css2);",
            "assets/app.js": 'fetch("https://cdn.jsdelivr.net/x.js")',
            "assets/app.js.map": '"https://unpkg.com/ignored-in-source-maps"',
        },
    )
    problems = [str(problem) for problem in check_site.check_site(site, ORIGIN)]
    assert problems == [
        "assets/app.js: may request https://cdn.jsdelivr.net/x.js at runtime",
        "assets/theme.css: loads https://fonts.googleapis.com/css2 from another host",
        "guide/index.html: 0 <h1> headings, expected 1 (give the page one `# Title`)",
    ]


def test_main_reports_problems_and_how_to_fix_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    site = write_site(tmp_path, {"index.html": page(head='<script src="https://unpkg.com/x.js"></script>')})
    assert check_site.main([str(site)]) == 1
    out = capsys.readouterr().out
    assert "1 problem(s)" in out
    assert "uv run mkdocs build --strict" in out


def test_main_passes_a_clean_site(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    site = write_site(tmp_path, {"index.html": page(), "404.html": page()})
    assert check_site.main([str(site)]) == 0
    assert "✓ 2 pages" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["a", "b"]])
def test_main_explains_its_usage(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert check_site.main(argv) == 2
    assert "usage:" in capsys.readouterr().out


def test_main_says_to_build_the_site_first(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert check_site.main([str(tmp_path / "site")]) == 2
    assert "mkdocs build --strict" in capsys.readouterr().out


def test_site_origin_is_read_from_the_mkdocs_config(tmp_path: Path) -> None:
    config = tmp_path / "mkdocs.yml"
    assert check_site.site_origin_of(config) == ""
    config.write_text("site_name: X\nsite_url: 'https://example.org/docs/'\n", encoding="utf-8")
    assert check_site.site_origin_of(config) == "https://example.org/docs/"
    config.write_text("site_name: X\n", encoding="utf-8")
    assert check_site.site_origin_of(config) == ""


def test_font_sources_return_the_preferred_relative_source_of_each_font_face() -> None:
    css = """
    @font-face { font-family: A; src: url(fonts/a.woff2) format("woff2"), url(fonts/a.woff) format("woff"); }
    @font-face{font-family:B;src:url("../fonts/b.woff2")format("woff2")}
    @font-face { font-family: C; src: url(data:font/woff2;base64,AAAA); }
    @font-face { font-family: D; src: url(https://example.org/d.woff2); }
    @font-face { font-family: E; font-display: swap; }
    .not-a-font { background: url(img/x.png); }
    """
    assert check_site.font_sources(css) == ["fonts/a.woff2", "../fonts/b.woff2"]


def test_a_missing_font_file_is_reported(tmp_path: Path) -> None:
    site = write_site(
        tmp_path,
        {
            "index.html": page(),
            "assets/katex.css": "@font-face{src:url(fonts/Main.woff2)format('woff2'),url(fonts/Main.ttf)}",
            "assets/ok.css": "@font-face{src:url(fonts/Here.woff2?v=1)}",
            "assets/fonts/Here.woff2": "",
        },
    )
    assert [str(problem) for problem in check_site.check_site(site, ORIGIN)] == [
        "assets/katex.css: @font-face source fonts/Main.woff2 is missing; the font would silently fall back"
    ]


def test_inline_scripts_that_load_analytics_are_reported() -> None:
    loader = '<script>var s=document.createElement("script");s.src="https://www.googletagmanager.com/gtag/js";</script>'
    found = messages(page(head=loader))
    assert found == ["inline script may request https://www.googletagmanager.com/gtag/js at runtime"]


def test_inline_scripts_without_external_hosts_pass() -> None:
    assert messages(page(head='<script>var config = {"base": "."};</script>')) == []
