# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Check a built docs site for the house rules MkDocs cannot check (ADR-001, ADR-009, ui-excellence skill).

Usage: `uv run python tools/check_site.py site` after `uv run mkdocs build --strict`.

1. Privacy: a page never makes a request to another host when it loads. No external scripts, stylesheets,
   fonts, images or frames, no `url(...)` or `@import` of other hosts in CSS, no known CDN or analytics host
   in the site's JavaScript, and no GitHub repository widget (Material fetches its star count from
   api.github.com at runtime). Links (`<a href>`) to other sites are fine: a browser follows them only when a
   reader clicks.
2. Fonts: the preferred source of every `@font-face` exists in the site (a missing font fails silently).
3. Landmarks: every page declares its language, has a title, a viewport, a skip link, one `<main>` and exactly
   one `<h1>`, and every image has an `alt` attribute.

The checks are generator-agnostic on purpose, so a later move to Zensical (ADR-009) is held to the same rules.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

# Attributes that make the browser fetch a resource as the page loads, per tag.
FETCHING_ATTRIBUTES: dict[str, tuple[str, ...]] = {
    "script": ("src",),
    "img": ("src", "srcset"),
    "source": ("src", "srcset"),
    "iframe": ("src",),
    "embed": ("src",),
    "object": ("data",),
    "video": ("src", "poster"),
    "audio": ("src",),
    "track": ("src",),
    "input": ("src",),
}
# `<link rel=...>` values that load something (as opposed to canonical, alternate, license, ...).
FETCHING_RELS = {"stylesheet", "icon", "preload", "modulepreload", "prefetch", "preconnect", "dns-prefetch",
                 "manifest", "apple-touch-icon", "mask-icon"}  # fmt: skip
# Hosts whose appearance in shipped JavaScript means a runtime request to a CDN, a font service or analytics.
FORBIDDEN_SCRIPT_HOSTS = (
    "unpkg.com",
    "cdn.jsdelivr.net",
    "cdnjs.cloudflare.com",
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "www.googletagmanager.com",
    "www.google-analytics.com",
    "plausible.io",
)
# Material loads this polyfill only in browsers without ResizeObserver (none we support), so it is allowed.
ALLOWED_SCRIPT_URLS = ("https://unpkg.com/resize-observer-polyfill",)

ABSOLUTE_URL = re.compile(r"^\s*(?:https?:)?//", re.IGNORECASE)
CSS_URL = re.compile(r"""url\(\s*['"]?(?P<url>[^'")\s]+)""", re.IGNORECASE)
CSS_IMPORT = re.compile(r"""@import\s+(?:url\()?\s*['"]?(?P<url>[^'")\s;]+)""", re.IGNORECASE)
FONT_FACE = re.compile(r"@font-face\s*\{(?P<body>[^}]*)\}", re.IGNORECASE)
FONT_SRC = re.compile(r"(?:^|[;{\s])src\s*:(?P<value>[^;}]*)", re.IGNORECASE)
SCRIPT_URL = re.compile(
    r"""(?:https?:)?//(?P<host>[a-z0-9.-]+\.[a-z]{2,})(?P<path>[^\s'"`)]*)""", re.IGNORECASE
)


@dataclass(frozen=True)
class Problem:
    """One broken rule, located in the built site."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


def is_external(url: str, site_origin: str = "") -> bool:
    """Return True if `url` points to another host than the site's own origin (e.g. `https://x.github.io`)."""
    if not ABSOLUTE_URL.match(url):
        return False
    return not (site_origin and url.strip().lower().startswith(site_origin.lower().rstrip("/") + "/"))


def _srcset_urls(value: str) -> list[str]:
    return [part.strip().split()[0] for part in value.split(",") if part.strip()]


@dataclass
class _PageScan(HTMLParser):
    site_origin: str = ""
    requests: list[str] = field(default_factory=list)
    styles: list[str] = field(default_factory=list)
    lang: str | None = None
    title: str = ""
    h1_count: int = 0
    main_count: int = 0
    has_viewport: bool = False
    has_skip_link: bool = False
    has_source_widget: bool = False
    images_without_alt: int = 0
    _in_title: bool = False
    _in_style: bool = False
    _in_script: bool = False
    scripts: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__init__(convert_charrefs=True)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # noqa: PLR0912
        values = {name: value or "" for name, value in attrs}
        for name in FETCHING_ATTRIBUTES.get(tag, ()):
            if name in values:
                urls = _srcset_urls(values[name]) if name == "srcset" else [values[name]]
                self.requests += [
                    f"<{tag} {name}> {url}" for url in urls if is_external(url, self.site_origin)
                ]
        if tag == "link" and FETCHING_RELS & set(values.get("rel", "").lower().split()):
            href = values.get("href", "")
            if is_external(href, self.site_origin):
                self.requests.append(f"<link rel={values['rel']}> {href}")
        if "style" in values:
            self.styles.append(values["style"])
        if values.get("data-md-component") == "source":
            self.has_source_widget = True
        if tag == "html":
            self.lang = values.get("lang") or None
        elif tag == "title":
            self._in_title = True
        elif tag == "style":
            self._in_style = True
        elif tag == "script" and "src" not in values:
            self._in_script = True
        elif tag == "h1":
            self.h1_count += 1
        elif tag == "main":
            self.main_count += 1
        elif tag == "meta" and values.get("name") == "viewport":
            self.has_viewport = True
        elif tag == "a" and values.get("href", "").startswith("#") and "skip" in values.get("class", ""):
            self.has_skip_link = True
        elif tag == "img" and "alt" not in values:
            self.images_without_alt += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "style":
            self._in_style = False
        elif tag == "script":
            self._in_script = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._in_style:
            self.styles.append(data)
        elif self._in_script:
            self.scripts.append(data)


def css_requests(css: str, site_origin: str = "") -> list[str]:
    """Return every external URL that `css` loads through `url(...)` or `@import`."""
    found = [m["url"] for m in CSS_IMPORT.finditer(css)] + [m["url"] for m in CSS_URL.finditer(css)]
    return sorted({url for url in found if is_external(url, site_origin)})


def font_sources(css: str) -> list[str]:
    """Return the first, preferred relative `url(...)` of every `@font-face` rule in `css`.

    Browsers stop at the first source they can load, so only that one has to ship (later ones are fallbacks).
    """
    found = []
    for rule in FONT_FACE.finditer(css):
        source = FONT_SRC.search(rule["body"])
        first = CSS_URL.search(source["value"]) if source else None
        if first and not ABSOLUTE_URL.match(first["url"]) and not first["url"].startswith(("data:", "/")):
            found.append(first["url"])
    return found


def script_requests(script: str) -> list[str]:
    """Return URLs on known CDN, font or analytics hosts that shipped JavaScript could request."""
    found = set()
    for match in SCRIPT_URL.finditer(script):
        url = match[0]
        host = match["host"].lower()
        if host in FORBIDDEN_SCRIPT_HOSTS and not url.startswith(ALLOWED_SCRIPT_URLS):
            found.add(url)
    return sorted(found)


def check_page(html: str, path: str, site_origin: str = "") -> list[Problem]:
    """Check one HTML page for external requests and the required landmarks."""
    scan = _PageScan(site_origin=site_origin)
    scan.feed(html)
    scan.close()
    problems = [Problem(path, f"loads {request} from another host") for request in scan.requests]
    problems += [
        Problem(path, f"inline CSS loads {url} from another host")
        for url in css_requests("\n".join(scan.styles), site_origin)
    ]
    problems += [
        Problem(path, f"inline script may request {url} at runtime")
        for url in script_requests("\n".join(scan.scripts))
    ]
    if scan.has_source_widget:
        problems.append(
            Problem(path, "the repository widget fetches api.github.com; override partials/source.html")
        )
    checks = [
        (scan.lang is not None, "no `lang` on <html>"),
        (bool(scan.title.strip()), "empty <title>"),
        (scan.has_viewport, "no viewport <meta>"),
        # Material's 404 page has no content anchor to skip to; every other page must have the link.
        (scan.has_skip_link or path == "404.html", "no skip link to the content"),
        (scan.main_count == 1, f"{scan.main_count} <main> elements, expected 1"),
        (scan.h1_count == 1, f"{scan.h1_count} <h1> headings, expected 1 (give the page one `# Title`)"),
        (scan.images_without_alt == 0, f"{scan.images_without_alt} <img> without `alt`"),
    ]
    return problems + [Problem(path, message) for ok, message in checks if not ok]


def check_site(site: Path, site_origin: str = "") -> list[Problem]:
    """Check every page, stylesheet and script of the built site in `site`."""
    problems: list[Problem] = []
    for file in sorted(site.rglob("*")):
        rel = str(file.relative_to(site))
        if file.suffix == ".html":
            problems += check_page(file.read_text(encoding="utf-8"), rel, site_origin)
        elif file.suffix == ".css":
            css = file.read_text(encoding="utf-8")
            problems += [
                Problem(rel, f"loads {url} from another host") for url in css_requests(css, site_origin)
            ]
            problems += [
                Problem(rel, f"@font-face source {url} is missing; the font would silently fall back")
                for url in font_sources(css)
                if not (file.parent / url.split("?")[0].split("#")[0]).is_file()
            ]
        elif file.suffix in {".js", ".mjs"}:
            script = file.read_text(encoding="utf-8", errors="replace")
            problems += [Problem(rel, f"may request {url} at runtime") for url in script_requests(script)]
    return problems


def site_origin_of(config: Path) -> str:
    """Read `site_url` from mkdocs.yml without evaluating its Python tags; return '' when there is none."""
    if not config.is_file():
        return ""
    match = re.search(r"^site_url:\s*(\S+)", config.read_text(encoding="utf-8"), re.MULTILINE)
    return match[1].strip("'\"") if match else ""


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python tools/check_site.py SITE_DIR   (build it first: uv run mkdocs build --strict)")
        return 2
    site = Path(args[0])
    if not (site / "index.html").is_file():
        print(
            f"{site}/index.html not found: the site is not built. Run `uv run mkdocs build --strict` first."
        )
        return 2
    pages = sum(1 for _ in site.rglob("*.html"))
    problems = check_site(site, site_origin_of(Path("mkdocs.yml")))
    if problems:
        print(f"check_site: {len(problems)} problem(s) in {site}/ ({pages} pages):")
        for problem in problems:
            print(f"  ✗ {problem}")
        print("Fix the page or template, rebuild with `uv run mkdocs build --strict`, then rerun this check.")
        return 1
    print(f"check_site: ✓ {pages} pages: no external requests, all fonts present, landmarks in place.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
