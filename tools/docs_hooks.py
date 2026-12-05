# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""MkDocs hooks for the Benchtop Lab docs site (registered under `hooks:` in mkdocs.yml).

- The command-line reference is rendered from the installed `benchtop` application at build time, so the page
  cannot drift from the code. Task cards (`docs/reference/tasks/`) are generated from the registered tasks the
  same way (`benchtop_sim.taskdocs`).
- Project lessons live beside their code in `projects/<project>/lesson/` (PLAN §5.2) and are served at
  `projects/<project>/` on the site; their "edit on GitHub" links point at the real files. A
  `<!-- benchtop:quiz projects/<project>/quiz.yaml -->` marker renders that project's quiz questions.
- Fonts that self-hosted third-party stylesheets reference by relative URL (KaTeX's `url(fonts/...woff2)`) are
  fetched at build time too. The privacy plugin rewrites absolute URLs only, so without this the maths would
  silently fall back to system fonts.
"""

from __future__ import annotations

import re
import shutil
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import typer.main
import yaml
from mkdocs.structure.files import File
from typer.testing import CliRunner

if TYPE_CHECKING:
    from collections.abc import Iterator


class CommandLike(Protocol):
    """The part of a Click command this hook reads. Typer bundles its own Click, so no `click` import here."""

    hidden: bool


ROOT = Path(__file__).resolve().parents[1]
PROJECTS = "projects"
LESSON_DIR = "lesson"
QUIZ_MARKER = re.compile(r"<!-- benchtop:quiz (?P<path>projects/[a-z0-9_]+/quiz\.yaml) -->")
CLI_MARKER = "<!-- benchtop:cli-reference -->"
TASK_CARD = re.compile(r"<!-- benchtop:task-card (?P<name>[a-z0-9_]+) -->")
EXTERNAL_DIR = "assets/external"  # the privacy plugin's `assets_fetch_dir`
FONT_CACHE = Path(".cache/mkdocs-privacy/relative-fonts")
# `url(fonts/a.woff2)`, quoted or not; not `url(https://...)`, `url(data:...)` or `url(/root/relative)`.
RELATIVE_WOFF2 = re.compile(
    r"""url\(\s*['"]?(?![a-z][a-z0-9+.-]*:|/)(?P<path>[^'")\s]+\.woff2)['"]?\s*\)""", re.I
)
FETCH_TIMEOUT_S = 30
MAX_FONT_BYTES = 2_000_000
WOFF2_MAGIC = b"wOF2"
HELP_WIDTH = 88
# Plain text at a fixed width, whatever terminal or CI system runs the build.
HELP_ENV = {"NO_COLOR": "1", "FORCE_COLOR": "0", "TERM": "dumb", "COLUMNS": str(HELP_WIDTH)}


def iter_commands(command: CommandLike, path: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """Yield the argument path of `command` and of every visible subcommand, depth first, in help order.

    Groups are recognised by their `commands` mapping rather than by class, so the walk works whichever Click
    (standalone or the copy bundled in Typer) built the command tree.
    """
    yield path
    subcommands: dict[str, CommandLike] = getattr(command, "commands", None) or {}
    for name, sub in subcommands.items():
        if not sub.hidden:
            yield from iter_commands(sub, (*path, name))


def help_text(app: typer.Typer, path: tuple[str, ...], prog_name: str) -> str:
    """Return the `--help` output of the command at `path`, as plain text without trailing spaces."""
    result = CliRunner().invoke(
        app, [*path, "--help"], prog_name=prog_name, env=HELP_ENV, terminal_width=HELP_WIDTH
    )
    if result.exit_code != 0:
        command = " ".join((prog_name, *path))
        code = result.exit_code
        message = f"`{command} --help` exited with code {code}; fix the command before building the docs."
        raise RuntimeError(message)
    lines = [line.rstrip() for line in result.output.splitlines()]
    return "\n".join(lines).strip("\n")


def render_cli_reference(app: typer.Typer, prog_name: str = "benchtop") -> str:
    """Render one Markdown section per command: a heading and the command's help in a text block."""
    sections = []
    for path in iter_commands(typer.main.get_command(app)):
        command = " ".join((prog_name, *path))
        level = "#" * min(3 + max(len(path) - 1, 0), 6)
        sections.append(f"{level} `{command}`\n\n```text\n{help_text(app, path, prog_name)}\n```")
    return "\n\n".join(sections)


def render_task_markers(markdown: str) -> str:
    """Replace task-card and task-index markers with cards generated from the registered tasks.

    Raises:
        RuntimeError: If a card marker names a task that is not registered.
    """
    if "<!-- benchtop:task-" not in markdown:
        return markdown
    from benchtop_sim import TASKS  # noqa: PLC0415  (imported only for the pages that need it)
    from benchtop_sim.describe import describe_task  # noqa: PLC0415
    from benchtop_sim.taskdocs import INDEX_MARKER, task_card_markdown, task_index_markdown  # noqa: PLC0415

    def card(match: re.Match[str]) -> str:
        name = match["name"]
        if name not in TASKS:
            message = f"Task card marker names {name!r}, which is not a registered task ({sorted(TASKS)})."
            raise RuntimeError(message)
        return task_card_markdown(describe_task(name))

    markdown = TASK_CARD.sub(card, markdown)
    if INDEX_MARKER in markdown:
        markdown = markdown.replace(INDEX_MARKER, task_index_markdown([describe_task(n) for n in TASKS]))
    return markdown


def lesson_files(root: Path = ROOT) -> dict[str, Path]:
    """Map each lesson file to its site path: `projects/p0_setup/lesson/x.md` → `projects/p0_setup/x.md`.

    Args:
        root: The repository root, which holds `projects/`.

    Returns:
        Site path (`src_uri`) → file, sorted by site path. Hidden files and `__pycache__` are left out.
    """
    found: dict[str, Path] = {}
    for lesson in sorted((root / PROJECTS).glob(f"*/{LESSON_DIR}")):
        for path in sorted(lesson.rglob("*")):
            relative = path.relative_to(lesson)
            if path.is_file() and not any(part.startswith((".", "__")) for part in relative.parts):
                found[f"{PROJECTS}/{lesson.parent.name}/{relative.as_posix()}"] = path
    return found


def lesson_edit_uri(src_uri: str) -> str:
    """Return a lesson page's edit path relative to `edit_uri` (`edit/main/docs/`), which is under `docs/`."""
    _, project, rest = src_uri.split("/", 2)
    return f"../{PROJECTS}/{project}/{LESSON_DIR}/{rest}"


def on_files(files: Any, config: Any, **_: object) -> Any:  # noqa: ANN401 (MkDocs passes its own objects)
    """MkDocs event: add every project's lesson files to the site, at `projects/<project>/`."""
    for src_uri, path in lesson_files().items():
        if files.get_file_from_path(src_uri) is not None:
            message = (
                f"{src_uri} exists in docs/ and in {path.parent}; keep lesson pages in the project folder."
            )
            raise RuntimeError(message)
        file = File.generated(config, src_uri, abs_src_path=str(path))
        file.edit_uri = lesson_edit_uri(src_uri)
        files.append(file)
    return files


def render_quiz(path: Path) -> str:
    """Render a project's `quiz.yaml` as Markdown: numbered questions, lettered choices, a chapter link each.

    Raises:
        RuntimeError: If the file is not a quiz with questions.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    questions = data.get("questions") if isinstance(data, dict) else None
    if not questions:
        message = f"{path} has no `questions`; a quiz marker must name a quiz.yaml."
        raise RuntimeError(message)
    blocks = []
    for number, question in enumerate(questions, start=1):
        chapter = str(question.get("chapter", "")) if isinstance(question, dict) else ""
        if not re.fullmatch(r"\d+-[a-z0-9-]+", chapter) or not isinstance(question.get("choices"), dict):
            name = question.get("id", number) if isinstance(question, dict) else number
            message = f"{path}: question {name} needs `chapter` (e.g. 02-meet-the-so101) and `choices`."
            raise RuntimeError(message)
        label = f"chapter {int(chapter.split('-', 1)[0])}"
        choices = "\n".join(f"    - **{key}** · {text}" for key, text in question["choices"].items())
        text = " ".join(str(question["text"]).split())
        blocks.append(
            f'{number}. {text} <span class="quiz-meta">`{question["id"]}` · '
            f"[{label}]({chapter}.md)</span>\n\n{choices}"
        )
    body = "\n\n".join(blocks)
    return f'<div class="quiz" markdown>\n\n{body}\n\n</div>\n'


def render_quiz_markers(markdown: str, root: Path = ROOT) -> str:
    """Replace each `<!-- benchtop:quiz projects/<p>/quiz.yaml -->` marker with the rendered quiz."""
    return QUIZ_MARKER.sub(lambda match: render_quiz(root / match["path"]), markdown)


def on_page_markdown(markdown: str, **_: object) -> str:
    """MkDocs event: replace marker comments with the command-line reference, task cards and quizzes."""
    markdown = render_quiz_markers(render_task_markers(markdown))
    if CLI_MARKER not in markdown:
        return markdown
    from benchtop_lab.cli import app  # noqa: PLC0415  (imported only for the one page that needs it)

    return markdown.replace(CLI_MARKER, render_cli_reference(app))


def relative_fonts(css: str) -> list[str]:
    """Return the WOFF2 files a stylesheet loads by relative URL, in order, without duplicates."""
    return list(dict.fromkeys(match["path"] for match in RELATIVE_WOFF2.finditer(css)))


def download(url: str, target: Path) -> None:
    """Fetch `url` (HTTPS only) to `target`, failing the build with the next step if it cannot."""
    if not url.startswith("https://"):
        raise RuntimeError(f"refusing to fetch {url}: only https:// sources are allowed")
    try:
        with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as response:  # noqa: S310 (https checked above)
            final = str(response.geturl())
            data = response.read(MAX_FONT_BYTES + 1)
    except OSError as error:
        message = (
            f"could not download {url} ({error}); check the network and rerun `uv run mkdocs build --strict`"
        )
        raise RuntimeError(message) from error
    # Never cache or ship an error page, a redirect to plain HTTP or something that is not a WOFF2 font.
    if not final.startswith("https://"):
        raise RuntimeError(f"{url} redirected to {final}; only https:// sources are allowed")
    if len(data) > MAX_FONT_BYTES or not data.startswith(WOFF2_MAGIC):
        raise RuntimeError(f"{url} did not return a WOFF2 font (got {len(data)} bytes); check the URL")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def self_host_relative_fonts(site: Path, cache: Path = FONT_CACHE) -> list[Path]:
    """Copy into `site` each WOFF2 font that a fetched stylesheet in assets/external references relatively.

    The stylesheet `assets/external/<host>/<path>/x.css` came from `https://<host>/<path>/x.css`, so its
    relative font `fonts/a.woff2` lives at `https://<host>/<path>/fonts/a.woff2`. Downloads are cached in
    `cache` so later builds work offline. Returns the font files written into the site.
    """
    external = site / EXTERNAL_DIR
    written = []
    for stylesheet in sorted(external.rglob("*.css")):
        origin = stylesheet.parent.relative_to(external).as_posix()
        for font in relative_fonts(stylesheet.read_text(encoding="utf-8")):
            target = (stylesheet.parent / font).resolve()
            if not target.is_relative_to(external.resolve()):
                raise RuntimeError(f"{stylesheet}: font path {font} leaves {EXTERNAL_DIR}/")
            if target.is_file():
                continue
            cached = cache / origin / font
            if not cached.is_file():
                download(f"https://{origin}/{font}", cached)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, target)
            written.append(target)
    return written


def on_post_build(config: Any, **_: object) -> None:  # noqa: ANN401 (MkDocs passes its config object)
    """MkDocs event: self-host the fonts of third-party stylesheets that the privacy plugin copied."""
    self_host_relative_fonts(Path(config["site_dir"]))
