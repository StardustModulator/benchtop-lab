# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Report cards: `report.md` and a self-contained `report.html` from a grading run (PLAN §7.3).

[write_reports][benchtop_grade.report.write_reports] is what `benchtop grade` and `benchtop report` call. It
reads the optional extras a report can show (the rubric the run was graded against, when its SHA-256 still
matches, and the learner's `reflections.md`), builds one
[ReportView][benchtop_grade.report.view.ReportView] and renders it twice:

- `report.html`: headline grade, summary numbers, criteria, the next experiment, success with interval bars,
  comparisons, robustness, stage funnels, failure taxonomy, failure gallery, reflections and the reproduction
  commands, with inline SVG charts and an embedded font; it fetches nothing from the network.
- `report.md`: the same content as Markdown tables, for GitHub and pull requests.

Both are written next to `results.json` by default, so the gallery's links to
`artifacts/videos/<policy>/<suite>/seed-N.{gif,mp4}` resolve.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import file_sha256, load_rubric, write_text_atomic
from benchtop_grade.report.content import ReportView
from benchtop_grade.report.html import render_html
from benchtop_grade.report.markdown import render_markdown
from benchtop_grade.report.view import build_view
from benchtop_grade.submission import REFLECTIONS_FILE, parse_reflections

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_grade.models import Results, Rubric

__all__ = [
    "REPORT_HTML",
    "REPORT_MD",
    "ReportFiles",
    "ReportView",
    "build_view",
    "render_html",
    "render_markdown",
    "write_reports",
]

REPORT_HTML: Final = "report.html"
REPORT_MD: Final = "report.md"
_MAX_REFLECTIONS_BYTES: Final = 1 << 20


@dataclass(frozen=True)
class ReportFiles:
    """Where the report cards were written.

    Attributes:
        markdown: `report.md`.
        html: `report.html`.
        notes: Caveats the report shows near its top, e.g. a changed rubric.
    """

    markdown: Path
    html: Path
    notes: tuple[str, ...] = ()


def _rubric(results: Results, rubric: Rubric | None, rubric_path: Path | None) -> tuple[Rubric | None, str]:
    if rubric_path is None or not rubric_path.is_file():
        return rubric, ""
    if file_sha256(rubric_path) != results.rubric_sha256:
        return None, (
            f"The rubric at `{_shown_path(rubric_path)}` has changed since this run (its SHA-256 "
            "differs), so "
            "its title and reflection prompts are not shown. The grade is the one recorded in results.json."
        )
    return rubric or load_rubric(rubric_path), ""


def _answers(submission: Path | None, rubric: Rubric | None) -> dict[str, str] | None:
    path = submission / REFLECTIONS_FILE if submission else None
    if path is None or not path.is_file():
        return None
    if path.stat().st_size > _MAX_REFLECTIONS_BYTES:
        raise BenchtopError(
            f"{path} is larger than 1 MiB, so the report does not quote it.",
            cause="Answers are a few hundred words each; a file this large is probably not reflections.md.",
            fix="Shorten it (one `## <id>` section per question), then rerun benchtop report.",
        )
    ids = {reflection.id for reflection in rubric.reflections} if rubric is not None else None
    return parse_reflections(path.read_text(encoding="utf-8", errors="replace"), source=str(path), ids=ids)


def _shown_path(path: Path) -> str:
    """`path` relative to the working directory when it is inside it, else as given, in POSIX form."""
    try:
        return Path(os.path.relpath(path)).as_posix() if path.is_absolute() else path.as_posix()
    except ValueError:  # pragma: no cover (another drive on Windows)
        return path.as_posix()


def write_reports(
    results: Results,
    results_path: Path,
    *,
    out_dir: Path | None = None,
    rubric: Rubric | None = None,
    rubric_path: Path | None = None,
    submission: Path | None = None,
    reflections: Mapping[str, str] | None = None,
    embed_fonts: bool = True,
) -> ReportFiles:
    """Write `report.md` and `report.html` for a grading run.

    Args:
        results: The validated results.
        results_path: The `results.json` they were read from or written to; its folder is the run folder,
            where the episode videos live.
        out_dir: Folder for the reports. Default: the run folder.
        rubric: The rubric, if already loaded. With `rubric_path` it is used only when that file's SHA-256
            matches the run's; without one it is trusted as given (the caller graded with it).
        rubric_path: The rubric file, to show its title and reflection prompts when it is unchanged.
        submission: The folder with the learner's `reflections.md`, whose answers the report quotes.
        reflections: The answers themselves, when already read (they take precedence over `submission`).
        embed_fonts: Embed the report font in the HTML.

    Returns:
        The paths written and the caveats shown.

    Raises:
        BenchtopError: If a report cannot be written, or `reflections.md` answers an id twice or is
            larger than 1 MiB.
    """
    run_dir = results_path.parent
    out = out_dir or run_dir
    chosen, note = _rubric(results, rubric, rubric_path)
    view: ReportView = build_view(
        results,
        rubric=chosen,
        reflections=reflections if reflections is not None else _answers(submission, chosen),
        run_dir=run_dir,
        report_dir=out,
        results_path=_shown_path(results_path),
    )
    notes = (note,) if note else ()
    view = replace(view, notes=notes)
    markdown, html = out / REPORT_MD, out / REPORT_HTML
    write_text_atomic(render_markdown(view), markdown)
    write_text_atomic(render_html(view, embed_fonts=embed_fonts), html)
    return ReportFiles(markdown, html, notes)
