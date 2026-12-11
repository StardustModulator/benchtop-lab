# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Render a report card as one self-contained HTML file (PLAN §7.3, ui-excellence skill §4).

The page is generated from a Jinja2 template with autoescaping on. Its style sheet, the Latin subsets of
the report fonts (as `data:` URIs) and its charts (inline SVG) are embedded, and gallery stills are
embedded as small JPEGs up to a byte budget, so the file opens offline and fetches nothing. Longer media
(the GIF thumbnails and MP4s) are linked by relative path and load only when the reader asks for them.
"""

from __future__ import annotations

import base64
import io
import re
from functools import cache
from importlib import resources
from typing import TYPE_CHECKING, Final

import jinja2
from markupsafe import Markup, escape
from PIL import Image, UnidentifiedImageError

from benchtop_grade.report import _format as fmt
from benchtop_grade.report.charts import Bar, BarGroup, Datum, Legend, bar_chart, interval_chart
from benchtop_grade.report.content import CHECKS_ONLY_NOTE, target_text

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_grade.report.content import ReportView

__all__ = ["POSTER_BUDGET", "render_html"]

POSTER_BUDGET: Final = 600_000
"""Bytes of embedded gallery stills (before base64); stills past it are shown as a note instead."""
_POSTER_WIDTH: Final = 240
_FONTS: Final = (
    ("Instrument Serif", "normal", "400", "instrument-serif-latin-normal.woff2"),
    ("Instrument Serif", "italic", "400", "instrument-serif-latin-italic.woff2"),
    ("Geist", "normal", "100 900", "geist-latin-wght-normal.woff2"),
    ("Geist Mono", "normal", "100 900", "geist-mono-latin-wght-normal.woff2"),
)
_LATIN: Final = (
    "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, "
    "U+2000-206F, U+20AC, U+2122, U+2190-2199, U+2212, U+2215, U+221E, U+2248, U+2260, U+2264-2265, "
    "U+FEFF, U+FFFD"
)
_FALLBACKS: Final = "\n".join(
    f'@font-face {{ font-family: "{family} Fallback"; src: {sources}; size-adjust: {size}; '
    f"ascent-override: {ascent}; descent-override: {descent}; line-gap-override: 0%; }}"
    for family, sources, size, ascent, descent in (
        (
            "Instrument Serif",
            'local("Times New Roman"), local("Liberation Serif"), local("Tinos")',
            "84.32%",
            "117.42%",
            "36.77%",
        ),
        ("Geist", 'local("Arial"), local("Liberation Sans"), local("Arimo")', "105.49%", "95.27%", "27.97%"),
        (
            "Geist Mono",
            'local("Courier New"), local("Liberation Mono"), local("Cousine")',
            "99.98%",
            "100.52%",
            "29.50%",
        ),
    )
)
"""Metric-matched local fallbacks (as in docs/assets/stylesheets/fonts.css), so text does not jump."""
_SPAN: Final = re.compile(r"`([^`]+)`")
_LIST_ITEM: Final = re.compile(r"(?:[-*+]|\d+[.)])\s")
_LEVEL_MARK: Final = {"pass": "P", "merit": "M", "distinction": "D"}
_SECTIONS: Final = (
    ("criteria", "Grade and criteria"),
    ("success", "Success by suite"),
    ("comparisons", "Comparisons"),
    ("robustness", "Robustness"),
    ("confusion", "Per-instruction confusion"),
    ("stages", "Stage funnel"),
    ("failures", "Failure taxonomy"),
    ("gallery", "Failure gallery"),
    ("reflections", "Reflections"),
    ("reproduce", "Reproduce this run"),
)

_POLICY_SECTIONS: Final = frozenset(
    {"success", "comparisons", "robustness", "confusion", "stages", "failures", "gallery"}
)
"""Sections about policy runs, which a checks-only report card (ADR-052) leaves out."""


def _assets() -> resources.abc.Traversable:
    return resources.files("benchtop_grade.report") / "assets"


@cache
def _font_css() -> str:
    faces = []
    for family, style, weight, name in _FONTS:
        data = base64.b64encode((_assets() / "fonts" / name).read_bytes()).decode("ascii")
        faces.append(
            f'@font-face {{ font-family: "{family}"; font-style: {style}; font-weight: {weight}; '
            f'font-display: swap; src: url("data:font/woff2;base64,{data}") format("woff2"); '
            f"unicode-range: {_LATIN}; }}"
        )
    return "\n".join([*faces, _FALLBACKS])


@cache
def _environment() -> jinja2.Environment:
    env = jinja2.Environment(
        loader=jinja2.PackageLoader("benchtop_grade.report", "templates"),
        autoescape=True,
        undefined=jinja2.StrictUndefined,
        trim_blocks=False,
        lstrip_blocks=False,
        keep_trailing_newline=True,
    )
    env.filters["spans"] = code_spans
    return env


def code_spans(text: str) -> Markup:
    """Escape `text` for HTML and turn its Markdown code spans into `<code>` elements."""
    escaped = str(escape(text))
    return Markup(_SPAN.sub(lambda match: f"<code>{match.group(1)}</code>", escaped))  # noqa: S704 (escaped above)


def _poster(path: Path | None, budget: list[int]) -> str | None:
    """A gallery still as a `data:` URI (re-encoded as a small JPEG), or `None` if missing or over budget."""
    if path is None or budget[0] <= 0:
        return None
    try:
        with Image.open(path) as image:
            still = image.convert("RGB")
            if still.width > _POSTER_WIDTH:
                still = still.resize((_POSTER_WIDTH, round(still.height * _POSTER_WIDTH / still.width)))
            buffer = io.BytesIO()
            still.save(buffer, format="JPEG", quality=82, optimize=True, progressive=True)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
        return None
    data = buffer.getvalue()
    if len(data) > budget[0]:
        budget[0] = 0
        return None
    budget[0] -= len(data)
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def _charts(view: ReportView) -> dict[str, object]:
    names = tuple(policy.id for policy in view.policies)
    many = len(names) > 1
    thresholds: dict[tuple[str, str], list[tuple[float, str, str]]] = {}
    for criterion in view.criteria:
        for suite, value, policy in criterion.thresholds:
            mark = (value, criterion.level, _LEVEL_MARK[criterion.level])
            thresholds.setdefault((suite, policy), []).append(mark)
    success = interval_chart(
        "fig-success",
        [
            Datum(
                r.suite_id,
                r.index,
                r.policy,
                r.rate,
                r.low,
                r.high,
                f"{fmt.number(r.rate)} {fmt.interval(r.low, r.high)}",
            )
            for r in view.suites
        ],
        title="Success rate per suite",
        desc="; ".join(
            f"{r.policy} on {r.suite_id}: {r.successes} of {r.n}, rate {fmt.number(r.rate)}, "
            f"95% interval {fmt.interval(r.low, r.high)}"
            for r in view.suites
        )
        + ".",
        axis_label="Success rate (fraction of episodes)",
        legend=Legend(
            names if many else (),
            (("interval", "95% interval"),) + ((("threshold", "threshold"),) if thresholds else ()),
        ),
        thresholds=thresholds,
    )
    charts: dict[str, object] = {"success": Markup(success)}  # noqa: S704 (built from escaped parts)
    if view.comparisons:
        charts["comparisons"] = Markup(  # noqa: S704
            interval_chart(
                "fig-comparisons",
                [
                    Datum(
                        c.suite_id,
                        0,
                        f"{c.policy_a} − {c.policy_b}",
                        c.diff,
                        c.low,
                        c.high,
                        f"{fmt.signed(c.diff)} {fmt.interval(c.low, c.high, sign=True)}",
                    )
                    for c in view.comparisons
                ],
                title="Difference in success rate between policies",
                desc="; ".join(
                    f"{c.policy_a} minus {c.policy_b} on {c.suite_id}: {fmt.signed(c.diff)}, "
                    f"95% interval {fmt.interval(c.low, c.high, sign=True)}, {c.verdict.replace('`', '')}"
                    for c in view.comparisons
                )
                + ".",
                axis_label="Difference in success rate (first minus second)",
                legend=Legend((), (("interval", "95% Newcombe interval"), ("zero", "no difference"))),
                diverging=True,
            )
        )
    if view.robustness:
        charts["robustness"] = Markup(  # noqa: S704
            interval_chart(
                "fig-robustness",
                [
                    Datum(
                        f"{r.suite_id} · {r.label}",
                        r.index,
                        r.policy,
                        r.diff,
                        r.low,
                        r.high,
                        f"{fmt.signed(r.diff)} {fmt.interval(r.low, r.high, sign=True)}",
                    )
                    for r in view.robustness
                ],
                title=(
                    "Change in success rate under perturbations"
                    if view.robustness_change[0] == "perturbation"
                    else f"Change in success rate: {view.robustness_change[0]}"
                ),
                desc="; ".join(
                    f"{r.policy} under {r.label}: {fmt.signed(r.diff)} against {r.baseline}, "
                    f"95% interval {fmt.interval(r.low, r.high, sign=True)}"
                    for r in view.robustness
                )
                + ".",
                axis_label=f"Change in success rate versus {view.robustness_change[1]}",
                legend=Legend(
                    names if many else (), (("interval", "95% Newcombe interval"), ("zero", "no change"))
                ),
                diverging=True,
            )
        )
    charts["funnels"] = [
        Markup(  # noqa: S704
            bar_chart(
                f"fig-funnel-{index}",
                [
                    BarGroup(
                        stage,
                        tuple(
                            Bar(s.index, s.policy, s.entered[i] / s.n, f"{s.entered[i]}/{s.n}")
                            for s in funnel.series
                        ),
                    )
                    for i, stage in enumerate(funnel.stages)
                ],
                title=f"Stage funnel of {funnel.suite_id}",
                desc="; ".join(
                    f"{s.policy}: "
                    + ", ".join(f"{stage} {s.entered[i]} of {s.n}" for i, stage in enumerate(funnel.stages))
                    for s in funnel.series
                )
                + ".",
                axis_label="Episodes that entered the stage (fraction)",
                legend=Legend(names if many else ()),
            )
        )
        for index, funnel in enumerate(view.funnels)
    ]
    if view.taxonomy:
        charts["taxonomy"] = Markup(  # noqa: S704
            bar_chart(
                "fig-taxonomy",
                [
                    BarGroup(
                        row.title,
                        tuple(
                            Bar(c.index, c.policy, c.share, f"{c.count} of {c.failures}", c.low, c.high)
                            if c.failures
                            else Bar(c.index, c.policy, 0.0, "no failures")
                            for c in row.counts
                        ),
                    )
                    for row in view.taxonomy
                ],
                title="Failure categories",
                desc="; ".join(
                    f"{row.title}: "
                    + ", ".join(
                        f"{c.policy} {f'{c.count} of {c.failures}' if c.failures else 'no'} failures"
                        for c in row.counts
                    )
                    for row in view.taxonomy
                )
                + ".",
                axis_label="Share of failed episodes",
                legend=Legend(names if many else (), (("interval", "95% interval"),)),
            )
        )
    return charts


def _paragraphs(text: str) -> list[str]:
    """Split Markdown prose into paragraphs, reflowing soft line breaks as Markdown does.

    A single newline inside a paragraph is a space (the learner's editor wrapped the line), except before a
    list item, which keeps its own line.
    """
    paragraphs = []
    for part in re.split(r"\n\s*\n", text):
        lines = [line.strip() for line in part.strip().splitlines() if line.strip()]
        if lines:
            paragraphs.append(
                lines[0] + "".join(("\n" if _LIST_ITEM.match(line) else " ") + line for line in lines[1:])
            )
    return paragraphs


def render_html(view: ReportView, *, embed_fonts: bool = True, poster_budget: int = POSTER_BUDGET) -> str:
    """Render the HTML report card.

    Args:
        view: The report's content (`benchtop_grade.report.view.build_view`).
        embed_fonts: Embed the report fonts (about 140 kB); without them the metric-matched fallbacks apply.
        poster_budget: Bytes of gallery stills to embed.

    Returns:
        A complete, self-contained HTML document.
    """
    sections = [
        (key, title)
        for key, title in _SECTIONS
        if (key not in _POLICY_SECTIONS or not view.checks_only)
        and (key != "comparisons" or view.comparisons)
        and (key != "robustness" or view.robustness)
        and (key != "confusion" or view.confusion)
        and (key != "stages" or view.funnels)
        and (key != "reflections" or view.reflections or view.reflections_note)
    ]
    figures: dict[str, int] = {}
    count = 1
    for key in ("success", "comparisons", "robustness", "stages", "failures"):
        if key in dict(sections) and (key != "failures" or view.taxonomy):
            figures[key] = count
            count += len(view.funnels) if key == "stages" else 1
    budget = [poster_budget]
    template = _environment().get_template("report.html.j2")
    return template.render(
        v=view,
        fmt=fmt,
        fonts=Markup(_font_css() if embed_fonts else _FALLBACKS),  # noqa: S704 (our own asset)
        css=Markup((_assets() / "report.css").read_text(encoding="utf-8")),  # noqa: S704 (our own asset)
        charts={} if view.checks_only else _charts(view),
        checks_only_note=CHECKS_ONLY_NOTE,
        sections=sections,
        section_number={key: index for index, (key, _) in enumerate(sections, start=1)},
        section_title=dict(sections),
        figure_number=figures,
        has_thresholds=any(c.thresholds for c in view.criteria),
        met=sum(c.met for c in view.criteria),
        posters=[_poster(item.poster_file, budget) for item in view.gallery],
        show_reflections="reflections" in dict(sections),
        condition=fmt.condition,
        target=target_text,
        paragraphs=_paragraphs,
    )
