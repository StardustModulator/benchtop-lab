# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Render a report card as Markdown (`report.md`): the same content as the HTML page, as tables and text.

It reads well on GitHub, in an editor and in a pull request. Charts are left to the HTML report; every number
they show is in a table here. Gallery thumbnails are linked relative to the report, so they show wherever the
run folder is browsed.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

from benchtop_grade.report._format import condition, interval, number, signed
from benchtop_grade.report.content import CHECKS_ONLY_NOTE, target_text

if TYPE_CHECKING:
    from benchtop_grade.report.content import ReportView

__all__ = ["render_markdown"]

_CELL: Final = re.compile(r"[|\r\n]+")


def _cell(text: str) -> str:
    """Make text safe inside a Markdown table cell: pipes and line breaks would end the cell or row."""
    return _CELL.sub(lambda match: "\\|" if "|" in match.group(0) else " ", text).strip()


def _code(text: str) -> str:
    """A Markdown code span that survives backticks inside `text`: its fence is longer than any run in it."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _text(text: str) -> str:
    """Learner-supplied text as inert Markdown: no raw HTML (which viewers render and may fetch from)."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _link(path: str) -> str:
    """A link destination in angle brackets, so spaces or parentheses in a path cannot end it early."""
    return f"<{path}>"


def _table(head: list[str], rows: list[list[str]], numeric: set[int]) -> list[str]:
    align = ["---:" if index in numeric else "---" for index in range(len(head))]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows]
    return [*lines, ""]


def _criteria(view: ReportView) -> list[str]:
    rows = [[c.level_word, c.text, "✓ Met" if c.met else "✕ Not met", c.detail or "–"] for c in view.criteria]
    return _table(["Level", "Criterion", "Result", "Detail"], rows, set())


def _retry(view: ReportView) -> list[str]:
    retry = view.retry
    if retry is None:
        return []
    lines = [f"## Next experiment: towards {retry.level_word}", ""]
    rows = [[b.requirement, b.measured, b.step] for b in retry.blockers]
    lines += _table(["Still needed", "Measured", "To close the gap"], rows, set())
    for e in retry.experiments:
        payoff = f" {e.payoff}" if e.payoff else ""
        lines += [
            f"- **{e.title}** ({e.count} of {e.failures}). {e.evidence}{payoff}",
            f"  Change to test: {e.change} Compare with: {e.baseline} Watch first: {e.seeds}.",
        ]
    if retry.experiments:
        lines += ["", retry.note, ""]
    return [*lines, "Grade the next attempt:", "", "```bash", retry.command, "```", ""]


def _suites(view: ReportView) -> list[str]:
    many = len(view.policies) > 1
    head = [
        *(["Policy"] if many else []),
        "Suite",
        "Condition",
        "Successes",
        "Rate [95% CI]",
        "Width",
        "To ±0.05",
    ]
    rows = [
        [
            *([_code(r.policy)] if many else []),
            _code(r.suite_id),
            condition(r),
            f"{r.successes}/{r.n}",
            f"{number(r.rate)} {interval(r.low, r.high)}",
            f"±{number(r.half_width)}",
            target_text(r),
        ]
        for r in view.suites
    ]
    first = 2 if many else 1
    return _table(head, rows, {first + 1, first + 2, first + 3, first + 4})


def _comparisons(view: ReportView) -> list[str]:
    rows = [
        [
            _code(c.suite_id),
            f"{_code(c.policy_a)} − {_code(c.policy_b)}",
            f"{number(c.rate_a)} − {number(c.rate_b)}",
            f"{signed(c.diff)} {interval(c.low, c.high, sign=True)}",
            c.verdict,
        ]
        for c in view.comparisons
    ]
    return _table(["Suite", "Policies", "Rates", "Difference [95% CI]", "Reading"], rows, {2, 3})


def _robustness(view: ReportView) -> list[str]:
    many = len(view.policies) > 1
    rows = [
        [
            *([_code(r.policy)] if many else []),
            _code(r.suite_id),
            r.label,
            f"{_code(r.baseline)} ({number(r.baseline_rate)})",
            number(r.rate),
            f"{signed(r.diff)} {interval(r.low, r.high, sign=True)}",
        ]
        for r in view.robustness
    ]
    changed = "What changed" if any(r.held_out for r in view.robustness) else "Perturbation"
    head = [*(["Policy"] if many else []), "Suite", changed, "Baseline", "Rate", "Change [95% CI]"]
    first = 1 if many else 0
    return _table(head, rows, {first + 3, first + 4})


def _confusion(view: ReportView) -> list[str]:
    lines = []
    for c in view.confusion:
        who = f" · {_code(c.policy)}" if len(view.policies) > 1 else ""
        wording = " · held-out wording" if c.held_out else ""
        lines += [f"**{_code(c.suite_id)}**{who} · {c.matrix.episodes} episodes{wording}", ""]
        head = [
            "Instruction named",
            *(f"{o} in box" for o in c.matrix.objects),
            "Box empty",
            "Episodes",
            "Succeeded",
        ]
        rows = []
        for r in c.matrix.rows:
            cells = [
                (f"**{n}** ({number(n / r.episodes)})" if o == r.named else f"{n} ({number(n / r.episodes)})")
                if r.episodes
                else "–"
                for o, n in zip(c.matrix.objects, r.in_box, strict=True)
            ]
            empty = f"{r.empty} ({number(r.empty / r.episodes)})" if r.episodes else "–"
            done = f"{r.successes} ({number(r.successes / r.episodes)})" if r.episodes else "not named"
            rows.append([r.named, *cells, empty, str(r.episodes), done])
        lines += _table(head, rows, set(range(1, len(head))))
    return lines


def _funnels(view: ReportView) -> list[str]:
    lines = []
    for funnel in view.funnels:
        lines += [f"**{_code(funnel.suite_id)}**", ""]
        head = ["Stage", *(_code(s.policy) if len(funnel.series) > 1 else "Entered" for s in funnel.series)]
        rows = [
            [stage, *(f"{s.entered[i]}/{s.n} ({number(s.entered[i] / s.n)})" for s in funnel.series)]
            for i, stage in enumerate(funnel.stages)
        ]
        lines += _table(head, rows, set(range(1, len(head))))
    return lines


def _taxonomy(view: ReportView) -> list[str]:
    many = len(view.policies) > 1
    head = ["Category", "What happened", *(_code(p.id) if many else "Failures" for p in view.policies)]
    rows = [
        [
            row.title,
            row.summary,
            *(
                f"{c.count} of {c.failures} ({number(c.share)} {interval(c.low, c.high)})"
                if c.failures
                else "no failures"
                for c in row.counts
            ),
        ]
        for row in view.taxonomy
    ]
    return _table(head, rows, set(range(2, len(head))))


def _gallery(view: ReportView) -> list[str]:
    if not view.gallery:
        return ["No episode failed.", ""]
    lines = []
    if view.failures > len(view.gallery):
        lines += [
            f"The first {len(view.gallery)} of {view.failures} failed episodes, one category at a time; "
            "every episode is listed in `results.json`.",
            "",
        ]
    many = len(view.policies) > 1
    for item in view.gallery:
        where = f"{_code(item.policy)} · " if many else ""
        stage = f", reached {_code(item.stage)}" if item.stage else ""
        lines.append(
            f"- **{item.title}**: {where}{_code(item.suite_id)} seed {item.seed}, {item.steps} steps{stage}."
        )
        if item.instruction:
            lines.append(f"  Instruction: “{_text(_cell(item.instruction))}”")
        media = []
        if item.gif:
            alt = f"Thumbnail of seed {item.seed}: {item.summary.rstrip('.').lower()}"
            media.append(f"![{alt}]({_link(item.gif)})")
        if item.video:
            media.append(f"[Full video (MP4)]({_link(item.video)})")
        if media:
            lines.append("  " + " ".join(media))
    return [*lines, ""]


def _reflections(view: ReportView) -> list[str]:
    lines = []
    if view.reflections_note:
        lines += [f"> {view.reflections_note}", ""]
    for reflection in view.reflections:
        words = f" ({reflection.words} words)" if reflection.answer else ""
        lines += [f"### {_code(reflection.id)}{words}", ""]
        if reflection.prompt:
            lines += [f"*{_text(_cell(reflection.prompt))}*", ""]
        if reflection.answer:
            lines += [("> " + _text(line)).rstrip() for line in reflection.answer.splitlines()] + [""]
        elif not view.reflections_note:
            lines += ["Not answered in reflections.md.", ""]
    return lines


def _reproduce(view: ReportView) -> list[str]:
    lines = []
    for policy in view.policies:
        rows = [["Kind", policy.kind], ["Loaded from", _code(policy.ref)]]
        if policy.checkpoint_sha256:
            rows.append(["Weights", f"sha256 {_code(policy.checkpoint_sha256)}"])
        rows += [[key.replace("_", " "), value] for key, value in policy.config]
        lines += [f"**Policy {_code(policy.id)}**", "", *_table(["", ""], rows, set())]
    for label, command in view.commands:
        lines += [f"{label}:", "", "```bash", command, "```", ""]
    lines += ["**Run**", "", *_table(["", ""], [[k, v] for k, v in view.run_spec], set())]
    lines += ["**Machine**", "", *_table(["", ""], [[k, v] for k, v in view.environment], set())]
    return lines


def render_markdown(view: ReportView) -> str:
    """Render the Markdown report card.

    Args:
        view: The report's content (`benchtop_grade.report.view.build_view`).

    Returns:
        The Markdown text, ending in a newline.
    """
    kind = "Official grade" if view.official else "Practice grade (not official)"
    lines = [f"# {view.title}: {view.glyph} {view.level_word}", ""]
    lines += [f"*Benchtop Lab report card for {_code(view.project)} · {kind} · {view.created}*", ""]
    if view.headline:
        h = view.headline
        lines += [
            f"{_code(h.policy)} succeeded on **{h.successes} of {h.n}** {_code(h.suite_id)} episodes: a "
            f"success rate of **{number(h.rate)}**, with a 95% interval of {interval(h.low, h.high)}.",
            "",
        ]
    if not view.official:
        lines += [
            "> **▲ Practice run.** This run used fewer suites or episodes than the rubric, so the grade is "
            "what these episodes would earn, not an official grade.",
            "",
        ]
    lines += [f"> {note}" for note in view.notes] + ([""] if view.notes else [])
    lines += _table([stat.label for stat in view.stats], [[stat.value for stat in view.stats]], set())
    if view.checks_only:
        lines += [CHECKS_ONLY_NOTE, ""]
    lines += ["## Grade and criteria", "", *_criteria(view), *_retry(view)]
    if not view.checks_only:
        lines += _policy_sections(view)
    if view.reflections or view.reflections_note:
        lines += ["## Reflections", "", *_reflections(view)]
    lines += ["## Reproduce this run", "", *_reproduce(view)]
    lines += [
        "---",
        "",
        "Generated by Benchtop Lab from `results.json`."
        + (
            ""
            if view.checks_only
            else " Intervals are 95% Wilson intervals (Newcombe for differences), recomputed from the "
            "episode counts."
        ),
    ]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).rstrip() + "\n"


def _policy_sections(view: ReportView) -> list[str]:
    """Success, comparisons, robustness, stages, failures and the gallery: the sections of a policy run."""
    lines = ["## Success by suite", ""]
    lines += [
        "Rates with 95% Wilson intervals. Thresholds apply to the interval's lower bound. "
        + view.threshold_note,
        "",
        *_suites(view),
    ]
    if view.comparisons:
        lines += [
            "## Comparisons",
            "",
            "Policies differ only when the 95% Newcombe interval excludes zero.",
            "",
        ]
        lines += _comparisons(view)
    if view.robustness:
        lines += [
            "## Robustness",
            "",
            (
                "Change in success rate against the unperturbed suite of the same task."
                if view.robustness_change[0] == "perturbation"
                else f"Change in success rate with each {view.robustness_change[0]}, against "
                f"{view.robustness_change[1]}."
            ),
            "",
        ]
        lines += _robustness(view)
    if view.confusion:
        lines += [
            "## Per-instruction confusion",
            "",
            "Which cube was in the box when each episode ended, for each cube the instruction named. "
            "Following the words fills the diagonal (bold); ignoring them puts the same column in every "
            "row. An episode with two cubes in the box counts in both columns. Shares are of the row's "
            "episodes.",
            "",
            *_confusion(view),
        ]
    if view.funnels:
        lines += [
            "## Stage funnel",
            "",
            "Episodes that got at least as far as each stage.",
            "",
            *_funnels(view),
        ]
    lines += ["## Failure taxonomy", ""]
    lines += _taxonomy(view) if view.taxonomy else ["No episode failed, so there is nothing to classify.", ""]
    lines += ["## Failure gallery", "", *_gallery(view)]
    return lines
