# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Report-card parts that need more than the counts: gallery media, reflections and reproduction commands."""

from __future__ import annotations

import os
import shlex
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final

from benchtop_grade.models import MetricCriterion
from benchtop_grade.report._format import min_successes, number
from benchtop_grade.report.content import GalleryItem, ReflectionView
from benchtop_grade.scoring import count_words
from benchtop_grade.taxonomy import CATEGORY_INFO, CategoryInfo
from benchtop_grade.video import poster_path, thumbnail_path

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from benchtop_grade.models import Results, Rubric
    from benchtop_grade.report.content import SuiteRow

__all__ = [
    "UNCLASSIFIED",
    "category_info",
    "gallery_items",
    "reflection_views",
    "reproduction_commands",
    "threshold_note",
]

UNCLASSIFIED: Final = "unclassified"
"""Taxonomy key of failures no rule placed (or whose policy raised)."""


def category_info(key: str) -> CategoryInfo | None:
    """The presentation of a failure category, or `None` for `unclassified`."""
    return next((info for category, info in CATEGORY_INFO.items() if category == key), None)


def _relative(target: str | Path, run_dir: Path, report_dir: Path) -> str | None:
    """`target` (relative to the run folder) as a POSIX path relative to the report, if the file exists."""
    path = run_dir / target
    if not path.is_file():
        return None
    return PurePosixPath(Path(os.path.relpath(path, report_dir))).as_posix()


def gallery_items(
    results: Results, run_dir: Path | None, report_dir: Path, limit: int
) -> tuple[tuple[GalleryItem, ...], int]:
    """Failed episodes, interleaving categories so the first rows show every kind of failure."""
    failed = [
        (policy.id, suite, episode)
        for policy in results.policies
        for suite in policy.suites
        for episode in suite.episodes
        if not episode.success
    ]
    seen: Counter[tuple[str, str]] = Counter()
    ranked = []
    for position, (policy_id, suite, episode) in enumerate(failed):
        key = (policy_id, episode.failure_category or UNCLASSIFIED)
        ranked.append((seen[key], position, policy_id, suite, episode))
        seen[key] += 1
    ranked.sort(key=lambda item: (item[0], item[1]))
    items = []
    for _, _, policy_id, suite, episode in ranked[:limit]:
        category = episode.failure_category or UNCLASSIFIED
        info = category_info(category)
        video = gif = poster = None
        poster_file = None
        if episode.video is not None and run_dir is not None:
            video = _relative(episode.video, run_dir, report_dir)
            gif = _relative(thumbnail_path(episode.video), run_dir, report_dir)
            poster = _relative(poster_path(episode.video), run_dir, report_dir)
            poster_file = run_dir / poster_path(episode.video) if poster else None
        items.append(
            GalleryItem(
                policy=policy_id,
                suite_id=suite.suite_id,
                seed=episode.seed,
                category=category,
                title=info.title if info else "Unclassified",
                summary=info.summary if info else "No rule matched this failure.",
                stage=episode.stage_reached,
                steps=episode.steps,
                instruction=episode.instruction,
                filmed=episode.video is not None,
                video=video,
                gif=gif,
                poster=poster,
                poster_file=poster_file,
            )
        )
    return tuple(items), len(failed)


def reflection_views(
    rubric: Rubric | None, answers: Mapping[str, str] | None
) -> tuple[tuple[ReflectionView, ...], str]:
    if rubric is None and answers is None:
        return (), (
            "Reflection answers are not stored in results.json. Rerun `benchtop report` with "
            "`--submission` pointing at the folder that holds reflections.md to include them."
        )
    prompts = {reflection.id: reflection.prompt for reflection in rubric.reflections} if rubric else {}
    ids = list(prompts) + [key for key in (answers or {}) if key not in prompts]
    views = []
    for key in ids:
        answer = (answers or {}).get(key)
        views.append(ReflectionView(key, prompts.get(key), answer, count_words(answer) if answer else 0))
    note = "" if answers is not None else "No reflections.md was found, so the answers are not shown."
    return tuple(views), note


def reproduction_commands(
    results: Results, rubric: Rubric | None, results_path: str
) -> tuple[tuple[str, str], ...]:
    grade = ["benchtop", "grade", results.project]
    for policy in results.policies:
        grade += ["--policy", policy.ref if policy.id == "policy" else f"{policy.id}={policy.ref}"]
    if not results.official:
        suites = [suite.suite_id for suite in results.policies[0].suites]
        if rubric is None or len(suites) < len(rubric.suites):
            grade += ["--suites", ",".join(suites)]
        counts = {suite.n for suite in results.policies[0].suites}
        rubric_counts = {suite.id: suite.episodes for suite in rubric.suites} if rubric else {}
        same_as_rubric = rubric is not None and all(
            rubric_counts.get(suite.suite_id) == suite.n for suite in results.policies[0].suites
        )
        if len(counts) == 1 and not same_as_rubric:
            grade += ["--episodes", str(counts.pop())]
    verify = ["benchtop", "grade", results.project, "--verify", results_path]
    report = ["benchtop", "report", results_path]
    return (
        ("Re-run the grade", shlex.join(grade)),
        ("Verify these results", shlex.join(verify)),
        ("Rebuild this report", shlex.join(report)),
    )


def threshold_note(results: Results, rows: Sequence[SuiteRow]) -> str:
    for result in results.grade.criteria:
        criterion = result.criterion
        if not (isinstance(criterion, MetricCriterion) and criterion.metric == "success_lb95"):
            continue
        if criterion.suite is None or criterion.op not in {">=", ">"}:
            continue
        row = next((row for row in rows if row.suite_id == criterion.suite and row.index == 0), None)
        if row is None:
            continue
        needed = min_successes(row.n, criterion.value)
        if needed is None:
            return (
                f"On `{row.suite_id}`'s {row.n} episodes, even {row.n} successes give a lower bound below "
                f"{number(criterion.value)}: the suite needs more episodes for this threshold."
            )
        count = f"all {row.n}" if needed == row.n else f"{needed} or more"
        return (
            f"For example, on `{row.suite_id}`'s {row.n} episodes a lower bound of at least "
            f"{number(criterion.value)} needs {count} successes; this run had {row.successes}."
        )
    return ""
