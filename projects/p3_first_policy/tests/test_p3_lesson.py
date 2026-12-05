# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P3 lesson pages follow the lesson-writing structure, stay in the site navigation, and quote the
recorded evidence correctly."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchtop_core.stats import wilson_interval

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
LESSON = PROJECT / "lesson"
PAGES = sorted(LESSON.glob("*.md"))
CHAPTERS = sorted(LESSON.glob("0[1-8]-*.md"))
PRIMERS = [
    ROOT / "docs" / "concepts" / f"{name}.md"
    for name in ("behaviour-cloning", "action-chunking", "normalization")
]
LICENCE_LINE = "<!-- SPDX-" + "License-Identifier: CC-BY-4.0 -->"  # split so REUSE does not read it
FRONT_MATTER = re.compile(r"\A---\n(?P<body>.*?)\n---\n", re.S)
CALIBRATION = ROOT / "baselines" / "calibration"


def _front_matter(page: Path) -> dict[str, object]:
    match = FRONT_MATTER.match(page.read_text(encoding="utf-8"))
    assert match is not None, f"{page.name} has no front matter"
    data = yaml.safe_load(match["body"])
    assert isinstance(data, dict)
    return data


def _exam(run: str) -> dict[str, Any]:
    data = json.loads((CALIBRATION / "p3-exam.json").read_text(encoding="utf-8"))
    suite: dict[str, Any] = data["runs"][run]["policies"]["policy"]["suites"]["nominal"]
    return suite


def test_eight_chapters_an_index_and_common_failures() -> None:
    assert len(CHAPTERS) == 8
    assert {p.name for p in PAGES} - {p.name for p in CHAPTERS} == {"index.md", "common-failures.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_a_title_description_licence_eyebrow_and_one_h1(page: Path) -> None:
    meta = _front_matter(page)
    assert str(meta["title"]).startswith("P3 ·")
    assert len(str(meta["description"])) >= 40
    text = page.read_text(encoding="utf-8")
    assert LICENCE_LINE in text
    assert "{ .eyebrow }" in text
    body = re.sub(r"```.*?```", "", text, flags=re.S)
    assert len(re.findall(r"^# ", body, re.M)) == 1


@pytest.mark.parametrize("page", PRIMERS, ids=lambda p: p.name)
def test_the_primers_define_their_terms_and_link_back_to_p3(page: Path) -> None:
    meta = _front_matter(page)
    assert len(str(meta["description"])) >= 40
    text = page.read_text(encoding="utf-8")
    assert LICENCE_LINE in text
    assert "p3_first_policy/index.md" in text
    assert "{ .lead }" in text


@pytest.mark.parametrize(
    "page", [p for p in CHAPTERS if p.name[:2] in {"01", "02", "04", "05", "06"}], ids=lambda p: p.name
)
def test_chapters_with_an_experiment_predict_before_they_explain(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    predict = text.find('!!! question "Predict')
    explain = max(text.find('??? example "Explain'), text.find('??? example "Run (recorded) and explain'))
    assert predict > -1, page.name
    if page.name[:2] != "02":  # chapter 2's prediction is answered by chapter 3's grade
        assert predict < explain, page.name


def test_no_placeholder_is_left_in_the_lesson() -> None:
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        assert not re.search(r"\b(ACT|MLP|SEED|EXAM|COMPARISON)_[A-Z]+\b|TODO|TBD", text), page.name


def test_the_index_links_every_chapter_in_order() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    linked = re.findall(r"\]\((0[1-8]-[a-z0-9-]+\.md)\)", index)
    assert linked == [p.name for p in CHAPTERS]


def test_every_lesson_page_and_primer_is_in_the_site_navigation() -> None:
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"projects/p3_first_policy/{page.name}" in nav, page.name
    for primer in PRIMERS:
        assert f"concepts/{primer.name}" in nav, primer.name


def test_the_readme_lists_every_chapter() -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for page in CHAPTERS:
        assert f"(lesson/{page.name})" in readme, page.name


@pytest.mark.parametrize(
    ("run", "label"),
    [("mlp_m3", "400 clean"), ("r6_mlp_abs_c30_1000", "1,000 clean"), ("r5_mlp_abs_c30_dart10", "400 with")],
)
def test_the_compounding_error_table_quotes_the_recorded_exam(run: str, label: str) -> None:
    suite = _exam(run)
    interval = wilson_interval(suite["successes"], suite["episodes"])
    bounds = f"[{interval.low:.2f}, {interval.high:.2f}]"
    row = f'{suite["successes"]} / 100 | <span class="interval">{bounds}</span>'
    for page in (LESSON / "04-compounding-error.md", ROOT / "docs" / "concepts" / "behaviour-cloning.md"):
        line = next(
            line for line in page.read_text(encoding="utf-8").splitlines() if line.startswith(f"| {label}")
        )
        assert row in line, (page.name, line)
        assert f"| {suite['failure_categories'].get('jitter', 0)} |" in line, (page.name, line)


def _lesson_evidence() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((CALIBRATION / "p3-lesson.json").read_text(encoding="utf-8"))
    return data


def test_chapter_1_quotes_the_recorded_dataset_and_its_statistics() -> None:
    dataset = _lesson_evidence()["dataset"]
    text = (LESSON / "01-demonstrations.md").read_text(encoding="utf-8")
    assert f"Saved {dataset['episodes']} episodes ({dataset['frames']:,} frames)" in text
    assert f"Seeds tried  {dataset['seeds_tried']}" in text
    assert f"Left out     {dataset['left_out_timed_out']} timed out" in text
    for features in dataset["stats"].values():
        for name, value in features.items():
            assert f"{name:18} mean {value['mean']:9.3f}   std {value['std']:8.3f}" in text, name


def test_chapter_3_quotes_the_recorded_practice_grade() -> None:
    grade = _lesson_evidence()["practice_grade"]
    suite = grade["policies"]["mlp"]["suites"]["practice"]
    resume = json.loads((CALIBRATION / "p3-resume.json").read_text(encoding="utf-8"))
    calibration = resume["runs"]["r5_mlp_abs_c30_dart10"]["policies"]["policy"]
    assert grade["policies"]["mlp"]["checkpoint_sha256"] == calibration["checkpoint_sha256"]
    assert suite["successes"] == calibration["suites"]["nominal"]["successes"] == 14
    text = (LESSON / "03-grade-and-read-the-report.md").read_text(encoding="utf-8")
    assert f"mlp      practice       {suite['successes']}/30" in text
    assert f"It took {grade['wall_seconds']} seconds" in text
    for stage, count in suite["stage_funnel"].items():
        assert f"| {stage} | {count} |" in text, stage
    for category, count in suite["failure_categories"].items():
        assert f"`{category}` {count}" in text, category


def test_the_chunking_table_quotes_the_recorded_practice_grades() -> None:
    tuning = json.loads((CALIBRATION / "p3-tuning.json").read_text(encoding="utf-8"))["runs"]
    text = (ROOT / "docs" / "concepts" / "action-chunking.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| ") and "/ 30 |" in line]
    expected = ["mlp_m3", "mlp_m3_n10", "act_a1_n30", "act_a1_n10", "act_a1_te"]
    assert len(rows) == len(expected)
    for row, run in zip(rows, expected, strict=True):
        successes = tuning[run]["policies"]["policy"]["suites"]["nominal"]["successes"]
        interval = wilson_interval(successes, 30)
        assert (
            f'| {successes} / 30 | <span class="interval">[{interval.low:.2f}, {interval.high:.2f}]' in row
        ), run


def test_the_adr_has_no_placeholder() -> None:
    decisions = (ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    adr = decisions[decisions.index("## ADR-055") :]
    assert not re.search(r"\b(ACT|MLP|SEED|EXAM|COMPARISON)_[A-Z]+\b", adr)


def test_chapter_6_quotes_the_recorded_official_grade() -> None:
    exam = _lesson_evidence()["exam_grade"]
    assert exam["official"] is True
    text = (LESSON / "06-compare-on-the-exam.md").read_text(encoding="utf-8")
    command = exam["command"].removeprefix("MUJOCO_GL=egl benchtop grade ")
    for flag in command.split():
        assert flag in text, flag
    for policy in exam["policies"].values():
        for suite in policy["suites"].values():
            assert f"{suite['successes']}/{suite['episodes']} succeeded" in text
            assert f"[{suite['lb95']:.2f}, {suite['ub95']:.2f}]" in text
    nominal = exam["policies"]["mlp"]["suites"]["nominal"], exam["policies"]["act"]["suites"]["nominal"]
    for suite in nominal:
        assert f"{suite['failure_categories']['missed_grasp']} `missed_grasp`" in text
        assert f"{suite['stage_funnel']['reach']}" in text
    for comparison in exam["comparisons"]:
        interval = f"[{comparison['diff_lb95']:+.2f}, {comparison['diff_ub95']:+.2f}]"
        assert interval in text, interval
