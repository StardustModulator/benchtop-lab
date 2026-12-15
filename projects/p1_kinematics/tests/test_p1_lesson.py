# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P1 lesson follows the lesson-writing structure, stays in the site navigation, and quotes its evidence.

Every success count the lesson states is checked against the recorded runs in `evidence/` and the IK numbers
against `baselines/calibration/p1-kinematics.json`, so a re-measured run that changes them fails here.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchtop_lab.checkers.p1_kinematics import IK_TARGETS

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
LESSON = PROJECT / "lesson"
PAGES = sorted(LESSON.glob("*.md"))
CHAPTERS = sorted(LESSON.glob("0[1-7]-*.md"))
LICENCE_LINE = "<!-- SPDX-" + "License-Identifier: CC-BY-4.0 -->"  # split so REUSE does not read it
FRONT_MATTER = re.compile(r"\A---\n(?P<body>.*?)\n---\n", re.S)
PRIMERS = ("frames-and-transforms.md", "jacobians-and-ik.md")


def _front_matter(page: Path) -> dict[str, object]:
    match = FRONT_MATTER.match(page.read_text(encoding="utf-8"))
    assert match is not None, f"{page.name} has no front matter"
    data = yaml.safe_load(match["body"])
    assert isinstance(data, dict)
    return data


def _chapter(number: int) -> str:
    (page,) = [p for p in CHAPTERS if p.name.startswith(f"0{number}-")]
    return page.read_text(encoding="utf-8")


def _suites(name: str) -> dict[str, Any]:
    record = json.loads((PROJECT / "evidence" / name).read_text(encoding="utf-8"))
    suites = record["runs"]["expert"]["policies"]["policy"]["suites"]
    assert isinstance(suites, dict)
    return suites


def test_seven_chapters_an_index_and_common_failures() -> None:
    assert len(CHAPTERS) == 7
    assert {p.name for p in PAGES} - {p.name for p in CHAPTERS} == {"index.md", "common-failures.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_a_title_description_licence_eyebrow_and_one_h1(page: Path) -> None:
    meta = _front_matter(page)
    assert str(meta["title"]).startswith("P1 ·")
    assert len(str(meta["description"])) >= 40
    text = page.read_text(encoding="utf-8")
    assert LICENCE_LINE in text
    assert "{ .eyebrow }" in text
    body = re.sub(r"```.*?```", "", text, flags=re.S)
    assert len(re.findall(r"^# ", body, re.M)) == 1


@pytest.mark.parametrize("page", CHAPTERS, ids=lambda p: p.name)
def test_every_chapter_predicts_before_it_runs_and_explains_after(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    predict, run, explain = (
        text.find(word) for word in ('!!! question "Predict"', "**Run.**", "**Explain.**")
    )
    assert -1 < predict < run < explain, page.name


def test_the_index_links_every_chapter_in_order() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    linked = re.findall(r"\]\((0[1-7]-[a-z0-9-]+\.md)\)", index)
    assert linked == [p.name for p in CHAPTERS]


def test_every_lesson_page_and_primer_is_in_the_site_navigation() -> None:
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"projects/p1_kinematics/{page.name}" in nav, page.name
    for primer in PRIMERS:
        assert f"concepts/{primer}" in nav, primer
        assert (ROOT / "docs" / "concepts" / primer).is_file()


def test_the_readme_lists_every_chapter() -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for page in CHAPTERS:
        assert f"(lesson/{page.name})" in readme, page.name


def test_the_grade_table_quotes_the_rubric_thresholds() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    for needle in (
        "`fk_max_error_mm` &lt; 1",
        "`ik_median_error_mm` &lt; 5",
        "`ik_within_1cm` ≥ 0.95",
        "lower bound ≥ 0.85 (at least 92 of 100)",
        "lower bound ≥ 0.70",
        "(≥ 200&nbsp;words)",
    ):
        assert needle in index, needle


def test_chapter_6_quotes_the_recorded_reference_grade() -> None:
    suites = _suites("reference-expert.json")
    text = _chapter(6)
    for suite in ("nominal", "mass", "friction", "noise"):
        successes = suites[suite]["successes"]
        assert re.search(rf"policy   {suite}\s+{successes}/100 ", text), suite
    assert suites["noise"]["successes"] == 84


def _power_of_ten(value: float) -> tuple[float, str]:
    """`value` as a mantissa and the superscript exponent the lesson prints (2.87e-13 -> 2.87, "⁻¹³")."""
    exponent = math.floor(math.log10(value))
    return value / 10**exponent, "10" + str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def test_the_prose_quotes_the_solutions_checks_and_recorded_grade() -> None:
    """Chapter 6's prose numbers (and chapter 2's FK error) follow `solution/checks.json` and the grade."""
    checks = json.loads((PROJECT / "solution" / "checks.json").read_text(encoding="utf-8"))
    record = json.loads((PROJECT / "reference" / "results.json").read_text(encoding="utf-8"))
    text = " ".join(_chapter(6).split())
    mantissa, power = _power_of_ten(checks["fk_max_error_mm"])
    assert f"`fk_max_error_mm` is rounding, {power}&nbsp;mm" in text
    assert f"{mantissa:.1f} × {power}&nbsp;mm" in " ".join(_chapter(2).split())
    assert f"The IK median, {checks['ik_median_error_mm']:.3f}&nbsp;mm," in text
    assert checks["ik_within_1cm"] == 1
    assert f"All {IK_TARGETS} targets are within 1&nbsp;cm." in text
    suites = {suite["suite_id"]: suite for suite in record["policies"][0]["suites"]}
    for suite in ("nominal", "mass", "friction"):
        assert suites[suite]["successes"] == suites[suite]["n"] == 100, suite
    assert "100 of 100 on `nominal`, `mass` and `friction`" in text
    assert f"and {suites['noise']['successes']} of 100 under action noise" in text
    assert record["grade"]["level"] == "distinction"
    assert "earns **Distinction**" in text


def test_chapter_7_quotes_the_recorded_noise_sweep_with_its_funnels_and_categories() -> None:
    suites = _suites("noise-sweep.json")
    text = _chapter(7)
    for suite, values in suites.items():
        assert re.search(rf"policy   {suite}\s+{values['successes']}/100 ", text), suite
    for suite in ("noise1", "noise2", "noise3"):
        funnel = suites[suite]["stage_funnel"]
        row = (
            f"| `{suite}` | " + " | ".join(str(funnel[s]) for s in ("reach", "grasp", "lift", "hold")) + " |"
        )
        assert row in text, row
        for category, count in suites[suite]["failure_categories"].items():
            assert f"{category.replace('_', ' ').replace('timeout hesitation', 'hesitation')} {count}" in text


def test_common_failures_quotes_the_missed_grasps_per_severity() -> None:
    suites = _suites("noise-sweep.json")
    missed = [suites[f"noise{n}"]["failure_categories"]["missed_grasp"] for n in (1, 2, 3)]
    text = (LESSON / "common-failures.md").read_text(encoding="utf-8")
    assert f"misses {missed[0]}, {missed[1]} and {missed[2]} grasps in 100" in text


def test_chapter_4_quotes_the_calibration_record() -> None:
    record = json.loads(
        (ROOT / "baselines" / "calibration" / "p1-kinematics.json").read_text(encoding="utf-8")
    )
    solvers = record["ik"]["solvers"]
    text = _chapter(4)
    for name, values in solvers.items():
        for key in ("median_mm", "p95_mm", "max_mm", "within_1cm", "converged"):
            assert f'"{key}": {values[key]},' in text, (name, key)
    one = solvers["dls_one_attempt"]
    assert f"{round(100 * (1 - one['within_1cm']))}&nbsp;%" in text
    assert f"{200 - one['converged']} solves stalled" in text


def test_chapter_5_quotes_the_recorded_practice_run() -> None:
    suites = _suites("practice-reference.json")
    counts = [suites[s]["successes"] for s in ("nominal", "noise1", "noise2", "noise3")]
    latency = [suites[f"latency{n}"]["successes"] for n in (1, 2, 3)]
    quoted = ", ".join(map(str, counts)) + " and " + ", ".join(map(str, latency)) + " of 30"
    assert quoted in _chapter(5).replace("\n", " ")
    assert {s["split"] for s in suites.values()} == {"val"}
    assert {s["episodes"] for s in suites.values()} == {30}


def test_the_millimetres_per_degree_range_matches_the_recorded_jacobian_run() -> None:
    record = (LESSON / "code" / "jacobian.txt").read_text(encoding="utf-8")
    values = [
        float(v)
        for joint in ("shoulder_pan", "shoulder_lift", "elbow_flex")
        for v in re.findall(rf"{joint} (\d+\.\d)", record)
    ]
    quoted = f"{math.floor(min(values))}–{math.floor(max(values))}&nbsp;mm"
    for number in (3, 7):
        assert quoted in _chapter(number).replace("\n", " "), f"chapter {number} should say {quoted}"


CHECKER_PLACEHOLDER = "The checker and the one command that runs\n    it come with P1's starter code"


def test_the_checker_placeholder_is_replaced_once_the_starter_exists() -> None:
    """Until S44 ships `starter/`, chapter 6 says the checker comes with it; then it must show the command."""
    chapter = _chapter(6)
    if not (PROJECT / "starter").is_dir():
        assert CHECKER_PLACEHOLDER in chapter
        return
    assert CHECKER_PLACEHOLDER not in chapter, "show the command that writes checks.json in chapter 6"
    assert re.search(r"```bash\n[^`]*checks\.json", chapter), "chapter 6 must run the command that writes it"
