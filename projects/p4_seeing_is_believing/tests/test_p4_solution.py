# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The model answer's numbers: the worked example adds up, and every measured number is recorded.

`solution/reflections.md` is a worked example until a trained pair is graded (ADR-051): its success counts
are invented, but each interval must be the one the report card would print for those counts, and every
pixel-change or contrast figure it quotes must be a recorded measurement.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Final

import pytest

from benchtop_core.stats.intervals import newcombe_interval, wilson_interval
from benchtop_grade.documents import load_rubric
from benchtop_grade.submission import parse_reflections

PROJECT: Final = Path(__file__).resolve().parents[1]
ANSWERS: Final = parse_reflections((PROJECT / "solution" / "reflections.md").read_text(encoding="utf-8"))
ROW: Final = re.compile(
    r"^\| (?P<suite>\w+) \| (?P<a>\d+)/100 \((?P<a_lo>[\d.]+)–(?P<a_hi>[\d.]+)\) "
    r"\| (?P<b>\d+)/100 \((?P<b_lo>[\d.]+)–(?P<b_hi>[\d.]+)\) "
    r"\| (?P<d_lo>[−+]?[\d.]+) to (?P<d_hi>[−+]?[\d.]+) \|$",
    re.M,
)


def _rows() -> dict[str, re.Match[str]]:
    return {match["suite"]: match for match in ROW.finditer(ANSWERS["ablation"])}


def _value(text: str) -> float:
    return float(text.replace("−", "-"))


def test_the_worked_example_covers_every_suite_of_the_comparison() -> None:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    (artifact,) = rubric.artifacts
    assert list(_rows()) == list(artifact.suites)  # type: ignore[union-attr]


@pytest.mark.parametrize("suite", ["nominal", "lighting", "camera_pose", "distractors"])
def test_each_interval_is_the_one_the_report_card_would_print(suite: str) -> None:
    row = _rows()[suite]
    a, b = int(row["a"]), int(row["b"])
    for count, low, high in ((a, row["a_lo"], row["a_hi"]), (b, row["b_lo"], row["b_hi"])):
        interval = wilson_interval(count, 100)
        assert (round(interval.low, 2), round(interval.high, 2)) == (float(low), float(high)), suite
    difference = newcombe_interval(a, 100, b, 100)
    assert (round(difference.low, 2), round(difference.high, 2)) == (_value(row["d_lo"]), _value(row["d_hi"]))


def test_only_the_suite_whose_difference_excludes_zero_is_called_real() -> None:
    real = [suite for suite, row in _rows().items() if _value(row["d_lo"]) > 0 or _value(row["d_hi"]) < 0]
    assert real == ["camera_pose"]
    assert "Only camera_pose shows a real difference" in ANSWERS["ablation"]


def test_the_worked_example_clears_the_pass_and_merit_bars() -> None:
    rows = _rows()
    nominal_low = float(rows["nominal"]["a_lo"])
    merit_mean = sum(float(rows[s]["a_lo"]) for s in ("lighting", "camera_pose", "distractors")) / 3
    rubric = load_rubric(PROJECT / "rubric.yaml")
    pass_bar, merit_bar = rubric.grades.pass_[0].value, rubric.grades.merit[0].value  # type: ignore[union-attr]
    assert nominal_low >= pass_bar
    assert merit_mean >= merit_bar


def _predicted(suite: str) -> int:
    before = " ".join(ANSWERS["predictions"].split("After grading")[0].split())
    match = re.search(rf"\b{suite} (\d+) %", before)
    assert match is not None, suite
    return int(match[1])


def test_the_predictions_after_grading_quote_the_worked_example() -> None:
    rows = _rows()
    text = " ".join(ANSWERS["predictions"].split())
    assert f"lighting cost most ({rows['nominal']['a']} % → {rows['lighting']['a']} %)" in text
    assert f"distractors least ({rows['distractors']['a']} %)" in text
    actual, predicted = int(rows["camera_pose"]["a"]), _predicted("camera_pose")
    direction = "optimistic" if predicted > actual else "pessimistic"
    assert f"slightly {direction} on camera_pose ({actual} % against my {predicted} %)" in text
    gain = int(rows["camera_pose"]["a"]) - int(rows["camera_pose"]["b"])
    assert f"camera_pose, {gain} points" in text


def test_every_measured_number_quoted_is_recorded() -> None:
    changes = json.loads((PROJECT / "reference" / "pixel-change.json").read_text(encoding="utf-8"))["changes"]

    def visible(key: str, camera: str) -> str:
        return f"{changes[key][camera]['visible_share'] * 100:.1f} %"

    both = " ".join((ANSWERS["predictions"] + " " + ANSWERS["ablation"]).split())
    for quoted in (
        visible("lighting:2", "front"),
        visible("lighting:2", "wrist"),
        visible("distractors:2", "front"),
        visible("camera_pose:2", "front"),
        visible("camera_pose:2", "wrist"),
        visible("augmentation", "front"),
        f"({changes['augmentation']['front']['mean_abs']} levels on average)",
    ):
        assert quoted in both, quoted


def test_hypotheses_about_unwatched_videos_are_marked() -> None:
    ablation = ANSWERS["ablation"]
    assert "missed_grasp" in ablation
    for sentence in re.split(r"(?<=[.;])\s", ablation):
        if "missed" in sentence or "videos" in sentence:
            assert "hypothes" in sentence, sentence
