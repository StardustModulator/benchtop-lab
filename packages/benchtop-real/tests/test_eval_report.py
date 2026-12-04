# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The Markdown report and the `checks.json` values of a real evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from real_eval_examples import entry, example_log

from benchtop_real.evaluation import (
    CHECK_IDS,
    PASS_LOWER_BOUND,
    RealEvalLog,
    RobotRecord,
    check_values,
    headline,
    index_ranges,
    missing_videos,
    pass_bar,
    render_markdown,
)

if TYPE_CHECKING:
    from pathlib import Path


def _without_calibration(log: RealEvalLog, **robot: object) -> RealEvalLog:
    data = log.model_dump()
    data["robot"] = RobotRecord(id="f", **robot)  # type: ignore[arg-type]
    return RealEvalLog.model_validate(data)


def test_the_report_leads_with_the_count_and_its_interval() -> None:
    text = render_markdown(example_log())
    assert text.startswith("# Real evaluation · pick_place: cube into the bin\n")
    assert (
        "**15 of 20 trials succeeded (75%). With 95% confidence the true success rate is between "
        "53% and 89%.**" in text
    )
    assert (
        "P8's Pass asks for a lower bound of at least 40% over a complete run of at least 20 trials. "
        "Meets the criterion" in text
    )
    assert "With 20 trials, that takes at least 13 successes." in text


def test_the_report_has_every_section_in_order() -> None:
    text = render_markdown(example_log())
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == ["## Zones", "## Failures", "## Trials", "## Protocol"]
    assert (
        "![Success by zone of the grid mat, robot base at the bottom. 15 of 20 trials succeeded (75%). "
        "With 95% confidence the true success rate is between 53% and 89%. No success in C3.]"
        "(zone-heatmap.svg)" in text
    )
    assert "| C3 | far right | 2 | 0 | 0% |" in text
    assert "| Missed grasp (`missed_grasp`) | 2 |" in text
    assert "| 1 | " in text
    assert "✕ failure | Missed grasp | Closed early; the cube was at the far edge. |" in text
    assert "[videos/trial-01.mp4](<videos/trial-01.mp4>)" in text
    assert "(UTC+00:00) |" in text, "the time zone reads the same before and after a JSON round trip"
    assert "| Calibration | `abababababababab`… (SHA-256; calibration check pass) |" in text
    assert "| Plan | 20 trials, seed 0 |" in text
    assert text.endswith("schema version 1).*\n")


def test_a_low_result_says_what_pass_would_take() -> None:
    log = example_log([entry("success")] * 10 + [entry("failure", "jitter")] * 10)
    text = render_markdown(log)
    assert "Does not meet the criterion yet" in text
    assert "at least 13 successes" in text


def test_an_incomplete_run_says_how_to_continue() -> None:
    log = example_log([entry("success"), entry("failure", "collision"), None])
    text = render_markdown(log)
    assert "1 of 2 trials succeeded (50%); 2 of 20 planned trials run so far." in text
    assert "The run is incomplete: 2 of 20 trials" in text
    assert "`benchtop real eval --resume`" in text
    assert text.count("| 0 | 0 | – |") == 7, "zones without trials show a dash"


def test_an_empty_log_reports_no_trials() -> None:
    text = render_markdown(example_log([None]))
    assert "**No trials yet.**" in text
    assert "## Trials" not in text
    assert "## Failures" not in text
    assert "P8's Pass" not in text
    assert headline(example_log([None])) == "No trials yet."


def test_missing_videos_are_flagged(tmp_path: Path) -> None:
    log = example_log()
    (tmp_path / "videos").mkdir()
    for index in range(1, 21):
        if index not in {4, 9}:
            (tmp_path / "videos" / f"trial-{index:02d}.mp4").write_bytes(b"x")
    missing = missing_videos(log, tmp_path)
    assert missing == [4, 9]
    text = render_markdown(log, missing=missing)
    assert "(<videos/trial-04.mp4>) (missing)" in text
    assert "No video file was found for trials 4, 9." in text


def test_absolute_and_absent_videos(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    log = example_log([entry("success", video=str(clip)), entry("success"), None])
    assert missing_videos(log, tmp_path / "elsewhere") == []
    text = render_markdown(log)
    assert "| none |" in text


def test_calibration_notes() -> None:
    unrecorded = render_markdown(_without_calibration(example_log()))
    assert "| Calibration | not recorded |" in unrecorded
    assert "Pass `--calib-check`" in unrecorded
    failed_robot = _without_calibration(example_log(), calibration_sha256="cd" * 32, calib_check="fail")
    failed = render_markdown(failed_robot)
    assert "The calibration check this log refers to failed" in failed


def test_table_cells_cannot_break_the_table() -> None:
    log = example_log([entry("failure", "other", "a | b\nc"), None])
    text = render_markdown(log)
    assert "| a \\| b c |" in text


def test_check_values_feed_the_rubric(tmp_path: Path) -> None:
    log = example_log()
    folder = tmp_path
    (folder / "videos").mkdir()
    for index in range(1, 18):
        (folder / "videos" / f"trial-{index:02d}.mp4").write_bytes(b"x")
    values = check_values(log, folder)
    assert set(values) == set(CHECK_IDS)
    assert values["real_trials"] == 20
    assert values["real_successes"] == 15
    assert values["real_success_rate"] == 0.75
    assert values["real_success_lb95"] == pytest.approx(log.summary.lb95)
    assert values["real_success_lb95"] >= PASS_LOWER_BOUND
    assert values["real_zones_tested"] == 9
    assert values["real_zones_succeeded"] == 8
    assert values["real_videos"] == 17, "only video files that exist count"
    assert all(isinstance(value, float) for value in values.values())


def test_check_values_before_any_trial_leave_out_the_rate(tmp_path: Path) -> None:
    values = check_values(example_log([None]), tmp_path)
    assert "real_success_lb95" not in values
    assert "real_success_rate" not in values
    assert values["real_trials"] == 0
    assert values["real_zones_tested"] == 0


def test_check_ids_are_rubric_identifiers() -> None:
    for check_id, description in CHECK_IDS.items():
        assert check_id.startswith("real_")
        assert check_id.replace("_", "").isalnum()
        assert check_id.islower()
        assert description


@pytest.mark.parametrize(
    ("indices", "text"),
    [([], ""), ([4], "4"), ([1, 2, 3, 5, 7, 8], "1–3, 5, 7–8"), ([9, 1, 2, 2], "1–2, 9")],
)
def test_index_ranges(indices: list[int], text: str) -> None:
    assert index_ranges(indices) == text


def test_pass_bar_says_whether_the_lower_bound_clears_40_percent() -> None:
    assert pass_bar(example_log()) == ("met", "lower bound 53% ≥ 40%")
    low = example_log([entry("success")] * 12 + [entry("failure", "jitter")] * 8)
    assert pass_bar(low) == ("not_met", "lower bound 38% < 40% (needs 13 of 20 successes)")
    assert pass_bar(example_log([None])) is None


def test_a_short_or_unfinished_run_is_only_provisional() -> None:
    three = example_log([entry("success")] * 3 + [None])
    assert three.summary.lb95 is not None
    assert three.summary.lb95 > 0.40, "3 of 3 already has a lower bound above the bar"
    assert pass_bar(three) == (
        "provisional",
        "lower bound 43% ≥ 40%, provisional: 3 of the 20 trials P8 asks for",
    )
    text = render_markdown(three)
    assert "*Provisional:* 3 of the 20 trials are in" in text
    assert "Meets the criterion" not in text
    nine = example_log([entry("success")] * 9, trials=9)
    assert nine.complete
    assert pass_bar(nine) == (
        "provisional",
        "lower bound 70% ≥ 40%, provisional: 9 of the 20 trials P8 asks for",
    )


def test_lower_bounds_round_down_so_the_sign_never_contradicts_the_number() -> None:
    log = example_log([entry("success")] * 12 + [entry("failure", "jitter")] * 8)
    assert log.summary.lb95 is not None
    assert 0.38 < log.summary.lb95 < 0.39
    assert "between 38% and 79%" in headline(log)
