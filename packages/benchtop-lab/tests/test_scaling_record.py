# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The scaling record (`outputs/scaling.json`) and the predictions read from `reflections.md`."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from benchtop_core.errors import BenchtopError
from benchtop_lab.scaling import (
    RECORD,
    PredictionError,
    ScalingRecord,
    ScalingRun,
    parse_predictions,
    read_record,
    write_record,
)
from benchtop_lab.scaling.record import MAX_RECORD_BYTES, utc_now

if TYPE_CHECKING:
    from pathlib import Path

WHEN = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)


def run(demonstrations: int = 25, **overrides: Any) -> ScalingRun:
    fields: dict[str, Any] = {
        "demonstrations": demonstrations,
        "prediction": 4,
        "predicted_at_utc": WHEN,
        "dataset": f"outputs/scaling/demos-{demonstrations}",
        "checkpoint": f"outputs/scaling/mlp-{demonstrations}/checkpoints/last/pretrained_model",
        "results": f"outputs/scaling/grade-{demonstrations}/results.json",
        "steps": 20_000,
        "batch_size": 256,
        "frames": 6_510,
        "successes": 6,
        "episodes": 30,
        "rate": 0.2,
        "low": 0.095,
        "high": 0.373,
        "graded_at_utc": WHEN + timedelta(minutes=2),
    }
    return ScalingRun(**(fields | overrides))


def section(*lines: str) -> str:
    return "## exam_comparison\n\n- 3 demonstrations: 1 of 30\n\n## scaling_prediction\n\n" + "\n".join(lines)


class TestParsePredictions:
    def test_reads_one_line_per_size(self) -> None:
        text = section(
            "- 25 demonstrations: 3 of 30", "- 50 demonstrations: 6 of 30", "- 100 demonstrations: 9 of 30"
        )
        assert parse_predictions(text, episodes=30) == {25: 3, 50: 6, 100: 9}

    @pytest.mark.parametrize(
        "line",
        [
            "* 1,000 demonstrations = 12 out of 30",
            "1000 Demonstrations: 12/30",
            "+ 1000 demonstration: 12 of 30 (a guess)",
        ],
    )
    def test_accepts_common_spellings(self, line: str) -> None:
        assert parse_predictions(section(line), episodes=30) == {1000: 12}

    def test_ignores_other_sections_comments_and_placeholders(self) -> None:
        text = section(
            "<!-- - 25 demonstrations: 30 of 30 -->", "- 25 demonstrations: ? of 30", "Why: 50 of 30"
        )
        assert parse_predictions(text, episodes=30) == {}

    def test_missing_section_reads_as_no_predictions(self) -> None:
        assert parse_predictions("## exam_comparison\n\ntext\n", episodes=30) == {}

    def test_repeating_the_same_prediction_is_harmless(self) -> None:
        text = section("- 25 demonstrations: 3 of 30", "- 25 demonstrations: 3 of 30")
        assert parse_predictions(text, episodes=30) == {25: 3}

    def test_refuses_a_prediction_out_of_another_number_of_episodes(self) -> None:
        with pytest.raises(PredictionError, match="out of 100 episodes") as raised:
            parse_predictions(section("- 25 demonstrations: 30 of 100"), episodes=30)
        assert "<successes> of 30" in raised.value.fix

    def test_refuses_more_successes_than_episodes(self) -> None:
        with pytest.raises(PredictionError, match="more successes than episodes"):
            parse_predictions(section("- 25 demonstrations: 31 of 30"), episodes=30)

    def test_refuses_two_different_predictions_for_one_size(self) -> None:
        with pytest.raises(PredictionError, match="two different numbers for 25"):
            parse_predictions(
                section("- 25 demonstrations: 3 of 30", "- 25 demonstrations: 9 of 30"), episodes=30
            )


class TestScalingRun:
    def test_passes_is_how_often_each_frame_was_seen(self) -> None:
        assert run().passes == pytest.approx(20_000 * 256 / 6_510)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"successes": 31}, "31 successes out of 30"),
            ({"prediction": None}, "both be set or both be null"),
            ({"predicted_at_utc": None}, "both be set or both be null"),
            ({"prediction": 31}, "prediction of 31 out of 30"),
            ({"rate": 0.5}, "outside its interval"),
            ({"predicted_at_utc": datetime(2026, 12, 5, 15, 0)}, "timezone"),  # noqa: DTZ001 naive on purpose
            ({"surprise": 1}, "Extra inputs"),
        ],
    )
    def test_rejects_inconsistent_runs(self, overrides: dict[str, Any], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            run(**overrides)

    def test_an_unpredicted_point_has_neither_prediction_nor_time(self) -> None:
        point = run(400, prediction=None, predicted_at_utc=None)
        assert point.prediction is None


class TestScalingRecord:
    def test_with_run_keeps_sizes_sorted_and_replaces_a_size(self) -> None:
        record = ScalingRecord().with_run(run(100)).with_run(run(25)).with_run(run(50))
        assert [item.demonstrations for item in record.runs] == [25, 50, 100]
        replaced = record.with_run(run(50, successes=9, rate=0.3, low=0.17, high=0.48))
        assert [item.successes for item in replaced.runs] == [6, 9, 6]
        assert replaced.run_for(50) == run(50, successes=9, rate=0.3, low=0.17, high=0.48)
        assert replaced.run_for(75) is None

    @pytest.mark.parametrize("sizes", [[50, 25], [25, 25]])
    def test_rejects_unordered_or_repeated_sizes(self, sizes: list[int]) -> None:
        with pytest.raises(ValidationError, match="distinct sizes in increasing order"):
            ScalingRecord(runs=[run(size) for size in sizes])

    def test_round_trips_through_the_file(self, tmp_path: Path) -> None:
        record = ScalingRecord(runs=[run(25), run(50)])
        path = tmp_path / RECORD
        write_record(record, path)
        assert read_record(path) == record
        assert path.read_text(encoding="utf-8").endswith("}\n")

    def test_a_missing_file_is_no_record(self, tmp_path: Path) -> None:
        assert read_record(tmp_path / RECORD) is None

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            ("{not json", "is not a scaling record"),
            ('{"schema_version": 2, "runs": []}', "is not a scaling record"),
            ('{"project": "p4_seeing_is_believing", "runs": []}', "is not a scaling record"),
        ],
    )
    def test_a_damaged_file_says_how_to_rebuild_it(self, tmp_path: Path, content: str, message: str) -> None:
        path = tmp_path / "scaling.json"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(BenchtopError, match=message) as raised:
            read_record(path)
        assert "run the scaling script again" in raised.value.fix

    def test_an_oversized_file_is_refused_unread(self, tmp_path: Path) -> None:
        path = tmp_path / "scaling.json"
        path.write_bytes(b" " * (MAX_RECORD_BYTES + 1))
        with pytest.raises(BenchtopError, match="larger than"):
            read_record(path)


def test_the_clock_is_timezone_aware() -> None:
    assert utc_now().tzinfo is not None
