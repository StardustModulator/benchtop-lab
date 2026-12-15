# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Performance regression thresholds (S64, ADR-072): parsing, the check, the table and `--thresholds`."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from benchtop_sim import benchmark
from benchtop_sim.benchmark import BenchmarkReport, Measurement
from benchtop_sim.benchmark.__main__ import main
from benchtop_sim.benchmark.thresholds import (
    Threshold,
    ThresholdError,
    ThresholdResult,
    Thresholds,
    check_thresholds,
    format_thresholds,
    load_thresholds,
    parse_thresholds,
)

if TYPE_CHECKING:
    from pathlib import Path

RATE = {"measurement": "State-only step", "unit": "steps/s", "baseline": 8000.0, "min": 3200.0}
LATENCY = {"measurement": "reset(), 95th percentile", "unit": "ms", "baseline": 7.0, "max": 17.5}
RENDER = {"measurement": "Render, 2 cameras 128×128", "unit": "steps/s", "baseline": 3.0, "min": 1.2}


def _document(*entries: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"version": 1, "description": "test", "thresholds": list(entries), **extra}


def _report(
    state: float | None = 8000.0, p95: float | None = 7.0, render: float | None = 3.0
) -> BenchmarkReport:
    return BenchmarkReport(
        "reach",
        (
            Measurement("State-only step", state, "steps/s"),
            Measurement("reset(), 95th percentile", p95, "ms"),
            Measurement("Render, 2 cameras 128×128", render, "steps/s", detail="skipped, no OpenGL: no EGL"),
        ),
    )


THRESHOLDS = parse_thresholds(_document(RATE, LATENCY, RENDER))


def test_a_valid_file_parses_in_order() -> None:
    parsed = parse_thresholds(_document(RATE, LATENCY, machine={"runner": "ubuntu-latest"}, command="make x"))
    assert [t.measurement for t in parsed.thresholds] == ["State-only step", "reset(), 95th percentile"]
    assert parsed.thresholds[0] == Threshold("State-only step", "steps/s", 8000.0, min=3200.0)
    assert parsed.thresholds[1].max == 17.5
    assert parsed.machine == {"runner": "ubuntu-latest"}
    assert parsed.command == "make x"


@pytest.mark.parametrize(
    ("document", "problem"),
    [
        ([], "must hold a JSON object"),
        ({"version": 2, "thresholds": [RATE]}, "`version` must be 1"),
        (_document(), "non-empty list"),
        ({"version": 1, "thresholds": RATE}, "non-empty list"),
        ({"version": 1, "thresholds": ["State-only step"]}, "must be a JSON object"),
        (_document({**RATE, "floor": 1}), "unknown keys ['floor']"),
        (_document({**RATE, "measurement": ""}), "non-empty strings"),
        (_document({k: v for k, v in RATE.items() if k != "unit"}), "non-empty strings"),
        (_document({**RATE, "baseline": "fast"}), "`baseline` must be a finite number"),
        (_document({**RATE, "baseline": True}), "`baseline` must be a finite number"),
        (_document({**RATE, "baseline": float("nan")}), "`baseline` must be a finite number"),
        (_document({**RATE, "baseline": 0}), "`baseline` must be a positive number"),
        (_document({**RATE, "max": 9000.0}), "exactly one of `min`"),
        (_document({k: v for k, v in RATE.items() if k != "min"}), "exactly one of `min`"),
        # A floor above the baseline would fail on the reference machine itself; a ceiling below it too.
        (_document({**RATE, "min": 9000.0}), "at most the baseline"),
        (_document({**RATE, "min": 0}), "above 0"),
        (_document({**LATENCY, "max": 5.0}), "at least the baseline"),
        (_document(RATE, RATE), "listed more than once: ['State-only step']"),
        (_document(RATE, machine=["x"]), "`machine` must be an object"),
    ],
)
def test_bad_files_are_explained(document: object, problem: str) -> None:
    with pytest.raises(ThresholdError) as raised:
        parse_thresholds(document, "t.json")
    message = str(raised.value)
    assert problem in message
    assert message.startswith("t.json")
    assert "Fix the thresholds file" in message  # and what to do about it


def test_load_reads_json_and_explains_unreadable_files(tmp_path: Path) -> None:
    good = tmp_path / "t.json"
    good.write_text(json.dumps(_document(RATE)), encoding="utf-8")
    assert load_thresholds(good).thresholds[0].measurement == "State-only step"
    with pytest.raises(ThresholdError, match=r"cannot read the thresholds file .*missing\.json"):
        load_thresholds(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ThresholdError, match=r"not valid JSON .* at line 1"):
        load_thresholds(broken)


def test_values_at_the_limit_pass_and_past_it_fail() -> None:
    rate, latency = Threshold("a", "steps/s", 10.0, min=4.0), Threshold("b", "ms", 1.0, max=2.5)
    assert rate.allows(4.0)
    assert not rate.allows(3.99)
    assert latency.allows(2.5)
    assert not latency.allows(2.51)
    assert rate.limit_text == "≥ 4.0"
    assert latency.limit_text == "≤ 2.50"


def test_a_normal_night_is_within_every_threshold() -> None:
    results = check_thresholds(_report(state=7000.0, p95=9.0, render=2.5), THRESHOLDS)
    assert all(r.passed for r in results)
    assert results[0].change == pytest.approx(-0.125)


def test_a_slowdown_past_a_limit_is_a_regression() -> None:
    results = check_thresholds(_report(state=3000.0, p95=18.0), THRESHOLDS)
    assert [r.passed for r in results] == [False, False, True]
    text = format_thresholds(results, "t.json")
    assert "✕ regressed" in text
    assert "2 of 3 measurements outside their thresholds:" in text
    assert "• State-only step: 3,000 steps/s, limit ≥ 3,200" in text
    assert "• reset(), 95th percentile: 18.00 ms, limit ≤ 17.50" in text
    assert "Re-run the benchmark to rule out a noisy machine." in text
    assert max(len(line) for line in text.splitlines()) <= 80


def test_a_measurement_that_was_not_made_fails_instead_of_passing_silently() -> None:
    report = BenchmarkReport(
        "reach",
        (
            Measurement("State-only step", 8000.0, "steps/s"),
            Measurement("reset(), 95th percentile", 7.0, "s"),  # another unit
            Measurement("Render, 2 cameras 128×128", None, "steps/s", detail="skipped, no OpenGL: no EGL"),
        ),
    )
    results = check_thresholds(
        report, parse_thresholds(_document(RATE, LATENCY, RENDER, {**RATE, "measurement": "Gone"}))
    )
    assert [(r.passed, r.note) for r in results] == [
        (True, ""),
        (False, "measured in s, threshold in ms"),
        (False, "skipped, no OpenGL: no EGL"),
        (False, "not in this run's report"),
    ]
    text = format_thresholds(results, "t.json")
    assert text.count("✕ not measured") == 3
    assert "• Gone: not measured: not in this run's report" in text


def test_a_skipped_measurement_without_a_detail_still_says_why() -> None:
    report = BenchmarkReport("reach", (Measurement("State-only step", None, "steps/s"),))
    (result,) = check_thresholds(report, parse_thresholds(_document(RATE)))
    assert (result.passed, result.note, result.change) == (False, "skipped", None)


def test_the_table_reads_like_the_benchmark_report() -> None:
    results = check_thresholds(_report(state=8800.0), THRESHOLDS)
    text = format_thresholds(results, "baselines/performance/nightly-ubuntu.json")
    lines = text.splitlines()
    assert lines[0] == "Regression thresholds · baselines/performance/nightly-ubuntu.json"
    assert lines[2].split() == ["Measurement", "Result", "Baseline", "Change", "Limit", "Status"]
    assert "State-only step             8,800     8,000    +10%  ≥ 3,200  ✓ within" in text
    assert "−" not in lines[3]  # a rise is "+", and a fall uses a real minus sign
    assert "Render, 2 cameras 128×128     3.0       3.0     +0%  ≥ 1.2    ✓ within" in text
    assert lines[-1] == "Every measurement is within its threshold."
    assert "\x1b[" not in text


def test_a_zero_baseline_has_no_relative_change() -> None:
    result = ThresholdResult(Threshold("x", "ms", 0.0, max=1.0), 0.5, passed=True)
    assert result.change is None


def _patched(monkeypatch: pytest.MonkeyPatch, report: BenchmarkReport) -> None:
    monkeypatch.setattr(benchmark, "run_benchmark", lambda *a, **k: report)


def _file(tmp_path: Path) -> Path:
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(_document(RATE, LATENCY, RENDER)), encoding="utf-8")
    return path


def test_the_command_line_passes_within_the_thresholds_and_records_them_in_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patched(monkeypatch, _report())
    out = tmp_path / "bench.json"
    assert main(["--thresholds", str(_file(tmp_path)), "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "Regression thresholds · " in printed
    assert "Every measurement is within its threshold." in printed
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["thresholds"]["file"].endswith("thresholds.json")
    assert document["thresholds"]["results"][0] == {
        "measurement": "State-only step",
        "unit": "steps/s",
        "value": 8000.0,
        "baseline": 8000.0,
        "min": 3200.0,
        "max": None,
        "passed": True,
        "note": "",
    }


def test_the_command_line_fails_on_a_regression_without_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patched(monkeypatch, _report(render=None))
    assert main(["--thresholds", str(_file(tmp_path))]) == 1
    assert "• Render, 2 cameras 128×128: not measured" in capsys.readouterr().out


def test_a_bad_thresholds_file_is_a_usage_error_before_measuring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def never(*args: object, **kwargs: object) -> BenchmarkReport:
        raise AssertionError("measured although the thresholds file is broken")

    monkeypatch.setattr(benchmark, "run_benchmark", never)
    assert main(["--thresholds", str(tmp_path / "missing.json")]) == 2
    assert "error: cannot read the thresholds file" in capsys.readouterr().err


def test_the_committed_thresholds_are_valid_and_cover_the_budgeted_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    committed = load_thresholds(root / "baselines" / "performance" / "nightly-ubuntu.json")
    assert isinstance(committed, Thresholds)
    names = {t.measurement for t in committed.thresholds}
    assert {"State-only step", "reset(), 95th percentile", "Render, 2 cameras 128×128"} <= names
    by_name = {t.measurement: t for t in committed.thresholds}
    # The limits never let a run through that misses a PLAN §6.6 budget the simulator meets today.
    assert by_name["State-only step"].min is not None
    assert by_name["State-only step"].min >= benchmark.STATE_STEPS_BUDGET
    assert by_name["reset(), 95th percentile"].max is not None
    assert by_name["reset(), 95th percentile"].max <= benchmark.RESET_P95_BUDGET_MS
    # Every name is one the benchmark reports (a typo would fail every night as "not in this run's report").
    # Rendering is stubbed (no OpenGL here) so the render row's name comes from the benchmark's own code.
    monkeypatch.setattr(benchmark, "measure_rendered_steps", lambda *args, **kwargs: 1.0)
    report = benchmark.run_benchmark("reach", steps=20, resets=3, render_steps=1)
    reported = {m.name for m in report.measurements}
    assert names <= reported
    assert "make benchmark" in committed.command
