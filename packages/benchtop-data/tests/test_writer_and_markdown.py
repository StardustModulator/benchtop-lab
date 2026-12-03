# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`write_dataset` (fixtures on disk, read back by the doctor) and `render_markdown` (doctor-report.md)."""

import json
import re
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from benchtop_core.errors import BenchtopError
from benchtop_data import DoctorReport, diagnose
from benchtop_data.broken import PROBLEMS, broken_dataset
from benchtop_data.figures import axis_maximum, points_figure
from benchtop_data.markdown import episode_list, points_lost, render_markdown, verdict
from benchtop_data.models import Plot
from benchtop_data.writer import WrittenDataset, write_dataset

EPISODES = 12


@pytest.fixture(scope="module", autouse=True)
def offline() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        yield


def _check(written: WrittenDataset) -> DoctorReport:
    return diagnose(
        written.root, annotations=written.annotations, calibration_reference=written.calibration_reference
    )


def test_a_clean_dataset_reads_back_clean(tmp_path: Path) -> None:
    built = broken_dataset(n_episodes=EPISODES)
    written = write_dataset(built.dataset, tmp_path / "clean")
    report = _check(written)
    assert report.findings == ()
    assert report.score == 100
    assert report.dataset.n_episodes == EPISODES
    assert report.dataset.n_frames == built.dataset.n_frames
    assert written.annotations is None
    assert written.calibration_reference is None
    assert written.check_command() == f"benchtop data check {tmp_path / 'clean'}"
    log = json.loads((tmp_path / "clean" / "meta" / "benchtop" / "recording.json").read_text())
    assert log["config"] == {"kind": "benchtop-data-fixture", "source": "synthetic://so101-pick?seed=0"}


def test_planted_problems_survive_the_round_trip(tmp_path: Path) -> None:
    built = broken_dataset(
        "gripper-chatter", "stale-stats", "same-place", "recalibrated-arm", n_episodes=EPISODES
    )
    written = write_dataset(built.dataset, tmp_path / "bad", config=built.config)
    assert written.annotations == tmp_path / "bad" / "meta" / "benchtop" / "annotations.json"
    assert written.calibration_reference is not None
    command = written.check_command()
    assert "--annotations" in command
    assert "--calibration-reference" in command
    report = _check(written)
    found = {(f.check_id, f.severity.value, f.episodes) for f in report.findings}
    assert found == {(p.problem.check_id, p.problem.severity.value, p.episodes) for p in built.planted}


def test_a_wrong_frame_rate_is_written_to_the_metadata(tmp_path: Path) -> None:
    built = broken_dataset("wrong-fps", n_episodes=EPISODES)
    written = write_dataset(built.dataset, tmp_path / "fps")
    info = json.loads((written.root / "meta" / "info.json").read_text())
    assert info["fps"] == 60
    report = _check(written)
    assert {f.check_id for f in report.findings} == {"D2"}
    assert report.has_errors


def test_cameras_and_dropped_frames_are_refused(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match="has camera features"):
        write_dataset(broken_dataset("frozen-frames", n_episodes=10).dataset, tmp_path / "video")
    with pytest.raises(BenchtopError, match="unevenly spaced timestamps"):
        write_dataset(broken_dataset("dropped-frames").dataset, tmp_path / "gaps")
    assert not (tmp_path / "video").exists()
    assert not (tmp_path / "gaps").exists()


def test_an_existing_folder_is_never_overwritten(tmp_path: Path) -> None:
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "notes.txt").write_text("mine")
    with pytest.raises(BenchtopError, match="already exists and is not empty"):
        write_dataset(broken_dataset().dataset, tmp_path / "taken")
    assert (tmp_path / "taken" / "notes.txt").read_text() == "mine"


# ------------------------------------------------------------------------------------------- Markdown


@pytest.fixture(scope="module")
def mixed_report() -> DoctorReport:
    built = broken_dataset("renamed-joints", n_episodes=10)
    return diagnose(built.dataset)


@pytest.fixture(scope="module")
def warned_report() -> DoctorReport:
    built = broken_dataset("idle-start", "failed-episodes", n_episodes=10, seed=2)
    return diagnose(built.dataset)


def test_markdown_has_the_summary_the_checks_and_the_findings(warned_report: DoctorReport) -> None:
    text = render_markdown(warned_report)
    assert text.startswith("# Dataset doctor report\n")
    assert text.endswith("\n")
    assert f"**{verdict(warned_report)}**" in text
    assert "| Dataset | `synthetic://so101-pick?seed=2&broken=idle-start,failed-episodes` |" in text
    assert "| Checked by | benchtop-data " in text
    for check in warned_report.checks:
        assert re.search(rf"^\| {check.check_id} \| {re.escape(check.title)} \| ", text, re.MULTILINE)
    for finding in warned_report.findings:
        assert f"### {finding.check_id} · {finding.title}" in text
        assert finding.detail in text
        assert f"**Fix.** {finding.fix}" in text
        assert f"[About {finding.check_id}]({finding.docs_url})" in text
    assert "Skipped checks are left out of the score:" in text
    assert "- **D13** The dataset has no cameras" in text


def test_statuses_and_severities_are_words_not_only_glyphs(warned_report: DoctorReport) -> None:
    text = render_markdown(warned_report)
    assert "| ✓ passed |" in text
    assert "| ▲ warned |" in text
    assert "| – skipped |" in text
    assert "**▲ warning** · episodes " in text


def test_an_error_explains_the_cap(mixed_report: DoctorReport) -> None:
    text = render_markdown(mixed_report)
    assert mixed_report.score == 50
    assert "An error caps the score at 50" in text
    assert "| ✕ failed |" in text
    assert "**✕ error** · the whole dataset" in text


def test_a_clean_report_says_so() -> None:
    report = diagnose(broken_dataset(n_episodes=10).dataset)
    text = render_markdown(report)
    assert "None: every check that ran passed." in text
    assert "An error caps" not in text
    assert verdict(report) == "Score 100/100: 0 errors, 0 warnings, 0 info."


def test_points_lost_add_up_to_the_score(warned_report: DoctorReport) -> None:
    lost = points_lost(warned_report)
    assert set(lost) == {c.check_id for c in warned_report.checks}
    assert warned_report.score == int(100 - sum(lost.values()))
    assert all(lost[c.check_id] == 0 for c in warned_report.checks if c.status.value == "skipped")


def test_table_cells_cannot_be_broken_by_pipes_and_figures_are_shown(warned_report: DoctorReport) -> None:
    plot = Plot(check_id="D4", title="Idle | time", path="figures/d4.svg", alt="Seconds idle per episode")
    overall = Plot(title="Points lost per check", path="doctor-points.svg", alt="Bar chart")
    report = warned_report.model_copy(update={"generator": "doctor | test", "plots": (plot, overall)})
    text = render_markdown(report)
    assert "![Bar chart](doctor-points.svg)\n\n*Points lost per check*" in text
    assert text.index("doctor-points.svg") < text.index("## Findings")
    assert "| Checked by | doctor \\| test |" in text
    assert "![Seconds idle per episode](figures/d4.svg)" in text
    assert "*D4 · Idle \\| time*" in text


def test_no_score_without_checks() -> None:
    report = diagnose(broken_dataset(n_episodes=10).dataset, only=["D13"])
    assert report.score is None
    assert verdict(report) == "No check ran, so there is no score."
    assert "caps" not in render_markdown(report)


@pytest.mark.slow
@pytest.mark.parametrize("name", [name for name, problem in PROBLEMS.items() if problem.writable])
def test_every_writable_problem_reads_back_exactly(name: str, tmp_path: Path) -> None:
    built = broken_dataset(name, n_episodes=EPISODES, seed=1)
    report = _check(write_dataset(built.dataset, tmp_path / name, config=built.config))
    (plant,) = built.planted
    found = {(f.check_id, f.severity, f.episodes) for f in report.findings if f.severity.value != "info"}
    assert {f.check_id for f in report.findings} == {plant.problem.check_id}
    assert {(c, s) for c, s, _ in found} == {(plant.problem.check_id, plant.problem.severity)}
    assert {e for _, _, e in found} == {plant.episodes}


@pytest.mark.parametrize(
    ("steps", "message"),
    [(0.0, "timestamps that do not advance"), (3.0, "frames 3 s apart, under 1 frame per second")],
)
def test_timestamps_without_a_frame_rate_are_refused(tmp_path: Path, steps: float, message: str) -> None:
    dataset = broken_dataset(n_episodes=10).dataset
    episodes = tuple(
        replace(e, timestamp=np.arange(e.length, dtype=np.float64) * steps) for e in dataset.episodes
    )
    with pytest.raises(BenchtopError, match=message):
        write_dataset(replace(dataset, episodes=episodes), tmp_path / "stuck")
    assert not (tmp_path / "stuck").exists()


def test_episode_lists_shorten_runs() -> None:
    assert episode_list((0, 1, 2, 3, 7, 9, 10)) == "0–3, 7, 9, 10"
    assert episode_list(tuple(range(500))) == "0–499"
    assert episode_list(()) == ""
    assert episode_list((4,)) == "4"


def test_the_points_figure_is_an_accessible_svg(warned_report: DoctorReport) -> None:
    svg = points_figure(warned_report)
    assert svg is not None
    root = ElementTree.fromstring(svg)  # noqa: S314  (our own output, not untrusted data)
    ns = "{http://www.w3.org/2000/svg}"
    assert root.get("role") == "img"
    title = root.find(f"{ns}title")
    assert title is not None
    assert title.text == f"Points lost per check (score {warned_report.score}/100)"
    desc = root.find(f"{ns}desc")
    assert desc is not None
    ran = [c for c in warned_report.checks if c.status.value != "skipped"]
    assert desc.text is not None
    assert all(f"{c.check_id} {c.title}:" in desc.text for c in ran)
    bars = [r for r in root.findall(f"{ns}rect") if r.get("class") != "bg"]
    assert len(bars) == sum(c.status.value == "warned" for c in ran)
    assert {b.get("class") for b in bars} == {"warned"}
    assert "prefers-color-scheme: dark" in svg
    texts = "".join(t.text or "" for t in root.iter(f"{ns}text"))
    assert "pts · warned" in texts  # status in words beside each bar, not colour alone
    assert "0.0 pts · passed" in texts
    assert "Skipped, left out of the score: D11, D13, D14, D15." in texts


def test_the_axis_ends_at_a_round_number_of_points() -> None:
    assert [axis_maximum(x) for x in (0.0, 0.4, 1.0, 1.2, 2.0, 5.9, 12.0, 30.0, 51.0, 100.0)] == [
        1,
        1,
        1,
        2,
        2,
        10,
        20,
        50,
        100,
        100,
    ]


def test_bars_are_drawn_to_scale_with_failed_checks_and_escaped_text(mixed_report: DoctorReport) -> None:
    lost = points_lost(mixed_report)
    renamed = mixed_report.model_copy(
        update={
            "checks": tuple(
                c.model_copy(update={"title": "Schema <&> features"}) if c.check_id == "D1" else c
                for c in mixed_report.checks
            )
        }
    )
    svg = points_figure(renamed)
    assert svg is not None
    root = ElementTree.fromstring(svg)  # noqa: S314  (our own output, not untrusted data)
    ns = "{http://www.w3.org/2000/svg}"
    (bar,) = [r for r in root.findall(f"{ns}rect") if r.get("class") == "failed"]
    top = axis_maximum(max(lost.values()))
    assert float(bar.get("width", "0")) == pytest.approx(200 * lost["D1"] / top, abs=0.05)
    texts = [t.text or "" for t in root.iter(f"{ns}text")]
    assert "Schema <&> features" in texts
    assert f"{top} points" in texts
    assert f"{lost['D1']:.1f} pts · failed" in texts
    assert "&lt;&amp;&gt;" in svg
    background = root.find(f"{ns}rect")
    assert background is not None
    assert background.get("class") == "bg"  # paints its own paper or charcoal: readable on any page


def test_no_figure_without_a_score() -> None:
    report = diagnose(broken_dataset(n_episodes=10).dataset, only=["D13"])
    assert points_figure(report) is None
