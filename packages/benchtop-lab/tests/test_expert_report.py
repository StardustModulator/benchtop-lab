# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop envs expert-report`: the report's summaries, real expert runs, the CLI and (`render`) videos.

The default suite runs a few real episodes of `reach` and `obstacle_place` and replaces video rendering with
a fake; the `render` tests at the end replay real seeds into MP4 files.
"""

import io
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

import benchtop_sim.experts
from benchtop_core.video import VideoInfo, read_mp4
from benchtop_lab.cli import app
from benchtop_lab.console import THEME
from benchtop_lab.envs import expert_run
from benchtop_lab.envs.expert_present import failure_reason, print_expert_report, route_balance
from benchtop_lab.envs.expert_report import REPORT_SCHEMA, ExpertEpisode, ExpertReport
from benchtop_lab.envs.expert_run import EpisodeVideo, record_videos, run_expert_report, video_seeds
from benchtop_sim.experts import ExpertError, draw_route
from benchtop_sim.render import RenderingUnavailableError

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
runner = CliRunner()
STAGES = ("reach", "grasp", "route", "place")


def invoke(args: list[str], *, columns: int = 100, **env: str) -> Any:
    return runner.invoke(app, ["envs", "expert-report", *args], env={"COLUMNS": str(columns), **env})


def episode(seed: int, outcome: str = "success", stage: str = "place", **kwargs: Any) -> ExpertEpisode:
    metrics = kwargs.pop("metrics", {"path_length_m": 0.5 + seed / 100, "drops": 0.0, "route": 1.0})
    return ExpertEpisode(seed=seed, outcome=outcome, steps=300, stage=stage, metrics=metrics, **kwargs)  # type: ignore[arg-type]


def report(*episodes: ExpertEpisode, task: str = "obstacle_place") -> ExpertReport:
    return ExpertReport(
        task=task, region="in_distribution", fps=30, episode_length=450, stages=STAGES, episodes=episodes
    )


SAMPLE = report(
    episode(0, planned_route="left", route="left"),
    episode(1, planned_route="right", route="right"),
    episode(2, "failure", "grasp", planned_route="left", route="none", metrics={"drops": 2.0, "route": 0.0}),
    episode(3, "expert_error", "", planned_route="right", error="PlanError: unreachable. Next: move it."),
    episode(4, planned_route="left", route="right"),
)


# --- the report's summaries -------------------------------------------------------------------------------


def test_the_funnel_counts_each_stage_after_the_ones_before_it() -> None:
    assert SAMPLE.funnel() == [("reach", 4), ("grasp", 4), ("route", 3), ("place", 3)]
    assert SAMPLE.successes == 3
    assert [e.seed for e in SAMPLE.failures] == [2, 3]


def test_routes_drawn_taken_and_off_route() -> None:
    assert SAMPLE.routes() == {"left": 1, "right": 2, "none": 1}
    assert SAMPLE.planned_routes() == {"left": 3, "right": 2}
    # Seed 3 never moved (an expert error is not "another route"); seeds 2 and 4 took another one.
    assert [e.seed for e in SAMPLE.off_route()] == [2, 4]
    plain = report(episode(0, metrics={}), task="reach")
    assert plain.routes() is None
    assert plain.planned_routes() is None


def test_route_balance_is_the_left_share_of_episodes_that_went_around() -> None:
    assert route_balance({"left": 1, "right": 3, "none": 6}) == pytest.approx(0.25)
    assert route_balance({"left": 0, "right": 0, "none": 2}) is None
    assert route_balance(None) is None


def test_spreads_skip_categories_and_non_finite_values() -> None:
    odd = report(
        episode(0, metrics={"path_length_m": 1.0, "route": 1.0, "success": 1.0}),
        episode(1, metrics={"path_length_m": math.inf, "route": -1.0}),
        episode(2, metrics={"path_length_m": 3.0, "stage_reached": 4.0}),
    )
    spreads = {spread.name: spread for spread in odd.spreads()}
    assert set(spreads) == {"episode_s", "path_length_m"}
    assert spreads["path_length_m"].count == 2
    assert spreads["path_length_m"].median == pytest.approx(2.0)
    assert spreads["path_length_m"].maximum == pytest.approx(3.0)
    assert spreads["episode_s"].median == pytest.approx(10.0)


def test_failure_reasons_name_the_stage_and_what_went_wrong() -> None:
    assert failure_reason(SAMPLE.episodes[2]) == (
        "time ran out after grasp; dropped the object 2\N{MULTIPLICATION SIGN}; drew left, took none"
    )
    assert failure_reason(SAMPLE.episodes[3]) == "expert could not plan: PlanError: unreachable"
    bumped = episode(7, "failure", "", metrics={"collisions_with_obstacle": 4.0})
    assert failure_reason(bumped) == "time ran out before the first stage; touched the wall in 4 steps"


def test_to_json_is_strict_json_with_the_summary_and_every_episode() -> None:
    odd = report(episode(0, metrics={"path_length_m": math.nan}), episode(1, "failure", "reach"))
    data = odd.to_json()
    text = json.dumps(data, allow_nan=False)  # NaN and infinity become null
    again = json.loads(text)
    assert again["schema"] == REPORT_SCHEMA
    assert again["seeds"] == {"first": 0, "count": 2}
    summary = again["summary"]
    assert summary["successes"] == 1
    assert summary["failure_seeds"] == [1]
    low, high = summary["interval_95"]
    assert 0 < low < 0.5 < high < 1
    assert again["episodes"][0]["metrics"]["path_length_m"] is None
    assert report().to_json()["summary"]["success_rate"] is None


def test_video_seeds_are_capped_failures_and_one_success_per_route() -> None:
    assert video_seeds(SAMPLE, max_failures=1) == [0, 1, 2]
    assert video_seeds(SAMPLE, max_failures=0) == [0, 1]
    reach = report(episode(5, metrics={}), episode(6, metrics={}), task="reach")
    assert video_seeds(reach, max_failures=3) == [5]


# --- real runs --------------------------------------------------------------------------------------------


def test_a_real_obstacle_place_run_draws_and_takes_balanced_routes() -> None:
    done: list[int] = []
    result = run_expert_report(
        "obstacle_place", episodes=2, seed=10, on_episode=lambda e: done.append(e.seed)
    )
    assert done == [10, 11]
    assert result.successes == 2
    assert [e.planned_route for e in result.episodes] == [draw_route(0, 10), draw_route(0, 11)]
    assert result.routes() is not None
    assert result.planned_routes() == {"left": 1, "right": 1}
    assert not result.off_route()
    assert result.funnel() == [(stage, 2) for stage in STAGES]


def test_a_real_reach_run_has_no_routes() -> None:
    result = run_expert_report("reach", episodes=2, region="extrapolation")
    assert result.region == "extrapolation"
    assert result.successes == 2
    assert result.routes() is None
    assert all(e.planned_route is None for e in result.episodes)


def test_an_expert_error_is_an_outcome_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(self: Any, obs: Any, info: Any) -> None:
        raise ExpertError("cannot plan this one")

    monkeypatch.setattr(benchtop_sim.experts.ReachExpert, "on_reset", refuse)
    result = run_expert_report("reach", episodes=1)
    assert result.episodes[0].outcome == "expert_error"
    assert result.episodes[0].error == "cannot plan this one"
    assert result.episodes[0].steps == 0


@pytest.mark.parametrize("episodes", [0, -1, True, 1.5])
def test_run_expert_report_needs_a_positive_episode_count(episodes: Any) -> None:
    with pytest.raises(ValueError, match="`episodes` must be a positive integer"):
        run_expert_report("reach", episodes=episodes)


def test_record_videos_refuses_seeds_that_are_not_in_the_report(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"seeds \[9\] are not in the report"):
        record_videos(SAMPLE, [9], tmp_path)


# --- printing ---------------------------------------------------------------------------------------------


def _printed(result: ExpertReport, width: int, **kwargs: Any) -> str:
    console = Console(width=width, record=True, force_terminal=False, color_system=None, theme=THEME)
    print_expert_report(result, console, **kwargs)
    return console.export_text()


def _flat(text: str) -> str:
    """The text with every run of whitespace (line wraps included) as one space."""
    return " ".join(text.split())


def test_the_printed_report_lists_failures_routes_and_units() -> None:
    text = _printed(SAMPLE, 120, command="benchtop envs expert-report obstacle_place")
    assert "3 of 5 episodes succeeded (60%)" in text
    assert "▲" in text  # not every episode succeeded: a warning glyph, not colour alone
    assert re.search(r"left\s+3\s+1\s+25%", text)
    assert (
        "• Too few episodes to judge the balance: left is 33% of the 3 routes taken (target 45–55% over 200)."
        in _flat(text)
    )
    assert "2 took another route than drawn (seeds 2, 4)." in _flat(text)
    assert re.search(r"path_length_m\s+m\s", text)
    assert re.search(r"2\s+failure\s+grasp\s+time ran out after grasp", text)
    assert "Failures  2 of 5" in text
    assert "Run again: benchtop envs expert-report obstacle_place" in text


def test_a_narrow_terminal_keeps_the_seed_and_reason_and_fits() -> None:
    text = _printed(SAMPLE, 50)
    assert all(len(line) <= 50 for line in text.splitlines())
    assert re.search(r"3\s+expert could not plan", text)


LONG_METRICS = report(
    *(
        episode(
            seed,
            metrics={
                "joint_jerk": 7880.25 + seed,
                "final_object_error_m": 0.009,
                "collisions_with_obstacle": 0.0,
                "route": 1.0,
            },
            planned_route="left",
            route="left",
        )
        for seed in range(3)
    )
)


@pytest.mark.parametrize("width", [40, 50, 60, 71, 72, 100])
def test_every_metric_value_is_printed_whole_at_any_width(width: int) -> None:
    """Regression (S20 review): below 72 columns the Metrics table cropped numbers (7880 printed as 788)."""
    text = _printed(LONG_METRICS, width)
    assert all(len(line) <= width for line in text.splitlines())
    words = set(text.split())
    for value in ("7881.2", "7882.2", "0.009", "0"):
        assert value in words, (value, text)
    assert "final_object_error_m" in words
    if width < 72:
        assert re.search(r"median 7881\.2\s+p90 7882\.\d\s+max 7882\.2", text)


@pytest.mark.parametrize("width", [40, 100])
def test_a_run_without_failures_says_so_at_any_width(width: int) -> None:
    """Regression (S20 review): a narrow terminal printed a bare "Failures" heading with nothing under it."""
    text = _printed(LONG_METRICS, width)
    assert "✓ No failed seeds." in text


def test_the_balance_verdict_needs_200_episodes_around_the_wall() -> None:
    def runs(left: int, right: int) -> ExpertReport:
        sides = ["left"] * left + ["right"] * right
        return report(*(episode(i, planned_route=side, route=side) for i, side in enumerate(sides)))

    assert "✓ Balanced: left is 50% of the 200 routes taken (target 45–55%)." in _flat(
        _printed(runs(100, 100), 120)
    )
    assert "✓ Balanced: left is 45% of the 200 routes taken" in _flat(_printed(runs(90, 110), 120))
    assert "▲ Unbalanced: left is 44% of the 200 routes taken" in _flat(_printed(runs(88, 112), 120))
    assert "• Too few episodes to judge the balance: left is 50% of the 2 routes" in _flat(
        _printed(runs(1, 1), 120)
    )


def test_videos_are_listed_and_a_replay_that_differs_is_flagged() -> None:
    # A short relative folder: a long temporary one (macOS's /private/var/folders/...) wraps the line (S64).
    videos_dir = Path("outputs/videos")
    info = VideoInfo(
        path=videos_dir / "a.mp4", frames=30, width=64, height=32, fps=30, codec="h264", size_bytes=1
    )
    videos = [
        EpisodeVideo(seed=0, path=videos_dir / "a.mp4", info=info, episode=SAMPLE.episodes[0], matches=True),
        EpisodeVideo(seed=1, path=videos_dir / "b.mp4", info=info, episode=SAMPLE.episodes[2], matches=False),
    ]
    text = _printed(SAMPLE, 140, videos=videos)
    assert "outputs/videos/a.mp4  seed 0, success, 1.0 s" in text
    assert "(the replay ended differently from the report's run)" in _flat(text)


def test_ascii_consoles_get_ascii_glyphs_and_rules() -> None:
    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    console = Console(
        width=100, record=True, force_terminal=False, color_system=None, theme=THEME, file=stream
    )
    print_expert_report(SAMPLE, console)
    text = console.export_text()
    assert "! 3 of 5 episodes" in text
    assert text.isascii()


# --- the command ------------------------------------------------------------------------------------------


def test_the_command_prints_a_report_without_colour_codes_under_no_color() -> None:
    result = invoke(["reach", "--episodes", "2", "--seed", "3"], NO_COLOR="1", FORCE_COLOR="1")
    assert result.exit_code == 0, result.output
    assert not ANSI.search(result.output)
    assert "Expert report  reach" in result.output
    assert "Seeds       3–4 (2 episodes)" in result.output
    assert "2 of 2 episodes succeeded (100%)" in result.output
    assert "✓ No failed seeds." in result.output
    assert "Routes" not in result.output
    assert "Run again: benchtop envs expert-report reach --episodes 2 --seed 3" in result.output


def test_the_command_prints_json() -> None:
    result = invoke(["obstacle_place", "--episodes", "2", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["schema"] == REPORT_SCHEMA
    assert data["summary"]["planned_routes"] == {"left": 1, "right": 1}
    assert data["videos"] == []


@pytest.mark.parametrize(
    ("args", "code", "text"),
    [
        (["reahc"], 2, "Did you mean 'reach'?"),
        (["reach", "--region", "far"], 2, "Unknown --region 'far'"),
        (["reach", "--episodes", "0"], 2, "--episodes"),
        (["reach", "--seed", str(2**63 - 1), "--episodes", "2"], 2, "run past the largest episode seed"),
    ],
)
def test_the_command_refuses_bad_input(args: list[str], code: int, text: str) -> None:
    result = invoke(args, columns=200)
    assert result.exit_code == code
    assert text in result.output


def test_a_task_without_an_expert_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchtop_sim.experts, "EXPERT_TASKS", ("push",))
    result = invoke(["reach"], columns=200)
    assert result.exit_code == 2
    assert "There is no scripted expert for 'reach'." in result.output
    assert "Next: benchtop envs expert-report reach" in result.output


def test_an_expert_error_while_building_stops_with_a_next_step(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> ExpertReport:
        raise ExpertError("environment_state is off")

    monkeypatch.setattr(expert_run, "run_expert_report", broken)
    result = invoke(["reach"], columns=200)
    assert result.exit_code == 1
    assert "environment_state is off" in result.output


def test_videos_need_a_folder_whose_parent_exists(tmp_path: Path) -> None:
    afile = tmp_path / "taken"
    afile.write_text("x", encoding="utf-8")
    result = invoke(["reach", "--episodes", "1", "--videos", str(afile)], columns=200)
    assert result.exit_code == 1
    assert "is a file" in result.output
    result = invoke(["reach", "--episodes", "1", "--videos", str(tmp_path / "no" / "such")], columns=200)
    assert result.exit_code == 1
    assert "does not exist" in result.output
    assert "mkdir -p" in result.output


def test_videos_and_report_json_are_written_with_a_fake_renderer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[int]] = []

    def fake(result: ExpertReport, seeds: list[int], folder: Path, **kwargs: Any) -> list[EpisodeVideo]:
        calls.append(list(seeds))
        out = []
        for seed in seeds:
            path = folder / f"{result.task}-seed{seed}-success.mp4"
            path.write_bytes(b"")
            info = VideoInfo(path=path, frames=3, width=8, height=8, fps=30, codec="h264", size_bytes=0)
            ep = next(e for e in result.episodes if e.seed == seed)
            out.append(EpisodeVideo(seed=seed, path=path, info=info, episode=ep, matches=True))
            kwargs["on_video"](out[-1])
        return out

    monkeypatch.setattr(expert_run, "record_videos", fake)
    folder = tmp_path / "videos"
    result = invoke(["obstacle_place", "--episodes", "2", "--videos", str(folder)], columns=160)
    assert result.exit_code == 0, result.output
    assert calls == [[0, 1]]  # no failures: one success per route
    saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert [video["seed"] for video in saved["videos"]] == [0, 1]
    assert "obstacle_place-seed0-success.mp4" in result.output


def test_a_folder_that_cannot_be_written_stops_with_a_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (S20 review): an OSError while writing videos was a traceback."""

    def full(*args: Any, **kwargs: Any) -> list[EpisodeVideo]:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(expert_run, "record_videos", full)
    result = invoke(["reach", "--episodes", "1", "--videos", str(tmp_path / "v")], columns=200)
    assert result.exit_code == 1
    assert f"Could not write the videos or report.json to {tmp_path / 'v'}." in result.output
    assert "No space left on device" in result.output
    assert (
        "Next: benchtop envs expert-report reach --episodes 1 --seed 0 --videos reach-expert" in result.output
    )


def test_the_videos_folder_is_made_only_after_the_episodes_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> ExpertReport:
        raise ExpertError("environment_state is off")

    monkeypatch.setattr(expert_run, "run_expert_report", broken)
    result = invoke(["reach", "--videos", str(tmp_path / "v")], columns=200)
    assert result.exit_code == 1
    assert not (tmp_path / "v").exists()


def test_run_expert_report_refuses_seeds_past_the_largest() -> None:
    with pytest.raises(ValueError, match="2\\*\\*63 - 1"):
        run_expert_report("reach", episodes=2, seed=2**63 - 1)
    with pytest.raises(ValueError, match="between 0"):
        run_expert_report("reach", episodes=1, seed=-1)


def test_no_rendering_stops_with_the_mujoco_gl_hint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: Any, **kwargs: Any) -> list[EpisodeVideo]:
        raise RenderingUnavailableError("no EGL")

    monkeypatch.setattr(expert_run, "record_videos", unavailable)
    result = invoke(["reach", "--episodes", "1", "--videos", str(tmp_path / "v")], columns=200)
    assert result.exit_code == 1
    assert "Offscreen rendering is not available here" in result.output
    assert "MUJOCO_GL=egl benchtop envs expert-report reach" in result.output


# --- real videos ------------------------------------------------------------------------------------------


@pytest.mark.render
def test_a_replayed_seed_ends_as_the_report_said_and_is_a_real_video(tmp_path: Path) -> None:
    result = run_expert_report("obstacle_place", episodes=2, seed=4)
    videos = record_videos(result, [5], tmp_path, size=(64, 96))
    (video,) = videos
    assert video.matches
    assert video.path == tmp_path / "obstacle_place-seed5-success.mp4"
    frames = read_mp4(video.path)
    assert frames.shape[0] == result.episodes[1].steps + 1  # the reset frame, then one per step
    assert frames.shape[2] == 2 * 96 + 4  # front and wrist side by side, 4 px apart
