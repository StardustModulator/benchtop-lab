# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop demo` through Typer's runner: state-only `reach` datasets with the real expert (no OpenGL).

Outcomes that the `reach` expert never produces (time-outs, expert errors, Ctrl-C) are planted by wrapping
`benchtop_sim.demo.record_episode`, so the episodes still hold real frames.
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from typer.testing import CliRunner

import benchtop_sim
import benchtop_sim.demo
from benchtop_core.compat import DatasetRecorder, open_dataset
from benchtop_lab.cli import app
from benchtop_lab.demo import record as record_module
from benchtop_lab.demo.commands import _cameras, train_command
from benchtop_lab.demo.record import DemoResult, DemoSettings, default_max_attempts, keeps, settings_config
from benchtop_sim.render import RenderingUnavailableError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from benchtop_sim.demo import Outcome

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
runner = CliRunner()
REAL_RECORD = benchtop_sim.demo.record_episode


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def demo(out: Path, *args: str, **env: str) -> Any:
    return runner.invoke(
        app, ["demo", "reach", "--cameras", "none", "--out", str(out), *args], env={"COLUMNS": "200", **env}
    )


def plant(monkeypatch: pytest.MonkeyPatch, outcomes: dict[int, str]) -> None:
    """Make the seeds in `outcomes` end that way (`failure`, `expert_error` or `interrupt`)."""

    def record(
        env: Any, controller: Any, seed: int, sink: Callable[[dict[str, Any]], None], *, noise: Any = None
    ) -> Any:
        if outcomes.get(seed) == "interrupt":
            raise KeyboardInterrupt
        summary = REAL_RECORD(env, controller, seed, sink, noise=noise)
        outcome = outcomes.get(seed)
        if outcome is None:
            return summary
        error = "The arm cannot reach the waypoint" if outcome == "expert_error" else None
        return dataclasses.replace(summary, outcome=cast("Outcome", outcome), error=error)

    monkeypatch.setattr(benchtop_sim.demo, "record_episode", record)


def seeds(root: Path) -> tuple[list[int], list[int]]:
    log = DatasetRecorder.read_log(root)
    return [int(str(e["seed"])) for e in log.episodes], [int(str(e["seed"])) for e in log.discarded]


def test_records_a_state_only_dataset_that_lerobot_loads(tmp_path: Path) -> None:
    out = tmp_path / "ds"
    result = demo(out, "--episodes", "2")
    assert result.exit_code == 0, result.output
    text = result.output
    assert "benchtop demo · reach" in text
    assert "Cameras   none (state-only dataset)" in text
    assert "Seeds     train 0–13, at most 14 tried" in text
    assert re.search(r"seed +0 +success +\d+ frames +saved +1/2", text)
    assert "✓ Saved 2 episodes" in text
    assert "--policy.push_to_hub=false" in text
    assert f"--dataset.root={out}" in text
    view = open_dataset(out)
    assert view.info.total_episodes == 2
    assert view.info.robot_type == "so_follower"
    assert list(view.features)[:3] == ["observation.state", "observation.environment_state", "action"]
    assert view.tasks
    assert seeds(out) == ([0, 1], [])
    log = DatasetRecorder.read_log(out)
    assert log.complete
    assert log.episodes[0]["initial_objects"]
    assert log.config["task"] == "reach"


def test_resume_grows_the_dataset_and_a_finished_one_is_left_alone(tmp_path: Path) -> None:
    out = tmp_path / "ds"
    assert demo(out, "--episodes", "1").exit_code == 0
    grown = demo(out, "--episodes", "2")
    assert grown.exit_code == 0, grown.output
    assert "Resuming: 1 episode saved, 1 seed tried." in grown.output
    assert seeds(out) == ([0, 1], [])
    again = demo(out, "--episodes", "2")
    assert again.exit_code == 0
    assert "Saved 2 episodes" in again.output
    assert "seed " not in again.output.split("Resuming")[1].split("Saved")[0]
    assert open_dataset(out).info.total_episodes == 2


def test_resume_with_other_settings_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "ds"
    assert demo(out, "--episodes", "1").exit_code == 0
    result = demo(out, "--episodes", "2", "--region", "extrapolation")
    assert result.exit_code == 1
    assert "region" in result.output
    assert "same command" in result.output


def test_noise_is_recorded_in_the_settings_and_a_resume_must_repeat_it(tmp_path: Path) -> None:
    """S38: `--noise` disturbs the executed targets (DART); the dataset's settings say so."""
    out = tmp_path / "ds"
    assert demo(out, "--episodes", "1", "--noise", "0.5").exit_code == 0
    refused = demo(out, "--episodes", "2")
    assert refused.exit_code == 1
    assert "noise" in refused.output
    grown = demo(out, "--episodes", "2", "--noise", "0.5")
    assert grown.exit_code == 0, grown.output


def test_noise_settings_are_left_out_without_noise() -> None:
    clean = settings_config(DemoSettings(task="push", episodes=1))
    assert "noise_deg" not in clean
    assert "noise_correlation" not in clean
    noisy = settings_config(DemoSettings(task="push", episodes=1, noise_deg=1.5, noise_correlation=0.8))
    assert (noisy["noise_deg"], noisy["noise_correlation"]) == (1.5, 0.8)


def test_json_summary(tmp_path: Path) -> None:
    result = demo(tmp_path / "ds", "--episodes", "1", "--json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["saved"] == data["successes"] == data["tried"] == 1
    assert data["complete"] is True
    assert data["left_out"] == {"failed": 0, "expert_error": 0}


def test_failures_and_expert_errors_are_left_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plant(monkeypatch, {0: "failure", 2: "expert_error"})
    out = tmp_path / "ds"
    result = demo(out, "--episodes", "2")
    assert result.exit_code == 0, result.output
    assert seeds(out) == ([1, 3], [0, 2])
    assert "1 timed out (this run: seeds 0) · 1 expert error (seeds 2)" in result.output
    assert re.search(r"seed +0 +failure .* left out", result.output)
    assert open_dataset(out).info.total_episodes == 2


def test_keep_failures_saves_time_outs_but_never_expert_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant(monkeypatch, {0: "failure", 1: "expert_error"})
    out = tmp_path / "ds"
    result = demo(out, "--episodes", "2", "--keep-failures")
    assert result.exit_code == 0, result.output
    assert seeds(out) == ([0, 2], [1])
    assert "Successful   1 of the saved episodes" in result.output
    assert "successes and time-outs" in result.output


def test_running_out_of_attempts_fails_with_the_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant(monkeypatch, dict.fromkeys(range(10), "failure"))
    out = tmp_path / "ds"
    result = demo(out, "--episodes", "2", "--max-attempts", "3")
    assert result.exit_code == 1
    assert "▲ Saved 0 of 2 episodes" in result.output
    assert "Only 0 of 2 episodes were saved after 3 seeds." in result.output
    assert "--max-attempts 6" in result.output
    assert "Train" not in result.output
    assert seeds(out) == ([], [0, 1, 2])
    assert not DatasetRecorder.read_log(out).complete


def test_ctrl_c_keeps_saved_episodes_and_says_how_to_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant(monkeypatch, {1: "interrupt"})
    out = tmp_path / "ds"
    result = demo(out, "--episodes", "3", "--checkpoint-every", "5")
    assert result.exit_code == 130
    assert "Interrupted." in result.output
    assert "The dataset keeps 1 saved episode" in result.output
    assert "resume with:" in result.output
    assert seeds(out) == ([0], [])
    monkeypatch.undo()
    resumed = demo(out, "--episodes", "2")
    assert resumed.exit_code == 0, resumed.output
    assert seeds(out) == ([0, 1], [])


def test_unknown_task_and_task_without_expert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unknown = runner.invoke(app, ["demo", "reachh", "--out", str(tmp_path / "x")])
    assert unknown.exit_code == 2
    assert "Unknown task 'reachh'" in unknown.output

    def no_expert(env: Any) -> Any:
        raise benchtop_sim.ExpertError("No expert for 'reach'. Next: make_expert(...)")

    monkeypatch.setattr(benchtop_sim, "make_expert", no_expert)
    result = demo(tmp_path / "ds", "--episodes", "1")
    assert result.exit_code == 1
    assert "There is no scripted expert for 'reach' yet." in result.output
    assert "make_expert(" not in result.output  # the Python API hint is not a CLI next step
    assert not (tmp_path / "ds").exists()


def test_seeds_must_stay_in_the_train_split(tmp_path: Path) -> None:
    result = demo(tmp_path / "ds", "--episodes", "1", "--first-seed", "99999")
    assert result.exit_code == 1
    assert "not all in the 'reach' train split (0..99999)" in result.output
    assert not (tmp_path / "ds").exists()


def test_missing_offscreen_rendering_names_the_fix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(settings: DemoSettings) -> Any:
        raise RenderingUnavailableError("no OpenGL context")

    monkeypatch.setattr(record_module, "make_env", broken)
    result = runner.invoke(app, ["demo", "reach", "--out", str(tmp_path / "ds")])
    assert result.exit_code == 1
    assert "Offscreen rendering is not available" in result.output
    assert "MUJOCO_GL=egl" in result.output


def test_bad_camera_is_a_clear_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["demo", "reach", "--cameras", "side", "--out", str(tmp_path / "ds")])
    assert result.exit_code == 1
    assert "unknown camera" in result.output
    assert "benchtop envs show reach" in result.output


@pytest.mark.parametrize("env", [{"NO_COLOR": "1"}, {"FORCE_COLOR": "1"}])
def test_colour_settings(tmp_path: Path, env: dict[str, str]) -> None:
    result = demo(tmp_path / "ds", "--episodes", "1", **env)
    assert result.exit_code == 0, result.output
    assert "Saved 1 episode " in ANSI.sub("", result.output)
    assert bool(ANSI.search(result.output)) == ("FORCE_COLOR" in env)


@pytest.mark.parametrize(
    ("value", "cameras"),
    [("front,wrist", ("front", "wrist")), (" wrist , front ", ("wrist", "front")), ("none", ()), ("", ())],
)
def test_camera_option(value: str, cameras: tuple[str, ...]) -> None:
    assert _cameras(value) == cameras


def test_settings_helpers(tmp_path: Path) -> None:
    settings = DemoSettings(task="push", episodes=10, repo_id="local/x")
    assert settings.attempts_cap == default_max_attempts(10) == 30
    assert DemoSettings(task="push", episodes=10, max_attempts=12).attempts_cap == 12
    config = settings_config(settings)
    assert config["task"] == "push"
    assert config["cameras"] == ["front", "wrist"]
    assert "episodes" not in config
    assert "max_attempts" not in config
    assert "checkpoint_every" not in config
    command = train_command(DemoResult(root=tmp_path / "my demos", repo_id="local/x"))
    assert command.startswith(
        "lerobot-train --policy.type=act --policy.device=cpu --policy.push_to_hub=false"
    )
    assert f"'--dataset.root={tmp_path / 'my demos'}'" in command


def test_keeps_rule() -> None:
    base = {"seed": 0, "task": "t", "frames": 1, "initial_joints": (0.0,) * 6, "initial_objects": {}}
    only = DemoSettings(task="reach", episodes=1)
    every = DemoSettings(task="reach", episodes=1, success_only=False)
    for outcome, success_only, all_kept in (
        ("success", True, True),
        ("failure", False, True),
        ("expert_error", False, False),
    ):
        summary = benchtop_sim.demo.EpisodeSummary(outcome=outcome, **base)  # type: ignore[arg-type]
        assert keeps(summary, only) is success_only
        assert keeps(summary, every) is all_kept


@pytest.mark.render
def test_png_images_of_both_cameras(tmp_path: Path) -> None:
    """`--images` stores PNG frames instead of video; LeRobot reads them back at the requested size."""
    out = tmp_path / "ds"
    args = [
        "demo",
        "reach",
        "--episodes",
        "1",
        "--images",
        "--height",
        "48",
        "--width",
        "64",
        "--out",
        str(out),
    ]
    result = runner.invoke(app, args, env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert "front, wrist · 48×64 px (height × width) · PNG images" in result.output
    view = open_dataset(out)
    assert {view.features[key].dtype for key in view.camera_keys} == {"image"}
    frame = view.frame(0, images=True)
    for key in ("observation.images.front", "observation.images.wrist"):
        assert np.asarray(frame[key]).shape == (48, 64, 3)


def test_a_failed_first_render_leaves_no_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cameras open lazily, so the CLI renders once before it creates the dataset folder."""
    import benchtop_sim.env

    def no_gl(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise RenderingUnavailableError("no OpenGL context")

    monkeypatch.setattr(benchtop_sim.env.BenchtopEnv, "reset", no_gl)
    out = tmp_path / "ds"
    result = runner.invoke(app, ["demo", "reach", "--out", str(out)])
    assert result.exit_code == 1
    assert "Offscreen rendering is not available" in result.output
    assert not out.exists()


@pytest.mark.render
def test_resuming_a_video_dataset_keeps_every_episode_decodable(tmp_path: Path) -> None:
    """A resume starts new MP4 files; frames of episodes on both sides of it decode through LeRobot."""
    out = tmp_path / "ds"
    args = ["demo", "reach", "--height", "32", "--width", "32", "--out", str(out)]
    assert runner.invoke(app, [*args, "--episodes", "1"]).exit_code == 0
    resumed = runner.invoke(app, [*args, "--episodes", "2"])
    assert resumed.exit_code == 0, resumed.output
    view = open_dataset(out)
    assert view.info.total_episodes == 2
    assert len(list((out / "videos" / "observation.images.front").rglob("*.mp4"))) == 2
    for episode in view.episodes:
        for index in (episode.start, episode.stop - 1):
            frame = view.frame(index, images=True)
            assert np.asarray(frame["observation.images.wrist"]).shape == (32, 32, 3)
