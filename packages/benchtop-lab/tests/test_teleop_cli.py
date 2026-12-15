# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop teleop` end to end with scripted key events: state-only `reach` datasets that LeRobot loads.

The key scripts are what a person would type (`benchtop_sim.teleop.script.reach_key_script` for the reach
moves), replayed through `--keys-from`, so every path below runs the real controller, simulator and recorder.
"""

from __future__ import annotations

import json
import re
import sys
import time
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pytest
from rich.console import Console
from typer.testing import CliRunner

from benchtop_core.compat import DatasetRecorder, open_dataset
from benchtop_lab.cli import app
from benchtop_lab.teleop import commands as teleop_commands
from benchtop_lab.teleop.inputs import ScriptedKeys
from benchtop_lab.teleop.record import (
    RealTimeClock,
    TeleopResult,
    TeleopSettings,
    TeleopView,
    keeps,
    record_teleop,
    settings_config,
)
from benchtop_lab.teleop.view import live_panel, number, summary_rows
from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask
from benchtop_sim.demo import EpisodeSummary
from benchtop_sim.teleop import STEP_LEVELS, TeleopStatus, ToolPose
from benchtop_sim.teleop.script import reach_key_script

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_sim.demo import Outcome

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
runner = CliRunner()


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def reach_lines(*seeds: int) -> list[str]:
    env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        return reach_key_script(env, seeds)
    finally:
        env.close()


def script(tmp_path: Path, lines: list[str], name: str = "keys.txt") -> Path:
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def teleop(out: Path, keys: Path, *args: str, **env: str) -> Any:
    return runner.invoke(
        app,
        ["teleop", "reach", "--cameras", "none", "--out", str(out), "--keys-from", str(keys), *args],
        env={"COLUMNS": "200", **env},
    )


def log_of(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    log = DatasetRecorder.read_log(root)
    return [dict(e) for e in log.episodes], [dict(e) for e in log.discarded]


def test_three_scripted_episodes_make_a_dataset_lerobot_loads(tmp_path: Path) -> None:
    """Acceptance: a 3-episode dataset recorded with scripted key events loads in LeRobot."""
    out = tmp_path / "reach-teleop"
    result = teleop(out, script(tmp_path, reach_lines(0, 1, 2)), "--episodes", "3")
    assert result.exit_code == 0, result.output
    assert "Saved 3 episodes" in result.output
    assert "--output_dir=outputs/train/reach-teleop-teleop-act" in result.output
    saved, dropped = log_of(out)
    assert [e["seed"] for e in saved] == [0, 1, 2]
    assert {e["ended_by"] for e in saved} == {"success"}
    assert {e["input"] for e in saved} == {"script"}
    assert dropped == []
    dataset = open_dataset(out)
    assert dataset.info.total_episodes == 3
    assert dataset.info.robot_type == "so_follower"
    assert dataset.info.total_frames == sum(int(e["frames"]) for e in saved)
    from lerobot.datasets import LeRobotDataset

    loaded = LeRobotDataset("local/reach-teleop", root=out)
    assert loaded.meta.total_episodes == 3
    first = loaded[0]
    assert first["action"].shape == (6,)
    assert first["task"] == "Touch the red sphere with the gripper tip and hold it there."
    # The recorded actions are the controller's joint targets: the first one holds the start pose.
    assert np.allclose(first["action"].numpy(), first["observation.state"].numpy(), atol=1e-3)


def test_operator_ended_episodes_are_saved_only_with_keep_failures(tmp_path: Path) -> None:
    keys = script(tmp_path, ["enter", "w", "w", "r", "wait 5", "enter", "wait 2", "escape"])
    result = teleop(tmp_path / "a", keys, "--episodes", "2")
    assert result.exit_code == 1
    assert "1 ended early" in result.output
    assert "▲ Stopped with 0 of 2 episodes" in result.output
    assert "seed      0  ended early" in result.output
    saved, dropped = log_of(tmp_path / "a")
    assert saved == []
    assert [(e["seed"], e["ended_by"], e["success"]) for e in dropped] == [(0, "operator", False)]

    kept = teleop(tmp_path / "b", keys, "--episodes", "1", "--keep-failures")
    assert kept.exit_code == 0, kept.output
    saved, _ = log_of(tmp_path / "b")
    assert [(e["ended_by"], e["frames"]) for e in saved] == [("operator", 9)]


def test_discard_drops_the_episode_and_moves_to_the_next_seed(tmp_path: Path) -> None:
    lines = ["enter", "w", "w", "backspace", *reach_lines(1)]
    result = teleop(tmp_path / "d", script(tmp_path, lines), "--episodes", "1", "--keep-failures")
    assert result.exit_code == 0, result.output
    saved, dropped = log_of(tmp_path / "d")
    assert [(e["seed"], e["ended_by"]) for e in dropped] == [(0, "discarded")]
    assert [(e["seed"], e["ended_by"]) for e in saved] == [(1, "success")]


def test_time_limit_ends_an_idle_episode(tmp_path: Path) -> None:
    result = teleop(tmp_path / "t", script(tmp_path, ["enter", "wait 40"]), "--seconds", "1", "--json")
    assert result.exit_code == 1
    summary = json.loads(result.stdout)
    assert summary["left_out"] == {"time_limit": 1}
    assert summary["saved"] == 0
    assert summary["complete"] is False


def test_quit_drops_the_running_episode_and_the_same_command_resumes(tmp_path: Path) -> None:
    out = tmp_path / "r"
    first = teleop(
        out, script(tmp_path, [*reach_lines(0), "enter", "w", "escape"], "one.txt"), "--episodes", "2"
    )
    assert first.exit_code == 1
    assert "continue with" in first.output
    saved, dropped = log_of(out)
    assert ([e["seed"] for e in saved], dropped) == ([0], [])  # seed 1 was running: dropped, not logged
    second = teleop(out, script(tmp_path, reach_lines(1), "two.txt"), "--episodes", "2", "--json")
    assert second.exit_code == 0, second.output
    assert json.loads(second.stdout)["resumed_from"] == 1
    assert [e["seed"] for e in log_of(out)[0]] == [0, 1]
    done = teleop(out, script(tmp_path, [], "none.txt"), "--episodes", "2")
    assert done.exit_code == 0
    assert "Saved 2 episodes" in done.output


def test_resume_with_other_settings_is_refused(tmp_path: Path) -> None:
    out = tmp_path / "s"
    teleop(out, script(tmp_path, reach_lines(0)), "--episodes", "1")
    result = teleop(out, script(tmp_path, []), "--episodes", "2", "--seconds", "30")
    assert result.exit_code == 1
    assert "settings" in ANSI.sub("", result.output).lower()


def test_rich_terminal_output_and_no_color(tmp_path: Path) -> None:
    keys = script(tmp_path, reach_lines(0))
    coloured = teleop(tmp_path / "c", keys, "--episodes", "1", FORCE_COLOR="1")
    assert coloured.exit_code == 0, coloured.output
    assert ANSI.search(coloured.output)
    plain = teleop(tmp_path / "p", keys, "--episodes", "1", NO_COLOR="1")
    assert plain.exit_code == 0
    assert not ANSI.search(plain.output)
    assert "✓ Saved 1 episode " in plain.output
    for label in ("Dataset", "Episodes", "Seeds", "Cameras", "Input", "Seeds used", "Left out", "Train"):
        assert f"  {label}" in plain.output


def test_bad_task_input_and_seed(tmp_path: Path) -> None:
    keys = script(tmp_path, [])
    unknown = runner.invoke(app, ["teleop", "fly"])
    assert unknown.exit_code == 2
    assert "benchtop envs list" in unknown.output
    device = runner.invoke(app, ["teleop", "reach", "--input", "joystick"])
    assert device.exit_code == 2
    late = teleop(tmp_path / "x", keys, "--first-seed", "999999999")
    assert late.exit_code == 1
    assert "train split" in late.output
    missing = teleop(tmp_path / "y", tmp_path / "missing.txt")
    assert missing.exit_code == 1
    assert "Cannot read the key script" in missing.output


def test_ctrl_c_keeps_saved_episodes_and_says_how_to_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = reach_lines(0)

    class Interrupting(ScriptedKeys):
        def poll(self, steps: Any) -> list[Any]:
            items = super().poll(steps)
            if items == ["quit"]:
                raise KeyboardInterrupt
            return items

    monkeypatch.setattr("benchtop_lab.teleop.inputs.ScriptedKeys", Interrupting)
    result = teleop(tmp_path / "i", script(tmp_path, lines), "--episodes", "2")
    assert result.exit_code == 130
    assert "1 saved episode" in result.output
    assert "resume with" in result.output


def test_record_teleop_closes_with_the_viewer(tmp_path: Path) -> None:
    class Window:
        def __init__(self) -> None:
            self.syncs = 0
            self.closed = False

        def sync(self) -> bool:
            self.syncs += 1
            return self.syncs < 4

        def close(self) -> None:
            self.closed = True

    window = Window()
    views: list[TeleopView] = []
    settings = TeleopSettings(task="reach", episodes=1, cameras=(), repo_id="local/v")
    result = record_teleop(
        settings,
        tmp_path / "v",
        [ScriptedKeys(["enter"] * 10)],
        viewer=lambda env: window,
        on_update=views.append,
    )
    assert window.closed
    assert window.syncs == 4
    assert len(views) == 3
    assert views[-1].phase == "recording"
    assert not result.complete


def test_viewer_failure_is_a_note_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import mujoco.viewer

    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("launch_passive requires mjpython\nmore")

    monkeypatch.setattr(mujoco.viewer, "launch_passive", boom)
    console = Console(record=True, width=200)
    assert (
        teleop_commands._viewer_factory(console)(__import__("types").SimpleNamespace(model=1, data=2)) is None
    )
    assert "No viewer window (launch_passive requires mjpython)" in console.export_text()

    class Handle:
        running = True

        def is_running(self) -> bool:
            return self.running

        def sync(self) -> None:
            pass

        def close(self) -> None:
            self.running = False

    handle = Handle()
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *a, **k: handle)
    window = teleop_commands._viewer_factory(console)(BenchtopEnv(ReachTask(), EnvConfig(cameras=())))
    assert window is not None
    assert window.sync()
    window.close()
    assert not window.sync()


def test_display_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert not teleop_commands._display_available()
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert teleop_commands._display_available()
    monkeypatch.setattr(sys, "platform", "darwin")
    assert teleop_commands._display_available()


def test_sources_open_the_keyboard_and_an_optional_gamepad(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import ExitStack

    from benchtop_core.errors import BenchtopError

    class Keys:
        name = "keyboard"

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

    class Pad:
        name = "gamepad"
        device = "Pad"

        def close(self) -> None:
            pass

    monkeypatch.setattr("benchtop_lab.teleop.inputs.TerminalKeys", Keys)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("benchtop_lab.teleop.inputs.open_gamepad", lambda: None)
    with ExitStack() as stack:
        sources, described, live = teleop_commands._sources(stack, "auto", None)
        assert [s.name for s in sources] == ["keyboard"]
        assert (described, live) == ("keyboard (this terminal)", True)
        with pytest.raises(BenchtopError, match="No gamepad"):
            teleop_commands._sources(stack, "gamepad", None)
    monkeypatch.setattr("benchtop_lab.teleop.inputs.open_gamepad", Pad)
    with ExitStack() as stack:
        sources, described, _ = teleop_commands._sources(stack, "gamepad", None)
        assert [s.name for s in sources] == ["keyboard", "gamepad"]
        assert described == "keyboard (this terminal) + gamepad (Pad)"


def test_real_time_clock_paces_and_does_not_rush_after_a_late_step() -> None:
    clock = RealTimeClock(fps=100)
    start = time.perf_counter()
    for _ in range(5):
        clock.tick()
    assert time.perf_counter() - start >= 0.04
    time.sleep(0.05)  # a late step
    late = time.perf_counter()
    clock.tick()
    clock.tick()
    assert time.perf_counter() - late >= 0.009


# ---------------------------------------------------------------------------------------------- pure parts


def summary(outcome: Outcome = "success") -> EpisodeSummary:
    return EpisodeSummary(
        seed=0, task="t", outcome=outcome, frames=3, initial_joints=(0.0,) * 6, initial_objects={}
    )


def test_keep_rule_and_settings() -> None:
    strict = TeleopSettings(task="reach")
    loose = TeleopSettings(task="reach", success_only=False)
    assert keeps(summary(), "success", strict)
    assert not keeps(summary("failure"), "operator", strict)
    assert keeps(summary("failure"), "time_limit", loose)
    assert not keeps(summary(), "discarded", loose)
    config = settings_config(
        TeleopSettings(task="reach", episodes=9, checkpoint_every=2, episode_seconds=0.01)
    )
    assert config["kind"] == "benchtop-teleop"
    assert "episodes" not in config
    assert "checkpoint_every" not in config
    assert TeleopSettings(task="reach", episode_seconds=0.01).episode_steps == 1


def view(phase: str, *, at_limit: bool, message: str, stage: str = "reach") -> TeleopView:
    pose = ToolPose((0.25, -0.004, 0.12), 0.61, -0.2)
    status = TeleopStatus(pose, pose, 31.0, at_limit, 1, STEP_LEVELS[1])
    return TeleopView(phase, 4, 102, 1800, "Touch it.", status, stage, message, 1)  # type: ignore[arg-type]


def render(renderable: Any, *, utf8: bool = True, width: int = 100) -> str:
    console = Console(record=True, width=width, no_color=True, file=__import__("io").StringIO())
    if not utf8:
        console.encoding  # noqa: B018
        object.__setattr__(console, "_encoding", "ascii")
        console.file = __import__("io").TextIOWrapper(__import__("io").BytesIO(), encoding="ascii")
    console.print(renderable)
    return console.export_text()


def test_live_panel_shows_phase_pose_step_limit_and_keys() -> None:
    settings = TeleopSettings(task="reach", episodes=3)
    console = Console(record=True, width=100, file=__import__("io").StringIO())
    console.print(
        live_panel(view("recording", at_limit=True, message="Seed 3 succeeded."), settings, console)
    )
    text = console.export_text()
    assert "• RECORDING  episode 2 of 3 · seed 4 · 3.4 s of 60 s · stage reach" in text
    assert "x 0.250  y −0.004  z 0.120 m · pitch 35° · roll −11° · open 31 %" in text
    assert "5 mm · 5° · 10 % per press" in text
    assert "▲ At a limit: the arm cannot follow that input" in text
    assert "Seed 3 succeeded." in text
    assert "Backspace or X" in text
    console = Console(record=True, width=100, file=__import__("io").StringIO())
    console.print(live_panel(view("ready", at_limit=False, message="", stage=""), settings, console))
    ready = console.export_text()
    assert "• READY  episode 2 of 3 · seed 4 · press Enter to start" in ready
    assert "At a limit" not in ready
    console = Console(record=True, width=100, file=__import__("io").StringIO())
    console.print(live_panel(view("recording", at_limit=False, message="", stage=""), settings, console))
    assert "3.4 s of 60 s\n" in console.export_text()  # no empty "stage" before one is reached


def test_numbers_use_a_true_minus_and_ascii_falls_back() -> None:
    utf = Console(file=__import__("io").StringIO())
    assert number(-0.0042, 3, utf) == "−0.004"
    assert number(-0.0001, 3, utf) == "0.000"
    assert number(12.0, 0, utf) == "12"
    ascii_console = Console(file=__import__("io").TextIOWrapper(__import__("io").BytesIO(), encoding="ascii"))
    assert number(-1.5, 1, ascii_console) == "-1.5"
    rows = summary_rows(
        TeleopResult(root=__import__("pathlib").Path("x"), repo_id="r", dropped={"operator": 2}), None
    )
    assert ("Left out", "2 ended early") in rows
    assert all(label != "Train" for label, _ in rows)


@pytest.mark.render
def test_camera_episodes_record_as_decodable_video(tmp_path: Path) -> None:
    out = tmp_path / "video"
    result = runner.invoke(
        app,
        [
            "teleop",
            "reach",
            "--out",
            str(out),
            "--keys-from",
            str(script(tmp_path, reach_lines(0))),
            "--episodes",
            "1",
        ],
        env={"COLUMNS": "200", "MUJOCO_GL": __import__("os").environ.get("MUJOCO_GL", "egl")},
    )
    assert result.exit_code == 0, result.output
    from lerobot.datasets import LeRobotDataset

    dataset = LeRobotDataset("local/reach-teleop", root=out)
    last = dataset[len(dataset) - 1]
    for camera in ("front", "wrist"):
        assert tuple(last[f"observation.images.{camera}"].shape) == (3, 128, 128)


def test_a_double_tap_of_enter_neither_crashes_nor_wastes_a_seed(tmp_path: Path) -> None:
    """Regression: start + stop in one step used to save an empty episode (a crash) or burn a seed."""
    kept = teleop(
        tmp_path / "k", script(tmp_path, ["enter enter", "w", "enter"]), "--keep-failures", "--episodes", "1"
    )
    assert kept.exit_code == 0, kept.output
    saved, dropped = log_of(tmp_path / "k")
    assert [(e["seed"], e["ended_by"], e["frames"]) for e in saved] == [(0, "operator", 2)]
    assert dropped == []

    lines = ["enter backspace", "enter", "w", "enter", "escape"]  # a discard before any frame changes nothing
    strict = teleop(tmp_path / "s", script(tmp_path, lines, "strict.txt"), "--episodes", "1")
    assert strict.exit_code == 1
    saved, dropped = log_of(tmp_path / "s")
    assert saved == []
    assert [(e["seed"], e["ended_by"], e["frames"]) for e in dropped] == [(0, "operator", 2)]


def test_ready_state_keys_deltas_checkpoints_and_the_clock(tmp_path: Path) -> None:
    """Moves before the start key only prompt; home, step size and stick deltas work while recording."""
    from benchtop_sim.teleop import ToolDelta

    class Stick:
        name = "gamepad"

        def __init__(self) -> None:
            self.polls = 0

        def poll(self, steps: Any) -> list[Any]:
            self.polls += 1
            return [ToolDelta(dz=0.002)] if self.polls % 2 else []

        def close(self) -> None:
            pass

    class Clock:
        ticks = 0

        def tick(self) -> None:
            Clock.ticks += 1

    views: list[TeleopView] = []
    keys = ScriptedKeys(["w", "backspace", "=", "enter", "w", "h", "-", "enter", "enter", "w", "w", "enter"])
    settings = TeleopSettings(
        task="reach", episodes=2, cameras=(), success_only=False, checkpoint_every=1, repo_id="local/s"
    )
    result = record_teleop(settings, tmp_path / "s", [keys, Stick()], clock=Clock(), on_update=views.append)  # type: ignore[arg-type]
    assert result.complete
    assert result.saved == 2
    assert Clock.ticks == len(views) > 0
    assert views[0].phase == "ready"
    assert views[0].message.startswith("Press Enter")
    assert views[0].status.level == 1  # "=" was pressed after this view
    assert DatasetRecorder.read_log(tmp_path / "s").checkpoint >= 1
