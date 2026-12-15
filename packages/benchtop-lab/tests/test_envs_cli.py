# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `benchtop envs` through Typer's runner.

Rendering is replaced by a fake that writes a small real MP4, so these tests need no OpenGL; the `render`
test at the end writes a real sweep video.
"""

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mujoco.viewer
import numpy as np
import pytest
from typer.testing import CliRunner

from benchtop_core.video import VideoInfo, read_mp4, write_mp4
from benchtop_lab.cli import app
from benchtop_lab.envs import view as view_module
from benchtop_lab.envs.view import SweepEpisode
from benchtop_sim.render import RenderingUnavailableError

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
runner = CliRunner()


def invoke(args: list[str], *, columns: int = 100, **env: str) -> Any:
    return runner.invoke(app, ["envs", *args], env={"COLUMNS": str(columns), **env})


@pytest.fixture
def fake_render(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the renderer with one that records its arguments and writes a 3-frame video."""
    calls: list[dict[str, Any]] = []

    def render(
        task: str, out: Path, *, on_frame: Callable[[], None] | None = None, **kwargs: Any
    ) -> tuple[VideoInfo, SweepEpisode]:
        calls.append({"task": task, "out": out, **kwargs})
        height, width = kwargs["size"]
        frames = [np.full((height, width * len(kwargs["cameras"]), 3), 60 * i, np.uint8) for i in range(3)]
        info = write_mp4(frames, out, fps=30)
        if on_frame is not None:
            on_frame()
        return info, SweepEpisode(kwargs["seed"], steps=2)

    monkeypatch.setattr(view_module, "render_sweep_video", render)
    return calls


@pytest.fixture
def headless(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "MUJOCO_GL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("sys.platform", "linux")


# --- list and show


def test_envs_without_a_command_shows_help() -> None:
    result = invoke([])
    assert "list" in result.output
    assert "show" in result.output
    assert "view" in result.output


def test_list_names_every_task_with_its_stages_and_limit() -> None:
    result = invoke(["list"])
    assert result.exit_code == 0, result.output
    assert "Benchtop Lab tasks (7)" in result.output
    assert "reach → hold" in result.output
    assert "contact → push → settle" in result.output
    assert "reach → grasp → lift → hold" in result.output
    wide = invoke(["list"], columns=200).output  # the longest stage chains wrap at 100 columns
    assert "pick_place       reach → grasp → transport → place → release " in wide
    assert "sort             reach → grasp → transport → place " in wide
    assert "stack            reach → grasp → transport → align → release " in wide
    assert "obstacle_place   reach → grasp → route → place " in wide
    assert "150 steps" in result.output
    assert "300 steps" in result.output
    # The footer points at the first task in alphabetical order.
    assert "benchtop envs show obstacle_place" in result.output


def test_list_json_is_machine_readable() -> None:
    result = invoke(["list", "--json"])
    rows = json.loads(result.output)
    reach = next(row for row in rows if row["name"] == "reach")
    assert reach["stages"] == ["reach", "hold"]
    assert reach["episode_length"] == 150


@pytest.mark.parametrize("columns", [40, 60, 80, 100, 140])
def test_show_fits_the_terminal_and_never_splits_identifiers(columns: int) -> None:
    result = invoke(["show", "reach"], columns=columns)
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    # Commands are printed whole (soft-wrapped by the terminal) so they can be copied; all else fits.
    assert max(len(line.rstrip()) for line in lines if "benchtop " not in line) <= columns
    text = result.output
    for name in ("observation.environment_state", "shoulder_lift.pos", "final_object_error_m"):
        assert name in text, f"{name!r} split or missing at {columns} columns"
    for heading in ("Observation", "Action", "Metrics", "Regions"):
        assert any(line.startswith(heading) for line in lines)


def test_show_without_colour_or_terminal_is_plain_text() -> None:
    result = invoke(["show", "reach"], NO_COLOR="1")
    assert not ANSI.search(result.output)
    assert "percent open" in result.output


def test_show_json_has_spaces_metrics_and_regions() -> None:
    data = json.loads(invoke(["show", "reach", "--json"]).output)
    assert [entry["lerobot_key"] for entry in data["observation"]][2:] == [
        "observation.state",
        "observation.environment_state",
    ]
    assert len(data["action"]) == 6
    assert {metric["name"] for metric in data["metrics"]} >= {"success", "final_object_error_m"}
    assert all(metric["description"] for metric in data["metrics"])
    assert {region["name"] for region in data["regions"]} == {"in_distribution", "extrapolation"}


@pytest.mark.parametrize("command", ["show", "view", "export"])
def test_unknown_task_suggests_the_closest_name(command: str) -> None:
    result = invoke([command, "rech"])
    assert result.exit_code == 2
    assert "Unknown task 'rech'" in result.output
    assert "Did you mean 'reach'?" in result.output
    assert "benchtop envs show reach" in result.output


def test_unknown_task_without_a_close_match_lists_the_tasks() -> None:
    result = invoke(["show", "zzzzzz"])
    assert result.exit_code == 2
    names = "obstacle_place, pick_lift, pick_place, push, reach, sort, stack"
    assert f"Available tasks: {names}." in result.output
    assert "Next: benchtop envs list" in result.output


# --- view


def test_view_headless_writes_a_video(
    tmp_path: Path, fake_render: list[dict[str, Any]], headless: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = invoke(["view", "reach", "--seed", "3"])
    assert result.exit_code == 0, result.output
    target = tmp_path / "reach-sweep-seed3.mp4"
    assert target.stat().st_size > 0
    assert read_mp4(target).shape == (3, 240, 640, 3)
    assert fake_render[0]["cameras"] == ("front", "wrist")
    assert fake_render[0]["region"] == "in_distribution"
    assert "Wrote" in result.output
    assert "reach-sweep-seed3.mp4" in result.output
    assert "Seed 3; cameras front, wrist" in result.output


def test_view_options_reach_the_renderer(tmp_path: Path, fake_render: list[dict[str, Any]]) -> None:
    out = tmp_path / "front.mp4"
    args = ["view", "reach", "--mode", "video", "--out", str(out), "--camera", "front"]
    result = invoke([*args, "--height", "32", "--width", "48", "--region", "extrapolation"])
    assert result.exit_code == 0, result.output
    call = fake_render[0]
    assert (call["cameras"], call["size"], call["region"]) == (("front",), (32, 48), "extrapolation")
    assert read_mp4(out).shape[1:] == (32, 48, 3)


def test_view_refuses_to_overwrite_unless_asked(tmp_path: Path, fake_render: list[dict[str, Any]]) -> None:
    out = tmp_path / "v.mp4"
    out.write_bytes(b"mine")
    result = invoke(["view", "reach", "--mode", "video", "--out", str(out)])
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert "--overwrite" in result.output
    assert out.read_bytes() == b"mine"
    assert not fake_render
    again = invoke(["view", "reach", "--mode", "video", "--out", str(out), "--overwrite"])
    assert again.exit_code == 0, again.output
    assert out.read_bytes() != b"mine"


@pytest.mark.parametrize(
    ("name", "message"), [("clip.avi", "not an .mp4 file name"), ("missing/clip.mp4", "does not exist")]
)
def test_view_rejects_bad_output_paths(
    tmp_path: Path, fake_render: list[dict[str, Any]], name: str, message: str
) -> None:
    result = invoke(["view", "reach", "--mode", "video", "--out", str(tmp_path / name)])
    assert result.exit_code == 1
    assert message in result.output
    assert not fake_render


def test_view_unknown_mode_is_an_error() -> None:
    result = invoke(["view", "reach", "--mode", "hologram"])
    assert result.exit_code == 1
    assert "Unknown --mode 'hologram'" in result.output


def test_view_window_without_a_display_says_what_to_run(headless: None) -> None:
    result = invoke(["view", "reach", "--mode", "window"])
    assert result.exit_code == 1
    assert "No window can be opened here" in result.output
    assert "benchtop envs view reach --mode video" in result.output


def test_view_without_rendering_explains_the_fix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object, **__: object) -> None:
        raise RenderingUnavailableError("no EGL device")

    monkeypatch.setattr(view_module, "render_sweep_video", broken)
    result = invoke(["view", "reach", "--mode", "video", "--out", str(tmp_path / "v.mp4")])
    assert result.exit_code == 1
    assert "Offscreen rendering is not available" in result.output
    assert "MUJOCO_GL=egl" in result.output


def test_view_bad_camera_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def bad(*_: object, **__: object) -> None:
        raise ValueError("Unknown camera 'top'.")

    monkeypatch.setattr(view_module, "render_sweep_video", bad)
    result = invoke(["view", "reach", "--mode", "video", "--camera", "top", "--out", str(tmp_path / "v.mp4")])
    assert result.exit_code == 1
    assert "Unknown camera 'top'." in result.output


class FakeViewer:
    """Stands in for `mujoco.viewer.Handle`: runs for a fixed number of frames, then reports closed."""

    def __init__(self, frames: int) -> None:
        self.frames = frames
        self.synced = 0
        self.closed = False
        self.cam = type("Cam", (), {"lookat": np.zeros(3)})()

    def is_running(self) -> bool:
        return self.synced < self.frames

    def sync(self) -> None:
        self.synced += 1

    def lock(self) -> Any:
        import contextlib

        return contextlib.nullcontext()

    def close(self) -> None:
        self.closed = True


def test_view_window_plays_in_the_viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    viewer = FakeViewer(frames=5)
    monkeypatch.setattr(
        view_module, "detect_display", lambda *_: view_module.DisplayCheck(True, "DISPLAY=:0")
    )
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *_: viewer)
    monkeypatch.setattr("benchtop_lab.envs.view.time.sleep", lambda _: None)
    result = invoke(["view", "reach"])
    assert result.exit_code == 0, result.output
    assert "MuJoCo's viewer" in result.output
    assert "Played 1 episode(s)." in result.output
    assert viewer.closed


def test_view_window_that_cannot_open_falls_back_to_a_video(
    tmp_path: Path, fake_render: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_glfw(*_: object) -> None:
        raise RuntimeError("could not initialise GLFW")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        view_module, "detect_display", lambda *_: view_module.DisplayCheck(True, "DISPLAY=:0")
    )
    monkeypatch.setattr(mujoco.viewer, "launch_passive", no_glfw)
    result = invoke(["view", "reach", "--mode", "window"])
    assert result.exit_code == 0, result.output
    assert "could not open: could not initialise GLFW" in result.output
    assert "Writing a video instead." in result.output
    assert (tmp_path / "reach-sweep-seed0.mp4").exists()
    assert fake_render


# --- export and verify


def test_export_then_verify_then_tamper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = invoke(["export", "reach"])
    assert result.exit_code == 0, result.output
    folder = tmp_path / "envhub" / "reach"
    assert (folder / "env.py").is_file()
    assert "benchtop envs verify ./envhub/reach" in result.output
    assert "--env.hub_path=./envhub/reach" in result.output
    ok = invoke(["verify", str(folder)])
    assert ok.exit_code == 0, ok.output
    assert "matches its manifest" in " ".join(ok.output.split())  # a long tmp path can wrap the line
    (folder / "env.py").write_text("# changed\n")
    (folder / "extra.txt").write_text("added\n")
    bad = invoke(["verify", str(folder)])
    assert bad.exit_code == 1
    assert "does not match its manifest" in " ".join(bad.output.split())
    assert "env.py" in bad.output
    assert "extra.txt" in bad.output


def test_export_twice_needs_overwrite(tmp_path: Path) -> None:
    folder = tmp_path / "out"
    assert invoke(["export", "reach", "--out", str(folder)]).exit_code == 0
    again = invoke(["export", "reach", "--out", str(folder)])
    assert again.exit_code == 1
    assert "--overwrite" in again.output
    assert invoke(["export", "reach", "--out", str(folder), "--overwrite"]).exit_code == 0


def test_export_never_overwrites_a_foreign_folder(tmp_path: Path) -> None:
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "notes.txt").write_text("precious\n")
    result = invoke(["export", "reach", "--out", str(folder), "--overwrite"])
    assert result.exit_code == 1
    assert "those are never replaced" in result.output
    assert (folder / "notes.txt").read_text() == "precious\n"


def test_export_all_writes_every_task_and_prints_a_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = invoke(["export", "--all"], columns=120, NO_COLOR="1")
    assert result.exit_code == 0, result.output
    assert not ANSI.search(result.output)
    from benchtop_sim import TASKS

    assert sorted(path.name for path in (tmp_path / "envhub").iterdir()) == sorted(TASKS)
    assert f"Exported {len(TASKS)} tasks to ./envhub" in result.output
    for task in TASKS:
        assert f"./envhub/{task}" in result.output
    assert "benchtop envs verify ./envhub/reach" in result.output
    assert "--env.hub_path=./envhub/reach" in result.output


def test_export_all_twice_needs_overwrite_and_writes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "hub"
    assert invoke(["export", "--all", "--out", str(root)]).exit_code == 0
    (root / "stack" / "env.py").write_text("# kept\n")
    again = invoke(["export", "--all", "--out", str(root)])
    assert again.exit_code == 1
    assert "Nothing was written." in again.output
    assert "--overwrite" in again.output
    assert (root / "stack" / "env.py").read_text() == "# kept\n"


def test_export_all_never_overwrites_a_foreign_folder(tmp_path: Path) -> None:
    root = tmp_path / "hub"
    (root / "sort").mkdir(parents=True)
    (root / "sort" / "notes.txt").write_text("precious\n")
    result = invoke(["export", "--all", "--out", str(root), "--overwrite"])
    assert result.exit_code == 1
    assert "those are never replaced" in result.output
    assert sorted(path.name for path in root.iterdir()) == ["sort"]


@pytest.mark.parametrize("args", [["export", "reach"], ["export", "--all"]])
def test_a_foreign_folder_never_suggests_overwrite(tmp_path: Path, args: list[str]) -> None:
    """Regression (S16 review): `--overwrite` cannot replace a folder that is not an export: never hint it."""
    root = tmp_path / "hub"
    folder = root / "reach" if "--all" in args else root
    folder.mkdir(parents=True)
    (folder / "notes.txt").write_text("precious\n")
    result = invoke([*args, "--out", str(root)])
    assert result.exit_code == 1
    assert "those are never replaced" in result.output
    assert "--overwrite" not in result.output
    assert (folder / "notes.txt").read_text() == "precious\n"


def test_export_all_on_a_narrow_terminal_drops_the_folder_column(tmp_path: Path) -> None:
    root = tmp_path / "hub"
    result = invoke(["export", "--all", "--out", str(root)], columns=60, NO_COLOR="1")
    assert result.exit_code == 0, result.output
    table = result.output.split("Task", 1)[1].split("Check one:", 1)[0]
    assert "Folder" not in table
    assert str(root) not in table
    assert all(len(line) <= 60 for line in table.splitlines())


def test_export_all_into_a_file_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "file"
    target.write_text("x")
    result = invoke(["export", "--all", "--out", str(target)])
    assert result.exit_code == 1
    assert "is a file" in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [(["export"], "No task to export."), (["export", "reach", "--all"], "Both a task ('reach') and --all")],
)
def test_export_needs_exactly_one_of_a_task_and_all(args: list[str], message: str) -> None:
    result = invoke(args)
    assert result.exit_code == 2
    assert message in result.output


def test_verify_a_folder_that_is_not_an_export(tmp_path: Path) -> None:
    result = invoke(["verify", str(tmp_path)])
    assert result.exit_code == 1
    assert "is not an EnvHub export" in result.output
    assert "benchtop envs export reach" in result.output


@pytest.mark.render
def test_view_renders_a_real_sweep_video(tmp_path: Path) -> None:
    out = tmp_path / "sweep.mp4"
    # One small camera keeps this fast on software GL; tiling is covered by the unit tests above.
    args = ["view", "reach", "--mode", "video", "--out", str(out), "--camera", "front"]
    result = invoke([*args, "--height", "64", "--width", "64"])
    assert result.exit_code == 0, result.output
    frames = read_mp4(out)
    assert out.stat().st_size > 0
    assert frames.shape[1:] == (64, 64, 3)
    assert frames.shape[0] > 300  # the whole sweep, unless the task happened to succeed
    assert float(frames.std()) > 5.0  # a scene, not a blank frame
    assert not np.array_equal(frames[0], frames[len(frames) // 2])  # the arm moved


# --- review regressions (S09)


@pytest.mark.parametrize(
    "manifest", ["[]", '{"files": ["a"]}', '{"files": {"a": 1}}', "not json", None], ids=str
)
def test_verify_rejects_malformed_manifests_without_a_traceback(tmp_path: Path, manifest: str | None) -> None:
    target = tmp_path / "benchtop_export.json"
    if manifest is None:
        target.mkdir()  # a folder where the manifest should be
    else:
        target.write_text(manifest)
    result = invoke(["verify", str(tmp_path)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "is not an EnvHub export" in result.output


def test_verify_hint_names_the_task_and_folder(tmp_path: Path) -> None:
    folder = tmp_path / "exp"
    assert invoke(["export", "reach", "--out", str(folder)]).exit_code == 0
    (folder / "env.py").write_text("# changed\n")
    changed = " ".join(invoke(["verify", str(folder)]).output.split())
    assert f"export it again: benchtop envs export reach --out {folder} --overwrite" in changed
    (folder / "extra.txt").write_text("added\n")
    added = " ".join(invoke(["verify", str(folder)]).output.split())
    assert "move the files that are not in the manifest out of the folder" in added
    # and the suggested command then works
    (folder / "extra.txt").unlink()
    assert invoke(["export", "reach", "--out", str(folder), "--overwrite"]).exit_code == 0
    assert invoke(["verify", str(folder)]).exit_code == 0


def test_view_unknown_region_fails_before_anything_runs(fake_render: list[dict[str, Any]]) -> None:
    result = invoke(["view", "reach", "--mode", "video", "--region", "moon"])
    assert result.exit_code == 1
    assert "Unknown --region 'moon'" in result.output
    assert "in_distribution or extrapolation" in result.output
    assert not fake_render


def test_view_out_that_is_a_folder_is_an_error(tmp_path: Path, fake_render: list[dict[str, Any]]) -> None:
    folder = tmp_path / "clip.mp4"
    folder.mkdir()
    result = invoke(["view", "reach", "--mode", "video", "--out", str(folder), "--overwrite"])
    assert result.exit_code == 1
    assert "is a folder" in result.output
    assert not fake_render


def test_view_window_says_video_options_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        view_module, "detect_display", lambda *_: view_module.DisplayCheck(True, "DISPLAY=:0")
    )
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *_: FakeViewer(frames=2))
    monkeypatch.setattr("benchtop_lab.envs.view.time.sleep", lambda _: None)
    result = invoke(["view", "reach", "--mode", "window", "--camera", "front"])
    assert result.exit_code == 0, result.output
    assert "the window ignores them" in " ".join(result.output.split())


def test_task_prose_is_never_parsed_as_markup() -> None:
    import dataclasses
    import io

    from benchtop_lab.console import make_console
    from benchtop_lab.envs.present import print_task_info
    from benchtop_sim.describe import describe_task

    info = describe_task("reach")
    metric = dataclasses.replace(info.metrics[0], description="Opening [bold]in[/bold] percent [open].")
    region = dataclasses.replace(info.regions[0], description="Seeds [red]0-9[/red].")
    info = dataclasses.replace(info, metrics=(metric,), regions=(region,), instruction="Press [b] then go.")
    stream = io.StringIO()
    print_task_info(info, make_console(stream, env={}))
    text = " ".join(stream.getvalue().split())
    assert "Opening [bold]in[/bold] percent [open]." in text
    assert "Seeds [red]0-9[/red]." in text
    assert "Press [b] then go." in text


@pytest.mark.parametrize("args", [["show", "reach"], ["list"], ["show", "rech"]])
def test_ascii_terminals_get_ascii_output(args: list[str]) -> None:
    env = {**os.environ, "PYTHONIOENCODING": "ascii", "COLUMNS": "100", "NO_COLOR": "1"}
    done = subprocess.run(
        [sys.executable, "-m", "benchtop_lab", "envs", *args], capture_output=True, env=env, check=False
    )
    assert done.returncode in {0, 2}
    out = done.stdout + done.stderr
    out.decode("ascii")  # raises if anything is not ASCII
    assert b"Traceback" not in out
    assert b"?" not in out.replace(b"Did you mean 'reach'?", b"")  # no character was lost to "?"
