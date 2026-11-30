# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `benchtop_lab.envs.view`: display detection, tiling, the sweep episode and the viewer loop."""

import contextlib
from typing import Any

import numpy as np
import pytest

from benchtop_lab.envs.view import (
    DisplayCheck,
    detect_display,
    make_view_env,
    play_in_viewer,
    resolve_mode,
    sweep_episode,
    tile,
)
from benchtop_sim.sweep import joint_sweep


@pytest.mark.parametrize(
    ("env", "platform", "available", "reason"),
    [
        ({"MUJOCO_GL": "egl", "DISPLAY": ":0"}, "linux", False, "MUJOCO_GL=egl"),
        ({"MUJOCO_GL": " OSMesa "}, "darwin", False, "MUJOCO_GL=osmesa"),
        ({}, "darwin", True, "desktop platform"),
        ({}, "win32", True, "desktop platform"),
        ({"DISPLAY": ":1"}, "linux", True, "DISPLAY=:1"),
        ({"WAYLAND_DISPLAY": "wayland-0"}, "linux", True, "WAYLAND_DISPLAY=wayland-0"),
        ({"DISPLAY": ""}, "linux", False, "no DISPLAY"),
        ({"MUJOCO_GL": "glfw"}, "freebsd14", False, "no DISPLAY"),
    ],
)
def test_detect_display(env: dict[str, str], platform: str, available: bool, reason: str) -> None:
    check = detect_display(env, platform)
    assert check.available is available
    assert reason in check.reason


@pytest.mark.parametrize(
    ("requested", "available", "expected"),
    [
        ("auto", True, "window"),
        ("auto", False, "video"),
        ("video", True, "video"),
        ("video", False, "video"),
        ("window", True, "window"),
    ],
)
def test_resolve_mode(requested: Any, available: bool, expected: str) -> None:
    assert resolve_mode(requested, DisplayCheck(available, "x")) == expected


def test_resolve_mode_window_without_display_explains_why() -> None:
    with pytest.raises(ValueError, match="No window can be opened here: no DISPLAY"):
        resolve_mode("window", DisplayCheck(False, "no DISPLAY or WAYLAND_DISPLAY is set"))


def test_tile_places_images_side_by_side_with_a_gap() -> None:
    a = np.full((4, 3, 3), 200, np.uint8)
    b = np.full((4, 5, 3), 100, np.uint8)
    tiled = tile([a, b], gap=2)
    assert tiled.shape == (4, 10, 3)
    assert (tiled[:, :3] == 200).all()
    assert (tiled[:, 3:5] == 24).all()
    assert (tiled[:, 5:] == 100).all()
    np.testing.assert_array_equal(tile([a]), a)


@pytest.mark.parametrize(
    ("images", "match"),
    [([], "no images"), ([np.zeros((4, 4, 3), np.uint8), np.zeros((5, 4, 3), np.uint8)], "same height")],
)
def test_tile_rejects_bad_input(images: list[np.ndarray[Any, Any]], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        tile(images)


def test_make_view_env_rejects_unknown_region() -> None:
    with pytest.raises(ValueError, match="region"):
        make_view_env("reach", region="moon", render=False)


def test_sweep_episode_plays_the_whole_sweep_without_rendering() -> None:
    env = make_view_env("reach", render=False)
    try:
        observations = list(sweep_episode(env, seed=0))
    finally:
        env.close()
    assert len(observations) == len(joint_sweep(fps=30)) + 1  # the reset observation first
    assert "pixels" not in observations[0]


class FakeViewer:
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
        return contextlib.nullcontext()

    def close(self) -> None:
        self.closed = True


def test_play_in_viewer_moves_on_to_the_next_seed_and_paces_in_real_time() -> None:
    env = make_view_env("reach", render=False)
    steps = len(joint_sweep(fps=30))
    viewer = FakeViewer(frames=10_000)
    sleeps: list[float] = []
    try:
        played = play_in_viewer(
            env, seed=7, launch=lambda *_: viewer, clock=lambda: 0.0, sleep=sleeps.append, max_episodes=2
        )
    finally:
        env.close()
    assert [record.seed for record in played] == [7, 8]
    assert all(record.steps == steps for record in played)
    assert viewer.closed
    assert sleeps
    assert all(s == pytest.approx(1 / 30) for s in sleeps)
    assert viewer.cam.distance > 0  # the free camera is aimed at the workspace


def test_play_in_viewer_stops_when_the_window_closes() -> None:
    env = make_view_env("reach", render=False)
    viewer = FakeViewer(frames=3)
    try:
        played = play_in_viewer(env, seed=0, launch=lambda *_: viewer, sleep=lambda _: None)
    finally:
        env.close()
    assert len(played) == 1
    assert played[0].steps <= 3
    assert viewer.closed
