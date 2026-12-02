# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Filming real episodes through the suite runner (needs offscreen OpenGL: `MUJOCO_GL=egl`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from benchtop_core.video import read_mp4
from benchtop_grade.adapters import CallableAdapter, hold_position
from benchtop_grade.models import Suite
from benchtop_grade.runner import SuiteRunner
from benchtop_grade.video import VideoOptions, VideoPlan, poster_path, thumbnail_path
from benchtop_sim.env import EnvConfig

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.render

STEPS = 12
OPTIONS = VideoOptions(height=64, width=96, thumbnail_width=48, thumbnail_frames=4, success_fraction=0.0)


def _run(run_dir: Path, workers: int, checkpoint: Path | None = None) -> tuple[object, list[str | None]]:
    runner = SuiteRunner(
        "p-2026", env_config=EnvConfig(cameras=(), episode_length=STEPS), workers=workers, progress=False
    )
    run = runner.run(
        Suite(id="filmed", task="reach", split="train", episodes=3),
        CallableAdapter(f"{hold_position.__module__}:hold_position"),
        videos=VideoPlan(run_dir, options=OPTIONS),
        checkpoint=checkpoint,
    )
    assert run.result is not None
    return run.result.model_dump(mode="json"), [episode.video for episode in run.episodes]


def test_failures_are_filmed_and_workers_agree(tmp_path: Path) -> None:
    one, videos = _run(tmp_path / "one", workers=1)
    two, _ = _run(tmp_path / "two", workers=2)
    assert one == two
    assert videos == [f"artifacts/videos/filmed/seed-{seed}.mp4" for seed in range(3)]
    for relative in videos:
        assert relative is not None
        first = read_mp4(tmp_path / "one" / relative)
        second = read_mp4(tmp_path / "two" / relative)
        assert first.shape == (STEPS + 1, 64, 96, 3)  # the reset frame and every step
        assert first.mean() > 5  # a lit scene, not a black frame
        assert np.abs(first.astype(np.int16) - second.astype(np.int16)).mean() < 1.0
        assert (tmp_path / "one" / thumbnail_path(relative)).is_file()
        assert (tmp_path / "one" / poster_path(relative)).is_file()
    assert not list((tmp_path / "one").rglob(".*part*"))


def test_resume_keeps_the_videos_already_recorded(tmp_path: Path) -> None:
    checkpoint = tmp_path / "filmed.jsonl"
    first, videos = _run(tmp_path, workers=1, checkpoint=checkpoint)
    again, videos_again = _run(tmp_path, workers=1, checkpoint=checkpoint)
    assert first == again
    assert videos == videos_again
    assert all((tmp_path / str(video)).is_file() for video in videos)


def test_partial_resume_replaces_a_stale_video(tmp_path: Path) -> None:
    checkpoint = tmp_path / "filmed.jsonl"
    runner = SuiteRunner(
        "p-2026", env_config=EnvConfig(cameras=(), episode_length=STEPS), workers=1, progress=False
    )
    suite = Suite(id="filmed", task="reach", split="train", episodes=2)
    adapter = CallableAdapter(f"{hold_position.__module__}:hold_position")
    plan = VideoPlan(tmp_path, options=OPTIONS)
    first = runner.run(suite, adapter, videos=plan, checkpoint=checkpoint, max_episodes=1)
    assert first.remaining == (1,)
    stale = plan.path("filmed", 1)  # an earlier run was killed while filming seed 1
    stale.write_bytes(b"not a video")
    done = runner.run(suite, adapter, videos=plan, checkpoint=checkpoint)
    assert done.result is not None
    assert [episode.video for episode in done.episodes] == [plan.relative_path("filmed", s) for s in (0, 1)]
    assert read_mp4(stale).shape == (STEPS + 1, 64, 96, 3)
