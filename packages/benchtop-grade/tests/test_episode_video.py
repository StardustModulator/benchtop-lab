# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Episode videos: which are kept, where they go, the GIF thumbnail and poster, and capture without GL."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from benchtop_core.video import read_mp4
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.video import (
    GIF_FINAL_HOLD_MS,
    EpisodeCapture,
    VideoOptions,
    VideoPlan,
    _Reservoir,
    keep_video,
    poster_path,
    thumbnail_path,
    write_gif,
    write_poster,
)

if TYPE_CHECKING:
    import numpy.typing as npt


def _frame(shade: int, height: int = 48, width: int = 64) -> npt.NDArray[np.uint8]:
    image = np.zeros((height, width, 3), np.uint8)
    image[..., 0] = shade
    image[:, : width // 2, 2] = 255 - shade
    return image


# ----------------------------------------------------------------------------------------------- options


def test_default_options() -> None:
    options = VideoOptions()
    assert (options.camera, options.height, options.width) == ("front", 240, 320)
    assert options.failures
    assert options.success_fraction == 0.1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"camera": ""}, "camera"),
        ({"height": 8}, "height"),
        ({"width": True}, "width"),
        ({"thumbnail_width": 4000}, "thumbnail_width"),
        ({"success_fraction": 1.5}, "success_fraction"),
        ({"success_fraction": float("nan")}, "success_fraction"),
        ({"success_fraction": True}, "success_fraction"),
        ({"thumbnail_frames": 1}, "thumbnail_frames"),
        ({"thumbnail_frames": 2.5}, "thumbnail_frames"),
    ],
)
def test_bad_options_are_refused(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        VideoOptions(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("folder", ["", "/abs", "../out", "a/../../b", "a\\b"])
def test_plan_folder_must_stay_inside_the_run(tmp_path: Path, folder: str) -> None:
    with pytest.raises(ValueError, match="relative"):
        VideoPlan(tmp_path, folder=folder)


def test_plan_paths(tmp_path: Path) -> None:
    plan = VideoPlan(tmp_path, folder="artifacts/videos/act")
    assert plan.relative_path("exam", 12) == "artifacts/videos/act/exam/seed-12.mp4"
    assert plan.path("exam", 12) == tmp_path / "artifacts/videos/act/exam/seed-12.mp4"
    assert thumbnail_path("a/seed-1.mp4") == "a/seed-1.gif"
    assert poster_path("a/seed-1.mp4") == "a/seed-1.png"
    assert thumbnail_path(Path("a/seed-1.mp4")) == Path("a/seed-1.gif")
    assert isinstance(poster_path(Path("x.mp4")), Path)


# --------------------------------------------------------------------------------------------- selection


def test_failures_are_kept_unless_switched_off() -> None:
    assert keep_video(success=False, seed=1, suite_id="s", options=VideoOptions())
    assert not keep_video(success=False, seed=1, suite_id="s", options=VideoOptions(failures=False))


def test_success_sampling_is_deterministic_and_close_to_the_fraction() -> None:
    options = VideoOptions(success_fraction=0.25)
    kept = [keep_video(success=True, seed=seed, suite_id="exam", options=options) for seed in range(4000)]
    again = [keep_video(success=True, seed=seed, suite_id="exam", options=options) for seed in range(4000)]
    assert kept == again
    assert 0.22 < sum(kept) / len(kept) < 0.28
    other = [keep_video(success=True, seed=seed, suite_id="other", options=options) for seed in range(4000)]
    assert other != kept  # the suite id changes the draw
    assert not any(
        keep_video(success=True, seed=s, suite_id="x", options=VideoOptions(success_fraction=0.0))
        for s in range(200)
    )
    assert all(
        keep_video(success=True, seed=s, suite_id="x", options=VideoOptions(success_fraction=1.0))
        for s in range(200)
    )


# ------------------------------------------------------------------------------------------- reservoir


@pytest.mark.parametrize("count", [1, 5, 23, 24, 47, 48, 100, 451])
def test_reservoir_keeps_evenly_spaced_frames_and_the_last(count: int) -> None:
    reservoir = _Reservoir(24)
    frames = [np.full((1, 1, 3), i % 256, np.uint8) for i in range(count)]
    for frame in frames:
        reservoir.add(frame)
    kept = reservoir.frames()
    assert kept[0] is frames[0]
    assert kept[-1] is frames[-1]
    assert len(kept) <= 2 * 24
    if count >= 24:
        assert len(kept) >= 24
    else:
        assert len(kept) == count
    indices = [next(i for i, f in enumerate(frames) if f is k) for k in kept[:-1]]
    gaps = set(np.diff(indices).tolist()) if len(indices) > 1 else {1}
    assert len(gaps) == 1  # even spacing


def test_empty_reservoir() -> None:
    assert _Reservoir(4).frames() == []


# ------------------------------------------------------------------------------------------ gif, poster


def test_gif_plays_once_under_five_seconds_and_rests_on_the_outcome(tmp_path: Path) -> None:
    frames = [_frame(shade) for shade in range(0, 240, 12)]
    path = write_gif(frames, tmp_path / "t.gif", width=32)
    with Image.open(path) as gif:
        assert gif.format == "GIF"
        assert gif.size == (32, 24)
        assert "loop" not in gif.info  # no NETSCAPE block: browsers play it once
        durations = []
        for index in range(getattr(gif, "n_frames", 1)):
            gif.seek(index)
            durations.append(gif.info["duration"])
        assert getattr(gif, "n_frames", 1) == len(frames)
        last = np.asarray(gif.convert("RGB"))
    assert durations[-1] == GIF_FINAL_HOLD_MS
    assert sum(durations) < 5000
    assert all(40 <= d <= 200 for d in durations[:-1])
    # The last frame is the last input frame (red high), not the first.
    assert last[..., 0].mean() > 200
    assert not list(tmp_path.glob(".*part"))


def test_gif_of_one_frame_and_no_upscaling(tmp_path: Path) -> None:
    path = write_gif([_frame(10, 20, 30)], tmp_path / "one.gif", width=240)
    with Image.open(path) as gif:
        assert gif.size == (30, 20)
        assert getattr(gif, "n_frames", 1) == 1


def test_gif_refuses_bad_frames_and_leaves_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no frames"):
        write_gif([], tmp_path / "e.gif")
    with pytest.raises(ValueError, match="frame 1"):
        write_gif([_frame(0), _frame(0, 10, 10)], tmp_path / "e.gif")
    with pytest.raises(ValueError, match="frame 0"):
        write_gif([np.zeros((4, 4), np.uint8)], tmp_path / "e.gif")
    assert list(tmp_path.iterdir()) == []


def test_poster_is_a_png_at_thumbnail_width(tmp_path: Path) -> None:
    path = write_poster(_frame(200, 240, 320), tmp_path / "p.png", width=160)
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.size == (160, 120)


def test_poster_failure_leaves_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="frame 0"):
        write_poster(np.zeros((4, 4, 3), np.float32), tmp_path / "p.png")
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------------- capture without GL


class _FakeCapture(EpisodeCapture):
    """Renders a gradient whose red channel counts frames, so no OpenGL is needed."""

    def __init__(self, plan: VideoPlan, suite_id: str) -> None:
        super().__init__(plan, suite_id)
        self.rendered = 0

    def _render(self, env: object) -> npt.NDArray[np.uint8]:
        del env
        self.rendered += 1
        return _frame(min(255, 5 * self.rendered), 48, 64)


def _env() -> SimpleNamespace:
    return SimpleNamespace(fps=30, model=object(), data=object(), task="reach")


def _film(capture: EpisodeCapture, seed: int, steps: int, *, success: bool) -> str | None:
    env = _env()
    capture.start(env, seed)  # type: ignore[arg-type]
    for _ in range(steps):
        capture.frame(env)  # type: ignore[arg-type]
    return capture.finish(success=success)


def test_a_failure_is_kept_with_thumbnail_and_poster(tmp_path: Path) -> None:
    plan = VideoPlan(tmp_path, options=VideoOptions(success_fraction=0.0, thumbnail_width=32))
    capture = _FakeCapture(plan, "exam")
    relative = _film(capture, 7, 30, success=False)
    assert relative == "artifacts/videos/exam/seed-7.mp4"
    assert PurePosixPath(relative).parts[0] == "artifacts"
    video = tmp_path / relative
    assert read_mp4(video).shape == (31, 48, 64, 3)  # reset frame + 30 steps
    assert Path(thumbnail_path(video)).is_file()
    assert Path(poster_path(video)).is_file()
    assert sorted(p.name for p in video.parent.iterdir()) == ["seed-7.gif", "seed-7.mp4", "seed-7.png"]
    capture.close()


def test_an_unsampled_success_is_dropped_and_removes_a_stale_video(tmp_path: Path) -> None:
    plan = VideoPlan(tmp_path, options=VideoOptions(success_fraction=0.0))
    capture = _FakeCapture(plan, "exam")
    assert _film(capture, 3, 5, success=False) is not None
    # The same seed run again (a resumed run) and this time it succeeds: the old files go.
    assert _film(capture, 3, 5, success=True) is None
    assert list((tmp_path / "artifacts/videos/exam").iterdir()) == []


def test_finish_without_start_and_abort(tmp_path: Path) -> None:
    capture = _FakeCapture(VideoPlan(tmp_path), "exam")
    assert capture.finish(success=False) is None
    capture.frame(_env())  # type: ignore[arg-type]
    assert capture.rendered == 0
    capture.start(_env(), 1)  # type: ignore[arg-type]
    capture.abort()
    assert capture.finish(success=False) is None
    assert list((tmp_path / "artifacts/videos/exam").iterdir()) == []
    capture.close()
    capture.close()


def test_a_save_error_is_explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import benchtop_grade.video as video_module

    def full(*args: object, **kwargs: object) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(video_module, "write_gif", full)
    capture = _FakeCapture(VideoPlan(tmp_path), "exam")
    with pytest.raises(SuiteRunnerError, match="seed 4") as info:
        _film(capture, 4, 3, success=False)
    assert "run folder" in info.value.fix


def test_unknown_camera_is_explained(tmp_path: Path) -> None:
    from benchtop_sim.env import BenchtopEnv, EnvConfig
    from benchtop_sim.tasks import make_task

    env = BenchtopEnv(make_task("reach"), EnvConfig(cameras=()))
    env.reset(seed=0)
    capture = EpisodeCapture(VideoPlan(tmp_path, options=VideoOptions(camera="ceiling")), "exam")
    try:
        with pytest.raises(SuiteRunnerError, match="ceiling"):
            capture.start(env, 0)
        too_big = EpisodeCapture(VideoPlan(tmp_path, options=VideoOptions(height=1920, width=1920)), "exam")
        with pytest.raises(SuiteRunnerError, match="offscreen buffer"):
            too_big.start(env, 0)
    finally:
        capture.close()
        env.close()
    assert not any(tmp_path.rglob("*.mp4"))
