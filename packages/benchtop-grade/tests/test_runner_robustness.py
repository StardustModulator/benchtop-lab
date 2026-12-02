# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Suite runner regressions: crash-safe checkpoint repair, progress on pipes and terminals, perturbed
worker invariance, and which errors stop a suite."""

from __future__ import annotations

import io
import logging
import os
import pickle
from typing import TYPE_CHECKING

import numpy as np
import pytest
from rich.console import Console

from benchtop_grade.adapters import CallableAdapter, ReplayAdapter, hold_position
from benchtop_grade.checkpoint import Checkpoint, RunPlan
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import EpisodeRecord, PerturbationSpec, Suite
from benchtop_grade.progress import THEME, RunProgress, bar_width, live_bar, make_console
from benchtop_grade.runner import SuiteRunner
from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.so101 import HOME

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

SALT = "p3-2026"
_HOME = np.asarray(HOME, dtype=np.float32)
_RICH_FINISHED_RGB = "38;2;114;156;31"
"""Rich's default `bar.finished` colour, a fixed RGB the terminal theme cannot remap."""


class _Tty(io.StringIO):
    """A text stream that says it is a terminal."""

    def isatty(self) -> bool:
        return True


def _runner(episode_length: int = 2, **overrides: object) -> SuiteRunner:
    overrides.setdefault("workers", 1)
    overrides.setdefault("progress", False)
    config = EnvConfig(cameras=(), episode_length=episode_length)
    return SuiteRunner(SALT, env_config=config, **overrides)  # type: ignore[arg-type]


def _suite(n: int, **overrides: object) -> Suite:
    values: dict[str, object] = {"id": "nominal", "task": "reach", "split": "train", "episodes": n}
    values.update(overrides)
    return Suite(**values)  # type: ignore[arg-type]


def _hold() -> CallableAdapter:
    return CallableAdapter("benchtop_grade.adapters:hold_position")


def _plan() -> RunPlan:
    return RunPlan(
        suite_id="nominal",
        task="reach",
        split="train",
        region="in_distribution",
        exam_salt=SALT,
        seeds=[0, 1],
        stages=["reach", "hold"],
        policy_kind="callable",
        policy_ref="hold",
        fps=30,
        episode_length=2,
        cameras=[],
        image_height=128,
        image_width=128,
        environment_state=False,
        joint_noise=0.0,
        camera_jitter_m=0.0,
    )


def _record(seed: int) -> EpisodeRecord:
    return EpisodeRecord(seed=seed, success=False, stage_reached=None, steps=2)


# Checkpoint repair ---------------------------------------------------------------------------------


def test_a_torn_tail_is_cut_in_place_and_finished_bytes_are_never_rewritten(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    Checkpoint(_plan(), path).append(_record(0))
    durable = path.read_bytes()
    with path.open("ab") as handle:
        handle.write(b'{"seed":1,"succ')
    inode = path.stat().st_ino

    reloaded = Checkpoint(_plan(), path)

    assert [episode.seed for episode in reloaded.ordered()] == [0]
    assert path.read_bytes() == durable
    assert path.stat().st_ino == inode  # cut in place, not replaced by a rewritten file
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[-1].startswith('{"seed":0')


def test_a_complete_last_line_only_gains_its_newline(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    Checkpoint(_plan(), path).append(_record(0))
    complete = path.read_bytes()
    path.write_bytes(complete.rstrip(b"\n"))

    assert [episode.seed for episode in Checkpoint(_plan(), path).ordered()] == [0]
    assert path.read_bytes() == complete


def test_a_failed_repair_is_a_suite_runner_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "run.jsonl"
    Checkpoint(_plan(), path).append(_record(0))
    with path.open("ab") as handle:
        handle.write(b'{"se')

    def refuse(target: object, length: int) -> None:
        del target, length
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(os, "truncate", refuse)
    with pytest.raises(SuiteRunnerError, match="cut-off last line") as caught:
        Checkpoint(_plan(), path)
    assert "writable" in caught.value.fix
    assert path.read_bytes().endswith(b'{"se')  # nothing was lost or half-written


# Progress -------------------------------------------------------------------------------------------


def test_force_color_on_a_pipe_prints_lines_not_a_live_bar() -> None:
    pipe = io.StringIO()
    console = make_console(pipe, env={"FORCE_COLOR": "1"})
    assert console.is_terminal  # FORCE_COLOR makes Rich style the stream ...
    assert not live_bar(console)  # ... but a pipe never gets cursor moves.

    _runner(console=console, progress=True).run(_suite(2), _hold())

    text = pipe.getvalue()
    assert "\x1b[?25" not in text
    assert "\r" not in text
    assert "\n0." not in text  # a log line is never hard-wrapped at the console width
    assert "failed" in text
    assert "\u00a0steps" in text
    assert "Wilson interval" in text


def test_a_terminal_bar_names_its_counts_and_finishes_in_the_semantic_colour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    tty = _Tty()
    console = Console(
        file=tty,
        force_terminal=True,
        no_color=False,
        color_system="truecolor",
        width=100,
        theme=THEME,
        highlight=False,
    )
    assert live_bar(console)
    view = RunProgress(
        console, enabled=True, total=2, completed=0, successes=0, suite_id="nominal", task="reach", workers=1
    )
    with view:
        view.episode(_record(0))
        view.episode(EpisodeRecord(seed=1, success=True, stage_reached="hold", steps=2))
        live = view._progress
        assert live is not None
        live.refresh()

    text = tty.getvalue()
    assert "2/2" in text
    assert "\u00a01 succeeded" in text
    assert "\u00a01 failed" in text
    assert _RICH_FINISHED_RGB not in text
    assert "\x1b[32m" in text  # the semantic `success` green, which a terminal theme can remap
    assert "\x1b[?25l" in text  # a real terminal does get the live bar


def test_no_color_or_a_dumb_terminal_turns_the_bar_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    assert live_bar(Console(file=_Tty(), force_terminal=True, no_color=False, theme=THEME))
    assert not live_bar(Console(file=_Tty(), force_terminal=True, no_color=True, theme=THEME))
    monkeypatch.setenv("TERM", "dumb")
    assert not live_bar(Console(file=_Tty(), force_terminal=True, no_color=False, theme=THEME))
    assert not live_bar(Console(file=io.StringIO(), force_terminal=False, theme=THEME))


@pytest.mark.parametrize(("columns", "width"), [(20, 10), (40, 10), (80, 20), (120, 30), (400, 40)])
def test_the_bar_fits_the_terminal(columns: int, width: int) -> None:
    assert bar_width(columns) == width


# Worker invariance under perturbations ------------------------------------------------------------


def _stepping_replay(seeds: range, length: int) -> ReplayAdapter:
    """A different joint target every step and every seed, so held or leaked actions change the run."""
    episodes: dict[int, np.ndarray[tuple[int, ...], np.dtype[np.float32]]] = {}
    for seed in seeds:
        ramp = np.linspace(0.0, 6.0 + seed, length, dtype=np.float32)[:, None]
        episodes[seed] = (_HOME[None, :] + ramp * np.float32(1.0)).astype(np.float32)
        episodes[seed][:, 5] = _HOME[5]
    return ReplayAdapter(episodes, ref="ramp", pad="error")


@pytest.mark.parametrize(
    "perturbation",
    [PerturbationSpec(family="action_noise", severity=3), PerturbationSpec(family="latency", severity=3)],
    ids=["action_noise", "latency"],
)
def test_perturbed_runs_match_across_worker_counts(perturbation: PerturbationSpec) -> None:
    length = 6
    suite = _suite(4, perturbation=perturbation)
    one = _runner(length, workers=1).run(suite, _stepping_replay(range(4), length))
    two = _runner(length, workers=2).run(suite, _stepping_replay(range(4), length))
    clean = _runner(length, workers=1).run(_suite(4), _stepping_replay(range(4), length))

    assert one.result is not None
    assert two.result is not None
    assert one.result.model_dump(mode="json") == two.result.model_dump(mode="json")
    # The perturbation really acted, so a reset leak between a worker's episodes would show.
    assert [e.model_dump() for e in one.episodes] != [e.model_dump() for e in clean.episodes]


# Which errors stop a suite --------------------------------------------------------------------------


def test_an_environment_error_in_step_stops_the_suite(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_step(self: BenchtopEnv, action: object) -> object:
        del self, action
        raise ValueError("task metric clash")

    monkeypatch.setattr(BenchtopEnv, "step", broken_step)
    with pytest.raises(SuiteRunnerError, match="task metric clash"):
        _runner().run(_suite(2), _hold())


def test_a_suite_runner_error_from_a_policy_is_not_recorded_as_a_failed_episode() -> None:
    def misconfigured(
        obs: Mapping[str, object], info: Mapping[str, object]
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
        del obs, info
        raise SuiteRunnerError("bad setup", cause="The test asked for it.", fix="None needed.")

    with pytest.raises(SuiteRunnerError, match="bad setup"):
        _runner().run(_suite(2), CallableAdapter.from_callable(misconfigured, ref="misconfigured"))


def test_a_failing_close_does_not_hide_the_episode_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Fragile:
        def act(
            self, obs: Mapping[str, object], info: Mapping[str, object]
        ) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
            return hold_position(obs, info)

        def close(self) -> None:
            raise RuntimeError("close failed")

    def broken_step(self: BenchtopEnv, action: object) -> object:
        del self, action
        raise ValueError("the real error")

    monkeypatch.setattr(BenchtopEnv, "step", broken_step)
    adapter = CallableAdapter.from_callable(Fragile(), ref="fragile")
    with (
        caplog.at_level(logging.WARNING, logger="benchtop_grade.runner"),
        pytest.raises(SuiteRunnerError, match="the real error"),
    ):
        _runner().run(_suite(1), adapter)
    assert "also failed" in caplog.text


def test_a_failing_close_after_a_clean_run_keeps_the_result(caplog: pytest.LogCaptureFixture) -> None:
    class Fragile:
        def act(
            self, obs: Mapping[str, object], info: Mapping[str, object]
        ) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
            return hold_position(obs, info)

        def close(self) -> None:
            raise RuntimeError("close failed")

    with caplog.at_level(logging.WARNING, logger="benchtop_grade.runner"):
        run = _runner().run(_suite(1), CallableAdapter.from_callable(Fragile(), ref="fragile"))
    assert run.complete
    assert "close failed" in caplog.text


# A corrupt replay never plays a default ------------------------------------------------------------


@pytest.mark.parametrize(
    "state",
    [
        {"ref": "r", "pad": "loop", "episodes": {}},
        {"ref": None, "pad": "hold", "episodes": {}},
        {"ref": "r", "pad": "hold", "episodes": []},
        {"ref": "r", "pad": "hold"},
    ],
)
def test_a_corrupt_replay_pickle_is_refused(state: dict[str, object]) -> None:
    adapter = ReplayAdapter.__new__(ReplayAdapter)
    with pytest.raises(SuiteRunnerError, match="cannot play"):
        adapter.__setstate__(state)
    good = ReplayAdapter({0: _HOME.reshape(1, 6)}, ref="r")
    restored = pickle.loads(pickle.dumps(good))  # noqa: S301 (our own adapter)
    assert restored.describe("reach") == ("replay", "r")


def test_checkpoint_repair_does_not_touch_a_clean_file(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    Checkpoint(_plan(), path).append(_record(0))
    before = path.stat()
    Checkpoint(_plan(), path)
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
