# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Spike B (CPU training budget): pure helpers, plus one slow end-to-end `lerobot-train` run."""

from __future__ import annotations

import importlib.util
import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from spikes import spike_b_cpu_training as spike

if TYPE_CHECKING:
    from pathlib import Path

LINE = (
    "INFO 2026-11-30 22:01:02 lerobot_train.py:894 step:50 smpl:400 ep:1 epch:0.03 loss:3.512 grdn:41.200 "
    "lr:1.0e-05 data_s:0.004 prep_s:0.001 updt_s:0.480 step_s:0.486 smp/s:16"
)


def _window(step: float, step_s: float) -> spike.LogWindow:
    return spike.LogWindow(step=step, step_s=step_s, updt_s=step_s, data_s=0.0, loss=None)


def test_parse_log_line_reads_lerobot_metrics() -> None:
    w = spike.parse_log_line(LINE)
    assert w == spike.LogWindow(step=50, step_s=0.486, updt_s=0.480, data_s=0.004, loss=3.512)


def test_parse_log_line_expands_big_number_suffix() -> None:
    w = spike.parse_log_line("step:2K smpl:16K data_s:0.010 updt_s:0.200 step_s:0.210")
    assert w is not None
    assert w.step == 2000


@pytest.mark.parametrize(
    "line",
    [
        "",
        "INFO Creating dataset",
        "step:50 smpl:400 loss:3.5",  # no timings
        "step:50 data_s:0.004 updt_s:0.480",  # step_s missing
        "step:50 data_s:0.004 updt_s:abc step_s:0.486",  # malformed number
        "step:50 data_s:-0.004 updt_s:0.480 step_s:0.486",  # negative timing
        "cfg.steps=200 (200)",
    ],
)
def test_parse_log_line_rejects_non_metric_and_malformed_lines(line: str) -> None:
    assert spike.parse_log_line(line) is None


def test_steady_time_skips_warmup_windows() -> None:
    windows = [_window(25, 3.0), _window(50, 0.6), _window(75, 0.5), _window(100, 0.5)]
    assert spike.steady_time(windows, log_freq=25, warmup_steps=50, stat="mean") == pytest.approx(0.5)
    assert spike.steady_time(windows, log_freq=25, warmup_steps=0, stat="mean") == pytest.approx(4.6 / 4)


def test_steady_time_median_resists_contention_spikes() -> None:
    windows = [_window(25, 0.5), _window(50, 0.5), _window(75, 9.0), _window(100, 0.4), _window(125, 0.6)]
    assert spike.steady_time(windows, log_freq=25, warmup_steps=0) == pytest.approx(0.5)
    assert spike.steady_time(windows, log_freq=25, warmup_steps=0, stat="min") == pytest.approx(0.4)
    assert spike.steady_time(windows, log_freq=25, warmup_steps=0, stat="mean") == pytest.approx(2.2)
    assert spike.steady_time(windows, log_freq=25, warmup_steps=0, field="data_s") == 0.0
    with pytest.raises(ValueError, match="stat must be"):
        spike.steady_time(windows, log_freq=25, warmup_steps=0, stat="p90")


def test_steady_time_falls_back_to_all_windows_and_rejects_empty() -> None:
    windows = [_window(1, 2.0), _window(2, 1.0)]
    assert spike.steady_time(windows, log_freq=1, warmup_steps=10, stat="mean") == pytest.approx(1.5)
    with pytest.raises(ValueError, match="No `step"):
        spike.steady_time([], log_freq=25, warmup_steps=50)


def test_extrapolation_arithmetic() -> None:
    minutes = spike.extrapolate_minutes(0.5, 30.0, (10_000, 100_000))
    assert minutes == {10_000: pytest.approx(5030 / 60), 100_000: pytest.approx(50030 / 60)}
    assert spike.max_steps_in_budget(0.5, 30.0, 45.0) == 5340
    assert spike.max_steps_in_budget(0.5, 3000.0, 45.0) == 0
    assert spike.max_steps_in_budget(0.0, 30.0, 45.0) == 0


def test_decide_go_when_default_fits() -> None:
    v = spike.decide({"act_default": 40.0, "act_small": 10.0}, "20000 steps x batch 8", 45.0)
    assert v.status == "GO"
    assert v.options == ()


def test_decide_names_the_largest_smaller_variant_that_fits() -> None:
    minutes = {"act_default": 160.0, "act_small": 50.0, "act_tiny": 44.9}
    v = spike.decide(minutes, "20000 steps x batch 8", 45.0)
    assert v.status == "GO_WITH_SMALLER_ACT"
    assert v.reason.startswith("20000 steps x batch 8: act_tiny fits")
    assert "act_default 160.0" in v.reason
    assert spike.decide({**minutes, "act_small": 45.0}, "r", 45.0).reason.startswith("r: act_small fits")


def test_decide_no_go_lists_options_and_handles_missing_variants() -> None:
    v = spike.decide({"act_default": 160.0}, "20000 steps x batch 8", 45.0)
    assert v.status == "NO_GO"
    assert any("GPU" in o for o in v.options)
    assert spike.decide({"act_default": 46.0, "act_small": 45.01}, "r", 45.0).status == "NO_GO"
    assert spike.decide({}, "r", 45.0).status == "NO_GO"


def test_train_argv_disables_uploads_tracking_eval_and_checkpoints(tmp_path: Path) -> None:
    argv = spike.build_train_argv(
        ["lerobot-train"], tmp_path / "ds", tmp_path / "out", steps=200, batch_size=8, num_workers=2,
        log_freq=25, extra=spike.VARIANTS["act_small"],
    )  # fmt: skip
    hub_key = "push" + "_to_hub"
    hub_flags = [a for a in argv if hub_key in a]
    assert hub_flags == ["--policy." + hub_key + "=false"]
    assert not any("wandb" in a for a in argv)
    for flag in (
        "--trackio.enable=false",
        "--save_checkpoint=false",
        "--env_eval_freq=0",
        "--policy.device=cpu",
    ):
        assert flag in argv
    assert "--policy.type=act" in argv
    assert f"--dataset.root={tmp_path / 'ds'}" in argv
    assert argv[-3:] == list(spike.VARIANTS["act_small"])


def test_synthetic_episode_shapes_dtypes_and_plausibility() -> None:
    ep = spike.synthetic_episode(np.random.default_rng(3), 300)
    assert ep.state.shape == ep.action.shape == (300, 6)
    assert ep.env_state.shape == (300, spike.ENV_STATE_DIM)
    assert {ep.state.dtype, ep.action.dtype, ep.env_state.dtype} == {np.dtype(np.float32)}
    assert np.all(np.isfinite(ep.state))
    assert np.all(np.isfinite(ep.env_state))
    assert np.max(np.abs(np.diff(ep.action[:, :5], axis=0))) < 5.0  # smooth: < 5 degrees per frame
    assert ep.action[:, 5].min() == pytest.approx(5.0)  # gripper closes on the cube ...
    assert ep.action[:, 5].max() == pytest.approx(60.0)  # ... and opens again
    held = ep.state[:, 5] >= 25.0 - 0.5
    assert held.sum() > 0.2 * 300  # the measured gripper stalls on the cube while it is held
    quats = ep.env_state[:, [3, 4, 5, 6, 10, 11, 12, 13]].reshape(300, 2, 4)
    np.testing.assert_allclose(np.linalg.norm(quats, axis=-1), 1.0, atol=1e-5)
    assert not np.allclose(ep.env_state[0, :3], ep.env_state[-1, :3])  # the cube was carried


def test_synthetic_episode_is_deterministic_by_seed() -> None:
    a = spike.synthetic_episode(np.random.default_rng(7), 120)
    b = spike.synthetic_episode(np.random.default_rng(7), 120)
    c = spike.synthetic_episode(np.random.default_rng(8), 120)
    np.testing.assert_array_equal(a.action, b.action)
    np.testing.assert_array_equal(a.env_state, b.env_state)
    assert not np.array_equal(a.action, c.action)


def test_synthetic_episode_rejects_too_short() -> None:
    with pytest.raises(ValueError, match="at least 30 frames"):
        spike.synthetic_episode(np.random.default_rng(0), 10)


@pytest.mark.slow
@pytest.mark.skipif(
    importlib.util.find_spec("accelerate") is None,
    reason="lerobot-train needs accelerate (lerobot[training]); run under `uv run --with accelerate`",
)
def test_cli_end_to_end_tiny(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "result.json"
    args = [
        "--episodes",
        "2",
        "--frames",
        "60",
        "--steps",
        "3",
        "--variants",
        "act_default",
        "--out",
        str(out),
    ]
    assert spike.main(args) == 0
    result = json.loads(out.read_text())
    run = result["runs"][0]
    assert run["steady_step_s"] > 0
    assert math.isfinite(run["steady_step_s"])
    assert run["wall_s"] > 0
    assert len(run["windows"]) == 3
    assert result["verdict"]["status"] in {"GO", "GO_WITH_SMALLER_ACT", "NO_GO"}
    assert "verdict:" in capsys.readouterr().out
