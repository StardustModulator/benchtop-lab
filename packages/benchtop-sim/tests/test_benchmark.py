# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The throughput benchmark: smoke runs, budgets, the report table and the command line."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, ClassVar, Self

import mujoco
import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim import benchmark
from benchtop_sim.benchmark import BenchmarkReport, Measurement, run_benchmark
from benchtop_sim.benchmark.__main__ import main
from benchtop_sim.benchmark.report import format_report
from benchtop_sim.render import RenderingUnavailableError

if TYPE_CHECKING:
    from pathlib import Path

QUICK = ["--steps", "40", "--resets", "4"]
STATE_ROWS = [
    "State-only step",
    "reset(), median",
    "reset(), 95th percentile",
    "reset(), worst",
    "reset(), first",
]


def _no_gl(*args: object, **kwargs: object) -> float:
    raise RenderingUnavailableError("Could not create an offscreen OpenGL context (MUJOCO_GL=<unset>)")


def test_a_quick_state_only_run_measures_every_row() -> None:
    report = run_benchmark("reach", steps=40, resets=4, render=False)
    assert [m.name for m in report.measurements] == STATE_ROWS
    assert all(m.value is not None and m.value > 0 for m in report.measurements)
    by_name = {m.name: m for m in report.measurements}
    assert by_name["State-only step"].passed is not None
    assert by_name["reset(), median"].value <= by_name["reset(), worst"].value  # type: ignore[operator]
    assert set(report.machine) == {"python", "mujoco", "MUJOCO_GL", "cpus", "platform"}


def test_stepping_past_the_episode_length_resets_and_keeps_timing() -> None:
    assert benchmark.measure_state_steps("reach", steps=160) > 0  # reach truncates at 150 steps


def test_the_command_line_prints_a_table_and_writes_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "bench.json"
    assert main([*QUICK, "--no-render", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("Benchtop throughput benchmark · task reach · one process\n")
    assert "\x1b[" not in text  # plain text, whatever the terminal
    assert "Budget (PLAN §6.6)" in text
    assert max(len(line) for line in text.splitlines()) <= 80
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["task"] == "reach"
    assert [m["unit"] for m in document["measurements"]] == ["steps/s", "ms", "ms", "ms", "ms"]


def _fake_report(passed: bool | None, value: float | None = 1.0) -> BenchmarkReport:
    row = Measurement("State-only step", value, "steps/s", "≥ 2,000 steps/s", passed)
    return BenchmarkReport("reach", (row, Measurement("reset(), median", 1.0, "ms")))


@pytest.mark.parametrize(
    ("report", "check", "code"),
    [
        (_fake_report(True), True, 0),
        (_fake_report(False), True, 1),
        (_fake_report(False), False, 0),
        (_fake_report(None, value=None), True, 1),  # a budget that could not be measured is not met
    ],
)
def test_check_fails_unless_every_budget_is_measured_and_met(
    monkeypatch: pytest.MonkeyPatch, report: BenchmarkReport, check: bool, code: int
) -> None:
    monkeypatch.setattr(benchmark, "run_benchmark", lambda *a, **k: report)
    assert main(["--check"] if check else []) == code


def test_rendering_without_opengl_is_reported_as_skipped_and_fails_the_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(benchmark, "measure_rendered_steps", _no_gl)
    monkeypatch.setattr(benchmark, "quality_sweep", _no_gl)
    report = run_benchmark("reach", steps=20, resets=2, sizes=[(128, 128), (480, 640)], sweep=True)
    skipped = [m for m in report.measurements if m.value is None]
    assert [(m.name, m.budget) for m in skipped] == [
        ("Render, 2 cameras 128×128", "≥ 60 steps/s"),  # the budget stays visible
        ("Render, 2 cameras 640×480", None),
        ("Sweep", None),
    ]
    assert not report.budgets_met
    text = format_report(report)
    assert "• skipped" in text
    assert "skipped, no OpenGL: Could not create an offscreen OpenGL context" in text
    assert max(len(line) for line in text.splitlines()) <= 80


def test_other_render_errors_are_not_mistaken_for_missing_opengl(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> float:
        raise RuntimeError("ReachTask: found no reachable target")

    monkeypatch.setattr(benchmark, "measure_rendered_steps", broken)
    with pytest.raises(RuntimeError, match="no reachable target"):
        benchmark._render_rows("reach", [(128, 128)], 1, 0)


def test_only_the_128_px_render_has_a_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark, "measure_rendered_steps", lambda task, size, steps, seed: 61.0)
    rows = benchmark._render_rows("reach", [(128, 128), (480, 640)], 1, 0)
    assert [(m.budget, m.passed) for m in rows] == [("≥ 60 steps/s", True), (None, None)]


def test_sweep_rows_carry_one_note(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        benchmark, "quality_sweep", lambda task, size: [("MSAA, shadows", 4.0), ("no MSAA", 9.0)]
    )
    rows = benchmark._sweep_rows("reach", (128, 128))
    assert [m.name for m in rows] == ["Sweep: MSAA, shadows", "Sweep: no MSAA"]
    assert rows[0].detail == "frame pairs (front + wrist) of the scene at 128×128"
    assert rows[1].detail == ""


def test_the_table_fits_80_columns_on_a_very_fast_machine() -> None:
    # Regression: CI's faster runner measured 12,345.6 steps/s, which pushed a row to 81 columns.
    rows = (
        Measurement("State-only step", 999_999.4, "steps/s", "≥ 2,000 steps/s", passed=True),
        Measurement("reset(), median", 999.994, "ms"),
        Measurement("reset(), first", 999.994, "ms", detail="builds one-off caches; outside the budget"),
        Measurement("Render, 2 cameras 128×128", 99_999.0, "steps/s", "≥ 60 steps/s", True, detail="x"),
        Measurement("Render, 2 cameras 640×480", None, "steps/s", detail="skipped, no OpenGL: reason"),
        Measurement("Sweep", 999_999.0, "pairs/s", detail="y"),
    )
    lines = format_report(BenchmarkReport("reach", rows, {"python": "3.12.16"})).splitlines()
    assert max(len(line) for line in lines) <= 80
    assert "999,999" in lines[4]


def test_numbers_are_formatted_for_reading() -> None:
    rows = (
        Measurement("a", 12_345.65, "steps/s"),
        Measurement("b", 42.256, "ms"),
        Measurement("c", 3.14159, "ms"),
        Measurement("d", None, "ms", detail="skipped, no OpenGL: " + "a long reason " * 10),
        Measurement("e", 1.0, "steps/s", "≥ 2 steps/s", passed=False),
    )
    lines = format_report(BenchmarkReport("reach", rows)).splitlines()
    table = lines[4:9]
    assert [line.split()[1] for line in table] == ["12,346", "42.26", "3.14", "[1]", "1.0"]
    assert table[0].endswith("• no budget")
    assert table[3].endswith("• skipped")
    assert table[4].endswith("✕ misses")
    assert lines[10].startswith("[1] skipped, no OpenGL: a long reason")
    assert lines[11].startswith("    a long reason")  # footnotes wrap with a hanging indent
    assert max(len(line) for line in lines) <= 80
    # Results are right-aligned: every one ends just before the gap in front of the Unit column.
    unit = lines[3].index("Unit")
    assert all(line[unit - 3] != " " and line[unit - 2 : unit] == "  " for line in table)


@pytest.mark.parametrize("size", ["128", "axb", "0x10", "641x480", "640x481"])
def test_bad_sizes_are_rejected(size: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--sizes", size])
    assert exit_info.value.code == 2
    assert "image size" in capsys.readouterr().err


def test_sizes_accept_both_spellings() -> None:
    from benchtop_sim.benchmark.__main__ import _size

    assert _size("640x480") == (480, 640)
    assert _size("128×96") == (96, 128)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--steps", "0"], "0 is outside 1–10,000,000"),
        (["--steps", "lots"], "'lots' is not a whole number"),
        (["--seed", "-1"], "-1 is outside 0–"),
        (["--seed", str(2**63)], "is outside 0–"),
    ],
)
def test_bad_numbers_are_explained(args: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(args)
    assert message in capsys.readouterr().err


def test_an_unwritable_json_path_is_explained_before_measuring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(benchmark, "run_benchmark", lambda *a, **k: pytest.fail("measured anyway"))
    assert main(["--json", str(tmp_path / "missing" / "bench.json")]) == 2
    err = capsys.readouterr().err
    assert "does not exist" in err
    assert "Create it first or choose another --json path" in err


def test_a_failed_json_write_is_explained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(benchmark, "run_benchmark", lambda *a, **k: _fake_report(True))
    target = tmp_path / "taken"
    target.mkdir()  # a folder where the file should go
    assert main(["--json", str(target)]) == 2
    assert "could not write the JSON report" in capsys.readouterr().err


class _FakeRenderer:
    """Stands in for `mujoco.Renderer` so the timing code runs without OpenGL; records shadow flags."""

    shadow_flags: ClassVar[list[bool]] = []

    def __init__(self, model: mujoco.MjModel, height: int, width: int) -> None:
        self.height, self.width = height, width
        self.scene = mujoco.MjvScene(model, maxgeom=10)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def update_scene(self, data: mujoco.MjData, camera: str) -> None:
        del data, camera

    def render(self) -> npt.NDArray[np.uint8]:
        _FakeRenderer.shadow_flags.append(bool(self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]))
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def close(self) -> None:
        pass


def test_render_timing_and_the_sweep_with_a_stand_in_renderer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mujoco, "Renderer", _FakeRenderer)
    _FakeRenderer.shadow_flags = []
    report = run_benchmark("reach", steps=5, resets=1, render_steps=3, sizes=[(32, 32)], sweep=True)
    names = [m.name for m in report.measurements[5:]]
    assert names == [
        "Render, 2 cameras 32×32",
        "Sweep: MSAA, shadows",
        "Sweep: MSAA, no shadows",
        "Sweep: no MSAA, shadows",
        "Sweep: no MSAA, no shadows",
    ]
    assert all(m.value is not None and m.value > 0 for m in report.measurements[5:])
    # Each sweep setting renders warm-up + 30 frame pairs with its shadow flag; the env renders with defaults.
    sweep_flags = _FakeRenderer.shadow_flags[-4 * 31 * 2 :]
    assert sweep_flags == ([True] * 62 + [False] * 62) * 2


@pytest.mark.render
def test_rendered_steps_and_the_quality_sweep_run() -> None:
    assert benchmark.measure_rendered_steps("reach", (32, 32), steps=3) > 0
    sweep = benchmark.quality_sweep("reach", (32, 32), frames=1)
    assert [label for label, _ in sweep] == [
        "MSAA, shadows",
        "MSAA, no shadows",
        "no MSAA, shadows",
        "no MSAA, no shadows",
    ]
    assert all(rate > 0 for _, rate in sweep)
