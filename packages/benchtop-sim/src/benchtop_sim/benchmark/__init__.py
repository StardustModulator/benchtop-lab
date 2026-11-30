# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Throughput benchmark for Benchtop environments, measured against the PLAN §6.6 budget.

Run it on the machine you care about:

    uv run python -m benchtop_sim.benchmark
    MUJOCO_GL=egl uv run python -m benchtop_sim.benchmark --sizes 128x128 640x480 --quality-sweep
    uv run python -m benchtop_sim.benchmark --no-render --json bench.json --check

It measures, in one process:

- **state-only steps per second**: control steps with no cameras (budget ≥ 2,000);
- **`reset()` latency** in the `in_distribution` region: median, 95th percentile (budget < 20 ms) and worst,
  over seeded resets after a first one, which builds one-off caches and is reported on its own (PLAN §6.6
  excludes compile costs);
- **rendered steps per second**: control steps that render both cameras, per image size (budget ≥ 60 at
  128×128; other sizes have no budget);
- with `--quality-sweep`, frame pairs (`front` + `wrist`) per second of the task's scene with 4× MSAA on or
  off and shadows on or off, to show where rendering time goes.

Timings cover only the measured calls; generating actions and building environments are excluded. With
`--check` the command exits with status 1 when a budgeted measurement misses its budget or could not be
made (for nightly regression jobs).
"""

from __future__ import annotations

import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Final

import mujoco
import numpy as np

from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.render import RenderingUnavailableError, open_renderer
from benchtop_sim.scene import FRONT_CAMERA, WRIST_CAMERA
from benchtop_sim.tasks import make_task
from benchtop_sim.units import LEROBOT_MAX, LEROBOT_MIN

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = [
    "BenchmarkReport",
    "Measurement",
    "measure_rendered_steps",
    "measure_resets",
    "measure_state_steps",
    "quality_sweep",
    "run_benchmark",
]

STATE_STEPS_BUDGET: Final[float] = 2_000.0
RESET_P95_BUDGET_MS: Final[float] = 20.0
RENDER_BUDGET: Final[float] = 60.0
RENDER_BUDGET_SIZE: Final[tuple[int, int]] = (128, 128)
CAMERAS: Final[tuple[str, str]] = (FRONT_CAMERA, WRIST_CAMERA)


@dataclass(frozen=True, slots=True)
class Measurement:
    """One benchmark result.

    Attributes:
        name: What was measured, e.g. `"State-only step"`.
        value: The result, or `None` if it could not be measured (see `detail`).
        unit: Unit of `value`, e.g. `"steps/s"` or `"ms"`.
        budget: The PLAN §6.6 budget as text (e.g. `"≥ 2,000 steps/s"`), or `None` if there is none.
        passed: Whether the budget is met; `None` without a budget or a value.
        detail: A note for the reader: how it was measured, or why it could not be.
    """

    name: str
    value: float | None
    unit: str
    budget: str | None = None
    passed: bool | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Every measurement of one run, with the machine it ran on.

    Attributes:
        task: The task benchmarked.
        measurements: The results, in report order.
        machine: Python, MuJoCo, OpenGL backend, CPU count and platform.
    """

    task: str
    measurements: tuple[Measurement, ...]
    machine: dict[str, str] = field(default_factory=dict)

    @property
    def budgets_met(self) -> bool:
        """Whether every budgeted measurement was made and meets its budget."""
        return all(m.passed is True for m in self.measurements if m.budget is not None)

    def to_dict(self) -> dict[str, object]:
        """A JSON-ready dictionary of the report."""
        return {
            "task": self.task,
            "machine": dict(self.machine),
            "measurements": [asdict(m) for m in self.measurements],
        }


def _actions(n: int, seed: int) -> npt.NDArray[np.float32]:
    """`n` uniformly random joint targets: a policy that moves every joint every step."""
    rng = np.random.default_rng(seed)
    return rng.uniform(LEROBOT_MIN, LEROBOT_MAX, size=(n, len(LEROBOT_MIN))).astype(np.float32)


def _time_steps(env: BenchtopEnv, steps: int, seed: int) -> float:
    """Control steps per second over `steps` steps of random actions (resets are not timed)."""
    actions = _actions(steps, seed)
    env.reset(seed=seed)
    elapsed = 0.0
    for k, action in enumerate(actions):
        start = time.perf_counter()
        _, _, terminated, truncated, _ = env.step(action)
        elapsed += time.perf_counter() - start
        if terminated or truncated:
            env.reset(seed=seed + k + 1)
    return steps / elapsed


def measure_state_steps(task: str = "reach", steps: int = 3_000, seed: int = 0) -> float:
    """State-only control steps per second (no cameras) of a task's environment."""
    env = BenchtopEnv(make_task(task), EnvConfig(cameras=()))
    try:
        return _time_steps(env, steps, seed)
    finally:
        env.close()


def measure_resets(task: str = "reach", resets: int = 200, seed: int = 0) -> tuple[float, list[float]]:
    """Time `reset()` of a state-only environment in the `in_distribution` region.

    Returns:
        The first reset in milliseconds (it builds one-off caches), then each later reset's milliseconds.
    """
    env = BenchtopEnv(make_task(task), EnvConfig(cameras=()))
    times = []
    try:
        for k in range(resets + 1):
            start = time.perf_counter()
            env.reset(seed=seed + k)
            times.append((time.perf_counter() - start) * 1e3)
    finally:
        env.close()
    return times[0], times[1:]


def measure_rendered_steps(
    task: str = "reach", size: tuple[int, int] = RENDER_BUDGET_SIZE, steps: int = 60, seed: int = 0
) -> float:
    """Control steps per second when every step renders the `front` and `wrist` cameras at `size`.

    Raises:
        RenderingUnavailableError: If no offscreen OpenGL context can be created (set `MUJOCO_GL=egl`).
    """
    env = BenchtopEnv(make_task(task), EnvConfig(cameras=CAMERAS, image_size=size))
    try:
        env.reset(seed=seed)  # the first frame opens the OpenGL context; keep it out of the timing
        return _time_steps(env, steps, seed)
    finally:
        env.close()


def quality_sweep(
    task: str = "reach", size: tuple[int, int] = RENDER_BUDGET_SIZE, frames: int = 30
) -> list[tuple[str, float]]:
    """Frame pairs (`front` + `wrist`) per second of a task's scene at four render quality settings.

    Returns:
        `(setting, frame pairs per second)` for 4× MSAA on and off, each with shadows on and off.

    Raises:
        RenderingUnavailableError: If no offscreen OpenGL context can be created (set `MUJOCO_GL=egl`).
    """
    model = make_task(task).scene_spec().build()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    results = []
    for samples in (4, 0):
        model.vis.quality.offsamples = samples
        with open_renderer(model, height=size[0], width=size[1]) as renderer:
            for shadows in (True, False):
                _render_pairs(renderer, data, shadows, 1)  # warm-up
                start = time.perf_counter()
                _render_pairs(renderer, data, shadows, frames)
                rate = frames / (time.perf_counter() - start)
                label = f"{'MSAA' if samples else 'no MSAA'}, {'shadows' if shadows else 'no shadows'}"
                results.append((label, rate))
    return results


def _render_pairs(renderer: mujoco.Renderer, data: mujoco.MjData, shadows: bool, frames: int) -> None:
    for _ in range(frames):
        for camera in CAMERAS:
            renderer.update_scene(data, camera=camera)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
            renderer.render()


def size_text(size: tuple[int, int]) -> str:
    """`(height, width)` as `"W×H"`, the way image sizes are usually written."""
    return f"{size[1]}×{size[0]}"


def _skipped(error: RenderingUnavailableError) -> str:
    return f"skipped, no OpenGL: {error}"


def _render_rows(task: str, sizes: Sequence[tuple[int, int]], steps: int, seed: int) -> list[Measurement]:
    rows = []
    for size in sizes:
        name = f"Render, 2 cameras {size_text(size)}"
        budget = f"≥ {RENDER_BUDGET:,.0f} steps/s" if size == RENDER_BUDGET_SIZE else None
        try:
            rate: float | None = measure_rendered_steps(task, size, steps, seed)
            detail = ""
        except RenderingUnavailableError as error:
            rate, detail = None, _skipped(error)
        passed = None if rate is None or budget is None else rate >= RENDER_BUDGET
        rows.append(Measurement(name, rate, "steps/s", budget=budget, passed=passed, detail=detail))
    return rows


def _sweep_rows(task: str, size: tuple[int, int]) -> list[Measurement]:
    try:
        sweep = quality_sweep(task, size)
    except RenderingUnavailableError as error:
        return [Measurement("Sweep", None, "pairs/s", detail=_skipped(error))]
    note = f"frame pairs (front + wrist) of the scene at {size_text(size)}"
    return [
        Measurement(f"Sweep: {label}", rate, "pairs/s", detail=note if k == 0 else "")
        for k, (label, rate) in enumerate(sweep)
    ]


def run_benchmark(
    task: str = "reach",
    *,
    steps: int = 3_000,
    resets: int = 200,
    render_steps: int = 60,
    sizes: Sequence[tuple[int, int]] = (RENDER_BUDGET_SIZE,),
    render: bool = True,
    sweep: bool = False,
    seed: int = 0,
) -> BenchmarkReport:
    """Run every measurement and compare it with the budget.

    Args:
        task: Task name (see `benchtop_sim.tasks.TASKS`).
        steps: State-only steps to time.
        resets: Resets to time after the first.
        render_steps: Rendered steps to time per image size.
        sizes: Image sizes `(height, width)` to render at.
        render: Whether to measure rendering at all.
        sweep: Whether to add the render quality sweep (at the first size).
        seed: First episode seed; every run with the same arguments does the same work.
    """
    step_rate = measure_state_steps(task, steps, seed)
    first, later = measure_resets(task, resets, seed)
    p95 = float(np.percentile(later, 95))
    rows = [
        Measurement(
            "State-only step",
            step_rate,
            "steps/s",
            budget=f"≥ {STATE_STEPS_BUDGET:,.0f} steps/s",
            passed=step_rate >= STATE_STEPS_BUDGET,
        ),
        Measurement("reset(), median", statistics.median(later), "ms"),
        Measurement(
            "reset(), 95th percentile",
            p95,
            "ms",
            budget=f"< {RESET_P95_BUDGET_MS:.0f} ms",
            passed=p95 < RESET_P95_BUDGET_MS,
        ),
        Measurement("reset(), worst", max(later), "ms"),
        Measurement("reset(), first", first, "ms", detail="builds one-off caches; outside the budget"),
    ]
    if render:
        rows += _render_rows(task, sizes, render_steps, seed)
        if sweep:
            rows += _sweep_rows(task, sizes[0])
    return BenchmarkReport(task, tuple(rows), _machine())


def _machine() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
        "MUJOCO_GL": os.environ.get("MUJOCO_GL", "<unset>"),
        "cpus": str(os.cpu_count() or "?"),
        "platform": f"{platform.system()} {platform.machine()}",
    }
