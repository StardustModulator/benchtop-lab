# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure what mixing the two routes of `obstacle_place` does, and draw P5's chapter 2 figures from it.

The measurement runs the scripted stand-ins of `projects/p5_when_averaging_fails/lesson/code/blends.py` in the
simulator: `Blend(w)` sends `w` × the left-route expert's joint targets plus `1 − w` × the right-route
expert's, for eleven weights from 0 to 1 on seeds 0–9, and keeps each episode's success, route and wall
contact, plus the cube's path seen from above for seed 0 at weights 1, 0 and ½. It is CPU only and takes
about a minute. Figures are drawn from the committed record, like `tools/lesson_figures.py`: plain marks with
classes that the site's style sheet colours, so one SVG follows the light and the dark theme.

    uv run python tools/p5_lesson_figures.py --measure  # re-run the simulator, rewrite reference/blends.json
    uv run python tools/p5_lesson_figures.py            # redraw the figures from the record
    uv run python tools/p5_lesson_figures.py --check    # exit 1 if a committed figure is out of date
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

import mujoco
import numpy as np
import numpy.typing as npt

from benchtop_core.stats.intervals import wilson_interval
from benchtop_grade.report.charts import Datum, Legend, interval_chart
from benchtop_sim import BenchtopEnv, EnvConfig, ObstaclePlaceTask
from benchtop_sim.route import route_name

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_sim.route import WallFrame

ROOT: Final = Path(__file__).resolve().parent.parent
PROJECT: Final = ROOT / "projects" / "p5_when_averaging_fails"
RECORD: Final = PROJECT / "reference" / "blends.json"
FIGURES: Final = PROJECT / "lesson" / "figures"
SEEDS: Final = tuple(range(10))
WEIGHTS: Final = tuple(round(0.1 * i, 1) for i in range(11))
PATH_SEED: Final = 0
PATH_RUNS: Final = (("left", 1.0), ("right", 0.0), ("average", 0.5))
PATH_EVERY: Final = 3
"""Keep every third step of the cube's path (10 points a second), in millimetres."""

PATH_WIDTH: Final = 760
PATH_HEIGHT: Final = 540


@dataclass
class Episode:
    """One episode of a blend: outcome, route, wall contact and the cube's path in the wall's frame."""

    success: bool
    route: str
    contact_steps: int
    steps: int
    path_mm: list[list[float]] = field(default_factory=list)


class Policy(Protocol):
    """What `run_episode` needs of a stand-in from `blends.py`."""

    def reset(self, obs: Mapping[str, Any], info: Mapping[str, Any]) -> None: ...

    def act(self, obs: Mapping[str, Any], info: Mapping[str, Any]) -> npt.NDArray[np.float32]: ...


def _wall_frame(env: BenchtopEnv) -> WallFrame:
    task = env.task_def
    if not isinstance(task, ObstaclePlaceTask) or task.frame is None:  # pragma: no cover - built below
        raise TypeError("p5_lesson_figures: the environment is not a reset obstacle_place environment.")
    return task.frame


def _blends_module() -> Any:  # noqa: ANN401  (a module loaded from a file path)
    spec = importlib.util.spec_from_file_location("p5_blends", PROJECT / "lesson" / "code" / "blends.py")
    if spec is None or spec.loader is None:  # pragma: no cover - the file is part of the repository
        raise FileNotFoundError("projects/p5_when_averaging_fails/lesson/code/blends.py is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_episode(env: BenchtopEnv, policy: Policy, seed: int, *, track: bool = False) -> Episode:
    """Run `policy` (bound to `env`) for one episode of `seed` and summarise it."""
    obs, info = env.reset(seed=seed)
    policy.reset(obs, info)
    frame = _wall_frame(env)
    points: list[list[float]] = []
    steps = 0
    while True:
        if track and steps % PATH_EVERY == 0:
            u, v = frame.to_local(env.data.body("cube").xpos)[0]
            points.append([round(1000 * float(u), 1), round(1000 * float(v), 1)])
        obs, _, terminated, truncated, info = env.step(policy.act(obs, info))
        steps += 1
        if terminated or truncated:
            break
    metrics = info["metrics"]
    if track:
        u, v = frame.to_local(env.data.body("cube").xpos)[0]
        points.append([round(1000 * float(u), 1), round(1000 * float(v), 1)])
    return Episode(
        success=bool(info["is_success"]),
        route=route_name(float(metrics["route"])),
        contact_steps=int(metrics["collisions_with_obstacle"]),
        steps=steps,
        path_mm=points,
    )


def measure(seeds: tuple[int, ...] = SEEDS, weights: tuple[float, ...] = WEIGHTS) -> dict[str, Any]:
    """Run every blend weight on every seed, and the three tracked paths; return the record."""
    blends = _blends_module()
    env = BenchtopEnv(ObstaclePlaceTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        sweep = []
        for weight in weights:
            policy = blends.Blend(weight)
            policy.bind(env)
            episodes = [run_episode(env, policy, seed) for seed in seeds]
            routes = [e.route for e in episodes]
            sweep.append(
                {
                    "weight": weight,
                    "episodes": len(episodes),
                    "successes": sum(e.success for e in episodes),
                    "routes": {name: routes.count(name) for name in ("left", "right", "none")},
                    "contact_episodes": sum(e.contact_steps > 0 for e in episodes),
                    "contact_steps_mean": round(float(np.mean([e.contact_steps for e in episodes])), 1),
                    "steps_mean": round(float(np.mean([e.steps for e in episodes])), 1),
                }
            )
        paths = {}
        for name, weight in PATH_RUNS:
            policy = blends.Blend(weight)
            policy.bind(env)
            episode = run_episode(env, policy, PATH_SEED, track=True)
            paths[name] = {
                "weight": weight,
                "success": episode.success,
                "route": episode.route,
                "contact_steps": episode.contact_steps,
                "uv_mm": episode.path_mm,
            }
        env.reset(seed=PATH_SEED)
        frame = _wall_frame(env)
        goal = frame.to_local(env.data.body("goal").xpos)[0]
    finally:
        env.close()
    return {
        "schema_version": 1,
        "task": "obstacle_place",
        "made_by": "uv run python tools/p5_lesson_figures.py --measure",
        "mujoco": mujoco.__version__,
        "seeds": list(seeds),
        "sweep": sweep,
        "paths": {
            "seed": PATH_SEED,
            "every_steps": PATH_EVERY,
            "wall_half_length_mm": round(1000 * frame.half_length, 1),
            "goal_uv_mm": [round(1000 * float(goal[0]), 1), round(1000 * float(goal[1]), 1)],
            "runs": paths,
        },
    }


def _load() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(RECORD.read_text(encoding="utf-8"))
    return data


def _text(x: float, y: float, text: str, cls: str, anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}">{escape(text)}</text>'


def sweep_figure(record: dict[str, Any]) -> str:
    """Success of every blend weight on the same ten seeds, with 95% Wilson intervals."""
    data = []
    for row in record["sweep"]:
        weight, successes, episodes = float(row["weight"]), int(row["successes"]), int(row["episodes"])
        interval = wilson_interval(successes, episodes)
        label = {
            1.0: "w = 1.0 · left expert",
            0.0: "w = 0.0 · right expert",
            0.5: "w = 0.5 · the average",
        }.get(weight, f"w = {weight:.1f}")
        text = f"{successes}/{episodes} · {row['contact_episodes']} touched the wall"
        data.append(Datum(label, 0, "", successes / episodes, interval.low, interval.high, text))
    rows = {float(row["weight"]): row for row in record["sweep"]}
    failing = [w for w, row in rows.items() if row["successes"] == 0]
    span = f"{min(failing):.1f} to {max(failing):.1f}" if failing else "none"
    return interval_chart(
        "p5-sweep",
        data,
        title="Success of a blend of the two routes' commands, by weight on the left route",
        desc=(
            "Each row mixes the left-route expert's joint targets with weight w and the right-route "
            f"expert's with 1 − w, every step, on the same {len(record['seeds'])} seeds. The pure experts "
            f"(w = 1 and w = 0) succeed {rows[1.0]['successes']} and {rows[0.0]['successes']} times; "
            f"the plain average (w = 0.5) {rows[0.5]['successes']} times, touching the wall on "
            f"{rows[0.5]['contact_steps_mean']:g} steps on average. Weights from {span} never succeed."
        ),
        axis_label=f"Success rate on {len(record['seeds'])} seeds (95% interval)",
        legend=Legend(extra=(("interval", "95% Wilson interval"),)),
    )


def paths_figure(record: dict[str, Any]) -> str:
    """The cube's path seen from above, in the wall's frame, for the left, right and averaged commands."""
    paths = record["paths"]
    half = float(paths["wall_half_length_mm"])
    goal_u, goal_v = paths["goal_uv_mm"]
    runs = paths["runs"]
    # Page x is -v (the arm's left on the left), page y is -u (the far side of the wall at the top).
    scale = 2.6
    cx, cy = PATH_WIDTH / 2, 310.0  # room above the wall for the whole goal circle and its label

    def px(u: float, v: float) -> tuple[float, float]:
        return cx - scale * v, cy - scale * u

    parts: list[str] = []
    wx, wy = px(5.0, half)
    parts.append(
        f'<rect class="obstacle" x="{wx:.1f}" y="{wy:.1f}" width="{2 * half * scale:.1f}" '
        f'height="{10 * scale:.1f}"/>'
    )
    parts.append(_text(cx, cy + 4.5, "wall", "label inverse", "middle"))
    gx, gy = px(goal_u, goal_v)
    parts.append(f'<circle class="region" cx="{gx:.1f}" cy="{gy:.1f}" r="{45 * scale:.1f}"/>')
    parts.append(_text(gx, gy - 45 * scale - 8, "goal circle", "sublabel muted", "middle"))
    styles = {"left": "s0", "right": "s3 dash", "average": "s2 dot"}  # each line ≥ 3:1 on the page
    names = {"left": "left route", "right": "right route", "average": "the average"}
    for name, run in runs.items():
        points = [px(u, v) for u, v in run["uv_mm"]]
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        parts.append(f'<path class="line {styles[name]}" d="{d}"/>')
        outcome = "success" if run["success"] else f"fails, {run['contact_steps']} steps on the wall"
        label = f"{names[name]}: {outcome}"
        if name == "average":  # beside where it stopped, against the wall
            x, y = points[-1]
            parts.append(_text(x + 10, y + 18, label, "sublabel"))
        else:  # inside each route's widest point, so the two labels never meet at the goal
            x, y = (min if name == "left" else max)(points)
            anchor, dx = ("start", 12) if name == "left" else ("end", -12)
            parts.append(_text(x + dx, y + 4, label, "sublabel", anchor))
    sx, sy = px(*runs["left"]["uv_mm"][0])
    parts.append(f'<rect class="start" x="{sx - 5:.1f}" y="{sy - 5:.1f}" width="10" height="10"/>')
    parts.append(_text(sx, sy + 24, "cube starts here", "sublabel muted", "middle"))
    bar_x0, bar_y = 24.0, PATH_HEIGHT - 20.0
    parts.append(f'<path class="axis" d="M{bar_x0:.1f} {bar_y:.1f}h{50 * scale:.1f}"/>')
    parts.append(_text(bar_x0, bar_y - 8, "5 cm", "tick num"))
    parts.append(_text(PATH_WIDTH - 24, bar_y, "the arm is below the picture", "sublabel muted", "end"))
    average = runs["average"]
    title = "The cube's path from above: the left route, the right route and their average"
    desc = (
        f"Seed {paths['seed']}, seen from above with the arm at the bottom and the wall in the middle. The "
        f"left-route and right-route experts carry the cube around opposite ends of the wall into the goal "
        f"circle. Sending the average of their two commands every step drives the cube into the wall: route "
        f"{average['route']}, {average['contact_steps']} steps touching the wall, no success."
    )
    return (
        f'<svg class="chart" viewBox="0 0 {PATH_WIDTH} {PATH_HEIGHT}" role="img" '
        'aria-labelledby="p5-paths-t p5-paths-d" preserveAspectRatio="xMinYMin meet">'
        f'<title id="p5-paths-t">{escape(title)}</title><desc id="p5-paths-d">{escape(desc)}</desc>'
        + "".join(parts)
        + "</svg>"
    )


def figures(record: dict[str, Any] | None = None) -> dict[Path, str]:
    """Every P5 lesson figure: its path and its SVG markup, ending in a newline."""
    record = record if record is not None else _load()
    return {
        FIGURES / "paths.svg": paths_figure(record) + "\n",
        FIGURES / "sweep.svg": sweep_figure(record) + "\n",
    }


def stale() -> list[Path]:
    """The committed figures that are missing or differ from what the record produces."""
    return [p for p, svg in figures().items() if not p.exists() or p.read_text(encoding="utf-8") != svg]


def main(argv: list[str] | None = None) -> int:
    """Measure, draw, or with `--check` report the stale figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Exit 1 if a committed figure is out of date.")
    group.add_argument("--measure", action="store_true", help="Re-run the simulator and rewrite the record.")
    args = parser.parse_args(argv)
    if args.check:
        old = stale()
        for path in old:
            print(f"{path.relative_to(ROOT)} is out of date. Run `uv run python tools/p5_lesson_figures.py`.")
        return 1 if old else 0
    if args.measure:
        RECORD.write_text(json.dumps(measure(), indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {RECORD.relative_to(ROOT)}")
    for path, svg in figures().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(svg, encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
