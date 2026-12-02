# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What `benchtop envs expert-report` found: an expert's episodes on a run of seeds, and their summary.

The report answers the questions a demonstration dataset depends on: how often the expert succeeds (with a
Wilson interval), which seeds fail and how far they got (the stage funnel), how the metrics are spread and,
for `obstacle_place`, whether the two routes are balanced and every episode took the route it drew. Videos of
chosen seeds replay the same episode with cameras on: physics never reads the cameras, so a replayed seed
ends the same way (`EpisodeVideo.matches` checks it).

This module is the data and its pure summaries. `benchtop_lab.envs.expert_run` runs the episodes and writes
the videos; `benchtop_lab.envs.expert_present` prints the report.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["REPORT_SCHEMA", "ExpertEpisode", "ExpertReport", "MetricSpread", "Outcome"]

REPORT_SCHEMA: Final[str] = "benchtop-expert-report/1"
"""Identifies the JSON layout `ExpertReport.to_json` writes; bumped when a field changes meaning."""

type Outcome = Literal["success", "failure", "expert_error"]

_ENV_METRICS: Final[frozenset[str]] = frozenset({"success", "stage_reached", "time_to_success", "route"})
"""Metrics that are not spreads: the outcome itself, the stage index and the categorical route."""


@dataclass(frozen=True, slots=True)
class ExpertEpisode:
    """One episode of the expert.

    Attributes:
        seed: Episode seed; `benchtop envs expert-report <task> --seed <seed> --episodes 1` replays it.
        outcome: `success`, `failure` (time ran out) or `expert_error` (the expert could not plan).
        steps: Control steps taken.
        stage: The last stage reached (`""` for none).
        metrics: The environment's metrics after the last step.
        planned_route: The route the expert drew (`obstacle_place`), else `None`.
        route: The route the cube took (`obstacle_place`), else `None`.
        error: The expert's error message for `expert_error`, else `None`.
    """

    seed: int
    outcome: Outcome
    steps: int
    stage: str
    metrics: Mapping[str, float] = field(default_factory=dict)
    planned_route: str | None = None
    route: str | None = None
    error: str | None = None

    @property
    def success(self) -> bool:
        """Whether the episode ended in success."""
        return self.outcome == "success"

    def to_json(self) -> dict[str, Any]:
        """A JSON-ready dict."""
        return {
            "seed": self.seed,
            "outcome": self.outcome,
            "steps": self.steps,
            "stage": self.stage or None,
            "planned_route": self.planned_route,
            "route": self.route,
            "metrics": {name: _finite(value) for name, value in sorted(self.metrics.items())},
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class MetricSpread:
    """How one metric is spread over the episodes.

    Attributes:
        name: Metric name (`info["metrics"]`).
        median: Median over the episodes.
        p90: 90th percentile (linear interpolation).
        maximum: Largest value.
        count: Episodes with a finite value.
    """

    name: str
    median: float
    p90: float
    maximum: float
    count: int


@dataclass(frozen=True, slots=True)
class ExpertReport:
    """The expert's episodes on one task, region and run of seeds, and what they add up to.

    Attributes:
        task: Task name.
        region: `in_distribution` or `extrapolation`.
        fps: Control rate.
        episode_length: The task's time limit, control steps.
        stages: The task's stages, in order.
        episodes: Every episode, in seed order.
    """

    task: str
    region: str
    fps: int
    episode_length: int
    stages: tuple[str, ...]
    episodes: tuple[ExpertEpisode, ...]

    @property
    def successes(self) -> int:
        """Episodes that ended in success."""
        return sum(episode.success for episode in self.episodes)

    @property
    def failures(self) -> tuple[ExpertEpisode, ...]:
        """Episodes that did not succeed, in seed order."""
        return tuple(episode for episode in self.episodes if not episode.success)

    @property
    def seeds(self) -> tuple[int, ...]:
        """The seeds, in order."""
        return tuple(episode.seed for episode in self.episodes)

    def funnel(self) -> list[tuple[str, int]]:
        """How many episodes reached each stage (a stage counts only after the ones before it)."""
        reached = Counter(episode.stage for episode in self.episodes)
        out: list[tuple[str, int]] = []
        remaining = len(self.episodes) - reached.get("", 0)
        for stage in self.stages:
            out.append((stage, remaining))
            remaining -= reached.get(stage, 0)
        return out

    def routes(self) -> dict[str, int] | None:
        """Episodes per route taken (`left`, `right`, `none`), or `None` for a task without routes."""
        if not any(episode.route is not None for episode in self.episodes):
            return None
        counts = Counter(episode.route for episode in self.episodes if episode.route is not None)
        return {name: counts.get(name, 0) for name in ("left", "right", "none")}

    def planned_routes(self) -> dict[str, int] | None:
        """Episodes per route the expert drew, or `None` when the expert draws no route."""
        if not any(episode.planned_route for episode in self.episodes):
            return None
        counts = Counter(episode.planned_route for episode in self.episodes if episode.planned_route)
        return {name: counts.get(name, 0) for name in ("left", "right")}

    def off_route(self) -> tuple[ExpertEpisode, ...]:
        """Episodes whose cube did not take the route the expert drew."""
        return tuple(
            episode
            for episode in self.episodes
            if episode.planned_route
            and episode.outcome != "expert_error"
            and episode.route != episode.planned_route
        )

    def spreads(self) -> list[MetricSpread]:
        """Median, 90th percentile and maximum of every numeric metric, plus the episode length in seconds."""
        names = sorted({name for episode in self.episodes for name in episode.metrics} - _ENV_METRICS)
        columns: dict[str, list[float]] = {
            "episode_s": [episode.steps / self.fps for episode in self.episodes]
        }
        for name in names:
            columns[name] = [episode.metrics[name] for episode in self.episodes if name in episode.metrics]
        out = []
        for name, raw in columns.items():
            values = [value for value in raw if math.isfinite(value)]
            if values:
                p90 = float(np.percentile(values, 90))
                out.append(MetricSpread(name, statistics.median(values), p90, max(values), len(values)))
        return out

    def to_json(self) -> dict[str, Any]:
        """A JSON-ready dict: settings, the summary and every episode."""
        from benchtop_core.stats import wilson_interval  # noqa: PLC0415

        trials = len(self.episodes)
        interval = wilson_interval(self.successes, trials) if trials else None
        return {
            "schema": REPORT_SCHEMA,
            "task": self.task,
            "region": self.region,
            "fps": self.fps,
            "episode_length": self.episode_length,
            "seeds": {"first": self.seeds[0], "count": trials} if trials else {"first": None, "count": 0},
            "summary": {
                "episodes": trials,
                "successes": self.successes,
                "success_rate": self.successes / trials if trials else None,
                "interval_95": [interval.low, interval.high] if interval else None,
                "failure_seeds": [episode.seed for episode in self.failures],
                "funnel": dict(self.funnel()),
                "routes": self.routes(),
                "planned_routes": self.planned_routes(),
                "off_route_seeds": [episode.seed for episode in self.off_route()],
                "metrics": {
                    spread.name: {
                        "median": _finite(spread.median),
                        "p90": _finite(spread.p90),
                        "max": _finite(spread.maximum),
                        "count": spread.count,
                    }
                    for spread in self.spreads()
                },
            },
            "episodes": [episode.to_json() for episode in self.episodes],
        }


def _finite(value: float) -> float | None:
    """JSON has no NaN or infinity: those become `null`."""
    return float(value) if math.isfinite(value) else None
