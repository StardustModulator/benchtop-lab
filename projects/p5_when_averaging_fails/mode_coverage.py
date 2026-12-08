# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Read a P5 `results.json` and print each policy's mode coverage and contact with the wall.

The report card grades mode coverage with one number per route; this tool shows the whole picture behind it,
for every graded policy, on one suite:

- **success**: how many episodes succeeded, with the 95 % Wilson interval;
- **routes**: which way around the wall the successful episodes went, and each route's share of them with
  its interval. *Mode coverage* is P5's Merit rule: both routes used, each between 25 % and 75 % of the
  successes (the grader's `route_share`, compared on the point estimate);
- **failed episodes by route**: a failure with route `none` never got the cube around either end;
- **touched the wall**: the share of episodes with at least one control step in contact with the wall,
  and how long the contact lasted;
- with two or more policies, the difference in that share between the first and each other policy, with
  Newcombe's interval: a difference is real only when the interval excludes zero.

From the project folder:

    uv run python mode_coverage.py outputs/benchtop/grade/<run>/results.json
    uv run python mode_coverage.py outputs/benchtop/grade/<run>/results.json --suite nominal
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from benchtop_core.errors import BenchtopError
from benchtop_core.stats.intervals import Interval, newcombe_interval, wilson_interval
from benchtop_grade.documents import load_results

if TYPE_CHECKING:
    from collections.abc import Sequence

    from benchtop_grade.models import EpisodeRecord, Results

ROUTES = ("left", "right")
BAND = (0.25, 0.75)
"""P5's Merit band: each route's share of the successful episodes must lie in it (inclusive)."""


@dataclass(frozen=True)
class ModeCoverage:
    """What one policy did on one suite of `obstacle_place`.

    Attributes:
        policy: The policy's name in the rubric.
        suite: The suite's id.
        episodes: Episodes graded.
        successes: Successful episodes.
        routes: Successful episodes per route (`left`, `right`).
        failed_routes: Failed episodes per route (`left`, `right`, `none`).
        touched: Episodes with at least one step in contact with the wall.
        contact_steps: Steps in contact with the wall, one entry per episode that touched it.
    """

    policy: str
    suite: str
    episodes: int
    successes: int
    routes: dict[str, int]
    failed_routes: dict[str, int]
    touched: int
    contact_steps: tuple[int, ...]

    def share(self, route: str) -> float | None:
        """The share of successful episodes that took `route`, or `None` without a success."""
        return self.routes[route] / self.successes if self.successes else None

    def share_interval(self, route: str) -> Interval | None:
        """The 95 % Wilson interval of `share(route)`, or `None` without a success."""
        return wilson_interval(self.routes[route], self.successes) if self.successes else None

    @property
    def covered(self) -> bool:
        """P5's Merit rule: both routes used, each share of the successes inside `BAND`."""
        shares = [self.share(route) for route in ROUTES]
        return all(s is not None and BAND[0] <= s <= BAND[1] for s in shares)


def coverage(policy: str, suite: str, episodes: Sequence[EpisodeRecord]) -> ModeCoverage:
    """Summarise one policy's episodes of one suite.

    Raises:
        ValueError: There are no episodes, or an episode has no route (not an `obstacle_place` result).
    """
    if not episodes:
        raise ValueError(f"{policy}/{suite} has no episodes.")
    routes = dict.fromkeys(ROUTES, 0)
    failed = dict.fromkeys((*ROUTES, "none"), 0)
    contact: list[int] = []
    for episode in episodes:
        route = episode.metrics.route
        if route is None:
            raise ValueError(
                f"{policy}/{suite}: episode of seed {episode.seed} has no route. mode_coverage.py reads "
                "results of obstacle_place; grade with P5's rubric.yaml or practice.yaml."
            )
        if episode.success and route not in routes:
            raise ValueError(
                f"{policy}/{suite}: the successful episode of seed {episode.seed} has route {route!r}; a "
                f"success goes around the wall ({' or '.join(ROUTES)}). Grade again with P5's rubric.yaml or "
                "practice.yaml, or check that results.json was not edited by hand."
            )
        if route not in failed:
            raise ValueError(
                f"{policy}/{suite}: episode of seed {episode.seed} has route {route!r}, not one of "
                f"{', '.join(failed)}. Grade again with P5's rubric.yaml or practice.yaml."
            )
        (routes if episode.success else failed)[route] += 1
        steps = episode.metrics.collisions_with_obstacle or 0
        if steps > 0:
            contact.append(steps)
    return ModeCoverage(
        policy=policy,
        suite=suite,
        episodes=len(episodes),
        successes=sum(routes.values()),
        routes=routes,
        failed_routes=failed,
        touched=len(contact),
        contact_steps=tuple(contact),
    )


def from_results(results: Results, suite: str | None = None) -> list[ModeCoverage]:
    """Every policy's coverage of `suite` (default: the first suite of the first policy).

    Raises:
        ValueError: No policy was graded on `suite`.
    """
    if not results.policies:
        raise ValueError("results.json has no graded policy.")
    graded = [run.suite_id for record in results.policies for run in record.suites]
    if not graded:
        raise ValueError("results.json has no graded suite.")
    wanted = suite or graded[0]
    found = [
        coverage(record.id, run.suite_id, run.episodes)
        for record in results.policies
        for run in record.suites
        if run.suite_id == wanted
    ]
    if not found:
        known = sorted(set(graded))
        raise ValueError(
            f"No policy was graded on suite {wanted!r}. Suites in this file: {', '.join(known)}."
        )
    return found


def _rate(count: int, total: int) -> str:
    interval = wilson_interval(count, total)
    return f"{count}/{total}  {count / total:.2f} [{interval.low:.2f}, {interval.high:.2f}]"


def format_coverage(item: ModeCoverage) -> list[str]:
    """The lines describing one policy."""
    lines = [f"{item.policy} · {item.episodes} episodes of {item.suite}"]
    lines.append(f"  success            {_rate(item.successes, item.episodes)}")
    if item.successes:
        lines.append("  successes by route " + " · ".join(f"{r} {item.routes[r]}" for r in ROUTES))
        for route in ROUTES:
            share, interval = (
                item.routes[route] / item.successes,
                wilson_interval(item.routes[route], item.successes),
            )
            lines.append(f"  {route + ' share':<18} {share:.2f} [{interval.low:.2f}, {interval.high:.2f}]")
    failures = item.episodes - item.successes
    if failures:
        by_route = " · ".join(f"{r} {n}" for r, n in item.failed_routes.items() if n)
        lines.append(f"  failures by route  {by_route}")
    lines.append(f"  touched the wall   {_rate(item.touched, item.episodes)}")
    if item.contact_steps:
        steps = item.contact_steps
        lines.append(
            f"  steps on the wall  median {statistics.median(steps):g} · most {max(steps)} "
            "(episodes that touched it)"
        )
    low, high = (round(100 * b) for b in BAND)
    if not item.successes:
        verdict = "not measured: no successful episode to take a route"
    elif item.covered:
        verdict = f"met: both routes used, each between {low} % and {high} % of the successes"
    else:
        verdict = f"not met: a route has less than {low} % (or more than {high} %) of the successes"
    lines.append(f"  mode coverage      {verdict}")
    return lines


def format_report(items: Sequence[ModeCoverage]) -> str:
    """The whole report: one block per policy, then the wall-contact differences."""
    blocks = ["\n".join(format_coverage(item)) for item in items]
    first = items[0]
    for other in items[1:]:
        diff = newcombe_interval(first.touched, first.episodes, other.touched, other.episodes)
        rate = first.touched / first.episodes - other.touched / other.episodes
        verdict = "a real difference" if diff.excludes_zero() else "could be noise (the interval includes 0)"
        blocks.append(
            f"touched the wall, {first.policy} − {other.policy}: {rate:+.2f} "
            f"[{diff.low:+.2f}, {diff.high:+.2f}], {verdict}"
        )
    return "\n\n".join(blocks) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Print the report for a results.json; exit 1 with a hint when the file cannot be read."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("results", type=Path, help="A results.json written by benchtop grade.")
    parser.add_argument("--suite", help="Suite to read (default: the first one graded).")
    args = parser.parse_args(argv)
    try:
        items = from_results(load_results(args.results), args.suite)
    except (BenchtopError, ValueError) as error:
        print(f"mode_coverage.py: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(format_report(items))
    return 0


if __name__ == "__main__":
    sys.exit(main())
