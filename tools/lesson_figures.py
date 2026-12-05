# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Draw the lesson figures from the committed evidence records, so every figure is a measured result.

Each figure is an inline SVG built with the grader's chart module (`benchtop_grade.report.charts`): plain
marks with classes (`s0`, `grid`, `whisker`…) and no colours of their own, which the site's style sheet
maps onto the design tokens, so a figure follows the light and the dark theme. A lesson page inlines a
figure with the snippets extension, inside a `<figure class="chart-figure">` with a numbered caption.

    uv run python tools/lesson_figures.py          # rewrite the committed figures
    uv run python tools/lesson_figures.py --check  # exit 1 if a committed figure is out of date

`tests/test_lesson_figures.py` runs the check, so a changed record without regenerated figures fails CI.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from html import escape
from pathlib import Path
from typing import Any, Final

from benchtop_core.stats import Interval, newcombe_interval
from benchtop_core.stats.intervals import wilson_interval
from benchtop_grade.report.charts import Datum, Legend, interval_chart

ROOT: Final = Path(__file__).resolve().parent.parent
CALIBRATION: Final = ROOT / "baselines" / "calibration"
TRAINING: Final = ROOT / "baselines" / "training"
P3_FIGURES: Final = ROOT / "projects" / "p3_first_policy" / "lesson" / "figures"
P3_SCALING: Final = ROOT / "projects" / "p3_first_policy" / "reference" / "scaling.json"
"""The reference run of the scaling script (S48): 25, 50 and 100 demonstrations, practice-graded."""
PASS_BAR: Final = 0.30
MARGIN: Final = 0.10
"""The margin ADR-048 asks of every reference run's lower bound above the Pass bar."""

LOSS_WIDTH: Final = 760
LOSS_HEIGHT: Final = 300


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _datum(group: str, series: int, name: str, successes: int, episodes: int) -> Datum:
    interval = wilson_interval(successes, episodes)
    rate = successes / episodes
    text = f"{successes}/{episodes} · {rate:.2f} [{interval.low:.2f}, {interval.high:.2f}]"
    return Datum(group, series, name, rate, interval.low, interval.high, text)


def _nominal(run: dict[str, Any]) -> tuple[int, int]:
    (policy,) = run["policies"].values()
    suite = policy["suites"]["nominal"]
    return int(suite["successes"]), int(suite["episodes"])


def demonstrations_figure() -> str:
    """Chapter 4: the same MLP recipe on clean and noise-injected demonstrations, on the 100 exam seeds."""
    runs = _load(CALIBRATION / "p3-exam.json")["runs"]
    rows = (
        ("400 clean", "mlp_m3"),
        ("1,000 clean", "r6_mlp_abs_c30_1000"),
        ("400 with --noise 1.0", "r5_mlp_abs_c30_dart10"),
    )
    data = [_datum(label, 0, "", *_nominal(runs[key])) for label, key in rows]
    clean, more, noisy = (round(d.value * 100) for d in data)
    verdict = "beats" if data[2].value > data[1].value else "does not beat"
    overlap = "do not overlap" if data[0].high < data[2].low else "overlap"
    return interval_chart(
        "p3-demonstrations",
        data,
        title="Exam success of the same MLP recipe on three sets of demonstrations",
        desc=(
            f"Success rate on P3's 100 exam seeds with 95% Wilson intervals: {clean} of 100 after 400 clean "
            f"demonstrations, {more} after 1,000 clean ones and {noisy} after 400 noise-injected ones. "
            f"The noise-injected set {verdict} 2.5 times as many clean demonstrations, and the intervals "
            f"of the first and last rows {overlap}."
        ),
        axis_label="Success rate on 100 exam seeds (95% interval)",
        legend=Legend(extra=(("interval", "95% Wilson interval"),)),
    )


def exam_figure() -> str:
    """Chapter 6: three training seeds of the MLP recipe and ACT, on the same 100 exam seeds."""
    seeds = _load(CALIBRATION / "p3-seeds.json")["runs"]
    exam = _load(CALIBRATION / "p3-lesson.json")["exam_grade"]
    data = [
        _datum("MLP", 0, f"seed {run['training_seed']}", *_nominal(run))
        for run in sorted(seeds.values(), key=lambda run: int(run["training_seed"]))
    ]
    act = exam["policies"]["act"]["suites"]["nominal"]
    data.append(_datum("ACT", 1, "", int(act["successes"]), int(act["episodes"])))
    marks = [(PASS_BAR, "pass", "")]
    thresholds = {(d.group, d.name): marks for d in data}
    mlp = ", ".join(str(round(d.value * 100)) for d in data[:-1])
    act_successes = round(data[-1].value * 100)
    margin = min(d.low for d in data[:-1]) - PASS_BAR
    mlp_verdict = (
        f"clears the Pass bar of {PASS_BAR:.2f} by more than {MARGIN:.2f}"
        if margin > MARGIN
        else f"clears the Pass bar of {PASS_BAR:.2f}"
        if margin >= 0
        else f"does not all clear the Pass bar of {PASS_BAR:.2f}"
    )
    act_verdict = "reaches it" if data[-1].low >= PASS_BAR else "does not reach it"
    return interval_chart(
        "p3-exam",
        data,
        title="Exam success of the MLP recipe trained with three seeds, and of ACT",
        desc=(
            f"Success rate on P3's 100 exam seeds with 95% Wilson intervals. The MLP recipe trained with "
            f"seeds 1000, 2000 and 3000 succeeds {mlp} times; ACT, trained once, {act_successes} "
            f"times. Every MLP run's lower bound {mlp_verdict}; ACT's {act_verdict}."
        ),
        axis_label="Success rate on 100 exam seeds (95% interval)",
        legend=Legend(
            names=("MLP", "ACT"),
            extra=(("interval", "95% interval"), ("threshold", "Pass: lower bound ≥ 0.30")),
        ),
        thresholds=thresholds,
    )


def _text(x: float, y: float, text: str, cls: str, anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}">{escape(text)}</text>'


def loss_figure() -> str:
    """Chapter 2: the reference MLP's training loss against steps, on a logarithmic axis."""
    record = _load(TRAINING / "mlp_p3.json")
    curve = [(float(step), float(loss)) for step, loss in record["loss_curve"]]
    steps = float(record["steps"])
    bottom, top = 0.01, 0.5
    x0, x1, y0, y1 = 64.0, LOSS_WIDTH - 24.0, 36.0, LOSS_HEIGHT - 52.0

    def sx(step: float) -> float:
        return x0 + step / steps * (x1 - x0)

    def sy(loss: float) -> float:
        low, high = math.log10(bottom), math.log10(top)
        return y1 - (math.log10(loss) - low) / (high - low) * (y1 - y0)

    parts: list[str] = []
    for value in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
        y = sy(value)
        parts.append(f'<path class="grid" d="M{x0:.1f} {y:.1f}H{x1:.1f}"/>')
        parts.append(_text(x0 - 8, y + 5, f"{value:g}", "tick num", "end"))
    for step in range(0, int(steps) + 1, 5000):
        x = sx(step)
        parts.append(_text(x, y1 + 20, f"{step:,}", "tick num", "middle"))
    parts.append(f'<path class="axis" d="M{x0:.1f} {y1:.1f}H{x1:.1f}"/>')
    parts.append(_text((x0 + x1) / 2, y1 + 42, "Training step (batches of 256)", "axislabel muted", "middle"))
    parts.append(_text(x0 - 52, 14, "Loss (MSE, log scale)", "axislabel muted"))
    path = "M" + "L".join(f"{sx(step):.1f} {sy(loss):.1f}" for step, loss in curve)
    parts.append(f'<path class="line s0" d="{path}"/>')
    first, last = curve[0], curve[-1]
    for at, value in (first, last):
        parts.append(f'<circle class="mark s0" cx="{sx(at):.1f}" cy="{sy(value):.1f}" r="4.5"/>')
    parts.append(
        _text(sx(first[0]) + 10, sy(first[1]) + 4, f"{first[1]:.3f} after {first[0]:,.0f} steps", "num")
    )
    parts.append(
        _text(sx(last[0]) - 10, sy(last[1]) - 12, f"{last[1]:.3f} after {last[0]:,.0f}", "num", "end")
    )
    title = "Training loss of the reference MLP"
    desc = (
        f"Mean squared error on normalized actions, logged every 100 steps of the reference run (seed "
        f"{record['seed']}): {first[1]:.3f} after the first 100 steps, {last[1]:.3f} after {last[0]:,.0f}, "
        "falling steeply for the first thousand steps and slowly after that."
    )
    return (
        f'<svg class="chart" viewBox="0 0 {LOSS_WIDTH} {LOSS_HEIGHT}" role="img" '
        'aria-labelledby="p3-loss-t p3-loss-d" preserveAspectRatio="xMinYMin meet">'
        f'<title id="p3-loss-t">{escape(title)}</title><desc id="p3-loss-d">{escape(desc)}</desc>'
        + "".join(parts)
        + "</svg>"
    )


def _resolved(interval: Interval) -> bool:
    return not interval.low <= 0 <= interval.high


def scaling_figure() -> str:
    """Chapter 7: the reference scaling run, measured against predicted, with chapter 3's 400 point."""
    runs = _load(P3_SCALING)["runs"]
    practice = _load(CALIBRATION / "p3-lesson.json")["practice_grade"]["policies"]["mlp"]["suites"][
        "practice"
    ]
    data: list[Datum] = []
    for run in runs:
        group = f"{run['demonstrations']:,} demonstrations"
        data.append(_datum(group, 0, "measured", int(run["successes"]), int(run["episodes"])))
        predicted = int(run["prediction"]) / int(run["episodes"])
        text = f"{run['prediction']}/{run['episodes']} · {predicted:.2f}"
        data.append(Datum(group, 1, "predicted", predicted, predicted, predicted, text))
    data.append(_datum("400 (chapter 3)", 0, "", int(practice["successes"]), int(practice["episodes"])))
    points = [(f"{run['demonstrations']}", int(run["successes"]), int(run["episodes"])) for run in runs]
    points.append(("400", int(practice["successes"]), int(practice["episodes"])))
    resolved = [
        f"{a[0]} and {b[0]}"
        for index, a in enumerate(points)
        for b in points[index + 1 :]
        if not newcombe_interval(b[1], b[2], a[1], a[2]).low
        <= 0
        <= newcombe_interval(b[1], b[2], a[1], a[2]).high
    ]
    verdict = (
        "The differences resolved at 95% (Newcombe) are between " + "; ".join(resolved) + " demonstrations."
        if resolved
        else "No difference between sizes is resolved at 95% (Newcombe)."
    )
    measured = ", ".join(f"{run['successes']}" for run in runs)
    predicted_text = ", ".join(f"{run['prediction']}" for run in runs)
    sizes = ", ".join(f"{run['demonstrations']}" for run in runs)
    return interval_chart(
        "p3-scaling",
        data,
        title="Practice success of the MLP recipe at each number of demonstrations, measured and predicted",
        desc=(
            f"Success on P3's 30 practice seeds with 95% Wilson intervals. With {sizes} noise-injected "
            f"demonstrations the reference run completed {measured} of 30; the predictions written before "
            f"the runs were {predicted_text}. The 400-demonstration policy of chapters 2 and 3 completed "
            f"{practice['successes']} of 30. {verdict}"
        ),
        axis_label="Success rate on 30 practice seeds (95% interval)",
        legend=Legend(names=("measured", "predicted"), extra=(("interval", "95% Wilson interval"),)),
    )


def figures() -> dict[Path, str]:
    """Every lesson figure: its path and its SVG markup, ending in a newline."""
    return {
        P3_FIGURES / "loss.svg": loss_figure() + "\n",
        P3_FIGURES / "demonstrations.svg": demonstrations_figure() + "\n",
        P3_FIGURES / "exam.svg": exam_figure() + "\n",
        P3_FIGURES / "scaling.svg": scaling_figure() + "\n",
    }


def stale() -> list[Path]:
    """The committed figures that are missing or differ from what the records produce."""
    return [
        path
        for path, svg in figures().items()
        if not path.exists() or path.read_text(encoding="utf-8") != svg
    ]


def main(argv: list[str] | None = None) -> int:
    """Write the figures, or with `--check` report the stale ones."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--check", action="store_true", help="Exit 1 if a committed figure is out of date.")
    args = parser.parse_args(argv)
    if args.check:
        old = stale()
        for path in old:
            print(f"{path.relative_to(ROOT)} is out of date. Run `uv run python tools/lesson_figures.py`.")
        return 1 if old else 0
    for path, svg in figures().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(svg, encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
