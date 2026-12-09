# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Draw the two figures of the P2 lesson as self-contained SVG files, light and dark in one file.

* `coverage.svg` (chapter 4): the cube's start positions of the expert's first 3, 25 and 100 `pick_place`
  episodes over D11's 3 × 3 grid of the training region, seen from above, from `reference/runs.json`.
* `averaging.svg` (chapter 4 and the averaging primer): every episode's `shoulder_pan` command in
  `benchtop data broken mixed-strategies`, the two groups D10 finds, and the mean and median of all twenty.

Both are deterministic, so a test redraws them and compares. Run `uv run python tools/p2_figures.py` after a
deliberate change to the record or the drawing.
"""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

ROOT: Final = Path(__file__).resolve().parents[1]
PROJECT: Final = ROOT / "projects" / "p2_demonstrations"
RECORD: Final = PROJECT / "reference" / "runs.json"
ASSETS: Final = PROJECT / "lesson" / "assets"

_MONO: Final = '"Geist Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace'
_SANS: Final = 'Geist, "Geist Fallback", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif'
# Tokens of the ui-excellence skill: paper/charcoal roles and the Okabe–Ito series colours (light, dark).
_STYLE: Final = f"""<style>
  .bg {{ fill: #F2F1EC; }}
  .cell {{ fill: #E6E2DA; stroke: #7E7B74; stroke-width: 1; }}
  .empty {{ fill: url(#hatch); stroke: #7E7B74; stroke-width: 1; stroke-dasharray: 4 3; }}
  .hatch {{ stroke: #C5C4C0; stroke-width: 1.5; }}
  .grid {{ stroke: #C5C4C0; stroke-width: 1; }}
  .axis {{ stroke: #7E7B74; stroke-width: 1; }}
  .dot {{ fill: #0072B2; stroke: #F2F1EC; stroke-width: 0.75; }}
  .usual {{ stroke: #0072B2; }}
  .other {{ stroke: #D55E00; stroke-dasharray: 5 3; }}
  .ink {{ stroke: #1F1F1F; }}
  .thin {{ fill: none; stroke-width: 1.25; stroke-opacity: 0.9; stroke-linejoin: round; }}
  .thin.other {{ stroke-opacity: 1; }}
  .bold {{ fill: none; stroke-width: 3; stroke-linejoin: round; stroke-linecap: round; }}
  .dash {{ stroke-dasharray: 7 5; }}
  .dash2 {{ stroke-dasharray: 2 4; }}
  text {{ font-family: {_SANS}; font-size: 14px; fill: #1F1F1F;
         font-variant-numeric: tabular-nums lining-nums; }}
  .muted {{ fill: #4F4E4A; }}
  .mono {{ font-family: {_MONO}; font-size: 13px; }}
  .count {{ font-family: {_MONO}; font-size: 13px; font-weight: 600; paint-order: stroke;
           stroke: #F2F1EC; stroke-width: 3px; stroke-linejoin: round; }}
  .label {{ font-family: {_MONO}; font-size: 12px; letter-spacing: 0.08em; fill: #4F4E4A; }}
  @media (prefers-color-scheme: dark) {{
    .bg {{ fill: #1F1F1F; }}
    .cell {{ fill: #2E2D2B; stroke: #82817D; }}
    .empty {{ stroke: #82817D; }}
    .hatch, .grid {{ stroke: #393939; }}
    .axis {{ stroke: #82817D; }}
    .dot {{ fill: #56B4E9; stroke: #1F1F1F; }}
    .usual {{ stroke: #56B4E9; }}
    .other {{ stroke: #E69F00; }}
    .ink {{ stroke: #F2F1EC; }}
    .thin, .thin.other {{ stroke-opacity: 0.7; }}
    text {{ fill: #F2F1EC; }}
    .muted, .label {{ fill: #C5C4C0; }}
    .count {{ stroke: #1F1F1F; }}
  }}
</style>"""


def _f(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".") if value % 1 else str(int(value))


def _open(width: int, height: int, name: str, title: str, desc: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-labelledby="{name}-title {name}-desc">',
        f'<title id="{name}-title">{escape(title)}</title>',
        f'<desc id="{name}-desc">{escape(desc)}</desc>',
        _STYLE,
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}"/>',
    ]


# --- Coverage ---------------------------------------------------------------------------------------------

_SCALE: Final = 850.0  # pixels per metre, seen from above
_ROW: Final = 150


def _screen(radius: float, yaw_deg: float, cx: float, base_y: float) -> tuple[float, float]:
    """Table point at `radius`, `yaw_deg` to SVG: the arm points up the page, +y (left) is left."""
    yaw = math.radians(yaw_deg)
    return cx - radius * math.sin(yaw) * _SCALE, base_y - radius * math.cos(yaw) * _SCALE


def _cell_path(r0: float, r1: float, a0: float, a1: float, *, cx: float, base_y: float) -> str:
    p0 = _screen(r0, a0, cx, base_y)
    p1 = _screen(r1, a0, cx, base_y)
    p2 = _screen(r1, a1, cx, base_y)
    p3 = _screen(r0, a1, cx, base_y)
    o1, i0 = r1 * _SCALE, r0 * _SCALE
    # Increasing yaw runs right to left on the page: counter-clockwise on screen (sweep flag 0).
    return (
        f"M{p0[0]:.1f} {p0[1]:.1f} L{p1[0]:.1f} {p1[1]:.1f} A{o1:.1f} {o1:.1f} 0 0 0 {p2[0]:.1f} {p2[1]:.1f} "
        f"L{p3[0]:.1f} {p3[1]:.1f} A{i0:.1f} {i0:.1f} 0 0 1 {p0[0]:.1f} {p0[1]:.1f} Z"
    )


def coverage_svg(record: dict[str, Any]) -> str:
    """The coverage figure from the reference record's expert run."""
    expert = record["expert"]
    area = expert["area"]
    (r_min, r_max), (a_min, a_max) = area["radius"], area["yaw_deg"]
    starts = np.asarray(expert["cube_starts"], dtype=np.float64)
    radius = np.hypot(starts[:, 0], starts[:, 1])
    yaw = np.degrees(np.arctan2(starts[:, 1], starts[:, 0]))
    width = 520
    cx = 330.0
    lines: list[str] = []
    rows = [(n, expert["coverage"][n]) for n in ("3", "25", "100")]
    for index, (n, cover) in enumerate(rows):
        top = 20 + index * _ROW
        base_y = top + 18 + r_max * _SCALE  # the arm's base: off the figure, below the near edge
        lines.append(f'<text class="label" x="16" y="{top + 44}">FIRST {n} EPISODES</text>')
        lines.append(f'<text x="16" y="{top + 66}">{cover["occupied"]} of {cover["cells"]} cells</text>')
        lines.append(
            f'<text class="muted" x="16" y="{top + 86}">'
            f"coverage {cover['occupied'] / cover['cells']:.2f}</text>"
        )
        counts = cover["counts"]
        for row in range(3):
            r0 = r_min + (r_max - r_min) * row / 3
            r1 = r_min + (r_max - r_min) * (row + 1) / 3
            for col in range(3):
                a0 = a_min + (a_max - a_min) * col / 3
                a1 = a_min + (a_max - a_min) * (col + 1) / 3
                kind = "cell" if counts[row][col] else "empty"
                lines.append(f'<path class="{kind}" d="{_cell_path(r0, r1, a0, a1, cx=cx, base_y=base_y)}"/>')
        shown = int(n)
        for r, a in zip(radius[:shown], yaw[:shown], strict=True):
            x, y = _screen(float(r), float(a), cx, base_y)
            lines.append(f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="3"/>')
        for row in range(3):
            for col in range(3):
                rm = r_min + (r_max - r_min) * (row + 0.5) / 3
                am = a_min + (a_max - a_min) * (col + 0.5) / 3
                x, y = _screen(rm, am, cx, base_y)
                lines.append(
                    f'<text class="count" x="{x:.1f}" y="{y + 4.5:.1f}" text-anchor="middle">'
                    f"{counts[row][col]}</text>"
                )
    bottom = 20 + 3 * _ROW
    left = _screen(r_min, a_max, cx, 0)[0]
    right = _screen(r_min, a_min, cx, 0)[0]
    lines.append(
        f'<text class="muted" x="{cx}" y="{bottom + 22}" text-anchor="middle">↓ robot base '
        f"{round(r_min * 100)}&#160;cm below the near edge</text>"
    )
    lines.append(f'<text class="label" x="{left:.1f}" y="{bottom + 44}">LEFT</text>')
    lines.append(f'<text class="label" x="{right:.1f}" y="{bottom + 44}" text-anchor="end">RIGHT</text>')
    height = bottom + 56
    full = rows[-1][1]["counts"]
    least = min(min(row) for row in full)
    desc = (
        "The cube's start positions over the training region "
        f"(radius {_f(r_min * 100)} to {_f(r_max * 100)} cm "
        f"from the arm's base, {_f(-a_min)}° either side of straight ahead), split into 3 × 3 cells. "
        + " ".join(f"The first {n} episodes start in {c['occupied']} of 9 cells." for n, c in rows)
        + f" With 100 episodes the fullest cell holds {max(max(row) for row in full)} starts and the emptiest"
        f" {least}."
    )
    head = _open(width, height, "p2-coverage", "Where the expert's cube starts: 3, 25 and 100 episodes", desc)
    pattern = (
        '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)"><line class="hatch" x1="0" y1="0" x2="0" y2="6"/></pattern></defs>'
    )
    return "\n".join([*head, pattern, *lines, "</svg>"]) + "\n"


# --- Averaging --------------------------------------------------------------------------------------------


def averaging_paths(
    pan: dict[int, npt.NDArray[np.float64]], minority: set[int]
) -> dict[str, npt.NDArray[np.float64]]:
    """The mean of each group and the mean and median of all, from resampled `shoulder_pan` commands."""
    everyone = np.stack(list(pan.values()))
    return {
        "usual": np.mean([p for e, p in pan.items() if e not in minority], axis=0),
        "other": np.mean([p for e, p in pan.items() if e in minority], axis=0),
        "mean": everyone.mean(axis=0),
        "median": np.median(everyone, axis=0),
    }


def averaging_svg(pan: dict[int, npt.NDArray[np.float64]], minority: set[int]) -> str:
    """Every episode's `shoulder_pan` command, the two groups, and the mean and median of all twenty."""
    width, height = 520, 380
    left, right, top, bottom = 56.0, 500.0, 96.0, 330.0
    y_max = 80.0

    def point(t: float, value: float) -> tuple[float, float]:
        return left + t * (right - left), top + (y_max - value) / (2 * y_max) * (bottom - top)

    def polyline(values: npt.NDArray[np.float64], classes: str) -> str:
        ts = np.linspace(0.0, 1.0, len(values))
        coords = " ".join(
            f"{x:.1f},{y:.1f}"
            for x, y in (point(float(t), float(v)) for t, v in zip(ts, values, strict=True))
        )
        return f'<polyline class="{classes}" points="{coords}"/>'

    lines: list[str] = []
    for tick in (-60, -30, 0, 30, 60):
        _, y = point(0.0, tick)
        cls = "axis" if tick == 0 else "grid"
        lines.append(f'<line class="{cls}" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>')
        label = f"{tick:+d}°".replace("-", "−") if tick else "0°"
        lines.append(
            f'<text class="mono muted" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{label}</text>'
        )
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        x, _ = point(share, -y_max)
        anchor = "start" if share == 0 else "end" if share == 1 else "middle"
        lines.append(
            f'<text class="mono muted" x="{x:.1f}" y="{bottom + 20}" text-anchor="{anchor}">'
            f"{int(share * 100)}%</text>"
        )
    lines.append(
        f'<text class="muted" x="{(left + right) / 2}" y="{bottom + 42}" text-anchor="middle">'
        "share of the episode (each resampled to 101 points)</text>"
    )
    lines.append('<text class="label" x="16" y="24">SHOULDER_PAN COMMAND, DEGREES</text>')
    for episode, values in pan.items():
        lines.append(polyline(values, f"thin {'other' if episode in minority else 'usual'}"))
    paths = averaging_paths(pan, minority)
    lines.append(polyline(paths["mean"], "bold ink"))
    lines.append(polyline(paths["median"], "bold ink dash"))
    usual, other = len(pan) - len(minority), len(minority)
    legend = [
        (16, 44, "thin usual", f"{usual} episodes swing down"),
        (16, 66, "thin other", f"{other} episodes swing up"),
        (236, 44, "bold ink", "mean of all 20 (squared error)"),
        (236, 66, "bold ink dash", "median of all 20 (L1, as ACT)"),
    ]
    for x, y, cls, text in legend:
        style = ' style="stroke-opacity: 1; stroke-width: 2.5"' if "thin" in cls else ""
        lines.append(f'<line class="{cls}" x1="{x}" y1="{y - 5}" x2="{x + 28}" y2="{y - 5}"{style}/>')
        lines.append(f'<text x="{x + 36}" y="{y}">{escape(text)}</text>')
    swing = {name: float(values[np.argmax(np.abs(values[:60]))]) for name, values in paths.items()}
    deg = {
        name: ("+" if round(value) > 0 else "") + _f(round(value)).replace("-", "−")
        for name, value in swing.items()
    }
    desc = (
        "shoulder_pan over each of the 20 episodes of benchtop data broken mixed-strategies: "
        f"{usual} swing to about {deg['usual']}° and {other} to about {deg['other']}° before settling. "
        f"The mean of all 20 swings only to {deg['mean']}°, a path no episode took; the median "
        f"follows the majority, to {deg['median']}°."
    )
    head = _open(width, height, "p2-averaging", "Averaging two ways of swinging the shoulder", desc)
    return "\n".join([*head, *lines, "</svg>"]) + "\n"


def mixed_strategies_pan(points: int = 101) -> tuple[dict[int, npt.NDArray[np.float64]], set[int]]:
    """Resampled `shoulder_pan` commands of the `mixed-strategies` dataset and D10's minority group."""
    from benchtop_data import diagnose  # noqa: PLC0415
    from benchtop_data.broken import broken_dataset  # noqa: PLC0415

    dataset = broken_dataset("mixed-strategies").dataset
    (finding,) = diagnose(dataset, only=["D10"]).findings
    pan: dict[int, npt.NDArray[np.float64]] = {}
    for episode in dataset.episodes:
        action = episode.get("action")
        if action is None:
            msg = "the mixed-strategies dataset has no action column"
            raise RuntimeError(msg)
        pan[episode.index] = np.interp(
            np.linspace(0.0, 1.0, points), np.linspace(0.0, 1.0, len(action)), action[:, 0]
        )
    return pan, set(finding.episodes)


def figures() -> dict[str, str]:
    """Every figure, by file name under `lesson/assets/`."""
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    pan, minority = mixed_strategies_pan()
    return {"coverage.svg": coverage_svg(record), "averaging.svg": averaging_svg(pan, minority)}


def main() -> None:
    """Write the figures."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, svg in figures().items():
        (ASSETS / name).write_text(svg, encoding="utf-8")
        print(f"wrote {ASSETS / name}")


if __name__ == "__main__":
    main()
