# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Draw P8's chapter 3 figure: the real bench seen from above, to scale.

The grid comes from the mat's own geometry (`benchtop_real.mat.geometry`); the front camera, the box and the
lights are the positions the cameras-and-lighting guide and chapter 3 give (a test checks the camera against
the simulator's). Like `tools/p5_lesson_figures.py`, the SVG uses plain marks with classes that the site's
style sheet colours, so one file follows the light and the dark theme.

    uv run python tools/p8_lesson_figures.py            # redraw the figure
    uv run python tools/p8_lesson_figures.py --check    # exit 1 if the committed figure is out of date
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Final

from benchtop_real.mat.geometry import (
    BASE_FRONT_MM,
    BASE_HALF_WIDTH_MM,
    BASE_REAR_MM,
    GRID_HALF_WIDTH_MM,
    GRID_NEAR_MM,
    ZONE_MM,
)

ROOT: Final = Path(__file__).resolve().parents[1]
FIGURE: Final = ROOT / "projects" / "p8_real_arm" / "lesson" / "figures" / "bench.svg"

CAMERA_MM: Final = (700.0, -200.0, 400.0)
"""The front camera's lens in the base frame (x forward, y to the robot's left, z up)."""
CAMERA_AIM_MM: Final = (170.0, 0.0, 70.0)
"""The point the front camera looks at: 7 cm above a point 1 cm beyond zone A2's cross."""
BOX_MM: Final = 80.0
"""The box's outer side (the simulator's 8 cm tray)."""
BOX_GAP_MM: Final = 10.0
"""Chapter 3: the box's near edge sits 1 cm outside the grid, on the robot's right, level with row B."""

_SCALE: Final = 0.62  # pixels per millimetre
_ORIGIN: Final = (290.0, 500.0)  # where the base frame's origin lands in the 760 × 540 view
_NOTES_X: Final = 470


def _px(x_mm: float, y_mm: float) -> tuple[float, float]:
    """Base-frame millimetres to view pixels: forward is up, the robot's left is on the left."""
    return _ORIGIN[0] - y_mm * _SCALE, _ORIGIN[1] - x_mm * _SCALE


def _zone_centre(row: int, column: int) -> tuple[float, float]:
    """A zone's centre in millimetres; row 0 is `A` (nearest), column 0 is `1` (the robot's left)."""
    return GRID_NEAR_MM + ZONE_MM * (row + 0.5), GRID_HALF_WIDTH_MM - ZONE_MM * (column + 0.5)


def bench_figure() -> str:
    """The bench figure as one SVG element, with its title and description."""
    s = _SCALE
    far_mm = GRID_NEAR_MM + 3 * ZONE_MM
    marks: list[str] = [
        '<svg class="chart" viewBox="0 0 760 540" role="img" aria-labelledby="p8-bench-t p8-bench-d" '
        'preserveAspectRatio="xMinYMin meet">',
        '<title id="p8-bench-t">The P8 bench from above, to scale</title>',
        '<desc id="p8-bench-d">Top-down plan with the follower\u2019s base at the bottom. '
        f"The 3 by 3 grid of {ZONE_MM:.0f} mm zones starts {GRID_NEAR_MM:.0f} mm in front of the base, "
        "a cross at each zone centre: row A nearest the arm, row C farthest, "
        "column 1 on the robot\u2019s left. "
        "The box sits on the robot\u2019s right, level with row B, its near edge 1 cm outside the grid. "
        f"The front camera stands {CAMERA_MM[0] - far_mm:.0f} mm beyond the grid\u2019s far edge "
        f"and {-CAMERA_MM[1]:.0f} mm to the robot\u2019s right, {CAMERA_MM[2]:.0f} mm up, aimed at zone A2. "
        "The key light is above and to the robot\u2019s right, the dimmer fill light on its left.</desc>",
    ]
    add = marks.append
    for row in range(3):
        for column in range(3):
            x_mm, y_mm = _zone_centre(row, column)
            left, top = _px(x_mm + ZONE_MM / 2, y_mm + ZONE_MM / 2)
            side = ZONE_MM * s
            add(f'<rect class="axis" fill="none" x="{left:.1f}" y="{top:.1f}" width="{side:.1f}" '
                f'height="{side:.1f}"/>')  # fmt: skip
            add(f'<text class="sublabel" x="{left + side - 3:.1f}" y="{top + 13:.1f}" text-anchor="end">'
                f"{'ABC'[row]}{column + 1}</text>")  # fmt: skip
            cx, cy = _px(x_mm, y_mm)
            add(f'<path class="axis" d="M{cx - 5:.1f} {cy:.1f}h10M{cx:.1f} {cy - 5:.1f}v10"/>')
    left, top = _px(BASE_FRONT_MM, BASE_HALF_WIDTH_MM)
    add(f'<rect class="obstacle" x="{left:.1f}" y="{top:.1f}" width="{2 * BASE_HALF_WIDTH_MM * s:.1f}" '
        f'height="{(BASE_FRONT_MM - BASE_REAR_MM) * s:.1f}" rx="3"/>')  # fmt: skip
    bx, by = _px((BASE_FRONT_MM + BASE_REAR_MM) / 2, 0.0)
    add(f'<text class="sublabel inverse" x="{bx:.1f}" y="{by + 5:.1f}" text-anchor="middle">base</text>')
    add(f'<text class="sublabel muted" x="{bx:.1f}" y="{top - 8:.1f}" '
        'text-anchor="middle">follower, clamped</text>')  # fmt: skip
    box_near = -(GRID_HALF_WIDTH_MM + BOX_GAP_MM)
    row_b = _zone_centre(1, 0)[0]
    left, top = _px(row_b + BOX_MM / 2, box_near)
    add(f'<rect class="mark" fill="none" x="{left:.1f}" y="{top:.1f}" width="{BOX_MM * s:.1f}" '
        f'height="{BOX_MM * s:.1f}"/>')  # fmt: skip
    box_x, box_y = _px(row_b, box_near - BOX_MM / 2)
    add(f'<text class="sublabel" x="{box_x:.1f}" y="{box_y + 5:.1f}" text-anchor="middle">box</text>')
    cam_x, cam_y = _px(CAMERA_MM[0], CAMERA_MM[1])
    aim_x, aim_y = _px(CAMERA_AIM_MM[0], CAMERA_AIM_MM[1])
    add(f'<line class="region" x1="{cam_x:.1f}" y1="{cam_y:.1f}" x2="{aim_x:.1f}" y2="{aim_y:.1f}"/>')
    add(f'<rect class="start" x="{cam_x - 9:.1f}" y="{cam_y - 7:.1f}" width="18" height="14" rx="2"/>')
    add(f'<circle class="start" cx="{aim_x:.1f}" cy="{aim_y:.1f}" r="3"/>')
    n = _NOTES_X
    x, y, z = (f"{v:.0f}".replace("-", "−") for v in CAMERA_MM)
    add(f'<line class="grid" x1="{cam_x + 24:.1f}" y1="{cam_y:.1f}" x2="{n - 8}" y2="{cam_y:.1f}"/>')
    add(f'<text class="label" x="{n}" y="{cam_y + 5:.1f}">front camera</text>')
    add(f'<text class="sublabel num muted" x="{n}" y="{cam_y + 25:.1f}">x = {x}, y = {y}, z = {z} mm</text>')
    add(f'<text class="sublabel muted" x="{n}" y="{cam_y + 43:.1f}">'
        "dashed: aimed 1 cm beyond A2\u2019s cross</text>")  # fmt: skip
    add(f'<line class="grid" x1="{box_x + 28:.1f}" y1="{box_y:.1f}" x2="{n - 8}" y2="{box_y:.1f}"/>')
    add(f'<text class="label" x="{n}" y="{box_y + 5:.1f}">box, taped in place</text>')
    add(f'<text class="sublabel muted" x="{n}" y="{box_y + 25:.1f}">'
        "level with row B, 1 cm outside the grid</text>")  # fmt: skip
    add(f'<text class="label" x="{n}" y="{box_y + 75:.1f}">key light → above, robot\u2019s right</text>')
    add(f'<text class="sublabel muted" x="{n}" y="{box_y + 95:.1f}">about 1.5 m up, diffused</text>')
    add(f'<text class="label" x="20" y="{box_y + 75:.1f}">← fill light</text>')
    add(f'<text class="sublabel muted" x="20" y="{box_y + 95:.1f}">robot\u2019s left, dimmer</text>')
    _, far_y = _px(far_mm, 0.0)
    grid_right, _ = _px(far_mm, -GRID_HALF_WIDTH_MM)
    add(f'<line class="axis" x1="{cam_x + 20:.1f}" y1="{cam_y:.1f}" x2="{cam_x + 20:.1f}" y2="{far_y:.1f}"/>')
    add(f'<line class="axis" x1="{grid_right:.1f}" y1="{far_y:.1f}" x2="{cam_x + 26:.1f}" y2="{far_y:.1f}"/>')
    add(f'<text class="tick" x="{cam_x + 26:.1f}" y="{(cam_y + far_y) / 2 + 5:.1f}">'
        f"{CAMERA_MM[0] - far_mm:.0f}\u00a0mm</text>")  # fmt: skip
    add('<text class="sublabel muted" x="20" y="30">Seen from above, to scale.</text>')
    add('<text class="sublabel muted" x="20" y="48">'
        "Forward is up; the robot\u2019s left is on the left.</text>")  # fmt: skip
    add("</svg>")
    return "".join(marks) + "\n"


def stale() -> list[Path]:
    """The committed figures that differ from what this script draws now."""
    current = FIGURE.read_text(encoding="utf-8") if FIGURE.exists() else ""
    return [] if current == bench_figure() else [FIGURE]


def main(argv: list[str] | None = None) -> int:
    """Redraw the figure, or with `--check` report whether the committed one is out of date."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--check", action="store_true", help="exit 1 if the committed figure is out of date")
    args = parser.parse_args(argv)
    if args.check:
        out_of_date = stale()
        for path in out_of_date:
            print(f"{path.relative_to(ROOT)} is out of date: run uv run python tools/p8_lesson_figures.py")
        return 1 if out_of_date else 0
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE.write_text(bench_figure(), encoding="utf-8")
    print(f"wrote {FIGURE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
