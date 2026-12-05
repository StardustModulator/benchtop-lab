# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Draw P1's lesson figures as self-contained SVG files from the model and the recorded evidence.

Two figures, written to `projects/p1_kinematics/lesson/figures/`:

- `chain-side-view.svg` (chapter 1): the SO-101's joints and TCP at the home pose, seen from the arm's right,
  computed with MuJoCo's forward kinematics from the vendored model, with the base frame's axes.
- `noise-sweep.svg` (chapter 7): the built-in expert's success rate with its 95 % Wilson interval, nominal
  (`evidence/reference-expert.json`) and under action noise and latency (`evidence/noise-sweep.json`).

Each file paints its own background and carries a dark variant (`prefers-color-scheme`), like the other
figures on the site; colours are the site's tokens and the Okabe–Ito series, and series differ by marker
shape as well as colour. A test regenerates both and compares them byte for byte, so run this after
changing the model or the evidence:

    uv run python projects/p1_kinematics/tools/make_figures.py
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

import mujoco
import numpy as np
import numpy.typing as npt

from benchtop_sim.so101 import so101_model_path

PROJECT = Path(__file__).resolve().parents[1]
FIGURES = PROJECT / "lesson" / "figures"
EVIDENCE = PROJECT / "evidence"
HOME_DEG = (0.0, -60.0, 60.0, 35.0, 0.0)
"""The five arm joints of `benchtop_sim.so101.HOME`, in degrees."""

FONT_SANS = 'Geist, "Geist Fallback", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
FONT_MONO = '"Geist Mono", "Geist Mono Fallback", ui-monospace, "SF Mono", Menlo, Consolas, monospace'
STYLE = f"""<style>
  .bg {{ fill: #F2F1EC; }}
  .rule {{ stroke: #7E7B74; stroke-width: 1; fill: none; }}
  .grid {{ stroke: #C5C4C0; stroke-width: 1; }}
  .hatch {{ stroke: #C5C4C0; stroke-width: 1; }}
  .link {{ stroke: #1F1F1F; stroke-width: 5; stroke-linecap: round; stroke-linejoin: round; fill: none; }}
  .joint {{ fill: #F2F1EC; stroke: #1F1F1F; stroke-width: 2; }}
  .into {{ stroke: #1F1F1F; stroke-width: 1.5; }}
  .axisline {{ stroke: #4F4E4A; stroke-width: 1.25; stroke-dasharray: 5 4; fill: none; }}
  .frame {{ stroke: #3B4FD4; stroke-width: 2; fill: none; }}
  .framehead {{ fill: #3B4FD4; }}
  .tcp {{ fill: #D55E00; stroke: #1F1F1F; stroke-width: 1; }}
  .whisker {{ stroke-width: 2; }}
  .k {{ fill: #000000; stroke: #000000; }}
  .v {{ fill: #D55E00; stroke: #D55E00; }}
  .b {{ fill: #0072B2; stroke: #0072B2; }}
  text {{ font-family: {FONT_SANS}; font-size: 13px; fill: #1F1F1F;
         font-variant-numeric: tabular-nums lining-nums; }}
  .muted {{ fill: #4F4E4A; }}
  .mono {{ font-family: {FONT_MONO}; font-size: 12px; }}
  .accent {{ fill: #3B4FD4; }}
  .label {{ font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase;
           fill: #4F4E4A; }}
  @media (prefers-color-scheme: dark) {{
    .bg, .joint {{ fill: #1F1F1F; }}
    .rule {{ stroke: #82817D; }}
    .grid, .hatch {{ stroke: #393939; }}
    .link, .joint, .into, .tcp {{ stroke: #F2F1EC; }}
    .axisline {{ stroke: #C5C4C0; }}
    .frame {{ stroke: #909CE6; }}
    .framehead, .accent {{ fill: #909CE6; }}
    .k {{ fill: #F2F1EC; stroke: #F2F1EC; }}
    text {{ fill: #F2F1EC; }}
    .muted, .label {{ fill: #C5C4C0; }}
  }}
</style>"""


def _svg(name: str, size: tuple[int, int], title: str, desc: str, body: list[str]) -> str:
    width, height = size
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-labelledby="{name}-title {name}-desc">\n'
        f'<title id="{name}-title">{escape(title)}</title>\n<desc id="{name}-desc">{escape(desc)}</desc>\n'
    )
    return (
        head
        + STYLE
        + "\n"
        + f'<rect class="bg" x="0" y="0" width="{width}" height="{height}"/>\n'
        + ("\n".join(body) + "\n</svg>\n")
    )


def _text(x: float, y: float, text: str, cls: str = "", anchor: str = "start") -> str:
    attrs = f' class="{cls}"' if cls else ""
    end = "" if anchor == "start" else f' text-anchor="{anchor}"'
    return f'<text{attrs} x="{x:.1f}" y="{y:.1f}"{end}>{escape(text)}</text>'


def _arrow(x0: float, y0: float, x1: float, y1: float) -> list[str]:
    """A frame axis from (x0, y0) to (x1, y1) with a filled head."""
    angle = math.atan2(y1 - y0, x1 - x0)
    size, spread = 9.0, 0.45
    left = (x1 - size * math.cos(angle - spread), y1 - size * math.sin(angle - spread))
    right = (x1 - size * math.cos(angle + spread), y1 - size * math.sin(angle + spread))
    shaft_end = (x1 - 0.8 * size * math.cos(angle), y1 - 0.8 * size * math.sin(angle))
    return [
        f'<line class="frame" x1="{x0:.1f}" y1="{y0:.1f}" x2="{shaft_end[0]:.1f}" y2="{shaft_end[1]:.1f}"/>',
        f'<polygon class="framehead" points="{x1:.1f},{y1:.1f} {left[0]:.1f},{left[1]:.1f} '
        f'{right[0]:.1f},{right[1]:.1f}"/>',
    ]


def _into_page(x: float, y: float, r: float, cls: str) -> list[str]:
    """A circle with a cross: an axis pointing into the page."""
    d = r * 0.62
    return [
        f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/>',
        f'<line class="into" x1="{x - d:.1f}" y1="{y - d:.1f}" x2="{x + d:.1f}" y2="{y + d:.1f}"/>',
        f'<line class="into" x1="{x - d:.1f}" y1="{y + d:.1f}" x2="{x + d:.1f}" y2="{y - d:.1f}"/>',
    ]


def chain_points() -> dict[str, npt.NDArray[np.float64]]:
    """World positions (m) of the five arm joints and the TCP at the home pose, from the vendored model."""
    model = mujoco.MjModel.from_xml_path(str(so101_model_path()))
    data = mujoco.MjData(model)
    data.qpos[:5] = np.radians(HOME_DEG)
    mujoco.mj_kinematics(model, data)
    points = {model.joint(j).name: data.xpos[model.jnt_bodyid[j]].copy() for j in range(5)}
    points["tcp"] = data.site("gripperframe").xpos.copy()
    return points


def chain_figure() -> str:
    """The SO-101's chain at the home pose, side view (x to the right, z up, y into the page)."""
    points = chain_points()
    width, height, scale = 720, 470, 1.6  # px per mm
    ox, oy = 236.0, 372.0  # the base frame's origin on the page

    def page(p: npt.NDArray[np.float64]) -> tuple[float, float]:
        return ox + scale * 1000 * float(p[0]), oy - scale * 1000 * float(p[2])

    order = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "tcp"]
    xy = {name: page(points[name]) for name in order}
    body = [f'<line class="rule" x1="24" y1="{oy:.1f}" x2="{width - 24}" y2="{oy:.1f}"/>']
    body += [
        f'<line class="hatch" x1="{x:.1f}" y1="{oy + 1:.1f}" x2="{x - 10:.1f}" y2="{oy + 11:.1f}"/>'
        for x in range(40, width - 24, 14)
    ]
    body.append(_text(width - 24, oy + 30, "table", "label", "end"))

    # Joint axes that lie in the page: shoulder_pan (vertical) and wrist_roll (along the gripper).
    sx, sy = xy["shoulder_pan"]
    body.append(f'<line class="axisline" x1="{sx:.1f}" y1="{oy - 4:.1f}" x2="{sx:.1f}" y2="{sy - 52:.1f}"/>')
    (gx, gy), (tx, ty) = xy["wrist_roll"], xy["tcp"]
    ux, uy = (tx - gx) / math.hypot(tx - gx, ty - gy), (ty - gy) / math.hypot(tx - gx, ty - gy)
    body.append(
        f'<line class="axisline" x1="{gx - 40 * ux:.1f}" y1="{gy - 40 * uy:.1f}" '
        f'x2="{tx + 30 * ux:.1f}" y2="{ty + 30 * uy:.1f}"/>'
    )

    path = [(ox, oy)] + [xy[name] for name in order]
    body.append('<polyline class="link" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in path) + '"/>')
    for name in order[:5]:
        x, y = xy[name]
        if name in {"shoulder_lift", "elbow_flex", "wrist_flex"}:
            body += _into_page(x, y, 9, "joint")
        else:
            body.append(f'<circle class="joint" cx="{x:.1f}" cy="{y:.1f}" r="7"/>')
    tx, ty = xy["tcp"]
    body.append(
        f'<polygon class="tcp" points="{tx:.1f},{ty - 8:.1f} {tx + 8:.1f},{ty:.1f} '
        f'{tx:.1f},{ty + 8:.1f} {tx - 8:.1f},{ty:.1f}"/>'
    )

    labels = {  # name -> (dx, dy, anchor, second line)
        "shoulder_pan": (16, 22, "start", "turns about the vertical"),
        "shoulder_lift": (18, 6, "start", "axis into the page"),
        "elbow_flex": (-18, -2, "end", "axis into the page"),
        "wrist_flex": (18, -14, "start", "axis into the page"),
        "wrist_roll": (14, -24, "start", "turns about the gripper"),
        "tcp": (0, 30, "middle", "gripperframe site"),
    }
    for name, (dx, dy, anchor, note) in labels.items():
        x, y = xy[name]
        body.append(_text(x + dx, y + dy, "TCP" if name == "tcp" else name, "mono", anchor))
        body.append(_text(x + dx, y + dy + 16, note, "muted", anchor))

    # The base frame: x forward, z up, y into the page (the arm's left).
    body += _arrow(ox, oy, ox - 0.0, oy - 70)
    body += _arrow(ox, oy, ox + 70, oy)
    body.append(_text(ox - 10, oy - 64, "z up", "accent", "end"))
    body.append(_text(ox + 76, oy + 4, "x forward", "accent"))
    body.append(_text(ox, oy + 34, "base frame · y into the page (the arm's left)", "accent"))

    # Scale bar and key.
    bar_x, bar_y = width - 24 - 100 * scale, 446.0
    body.append(f'<line class="rule" x1="{bar_x:.1f}" y1="{bar_y:.1f}" x2="{width - 24}" y2="{bar_y:.1f}"/>')
    for x in (bar_x, width - 24):
        body.append(
            f'<line class="rule" x1="{x:.1f}" y1="{bar_y - 5:.1f}" x2="{x:.1f}" y2="{bar_y + 5:.1f}"/>'
        )
    body.append(_text(bar_x - 10, bar_y + 4, "100 mm", "muted", "end"))
    body.append(_text(24, 32, "Side view at home, seen from the arm's right", "label"))
    body += _into_page(32, 442, 7, "joint")
    body.append(_text(46, 446, "joint axis into the page", "muted"))
    body.append('<line class="axisline" x1="224" y1="442" x2="240" y2="442"/>')
    body.append(_text(246, 446, "joint axis in the page", "muted"))

    mm = {name: np.round(1000 * points[name], 0).astype(int) for name in order}
    desc = (
        "Side view of the SO-101 at its home pose (joints 0, -60, 60, 35, 0 degrees), computed from the "
        "model file: x forward to the right, z up, the arm's left into the page. The chain runs from the "
        "base on "
        f"the table to shoulder_pan ({mm['shoulder_pan'][0]} mm forward, {mm['shoulder_pan'][2]} mm up), "
        f"shoulder_lift ({mm['shoulder_lift'][0]}, {mm['shoulder_lift'][2]}), elbow_flex "
        f"({mm['elbow_flex'][0]}, {mm['elbow_flex'][2]}), wrist_flex ({mm['wrist_flex'][0]}, "
        f"{mm['wrist_flex'][2]}) and wrist_roll ({mm['wrist_roll'][0]}, {mm['wrist_roll'][2]}) to the TCP "
        f"({mm['tcp'][0]}, {mm['tcp'][2]}). shoulder_pan turns about the vertical; shoulder_lift, elbow_flex "
        "and wrist_flex turn about parallel axes pointing into the page; wrist_roll turns about the "
        "gripper's long axis."
    )
    return _svg("p1-chain", (width, height), "The SO-101's kinematic chain at the home pose", desc, body)


@dataclass(frozen=True)
class Row:
    """One suite of the sweep: its label, series class and marker, and its recorded result."""

    group: str
    label: str
    series: str
    successes: int
    episodes: int
    low: float
    high: float


def sweep_rows() -> list[Row]:
    """The nominal suite and the six perturbed suites, in display order, from the recorded evidence."""
    nominal = json.loads((EVIDENCE / "reference-expert.json").read_text(encoding="utf-8"))
    sweep = json.loads((EVIDENCE / "noise-sweep.json").read_text(encoding="utf-8"))
    suites = next(iter(sweep["runs"].values()))["policies"]["policy"]["suites"]
    base = next(iter(nominal["runs"].values()))["policies"]["policy"]["suites"]["nominal"]
    rows = [
        Row(
            "nominal", "no perturbation", "k", base["successes"], base["episodes"], base["lb95"], base["ub95"]
        )
    ]
    for family, group, series in (("noise", "action noise", "v"), ("latency", "latency", "b")):
        for severity in (1, 2, 3):
            s = suites[f"{family}{severity}"]
            rows.append(
                Row(
                    group, f"severity {severity}", series, s["successes"], s["episodes"], s["lb95"], s["ub95"]
                )
            )
    return rows


def _marker(series: str, x: float, y: float) -> str:
    if series == "v":  # diamond
        points = f"{x:.1f},{y - 7:.1f} {x + 7:.1f},{y:.1f} {x:.1f},{y + 7:.1f} {x - 7:.1f},{y:.1f}"
        return f'<polygon class="v" points="{points}"/>'
    if series == "b":  # square
        return f'<rect class="b" x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10"/>'
    return f'<circle class="k" cx="{x:.1f}" cy="{y:.1f}" r="5.5"/>'


def sweep_figure() -> str:
    """Success rate with its 95 % Wilson interval for each suite of the sweep, on a 0–1 axis."""
    rows = sweep_rows()
    width, row_h, group_gap, top = 720, 28, 14, 56
    x0, x1 = 200.0, 470.0
    groups = list(dict.fromkeys(r.group for r in rows))
    height = int(top + row_h * len(rows) + group_gap * (len(groups) - 1) + 58)

    def sx(v: float) -> float:
        return x0 + (x1 - x0) * v

    body = [_text(24, 30, "Success rate, 100 exam episodes per suite", "label")]
    body.append(_text(width - 24, 30, "successes · rate [95% interval]", "label", "end"))
    bottom = height - 46
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        body.append(
            f'<line class="grid" x1="{sx(tick):.1f}" y1="{top - 10}" x2="{sx(tick):.1f}" y2="{bottom:.1f}"/>'
        )
        body.append(_text(sx(tick), bottom + 18, f"{tick:g}", "muted", "middle"))
    body.append(f'<line class="rule" x1="{x0:.1f}" y1="{bottom:.1f}" x2="{x1:.1f}" y2="{bottom:.1f}"/>')
    body.append(_text((x0 + x1) / 2, bottom + 38, "success rate (share of episodes)", "muted", "middle"))

    y = float(top)
    previous = ""
    for row in rows:
        if row.group != previous and previous:
            y += group_gap
        if row.group != previous:
            body.append(_text(24, y + 4, row.group, "mono"))
        previous = row.group
        if row.group != "nominal":
            body.append(_text(x0 - 16, y + 4, row.label, "muted", "end"))
        rate = row.successes / row.episodes
        body.append(
            f'<line class="whisker {row.series}" x1="{sx(row.low):.1f}" y1="{y:.1f}" x2="{sx(row.high):.1f}" '
            f'y2="{y:.1f}"/>'
        )
        for end in (row.low, row.high):
            body.append(
                f'<line class="whisker {row.series}" x1="{sx(end):.1f}" y1="{y - 5:.1f}" x2="{sx(end):.1f}" '
                f'y2="{y + 5:.1f}"/>'
            )
        body.append(_marker(row.series, sx(rate), y))
        text = f"{row.successes}/{row.episodes} · {rate:.2f} [{row.low:.2f}, {row.high:.2f}]"
        body.append(_text(width - 24, y + 4, text, "mono", "end"))
        y += row_h

    parts = [f"{r.group} {r.label}: {r.successes} of {r.episodes}" for r in rows if r.group != "nominal"]
    desc = (
        f"The built-in open-loop pick_lift expert succeeds in {rows[0].successes} of {rows[0].episodes} exam "
        "episodes without a perturbation. Under action noise it falls with severity; latency does not affect "
        "it. " + "; ".join(parts) + ". Each mark is the success rate with its 95% Wilson interval."
    )
    return _svg("p1-sweep", (width, height), "The built-in expert under action noise and latency", desc, body)


FIGURE_FILES = {"chain-side-view.svg": chain_figure, "noise-sweep.svg": sweep_figure}


def main() -> None:
    """Write every figure into `lesson/figures/`."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURE_FILES.items():
        (FIGURES / name).write_text(draw(), encoding="utf-8")
        print(f"wrote {(FIGURES / name).relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
