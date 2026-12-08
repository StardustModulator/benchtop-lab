# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`outputs/scaling.svg`: a self-contained, accessible chart of the scaling record in both themes."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime

from benchtop_lab.scaling import ScalingRecord, ScalingRun, scaling_svg

SVG = "{http://www.w3.org/2000/svg}"
WHEN = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)


def parse(svg: str) -> ET.Element:
    return ET.fromstring(svg)  # noqa: S314  (our own output)


def point(demonstrations: int, successes: int, low: float, high: float, prediction: int | None) -> ScalingRun:
    return ScalingRun(
        demonstrations=demonstrations,
        prediction=prediction,
        predicted_at_utc=None if prediction is None else WHEN,
        dataset=f"outputs/scaling/demos-{demonstrations}",
        checkpoint=f"outputs/scaling/mlp-{demonstrations}/checkpoints/last/pretrained_model",
        results=f"outputs/scaling/grade-{demonstrations}/results.json",
        steps=20_000,
        batch_size=256,
        frames=260 * demonstrations,
        successes=successes,
        episodes=30,
        rate=successes / 30,
        low=low,
        high=high,
        graded_at_utc=WHEN,
    )


RECORD = ScalingRecord(
    runs=[
        point(25, 3, 0.035, 0.256, 3),
        point(50, 3, 0.035, 0.256, 6),
        point(100, 10, 0.192, 0.512, 9),
        point(400, 14, 0.302, 0.639, None),
    ]
)


def test_is_a_well_formed_svg_with_a_title_and_a_description_of_every_point() -> None:
    root = parse(scaling_svg(RECORD))
    assert root.tag == f"{SVG}svg"
    assert root.get("role") == "img"
    assert root.get("aria-labelledby") == "scaling-t scaling-d"
    assert root.get("width") is None  # scales to its container
    desc = root.findtext(f"{SVG}desc") or ""
    assert "25 demonstrations: 3 of 30 (95% interval 0.04 to 0.26), predicted 3" in desc
    assert "400 demonstrations: 14 of 30 (95% interval 0.30 to 0.64)." in desc
    assert root.findtext(f"{SVG}title") == "Practice success against the number of demonstrations"


def test_the_legend_cannot_overlap_and_narrow_windows_scroll() -> None:
    svg = scaling_svg(RECORD)
    assert "min-width:560px" in svg
    legend = re.search(r'<polygon class="predicted" points="([\d.]+),', svg)
    assert legend is not None
    assert float(legend.group(1)) > 78 + 14 + len("measured, 95% interval") * 7.5


def test_draws_one_interval_and_label_per_point_and_one_diamond_per_prediction() -> None:
    svg = scaling_svg(RECORD)
    root = parse(svg)
    whiskers = root.findall(f".//{SVG}path[@class='whisker']")
    circles = root.findall(f".//{SVG}circle[@class='measured']")
    diamonds = root.findall(f".//{SVG}polygon[@class='predicted']")
    assert (len(whiskers), len(circles), len(diamonds)) == (4 + 1, 4 + 1, 3 + 1)  # + the legend's marks
    labels = [text.text for text in root.iter(f"{SVG}text")]
    assert [label for label in labels if label and "/" in label] == ["3/30", "3/30", "10/30", "14/30"]
    assert {"3", "6", "9"} <= set(labels)
    assert {"25", "50", "100", "400"} <= set(labels)


def test_the_x_axis_is_logarithmic() -> None:
    root = parse(scaling_svg(RECORD))
    xs = [float(circle.get("cx") or 0) for circle in root.findall(f".//{SVG}circle[@class='measured']")][1:]
    assert xs == sorted(xs)
    assert abs((xs[1] - xs[0]) - (xs[2] - xs[1])) < 0.2  # 25 → 50 and 50 → 100 are both one doubling
    assert abs((xs[3] - xs[2]) - 2 * (xs[1] - xs[0])) < 0.2


def test_is_self_contained_and_uses_the_tokens_in_both_themes() -> None:
    svg = scaling_svg(RECORD)
    assert "<script" not in svg
    assert "href" not in svg
    assert "url(" not in svg
    assert "@media (prefers-color-scheme:dark)" in svg
    for token in ("#F2F1EC", "#1F1F1F", "#0072B2", "#56B4E9", "#E69F00"):
        assert token in svg
    assert '"Instrument Serif"' in svg
    assert '"Geist Mono"' in svg
    assert "max-width:760px" in svg
    colours = set(re.findall(r"#[0-9A-Fa-f]{6}", svg))
    tokens = {"#F2F1EC", "#1F1F1F", "#4F4E4A", "#C5C4C0", "#7E7B74", "#393939", "#82817D"}
    assert colours <= tokens | {"#0072B2", "#56B4E9", "#E69F00"}


def test_an_empty_record_says_nothing_ran_yet() -> None:
    svg = scaling_svg(ScalingRecord())
    root = parse(svg)
    assert "No size has been graded yet." in [text.text for text in root.iter(f"{SVG}text")]
    assert root.findtext(f"{SVG}desc") == "No size has been graded yet."


def test_a_single_point_draws_no_lines() -> None:
    root = parse(scaling_svg(ScalingRecord(runs=[point(25, 3, 0.035, 0.256, 3)])))
    assert root.findall(f".//{SVG}path[@class='measured-line']") == []
    assert root.findall(f".//{SVG}path[@class='predicted-line']") == []
