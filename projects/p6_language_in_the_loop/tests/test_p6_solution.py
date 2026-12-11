# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The model answer quotes only recorded numbers, and P6's rubric grades it as written.

No reference SmolVLA run exists yet (ADR-051), so `solution/reflections.md` analyses chapter 1's `parrot`
listener from `reference/warmup.json`. Every count, rate, interval and quoted instruction in it must come from
that record (or from `baselines/gpu/memory.json` and `reference/lora-by-hand.txt`), and every reflection
criterion of `rubric.yaml` must be met by it.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Final

import pytest

from benchtop_core.stats.intervals import newcombe_interval, wilson_interval
from benchtop_grade.documents import load_rubric
from benchtop_grade.models import ReflectionCriterion
from benchtop_grade.scoring import count_words
from benchtop_grade.submission import parse_reflections

PROJECT: Final = Path(__file__).resolve().parents[1]
ROOT: Final = PROJECT.parents[1]
ANSWERS: Final = parse_reflections((PROJECT / "solution" / "reflections.md").read_text(encoding="utf-8"))
PARROT: Final[dict[str, Any]] = json.loads(
    (PROJECT / "reference" / "warmup.json").read_text(encoding="utf-8")
)["policies"]["parrot"]
QUOTED: Final = re.compile(r'"([A-Z][^"]*[.?])"')


def _rate(successes: int, n: int) -> str:
    interval = wilson_interval(successes, n)
    return f"{successes}/{n},\n?\\s*{successes / n:.2f} \\[{interval.low:.2f}, {interval.high:.2f}\\]"


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_every_reflection_criterion_is_met_by_the_model_answer() -> None:
    rubric = load_rubric(PROJECT / "rubric.yaml")
    grades = rubric.grades
    criteria = [
        c
        for level in (grades.pass_, grades.merit, grades.distinction)
        for c in level
        if isinstance(c, ReflectionCriterion)
    ]
    assert {c.reflection for c in criteria} == set(ANSWERS)
    for criterion in criteria:
        assert count_words(ANSWERS[criterion.reflection]) >= criterion.min_words, criterion.reflection


def test_success_rates_and_intervals_are_the_records() -> None:
    nominal, held = PARROT["nominal"], PARROT["held_out"]
    assert (nominal["successes"], nominal["n"], held["successes"], held["n"]) == (40, 40, 10, 40)
    for name in ("predictions", "paraphrases"):
        answer = ANSWERS[name]
        assert re.search(_rate(40, 40), answer), name
        assert re.search(_rate(10, 40), answer), name


def test_the_robustness_interval_is_newcombes_on_the_record() -> None:
    nominal, held = PARROT["nominal"], PARROT["held_out"]
    diff = newcombe_interval(held["successes"], held["n"], nominal["successes"], nominal["n"])
    estimate = held["successes"] / held["n"] - nominal["successes"] / nominal["n"]
    assert diff.high < 0, "the drop is resolved: the interval excludes zero"
    shown = f"−{abs(estimate):.2f} [−{abs(diff.low):.2f}, −{abs(diff.high):.2f}]"
    assert shown in _flat(ANSWERS["paraphrases"])


def test_colour_counts_and_the_wrong_object_rate_are_the_records() -> None:
    episodes = PARROT["held_out"]["episodes"]
    named = Counter(e["named"] for e in episodes)
    assert named == Counter(e["named"] for e in PARROT["nominal"]["episodes"])
    text = _flat(ANSWERS["predictions"])
    assert (
        f"blue {named['blue']}, yellow {named['yellow']}, red {named['red']} and green {named['green']}"
        in text
    )
    wrong = PARROT["held_out"]["wrong_object"]
    assert f"{wrong}/{len(episodes)} = {wrong / len(episodes):.2f}" in text
    assert PARROT["nominal"]["wrong_object"] == 0
    assert all(e["in_box"] == ["red"] for e in episodes), "the held_out matrix is the single red column"
    assert all(e["in_box"] == [e["named"]] for e in PARROT["nominal"]["episodes"]), "nominal is a diagonal"


def test_every_quoted_instruction_is_a_recorded_held_out_episode_with_that_outcome() -> None:
    episodes = PARROT["held_out"]["episodes"]
    outcomes = {e["instruction"]: e["success"] for e in episodes}
    quoted = QUOTED.findall(_flat(ANSWERS["paraphrases"]))
    failed = [q for q in quoted if q in outcomes and not outcomes[q]]
    assert set(quoted) <= set(outcomes), set(quoted) - set(outcomes)
    assert len(failed) >= 3, "the reflection asks for at least three failed held-out episodes"
    assert all(outcomes[q] for q in quoted if q not in failed)
    assert all(e["in_box"] == ["red"] for e in episodes if e["instruction"] in failed)


def test_parameter_counts_and_the_lora_table_are_the_recorded_ones() -> None:
    memory = json.loads((ROOT / "baselines" / "gpu" / "memory.json").read_text(encoding="utf-8"))
    (entry,) = [r for r in memory["recipes"] if r["recipe"] == "p6_smolvla"]
    text = _flat(ANSWERS["architecture"])
    assert f"{entry['learnable_params']:,} trained parameters of {entry['total_params']:,}" in text
    assert f"{round(100 * entry['learnable_params'] / entry['total_params'])}%" in text
    table = (PROJECT / "reference" / "lora-by-hand.txt").read_text(encoding="utf-8")
    (row,) = [line.split() for line in table.splitlines() if line.split()[:1] == ["4"]]
    assert f"rank-4 adapter left {row[4]} of a rank-8 change missing" in text
    (eight,) = [line.split() for line in table.splitlines() if line.split()[:1] == ["8"]]
    assert float(eight[4]) == 0.0


@pytest.mark.parametrize("name", ["predictions", "architecture", "paraphrases"])
def test_the_model_answer_does_not_claim_a_smolvla_result(name: str) -> None:
    """Until a reference run exists, nothing in it may read as a measured SmolVLA success rate."""
    text = _flat(ANSWERS[name]).lower()
    assert "my smolvla succeeded" not in text
    assert not re.search(r"smolvla[^.]*\b\d+/100\b", text)
