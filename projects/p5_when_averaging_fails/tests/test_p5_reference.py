# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Every output and number the P5 lesson and its primers quote comes from a run recorded in `reference/`.

A block marked `<!-- benchtop:output reference/<file> -->` must appear in its record line by line and in
order (a line of only `⋮` stands for lines left out, `...` inside a line for text left out, as in P0 and P4).
The blend sweep quoted in chapter 2 and the multimodal-actions primer must equal `reference/blends.json`, and
LeRobot's settings in chapter 4 and the Diffusion Policy primer `reference/policy-facts.txt`. The slow tests
rerun the lesson's programs and compare their output with the record.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

import pytest

PROJECT: Final = Path(__file__).resolve().parents[1]
ROOT: Final = PROJECT.parents[1]
LESSON: Final = PROJECT / "lesson"
REFERENCE: Final = PROJECT / "reference"
MARKER: Final = re.compile(
    r"^<!-- benchtop:output (?P<path>\S+) -->\n```text\n(?P<body>.*?)^```$", re.M | re.S
)


def _text(*parts: str) -> str:
    path = ROOT.joinpath(*parts) if parts[0] == "docs" else LESSON.joinpath(*parts)
    return path.read_text(encoding="utf-8")


def _record(name: str) -> str:
    return (REFERENCE / name).read_text(encoding="utf-8")


def _blends() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(_record("blends.json"))
    return data


def _sweep() -> dict[float, dict[str, Any]]:
    return {float(row["weight"]): row for row in _blends()["sweep"]}


def _blocks() -> list[tuple[str, str, str]]:
    return [
        (page.name, match["path"], match["body"])
        for page in sorted(LESSON.glob("*.md"))
        for match in MARKER.finditer(page.read_text(encoding="utf-8"))
    ]


def _pattern(line: str) -> re.Pattern[str]:
    return re.compile(".*?".join(re.escape(part) for part in re.split(r" ?\.\.\. ?", line)))


def _unmatched(block: str, record: str) -> str | None:
    lines = [line.rstrip() for line in record.splitlines()]
    at = 0
    for line in block.splitlines():
        wanted = line.rstrip()
        if wanted.strip() in {"", "⋮"}:
            continue
        pattern = _pattern(wanted)
        while at < len(lines) and not pattern.fullmatch(lines[at]):
            at += 1
        if at == len(lines):
            return wanted
        at += 1
    return None


def test_every_recorded_output_is_quoted() -> None:
    quoted = {path for _, path, _ in _blocks()}
    recorded = {f"reference/{p.name}" for p in REFERENCE.glob("*.txt")}
    assert quoted == recorded


@pytest.mark.parametrize(("page", "path", "body"), _blocks(), ids=lambda v: str(v)[:40])
def test_a_marked_block_appears_in_its_record(page: str, path: str, body: str) -> None:
    record = (PROJECT / path).read_text(encoding="utf-8")
    assert _unmatched(body, record) is None, f"{page}: not in {path}: {_unmatched(body, record)!r}"


def test_the_block_matcher_rejects_text_that_was_not_recorded() -> None:
    assert _unmatched("seed 0\n⋮\nseed 2", "seed 0\nseed 1\nseed 2") is None
    assert _unmatched("seed 2\nseed 0", "seed 0\nseed 1\nseed 2") == "seed 0"
    assert _unmatched("Saved ... to out", "Saved 10 episodes to out") is None
    assert _unmatched("Saved 11 episodes", "Saved 10 episodes") == "Saved 11 episodes"


def test_chapter_1_describes_the_recorded_demonstrations() -> None:
    demo, chapter = _record("demo.txt"), _text("01-two-ways-around.md")
    lengths = {int(n) for n in re.findall(r"success\s+(\d+) frames", demo)}
    assert lengths == {290, 291}
    assert "290 or 291 frames" in chapter
    assert f"{max(lengths) / 30:.1f}" in chapter  # "about 9.7 seconds"
    assert "Routes       left 10 · right 10" in demo
    assert "exactly 10 and\n10" in chapter or "exactly 10 and 10" in chapter
    doctor = _record("doctor.txt")
    assert "groups of 10 and 10 episodes" in doctor
    assert "3.3 times" in doctor
    assert "3.3 times" in chapter


def test_chapter_2_quotes_the_averaged_runs() -> None:
    record = _record("average_two_experts.txt")
    walls = [int(line.split()[-1]) for line in record.splitlines() if " average " in line]
    assert len(walls) == 5
    assert all(" average     False    none" in line for line in record.splitlines() if " average " in line)
    chapter = _text("02-regression-to-the-mean.md")
    assert f"{min(walls)} to {max(walls)} of its control steps" in chapter


def test_chapter_2_and_the_primer_quote_the_blend_sweep() -> None:
    sweep = _sweep()
    episodes = {row["episodes"] for row in sweep.values()}
    assert episodes == {10}
    never = sorted(w for w, row in sweep.items() if row["successes"] == 0)
    always = sorted(w for w, row in sweep.items() if row["successes"] == 10)
    assert never == [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    assert always == [0.0, 0.1, 0.9, 1.0]
    assert all(sweep[w]["contact_episodes"] == 10 for w in never)
    chapter = _text("02-regression-to-the-mean.md")
    assert "every weight from 0.2 to 0.7 fails every seed" in chapter
    assert "and each of those\nepisodes touches the wall" in chapter
    assert "(`w` = 0.1\nand 0.9 succeed on all ten seeds)" in chapter
    numbers = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    eight = sweep[0.8]
    assert f"at 0.8, {numbers[eight['successes']]} of ten succeed" in chapter
    assert f"({numbers[eight['contact_episodes']]} of the ten touched the wall" in chapter
    assert "while at 0.2 none do" in chapter
    primer = _text("docs", "concepts", "multimodal-actions.md")
    for label, weight in (("Right expert ($w = 0$)", 0.0), ("Plain average ($w = 0.5$)", 0.5)):
        row = sweep[weight]
        assert f"| {label} | {row['successes']} | {row['contact_episodes']} |" in primer
    left = sweep[1.0]
    assert f"| Left expert ($w = 1$) | {left['successes']} | {left['contact_episodes']} |" in primer
    assert "from $w = 0.2$ to $0.7$ fails every seed" in primer


def test_the_paths_figure_record_is_the_runs_chapter_2_describes() -> None:
    runs = _blends()["paths"]["runs"]
    assert (runs["left"]["success"], runs["left"]["route"]) == (True, "left")
    assert (runs["right"]["success"], runs["right"]["route"]) == (True, "right")
    assert (runs["average"]["success"], runs["average"]["route"]) == (False, "none")
    first = _record("average_two_experts.txt").splitlines()[3]
    assert first.split()[-1] == str(runs["average"]["contact_steps"])  # seed 0 in both runs


def test_the_primer_quotes_the_recorded_regression_table() -> None:
    record = _record("regression_to_the_mean.txt")
    primer = _text("docs", "concepts", "multimodal-actions.md")
    for match in re.finditer(r"^\s+([+-]\d+)\s+(\d+)\s+([\d.]+)$", record, re.M):
        prediction, mse, mae = match.groups()
        shown = prediction.replace("-", "−") if prediction != "+0" else "0"
        assert f"| {shown} | {int(mse):,} | {mae} |" in primer, prediction


def _facts() -> dict[str, str]:
    return {
        match[1]: match[2]
        for match in re.finditer(r"^  (\w+)\s+(\S+)\s{2,}", _record("policy-facts.txt"), re.M)
    }


def test_lerobots_settings_quoted_are_the_recorded_ones() -> None:
    facts = _facts()
    primer = _text("docs", "concepts", "diffusion-policy.md")
    for name in (
        "n_obs_steps",
        "horizon",
        "num_train_timesteps",
        "noise_scheduler_type",
        "num_inference_steps",
        "prediction_type",
    ):
        assert f"| `{name}` | {facts[name]} |" in primer, name
    chapter = _text("04-latents-and-denoising.md")
    horizon, executed, levels = (
        int(facts["horizon"]),
        int(facts["n_action_steps"]),
        int(facts["num_train_timesteps"]),
    )
    assert f"predicts a {horizon}-step **horizon**" in chapter
    assert f"executes the first {executed} of\n    them" in chapter
    assert f"every one of its {levels} training noise levels" in chapter
    calls = math.ceil(290 / executed)
    assert f"is {calls} calls (rounding up)" in chapter
    assert f"about {calls * levels:,} passes per\nepisode" in chapter
    assert (
        f"| DDPM, all {levels} levels (LeRobot's default) | {levels} | about {calls * levels:,} |" in primer
    )
    assert re.search(r"^  latent at inference\s+zeros\s", _record("policy-facts.txt"), re.M)
    assert "acts with `z` set to zeros" in chapter


def _run(*args: str) -> str:
    env = {**os.environ, "COLUMNS": "100", "NO_COLOR": "1"}
    result = subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, check=True, timeout=900, cwd=PROJECT, env=env
    )
    return result.stdout


def test_the_regression_program_still_prints_its_record() -> None:
    assert _run("lesson/code/regression_to_the_mean.py") == _record("regression_to_the_mean.txt")


@pytest.mark.slow
def test_the_averaged_experts_still_behave_as_recorded() -> None:
    assert _run("lesson/code/average_two_experts.py") == _record("average_two_experts.txt")


@pytest.mark.slow
def test_policy_facts_still_prints_the_recorded_settings() -> None:
    """A LeRobot upgrade that changes a default must update chapter 4 and the Diffusion Policy primer."""
    assert _run("policy_facts.py") == _record("policy-facts.txt")
