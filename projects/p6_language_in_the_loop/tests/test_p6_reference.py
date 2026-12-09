# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Every output and number the P6 lesson quotes comes from a run recorded in the repository.

A block marked `<!-- benchtop:output reference/<file> -->` must appear in its record line by line and in
order (a line of only `⋮` stands for lines left out, `...` inside a line for text left out, as in P0 and
P4). The warm-up's numbers in chapter 1 must be those of `reference/warmup.json`, the parameter and memory
figures of chapters 4 and 5 and the LoRA primer those of `baselines/gpu/memory.json`, and the notebook
commands of chapter 5 those the P6 recipe really runs. The slow tests rerun the scripts and a sample of the
warm-up and compare them with the records.
"""

from __future__ import annotations

import importlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

import pytest

import p6_lesson_figures as figures
from benchtop_grade.callable_adapter import CallableAdapter
from benchtop_grade.models import InstructionSet, Suite
from benchtop_grade.runner import SuiteRunner
from benchtop_lab.notebooks import get_recipe, plan_run
from benchtop_sim.env import EnvConfig

PROJECT: Final = Path(__file__).resolve().parents[1]
ROOT: Final = PROJECT.parents[1]
LESSON: Final = PROJECT / "lesson"
REFERENCE: Final = PROJECT / "reference"
MARKER: Final = re.compile(
    r"^<!-- benchtop:output (?P<path>\S+) -->\n```text\n(?P<body>.*?)^```$", re.M | re.S
)
SUITE_ROW: Final = re.compile(
    r"^(?P<policy>\w+)\s+(?P<suite>nominal|held_out)\s+(?P<s>\d+)/(?P<n>\d+)\s", re.M
)


def _record() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((REFERENCE / "warmup.json").read_text(encoding="utf-8"))
    return data


def _text(*parts: str) -> str:
    path = ROOT.joinpath(*parts) if parts[0] == "docs" else LESSON.joinpath(*parts)
    return path.read_text(encoding="utf-8")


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


def test_the_warmup_record_is_the_run_the_lesson_quotes() -> None:
    record = _record()["policies"]
    rows = list(SUITE_ROW.finditer((REFERENCE / "warmup.txt").read_text(encoding="utf-8")))
    assert len(rows) == 8
    for row in rows:
        suite = record[row["policy"]][row["suite"]]
        assert (suite["successes"], suite["n"]) == (int(row["s"]), int(row["n"])), row[0]
        assert suite["successes"] == sum(e["success"] for e in suite["episodes"])
        assert suite["n"] == len(suite["episodes"])
    nominal, held_out = record["expert"]["nominal"], record["expert"]["held_out"]
    assert [e["seed"] for e in nominal["episodes"]] == [e["seed"] for e in held_out["episodes"]]
    assert [e["named"] for e in nominal["episodes"]] == [e["named"] for e in held_out["episodes"]]


def test_chapter_1_explains_the_recorded_numbers() -> None:
    record = _record()["policies"]
    text = _text("01-who-is-listening.md")
    episodes = record["expert"]["nominal"]["episodes"]
    named = {colour: sum(e["named"] == colour for e in episodes) for colour in figures.OBJECTS}
    assert f"green was\nnamed {named['green']} times and blue {named['blue']}" in text
    deaf, swapped = record["deaf"]["nominal"], record["swapped"]["nominal"]
    assert deaf["successes"] == named["red"]
    assert f"It wins exactly the {named['red']} episodes" in text
    assert f"in the other\n  {deaf['wrong_object']} the wrong cube" in text
    assert swapped["successes"] == named["red"] + named["yellow"]
    assert (
        f"{swapped['successes']}/40, the {named['red']} red\n  and {named['yellow']} yellow episodes" in text
    )
    assert record["parrot"]["held_out"]["successes"] == deaf["successes"]
    assert all(e["in_box"] for suites in record.values() for s in suites.values() for e in s["episodes"])


def test_the_confusion_figure_is_up_to_date() -> None:
    assert figures.stale() == [], "run: uv run python tools/p6_lesson_figures.py"


def test_the_figure_draws_each_panel_from_the_record() -> None:
    record = _record()["policies"]
    swapped = figures.rows(record["swapped"]["nominal"])
    green = next(row for row in swapped if row.named == "green")
    assert green.cells[figures.COLUMNS.index("blue")] == green.episodes
    svg = figures.confusion_figure(_record())
    assert "parrot · held-out paraphrases" in svg
    assert svg.count('class="zero"') == 4 * len(figures.OBJECTS), "one outlined diagonal cell per row"


def test_parameter_and_memory_figures_are_the_measured_ones() -> None:
    (entry,) = [
        r
        for r in json.loads((ROOT / "baselines" / "gpu" / "memory.json").read_text(encoding="utf-8"))[
            "recipes"
        ]
        if r["recipe"] == "p6_smolvla"
    ]
    trained, total = f"{entry['learnable_params']:,}", f"{entry['total_params']:,}"
    share = f"{round(100 * entry['learnable_params'] / entry['total_params'])}&nbsp;%"
    for text in (_text("04-fine-tuning-and-lora.md"), _text("docs", "concepts", "fine-tuning-and-lora.md")):
        assert f"{trained} of" in text
        assert total in text
        assert share in text
    gpu = _text("05-train-on-a-gpu.md")
    assert f"**{entry['t4_estimate_gib']:.1f}&nbsp;GiB at batch {entry['batch_size']}" in gpu
    assert f"leaving {entry['headroom_gib']:.1f}&nbsp;GiB**" in gpu
    failures = _text("common-failures.md")
    assert f"{entry['t4_estimate_gib']:.1f}&nbsp;GiB of the about 15&nbsp;GiB usable" in failures


def test_the_recorded_schedule_is_for_the_recipes_run_length() -> None:
    steps = get_recipe("p6_smolvla").steps
    record = (REFERENCE / "smolvla-parts.txt").read_text(encoding="utf-8")
    assert f"The schedule on the P6 recipe's {steps:,}-step run" in record
    assert f"num_training_steps ({steps})" in record
    assert f"decay: 30000 → {steps} " in record


def test_chapter_5_shows_the_commands_the_recipe_runs() -> None:
    plan = plan_run(get_recipe("p6_smolvla"), Path("outputs"), device="cuda", precision="fp16", dry_run=False)
    block = re.search(r"```bash\n(# 1\. Record.*?)```", _text("05-train-on-a-gpu.md"), re.S)
    assert block
    shown = shlex.split(block[1].replace("\\\n", " "), comments=True)
    left_out = {
        "--accelerator.mixed_precision",
        "--log_freq",
        "--save_freq",
        "--env_eval_freq",
        "--eval_steps",
    }
    left_out |= {"--trackio.enable"}
    for _step, argv in plan.steps:
        for arg in argv[2:]:
            if arg.split("=", 1)[0] in left_out:
                continue
            assert arg in shown, arg
    note = "--env_eval_freq=0 --eval_steps=0`, `--trackio.enable=false`"
    assert note in _text("05-train-on-a-gpu.md")


@pytest.mark.slow
def test_smolvla_parts_still_prints_the_recorded_configuration() -> None:
    """A LeRobot upgrade that changes SmolVLA's defaults must update chapters 3 and 4."""
    result = subprocess.run(
        [sys.executable, str(PROJECT / "smolvla_parts.py")], capture_output=True, text=True, check=True
    )
    assert result.stdout == (REFERENCE / "smolvla-parts.txt").read_text(encoding="utf-8")


@pytest.mark.slow
def test_instructions_still_prints_the_recorded_wordings() -> None:
    result = subprocess.run(
        [sys.executable, str(PROJECT / "instructions.py")], capture_output=True, text=True, check=True
    )
    record = (REFERENCE / "instructions.txt").read_text(encoding="utf-8")
    assert record.startswith(result.stdout)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "suite_id", "instructions"),
    [("Parrot", "held_out", "held_out"), ("Swapped", "nominal", None), ("Deaf", "nominal", None)],
)
def test_the_listeners_still_do_what_the_record_says(
    name: str, suite_id: str, instructions: InstructionSet | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rerun the first six warm-up seeds of a listener and compare every episode with the record."""
    monkeypatch.syspath_prepend(str(PROJECT))  # the project folder is on the path only here
    listeners = importlib.import_module("listeners")

    runner = SuiteRunner(
        "p6_language_in_the_loop",
        env_config=EnvConfig(cameras=(), environment_state=True),
        workers=1,
        progress=False,
    )
    suite = Suite(id=suite_id, task="sort", split="val", episodes=6, instructions=instructions)
    adapter = CallableAdapter.from_callable(getattr(listeners, name)(), ref=f"listeners:{name}")
    result = runner.run(suite, adapter).result
    assert result is not None
    recorded = _record()["policies"][name.lower()][suite_id]["episodes"][:6]
    got = [
        {
            "seed": e.seed,
            "instruction": e.instruction,
            "named": e.named_object,
            "in_box": e.metrics.objects_in_box,
            "success": e.success,
        }
        for e in result.episodes
    ]
    assert got == recorded
