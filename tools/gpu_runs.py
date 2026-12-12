# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Check a GPU notebook's `notebook-run.json` before it becomes calibration evidence (S40, ADR-051).

    uv run python tools/calibration_evidence.py adopt notebook-run.json [--out PATH] [--accept-changes WHY]

A volunteer's record is self-reported: these checks make it *consistent* (a full run of the unchanged recipe
on CUDA whose exam graded the committed measurement rubric officially, on the project's exam seeds), not
*proven*. The maintainer's review of the issue that brought it is the step that trusts it (ADR-051).
"""

from __future__ import annotations

import hashlib
import json
import shlex
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, get_args

import yaml

from benchtop_lab.notebooks import MEASUREMENTS, get_recipe, plan_measurement, plan_run
from benchtop_lab.notebooks.measure import RUBRIC_FOLDER
from benchtop_lab.notebooks.recipes import display_command
from benchtop_lab.notebooks.runtime import Platform

if TYPE_CHECKING:
    from collections.abc import Mapping

CALIBRATION: Final = Path("baselines/calibration")
GPU_RUNS: Final = Path("baselines/gpu/runs")
_PRECISIONS: Final = ("fp16", "bf16", "no")
_STEPS: Final = ("record", "strip", "train", "grade", "exam")


def recipe_problems(record: Mapping[str, Any]) -> list[str]:
    """Where the record's commands differ from the recipe's own (empty when they are the recipe's).

    The run's folder is read from the record command's `--out` and the commands are rebuilt with `plan_run`
    for that folder on CUDA at the record's precision, so any edited flag (steps, batch, policy,
    demonstrations) shows up as a difference.
    """
    commands = record.get("commands") or {}
    precision = record.get("precision")
    if precision not in _PRECISIONS:
        return [f"precision {precision!r} is not one of {', '.join(_PRECISIONS)}"]
    argv = shlex.split(str(commands.get("record", "")))
    if "--out" not in argv[:-1] or not argv[argv.index("--out") + 1].endswith("/data/recorded"):
        return ["the record step's command has no --out RUN/data/recorded, so the run cannot be rebuilt"]
    root = Path(argv[argv.index("--out") + 1]).parent.parent
    recipe = get_recipe(str(record["recipe"]))
    plan = plan_run(recipe, root, device="cuda", precision=precision, dry_run=False)
    expected = dict(plan.steps) | {"exam": plan_measurement(plan).command}
    # A comparison (P5's ACT, ADR-062; P4's strip and front-only training, ADR-063) is checked when the run
    # has one (COMPARE = False has none): all of its steps, once any of them ran.
    names = [name for name, _ in plan.compare_steps]
    compared = tuple(names) if any(name in commands for name in names) else ()
    return [
        f"the {step} step ran `{commands.get(step)}`, the recipe's is `{display_command(expected[step])}`"
        for step in (*_STEPS, *compared)
        if commands.get(step) != display_command(expected[step])
    ]


def record_problems(record: Mapping[str, Any], repo: Path = Path()) -> list[str]:
    """Why a notebook's `notebook-run.json` cannot calibrate a GPU threshold (empty when it can).

    It can when it is a full run (not the CPU dry run), trained on a CUDA GPU, whose exam measurement graded
    the committed measurement rubric officially (no `--episodes` override), every suite at the rubric's
    episodes. Changes to the recipe are reported by `recipe_problems`.

    Args:
        record: The parsed record.
        repo: The repository root (the committed rubrics are under `baselines/calibration/rubrics/`).
    """
    if record.get("schema_version") != 1:
        return [f"format {record.get('schema_version')!r} is not notebook-run.json version 1"]
    name = record.get("recipe")
    if not isinstance(name, str) or name not in MEASUREMENTS:
        return [f"recipe {name!r} has no reference measurement (there are {', '.join(sorted(MEASUREMENTS))})"]
    problems = []
    if record.get("platform") not in get_args(Platform):
        problems.append(f"platform {record.get('platform')!r} is not one of {', '.join(get_args(Platform))}")
    try:
        datetime.fromisoformat(str(record.get("created")))
    except ValueError:
        problems.append(f"created {record.get('created')!r} is not an ISO 8601 time")
    if record.get("dry_run") is not False:
        problems.append(
            "this is the CPU dry run (BENCHTOP_DRY_RUN=1, two training steps): run the full recipe"
        )
    if (record.get("accelerator") or {}).get("device") != "cuda":
        problems.append("the run did not train on a CUDA GPU")
    exam = record.get("exam")
    if not isinstance(exam, dict):
        return [*problems, "the record has no exam measurement: run the notebook with MEASURE = True"]
    return problems + _exam_problems(exam, name, repo)


def _exam_problems(exam: Mapping[str, Any], name: str, repo: Path) -> list[str]:
    problems = []
    rubric_path = repo / RUBRIC_FOLDER / MEASUREMENTS[name].rubric_file
    if exam.get("official") is not True:
        problems.append("the exam grade is practice, not official (were its episodes overridden?)")
    if exam.get("rubric_sha256") != hashlib.sha256(rubric_path.read_bytes()).hexdigest():
        problems.append(f"the exam graded a different rubric from {rubric_path}: re-run from this repository")
    project = get_recipe(name).project
    if exam.get("exam_salt") != project:
        problems.append(f"the exam seeds were not {project}'s (salt {exam.get('exam_salt')!r})")
    rubric = yaml.safe_load(rubric_path.read_text(encoding="utf-8"))
    graded = exam.get("suites") or {}
    for suite in rubric["suites"]:
        episodes = (graded.get(suite["id"]) or {}).get("episodes")
        if episodes != suite["episodes"]:
            problems.append(
                f"suite {suite['id']}: {episodes!r} episodes graded, the rubric asks for {suite['episodes']}"
            )
    levels = [level for level in ("pass", "merit", "distinction") for _ in rubric["grades"].get(level) or []]
    criteria = (exam.get("grade") or {}).get("criteria") or []
    if [criterion.get("level") for criterion in criteria] != levels:
        problems.append(f"the exam grade's criteria are not the rubric's ({len(criteria)} vs {len(levels)})")
    return problems


def evidence_references(record: Mapping[str, Any], file: str) -> list[tuple[str, str]]:
    """`(what, reference)` for every number of an adopted record's exam that a threshold can name.

    Args:
        record: An adopted `notebook-run.json`.
        file: Its path relative to `baselines/calibration/` (`../gpu/runs/NAME.json`).
    """
    exam = record["exam"]
    rows = [(f"{suite}: lower bound", f"{file}#/exam/suites/{suite}/lb95") for suite in exam["suites"]]
    rows += [
        (
            f"{criterion['level']} criterion {i}: observed"
            + (" (none measured)" if criterion.get("observed") is None else ""),
            f"{file}#/exam/grade/criteria/{i}/observed",
        )
        for i, criterion in enumerate(exam["grade"]["criteria"])
    ]
    return rows


def adopt(path: Path, out: Path | None = None, *, accept_changes: str = "") -> int:
    """Check the record at `path` and keep it under `GPU_RUNS` (or `out`); print what happened.

    Args:
        path: The volunteer's `notebook-run.json`.
        out: Where to keep it; default `baselines/gpu/runs/RECIPE-DATE-PLATFORM.json`.
        accept_changes: Why changes to the recipe are acceptable; saved into the kept record as
            `accepted_changes`. Empty refuses any change.

    Returns:
        0 when the record was kept, 1 otherwise.
    """
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"cannot read {path}: {exc}")
        print("  likely cause: a wrong path, or a partial download; next: download notebook-run.json again")
        return 1
    if not isinstance(record, dict):
        print(f"{path} is not a notebook-run.json (its top level is not an object)")
        return 1
    problems = record_problems(record)
    changes = [] if problems else recipe_problems(record)
    if problems or (changes and not accept_changes):
        print(f"{path} cannot calibrate a threshold:")
        for problem in problems + changes:
            print(f"  - {problem}")
        if changes and not problems:
            print(
                "  next: if the changes are acceptable (say, a smaller batch on a full T4), re-run adopt with"
            )
            print('        --accept-changes "why"; the reason is kept in the record for review')
        return 1
    if changes:
        record = {**record, "accepted_changes": {"why": accept_changes, "differences": changes}}
    out = out or GPU_RUNS / f"{record['recipe']}-{str(record['created'])[:10]}-{record['platform']}.json"
    if out.exists():
        print(f"{out} exists already: pass --out with a new name")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"adopted {path} as {out}; references for thresholds.json (relative to {CALIBRATION}):")
    file = Path("..") / out.relative_to(CALIBRATION.parent) if out.is_relative_to(CALIBRATION.parent) else out
    for what, reference in evidence_references(record, file.as_posix()):
        print(f"  {what:<44} {reference}")
    return 0
