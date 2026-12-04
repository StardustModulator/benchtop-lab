# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Evidence for the projects' grading thresholds, and the check that each one rests on it (S38, ADR-047).

    uv run python tools/calibration_evidence.py summarise baselines/calibration/p1-expert.json \\
        --description "..." --command "benchtop grade ..." expert=outputs/.../results.json
    uv run python tools/calibration_evidence.py check            # every threshold against its evidence
    uv run python tools/calibration_evidence.py adopt notebook-run.json   # a GPU reference run (ADR-051)

PLAN §5.3's thresholds are *provisional* until a measured reference backs them (PLAN, preamble). The
measurements live in `baselines/calibration/*.json`: grading runs summarised from `benchtop grade`'s
`results.json` (per suite: episodes, successes, rate and the 95% Wilson interval, stage funnel, failure
categories) and the kinematics and dataset records of `calibrate_kinematics.py` and `calibrate_dataset.py`.
`baselines/calibration/thresholds.json` lists every threshold with the JSON pointer of the reference value it
was calibrated against. A *calibrated* threshold must be met by every reference it names, by at least its
declared margin, and failed by every known-bad reference it names (so the bar separates right from wrong);
a *provisional* one names what blocks its calibration. A threshold may also name the criterion of a
measurement rubric (`rubrics/*.yaml`) that measures it; the criterion must have the same level, comparison
and value, so a rubric and the table cannot drift apart.

GPU thresholds (P3's ACT-state, P4–P6) are measured by a notebook run with `MEASURE = True` (S40, ADR-051).
`adopt` checks such a `notebook-run.json` (a full run on a CUDA GPU, graded officially on the committed
measurement rubric's exam seeds) and copies it to `baselines/gpu/runs/`, printing the evidence references
`thresholds.json` can then name.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import yaml

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

CALIBRATION: Final = Path("baselines/calibration")
THRESHOLDS: Final = CALIBRATION / "thresholds.json"
GPU_RUNS: Final = Path("baselines/gpu/runs")

Op = Literal[">=", ">", "<=", "<"]
_OPS: Final[dict[str, Callable[[float, float], bool]]] = {
    ">=": operator.ge,
    ">": operator.gt,
    "<=": operator.le,
    "<": operator.lt,
}


class EvidenceError(ValueError):
    """A threshold names evidence that does not exist or is not a number."""


def summarise_results(results: Mapping[str, Any]) -> dict[str, Any]:
    """Summarise a `benchtop grade` `results.json` per policy and suite (no per-episode records).

    Args:
        results: The parsed `results.json`.

    Returns:
        `{"policies": {policy id: {"ref", "checkpoint_sha256", "suites": {suite id: summary}}}, ...}`, where a
        suite summary has the task, split, perturbation, episodes, successes, rate, Wilson bounds, stage
        funnel and failure categories.
    """
    policies: dict[str, Any] = {}
    for policy in results["policies"]:
        suites: dict[str, Any] = {}
        for suite in policy["suites"]:
            suites[suite["suite_id"]] = {
                "task": suite["task"],
                "split": suite["split"],
                "region": suite["region"],
                "perturbation": suite["perturbation"],
                "episodes": suite["n"],
                "successes": suite["successes"],
                "rate": suite["rate"],
                "lb95": round(suite["lb95"], 4),
                "ub95": round(suite["ub95"], 4),
                "stage_funnel": {row["stage"]: row["entered"] for row in suite["stage_funnel"]},
                "failure_categories": dict(sorted(suite["taxonomy_counts"].items())),
            }
        policies[policy["id"]] = {
            "ref": policy["ref"],
            "checkpoint_sha256": policy["checkpoint_sha256"],
            "suites": suites,
        }
    fingerprint = results.get("fingerprint") or {}
    return {
        "benchtop_version": results.get("benchtop_version"),
        "sim_version": results.get("sim_version"),
        "seed_list_sha256": results.get("seed_list_sha256"),
        "packages": {
            name: version
            for name, version in sorted((fingerprint.get("packages") or {}).items())
            if name in {"mujoco", "lerobot", "torch"}
        },
        "policies": policies,
    }


def resolve(record: Any, pointer: str) -> Any:  # noqa: ANN401  (JSON)
    """Follow a JSON pointer (`/a/b/0`, RFC 6901) into a parsed JSON document.

    Raises:
        EvidenceError: If a step of the pointer does not exist.
    """
    if not pointer.startswith("/"):
        raise EvidenceError(f"a JSON pointer starts with '/', got {pointer!r}")
    node = record
    for raw in pointer[1:].split("/"):
        key = raw.replace("~1", "/").replace("~0", "~")
        try:
            node = node[int(key)] if isinstance(node, list) else node[key]
        except (KeyError, IndexError, ValueError, TypeError):
            raise EvidenceError(f"{pointer!r} has no {key!r}") from None
    return node


def reference_value(reference: str, root: Path = CALIBRATION) -> float:
    """The number a reference (`file.json#/json/pointer`, relative to `root`) points at.

    Raises:
        EvidenceError: If the file, the pointer or a number is missing.
    """
    name, _, pointer = reference.partition("#")
    path = root / name
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvidenceError(f"cannot read evidence {path}: {exc}") from exc
    value = resolve(document, pointer)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise EvidenceError(f"{reference} is {value!r}, not a finite number")
    return float(value)


@dataclass(frozen=True)
class Threshold:
    """One grading threshold and what backs it.

    Attributes:
        project: Project id, e.g. `p1_kinematics`.
        id: The criterion's name within the project.
        level: `pass`, `merit` or `distinction`.
        op: How a learner's value compares with `value`.
        value: The threshold.
        description: What is measured, in one sentence.
        status: `calibrated` (backed by `evidence`) or `provisional`.
        evidence: References (`file.json#/pointer`) to the reference values the threshold was set against.
        margin: How far beyond the threshold every reference value must be (in the value's unit).
        rejects: References to known-bad values the threshold must fail.
        blocked_by: For a provisional threshold, what its calibration waits for.
        rubric: The measurement rubric's criterion for this threshold (`rubrics/x.yaml#/grades/pass/0`).
        unit: Unit of `value`, if any (`mm`).
        notes: Why the value stands where it does, in plain sentences.
    """

    project: str
    id: str
    level: Literal["pass", "merit", "distinction"]
    op: Op
    value: float
    description: str
    status: Literal["calibrated", "provisional"]
    evidence: tuple[str, ...] = ()
    margin: float = 0.0
    rejects: tuple[str, ...] = ()
    blocked_by: str = ""
    rubric: str = ""
    unit: str = ""
    notes: tuple[str, ...] = field(default=())


_FIELDS: Final = frozenset(Threshold.__dataclass_fields__) - {"project"}
_REQUIRED: Final = frozenset({"id", "level", "op", "value", "description", "status"})
_CHOICES: Final[dict[str, tuple[str, ...]]] = {
    "level": ("pass", "merit", "distinction"),
    "op": tuple(_OPS),
    "status": ("calibrated", "provisional"),
}


def _threshold(path: Path, project: str, entry: Mapping[str, Any]) -> Threshold:
    where = f"{path}: {project}.{entry.get('id', '?')}"
    unknown = sorted(set(entry) - _FIELDS)
    missing = sorted(_REQUIRED - set(entry))
    if unknown or missing:
        raise ValueError(f"{where}: unknown keys {unknown}, missing keys {missing}")
    for key, choices in _CHOICES.items():
        if entry[key] not in choices:
            raise ValueError(f"{where}: {key} must be one of {', '.join(choices)}, got {entry[key]!r}")
    for key in ("value", "margin"):
        number = entry.get(key, 0.0)
        if isinstance(number, bool) or not isinstance(number, int | float) or not math.isfinite(number):
            raise ValueError(f"{where}: {key} must be a finite number, got {number!r}")
    if entry.get("margin", 0.0) < 0:
        raise ValueError(f"{where}: margin must be zero or more, got {entry['margin']!r}")
    values = dict(entry)
    for key in ("evidence", "rejects", "notes"):
        values[key] = tuple(values.get(key, ()))
    return Threshold(project=project, **values)


def load_thresholds(path: Path = THRESHOLDS) -> list[Threshold]:
    """Read and validate the thresholds file (format version 1).

    Args:
        path: The file.

    Returns:
        Every threshold, project by project, in file order.

    Raises:
        ValueError: If the format version is unknown or an entry has an unknown or missing key, an unknown
            level, comparison or status, a value that is not a finite number, or a negative margin; the
            message names the file and the entry.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("version") != 1:
        raise ValueError(f"{path}: unknown thresholds format {document.get('version')!r}")
    return [
        _threshold(path, project, entry)
        for project, entries in document["projects"].items()
        for entry in entries
    ]


def meets(threshold: Threshold, value: float, *, margin: float = 0.0) -> bool:
    """Whether `value` passes `threshold`, with `margin` to spare (in the direction of passing)."""
    compare = _OPS[threshold.op]
    shifted = threshold.value + margin if threshold.op in (">=", ">") else threshold.value - margin
    shifted = round(shifted, 12)  # 0.8 + 0.05 is 0.8500000000000001 in binary floating point
    return compare(value, shifted)


@dataclass(frozen=True)
class Verdict:
    """How a threshold stands against its evidence.

    Attributes:
        threshold: The threshold.
        references: Each evidence reference and its value.
        rejected: Each known-bad reference and its value.
        problems: Why a calibrated threshold is not backed (empty when it is).
    """

    threshold: Threshold
    references: tuple[tuple[str, float], ...]
    rejected: tuple[tuple[str, float], ...]
    problems: tuple[str, ...]


def judge(threshold: Threshold, root: Path = CALIBRATION) -> Verdict:
    """Check a threshold against its evidence.

    A calibrated threshold needs at least one reference; every reference must meet it by `margin` and every
    known-bad value must fail it. A provisional one needs `blocked_by`; its references are reported only.
    """
    references = tuple((ref, reference_value(ref, root)) for ref in threshold.evidence)
    rejected = tuple((ref, reference_value(ref, root)) for ref in threshold.rejects)
    problems: list[str] = []
    name = f"{threshold.project}.{threshold.id}"
    if threshold.status == "calibrated":
        if not references:
            problems.append(f"{name} is calibrated but names no evidence")
        for ref, value in references:
            if not meets(threshold, value, margin=threshold.margin):
                problems.append(
                    f"{name}: {ref} = {value:g} does not meet {threshold.op} {threshold.value:g} "
                    f"with a margin of {threshold.margin:g}"
                )
        for ref, value in rejected:
            if meets(threshold, value):
                problems.append(
                    f"{name}: the known-bad {ref} = {value:g} passes {threshold.op} {threshold.value:g}"
                )
    elif not threshold.blocked_by:
        problems.append(f"{name} is provisional but does not say what blocks its calibration")
    problems += rubric_problems(threshold, root)
    return Verdict(threshold, references, rejected, tuple(problems))


def rubric_problems(threshold: Threshold, root: Path = CALIBRATION) -> list[str]:
    """Where the rubric criterion a threshold names disagrees with it (empty when it agrees or names none).

    Raises:
        EvidenceError: If the rubric cannot be read or the pointer does not lead to a criterion.
    """
    if not threshold.rubric:
        return []
    file, sep, pointer = threshold.rubric.partition("#")
    if not sep:
        raise EvidenceError(f"expected rubrics/FILE.yaml#/grades/LEVEL/INDEX, got {threshold.rubric!r}")
    try:
        document = yaml.safe_load((root / file).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise EvidenceError(f"cannot read rubric {root / file}: {exc}") from exc
    criterion = resolve(document, pointer)
    name = f"{threshold.project}.{threshold.id}"
    if not isinstance(criterion, dict) or not {"op", "value"} <= set(criterion):
        raise EvidenceError(f"{threshold.rubric} is not a criterion with `op` and `value`")
    problems = []
    if not pointer.startswith(f"/grades/{threshold.level}/"):
        problems.append(f"{name} is a {threshold.level} threshold but {threshold.rubric} is not")
    value = criterion["value"]
    if criterion["op"] != threshold.op or not math.isclose(float(value), threshold.value, abs_tol=1e-12):
        problems.append(
            f"{name}: {threshold.op} {threshold.value:g} here, "
            f"{criterion['op']} {value!r} in {threshold.rubric}"
        )
    return problems


def record_problems(record: Mapping[str, Any], repo: Path = Path()) -> list[str]:
    """Why a notebook's `notebook-run.json` cannot calibrate a GPU threshold (empty when it can).

    It can when it is a full run (not the CPU dry run) trained on a CUDA GPU whose exam measurement graded the
    committed measurement rubric officially (no `--episodes` override), every suite at the rubric's episodes.

    Args:
        record: The parsed record.
        repo: The repository root (the committed rubrics are under `baselines/calibration/rubrics/`).
    """
    from benchtop_lab.notebooks import MEASUREMENTS, get_recipe  # noqa: PLC0415  (only `adopt` needs them)
    from benchtop_lab.notebooks.measure import RUBRIC_FOLDER  # noqa: PLC0415

    if record.get("schema_version") != 1:
        return [f"format {record.get('schema_version')!r} is not notebook-run.json version 1"]
    name = record.get("recipe")
    if not isinstance(name, str) or name not in MEASUREMENTS:
        return [f"recipe {name!r} has no reference measurement (there are {', '.join(sorted(MEASUREMENTS))})"]
    problems = []
    if record.get("dry_run") is not False:
        problems.append(
            "this is the CPU dry run (BENCHTOP_DRY_RUN=1, two training steps): run the full recipe"
        )
    if (record.get("accelerator") or {}).get("device") != "cuda":
        problems.append("the run did not train on a CUDA GPU")
    exam = record.get("exam")
    if not isinstance(exam, dict):
        return [*problems, "the record has no exam measurement: run the notebook with MEASURE = True"]
    rubric_path = repo / RUBRIC_FOLDER / MEASUREMENTS[name].rubric_file
    if exam.get("official") is not True:
        problems.append("the exam grade is practice, not official (were its episodes overridden?)")
    if exam.get("rubric_sha256") != hashlib.sha256(rubric_path.read_bytes()).hexdigest():
        problems.append(f"the exam graded a different rubric from {rubric_path}: re-run from this repository")
    if exam.get("exam_salt") != get_recipe(name).project:
        problems.append(
            f"the exam seeds were not {get_recipe(name).project}'s (salt {exam.get('exam_salt')!r})"
        )
    rubric = yaml.safe_load(rubric_path.read_text(encoding="utf-8"))
    graded = exam.get("suites") or {}
    for suite in rubric["suites"]:
        episodes = (graded.get(suite["id"]) or {}).get("episodes")
        if episodes != suite["episodes"]:
            problems.append(
                f"suite {suite['id']}: {episodes!r} episodes graded, the rubric asks for {suite['episodes']}"
            )
    criteria = (exam.get("grade") or {}).get("criteria") or []
    expected = sum(len(rubric["grades"].get(level) or []) for level in ("pass", "merit", "distinction"))
    if len(criteria) != expected:
        problems.append(f"the exam grade has {len(criteria)} criteria, the rubric {expected}")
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
        (f"{criterion['level']} criterion {i}: observed", f"{file}#/exam/grade/criteria/{i}/observed")
        for i, criterion in enumerate(exam["grade"]["criteria"])
    ]
    return rows


def _adopt_command(args: argparse.Namespace) -> int:
    record = json.loads(args.record.read_text(encoding="utf-8"))
    if problems := record_problems(record):
        print(f"{args.record} cannot calibrate a threshold:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    out = args.out or GPU_RUNS / f"{record['recipe']}-{str(record['created'])[:10]}-{record['platform']}.json"
    if out.exists():
        print(f"{out} exists already: pass --out with a new name")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"adopted {args.record} as {out}; references for thresholds.json (relative to {CALIBRATION}):")
    file = Path("..") / out.relative_to(CALIBRATION.parent) if out.is_relative_to(CALIBRATION.parent) else out
    for what, reference in evidence_references(record, file.as_posix()):
        print(f"  {what:<32} {reference}")
    return 0


def _summarise_command(args: argparse.Namespace) -> int:
    runs: dict[str, Any] = {}
    for item in args.runs:
        name, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"expected NAME=RESULTS_JSON, got {item!r}")
        runs[name] = summarise_results(json.loads(Path(path).read_text(encoding="utf-8")))
    record = {"version": 1, "description": args.description, "command": args.command, "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


def _check_command(args: argparse.Namespace) -> int:
    failed = 0
    for threshold in load_thresholds(args.thresholds):
        try:
            verdict = judge(threshold, args.thresholds.parent)
        except EvidenceError as exc:
            print(f"BAD  {threshold.project}.{threshold.id}: {exc}")
            print("     re-run the measurement that writes it (baselines/calibration/README.md lists them)")
            failed += 1
            continue
        values = ", ".join(f"{value:g}" for _, value in verdict.references) or "none"
        mark = "BAD " if verdict.problems else ("ok  " if threshold.status == "calibrated" else "prov")
        print(
            f"{mark} {threshold.project:<24} {threshold.id:<26} {threshold.level:<11} {threshold.status:<11} "
            f"{threshold.op} {threshold.value:g}{threshold.unit and ' ' + threshold.unit}  "
            f"reference: {values}"
        )
        for problem in verdict.problems:
            print(f"    {problem}")
        failed += bool(verdict.problems)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    """Summarise grading runs into evidence, or check every threshold against its evidence."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command_name", required=True)
    summarise = commands.add_parser("summarise", help="write an evidence file from results.json files")
    summarise.add_argument("out", type=Path)
    summarise.add_argument("--description", required=True)
    summarise.add_argument("--command", required=True, help="the command that produced the runs")
    summarise.add_argument("runs", nargs="+", help="NAME=path/to/results.json")
    summarise.set_defaults(handler=_summarise_command)
    check = commands.add_parser("check", help="check every threshold against its evidence")
    check.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    check.set_defaults(handler=_check_command)
    adopt = commands.add_parser(
        "adopt", help="check a GPU notebook's notebook-run.json and keep it as evidence"
    )
    adopt.add_argument("record", type=Path)
    adopt.add_argument(
        "--out", type=Path, help=f"where to keep it (default: {GPU_RUNS}/RECIPE-DATE-PLATFORM.json)"
    )
    adopt.set_defaults(handler=_adopt_command)
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
