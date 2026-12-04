# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Evidence for the projects' grading thresholds, and the check that each one rests on it (S38, ADR-045).

    uv run python tools/calibration_evidence.py summarise baselines/calibration/p1-expert.json \\
        --description "..." --command "benchtop grade ..." expert=outputs/.../results.json
    uv run python tools/calibration_evidence.py check            # every threshold against its evidence

PLAN §5.3's thresholds are *provisional* until a measured reference backs them (PLAN, preamble). The
measurements live in `baselines/calibration/*.json`: grading runs summarised from `benchtop grade`'s
`results.json` (per suite: episodes, successes, rate and the 95% Wilson interval, stage funnel, failure
categories) and the kinematics and dataset records of `calibrate_kinematics.py` and `calibrate_dataset.py`.
`baselines/calibration/thresholds.json` lists every threshold with the JSON pointer of the reference value it
was calibrated against. A *calibrated* threshold must be met by every reference it names, by at least its
declared margin, and failed by every known-bad reference it names (so the bar separates right from wrong);
a *provisional* one names what blocks its calibration.
"""

from __future__ import annotations

import argparse
import json
import operator
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

CALIBRATION: Final = Path("baselines/calibration")
THRESHOLDS: Final = CALIBRATION / "thresholds.json"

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
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise EvidenceError(f"{reference} is {value!r}, not a number")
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
    unit: str = ""
    notes: tuple[str, ...] = field(default=())


def load_thresholds(path: Path = THRESHOLDS) -> list[Threshold]:
    """Read the thresholds file (format version 1)."""
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("version") != 1:
        raise ValueError(f"{path}: unknown thresholds format {document.get('version')!r}")
    thresholds = []
    for project, entries in document["projects"].items():
        for entry in entries:
            values = dict(entry)
            for key in ("evidence", "rejects", "notes"):
                values[key] = tuple(values.get(key, ()))
            thresholds.append(Threshold(project=project, **values))
    return thresholds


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
    return Verdict(threshold, references, rejected, tuple(problems))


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
        verdict = judge(threshold, args.thresholds.parent)
        values = ", ".join(f"{value:g}" for _, value in verdict.references) or "none"
        mark = "ok " if not verdict.problems else "BAD"
        print(
            f"{mark} {threshold.project:<22} {threshold.id:<26} {threshold.level:<11} {threshold.status:<11} "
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
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
