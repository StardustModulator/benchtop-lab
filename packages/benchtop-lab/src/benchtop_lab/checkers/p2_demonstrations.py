# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P2's checker: measure the ten checks of `projects/p2_demonstrations/rubric.yaml` from a hand-in (ADR-058).

| Check | Measured from |
| --- | --- |
| `dataset_episodes` | episodes in `outputs/pick_place-expert` (the doctor's count of the data files) |
| `doctor_errors`, `doctor_score` | `benchtop data check` on that dataset, re-run here |
| `workspace_coverage` | share of D11's grid cells over the recorded training region holding a cube start |
| `diagnosis_correct`, `diagnosis_wrong` | `outputs/diagnosis.yaml` against the exam seed's planted problems |
| `teleop_episodes` | successful episodes of `outputs/pick_place-teleop`, from its recording log |
| `teleop_errors`, `teleop_score` | `benchtop data check` on the teleoperated dataset, re-run here |
| `teleop_idle_episodes` | episodes of the teleoperated dataset that D4 names |

The dataset doctor runs as `benchtop data check <folder>` does with its defaults (D11 judges the region the
recording log names), so the scores are the ones the learner saw; the handed-in `doctor-report.json` is
evidence only, since it can be edited. Both datasets must carry Benchtop's recording log naming `pick_place`,
the right recorder (`benchtop-demo` or `benchtop-teleop`) and the `in_distribution` region, so coverage is
always measured over the training region; a dataset without it is refused and its checks are not met.

What this cannot rule out: the recording log is a file the learner can edit, like the report, so its kind
and its success flags are trusted (the data cannot be replayed here). As with the quiz key (ADR-053), the
checker raises the cost of misreporting rather than ruling it out; P2 runs on the honour system.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_lab.checkers import Measured, Measurement

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_data import DoctorReport
    from benchtop_data.dataset import DoctorDataset

__all__ = [
    "DIAGNOSIS",
    "EXPERT",
    "REGION",
    "TASK",
    "TELEOP",
    "measure",
    "measure_diagnosis",
    "measure_expert",
    "measure_teleop",
    "read_diagnosis",
]

EXPERT: Final = "outputs/pick_place-expert"
TELEOP: Final = "outputs/pick_place-teleop"
DIAGNOSIS: Final = "outputs/diagnosis.yaml"
TASK: Final = "pick_place"
REGION: Final = "in_distribution"
MAX_JSON_BYTES: Final = 16 * 1024 * 1024
MAX_YAML_BYTES: Final = 64 * 1024
_RECORD: Final = {
    EXPERT: ("benchtop-demo", f"uv run benchtop demo {TASK} --episodes 100 --cameras none --out {EXPERT}"),
    TELEOP: ("benchtop-teleop", f"uv run benchtop teleop {TASK} --episodes 10 --cameras none --out {TELEOP}"),
}


def _say(error: BenchtopError) -> str:
    """A grader error as one detail: what happened, then the next step."""
    return f"{error.what} Next: {error.fix}" if error.fix else error.what


def _read(path: Path, limit: int) -> str:
    """A UTF-8 text file of at most `limit` bytes, read from one open handle."""
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        msg = f"{path.name} is more than the {limit:,} bytes this checker reads"
        raise ValueError(msg)
    return data.decode("utf-8", errors="replace")


@dataclass(frozen=True, slots=True)
class _Checked:
    """A dataset the doctor ran on, with its recording log's episodes."""

    dataset: DoctorDataset
    report: DoctorReport
    log_episodes: list[object]


def _recording_log(folder: str, root: Path) -> tuple[list[object] | None, str]:
    """The recording log's episodes, or why the dataset is refused (ADR-058)."""
    from benchtop_lab.data.workspace import RECORDING_LOG  # noqa: PLC0415

    kind, record = _RECORD[folder]
    again = f"record it again with `{record}`"
    path = root / RECORDING_LOG
    if not path.is_file():
        why = f"`{folder}` has no recording log (`{RECORDING_LOG.as_posix()}`)"
        return None, (
            f"{why}, so its task and region are unknown; {again} (copies made by "
            "`lerobot-edit-dataset` drop the log: hand in the original folder, or the one "
            "`outputs/trim.py` wrote)"
        )
    try:
        data = json.loads(_read(path, MAX_JSON_BYTES))
    except (OSError, ValueError, RecursionError) as error:
        return None, f"the recording log of `{folder}` is not readable JSON ({error}); {again}"
    config = data.get("config") if isinstance(data, dict) else None
    episodes = data.get("episodes") if isinstance(data, dict) else None
    if not isinstance(config, dict) or not isinstance(episodes, list):
        return None, f"the recording log of `{folder}` has no config or episodes; {again}"
    wanted = {"kind": kind, "task": TASK, "region": REGION}
    for key, value in wanted.items():
        if config.get(key) != value:
            said = config.get(key)
            return None, (
                f"the recording log of `{folder}` says {key} `{said}`, and P2 grades `{value}` "
                f"(kind, task and region must be {kind}, {TASK} and {REGION}); {again}"
            )
    return episodes, ""


def _check(folder: str, hand_in: Path) -> _Checked | str:
    """Run the doctor on a hand-in dataset as `benchtop data check` does, or say why it cannot."""
    from benchtop_data import DoctorConfig, diagnose  # noqa: PLC0415
    from benchtop_data.dataset import load_dataset  # noqa: PLC0415
    from benchtop_lab.data.commands import with_recorded_area  # noqa: PLC0415

    root = hand_in / folder
    if not root.is_dir():
        return f"no dataset at `{folder}`: record it with `{_RECORD[folder][1]}`"
    episodes, why = _recording_log(folder, root)
    if episodes is None:
        return why
    try:
        config, _ = with_recorded_area(DoctorConfig(), str(root), None, None)
        dataset = load_dataset(root)
        report = diagnose(dataset, config=config)
    except BenchtopError as error:
        return f"`benchtop data check {folder}` could not read it: {_say(error)}"
    return _Checked(dataset, report, episodes)


def _doctor(checked: _Checked, errors_id: str, score_id: str, folder: str) -> tuple[Measured, Measured]:
    from benchtop_data import Severity  # noqa: PLC0415

    report = checked.report
    errors = [finding.check_id for finding in report.findings if finding.severity is Severity.ERROR]
    named = f" ({', '.join(sorted(set(errors)))})" if errors else ""
    found = Measured(
        errors_id, float(len(errors)), f"{len(errors)} error-level findings{named} in `{folder}`"
    )
    if report.score is None:
        return found, Measured(score_id, None, "the dataset doctor ran no check, so there is no score")
    score = Measured(
        score_id, float(report.score), f"`benchtop data check {folder}` scored {report.score}/100"
    )
    return found, score


def _coverage(checked: _Checked, root: Path) -> Measured:
    """D11's grid over the recorded region: the share of cells holding at least one cube start."""
    from benchtop_data import DoctorConfig  # noqa: PLC0415
    from benchtop_data.checks.workspace import start_positions  # noqa: PLC0415
    from benchtop_data.coverage import grid_coverage  # noqa: PLC0415
    from benchtop_lab.data.workspace import recorded_area  # noqa: PLC0415

    recorded = recorded_area(root)
    if recorded is None or recorded.area is None:  # pragma: no cover  (pick_place always has an area)
        note = recorded.note if recorded is not None else "no recording log"
        return Measured("workspace_coverage", None, f"no training region to measure coverage over: {note}")
    positions = start_positions(checked.dataset)
    if positions is None or "cube" not in positions.objects:
        return Measured(
            "workspace_coverage",
            None,
            f"`{EXPERT}` has no cube positions (`observation.environment_state`): record it with "
            f"`{_RECORD[EXPERT][1]}`",
        )
    _, cube = positions.points("cube")
    settings = DoctorConfig().coverage
    grid = grid_coverage(
        cube, recorded.area, rows=settings.rows, cols=settings.cols, margin=settings.margin_m
    )
    share = grid.occupied / grid.cells
    detail = (
        f"the cube starts in {grid.occupied} of the {grid.cells} cells of D11's "
        f"{settings.rows}×{settings.cols} grid over {TASK}'s {REGION} region ({share:.0%})"
    )
    return Measured("workspace_coverage", round(share, 4), detail)


def measure_expert(hand_in: Path) -> tuple[Measured, ...]:
    """Measure `dataset_episodes`, `doctor_errors`, `doctor_score` and `workspace_coverage`."""
    ids = ("dataset_episodes", "doctor_errors", "doctor_score", "workspace_coverage")
    checked = _check(EXPERT, hand_in)
    if isinstance(checked, str):
        return tuple(Measured(check, None, checked) for check in ids)
    episodes = len(checked.dataset.episodes)
    counted = Measured("dataset_episodes", float(episodes), f"{episodes} episodes in `{EXPERT}`")
    errors, score = _doctor(checked, "doctor_errors", "doctor_score", EXPERT)
    return counted, errors, score, _coverage(checked, hand_in / EXPERT)


def _successes(checked: _Checked) -> Measured:
    entries = checked.log_episodes
    episodes = len(checked.dataset.episodes)
    if len(entries) != episodes:
        detail = (
            f"0 counted: the recording log lists {len(entries)} episodes but `{TELEOP}` holds {episodes} "
            "(episodes were added, removed or merged after recording); hand in the folder you recorded "
            "(trimming keeps every episode, so it keeps them in step)"
        )
        return Measured("teleop_episodes", 0.0, detail)
    wins = sum(1 for entry in entries if isinstance(entry, dict) and entry.get("success") is True)
    return Measured("teleop_episodes", float(wins), f"{wins} of {episodes} episodes in `{TELEOP}` succeeded")


def _idle(checked: _Checked) -> Measured:
    named = sorted({k for f in checked.report.findings if f.check_id == "D4" for k in f.episodes})
    if not named:
        return Measured("teleop_idle_episodes", 0.0, "D4 names no episode: no idle start or end")
    shown = ", ".join(str(k) for k in named)
    detail = f"D4 names {len(named)} episode{'s' if len(named) != 1 else ''} ({shown}): trim them (chapter 5)"
    return Measured("teleop_idle_episodes", float(len(named)), detail)


def measure_teleop(hand_in: Path) -> tuple[Measured, ...]:
    """Measure `teleop_episodes`, `teleop_errors`, `teleop_score` and `teleop_idle_episodes`."""
    ids = ("teleop_episodes", "teleop_errors", "teleop_score", "teleop_idle_episodes")
    checked = _check(TELEOP, hand_in)
    if isinstance(checked, str):
        return tuple(Measured(check, None, checked) for check in ids)
    errors, score = _doctor(checked, "teleop_errors", "teleop_score", TELEOP)
    return _successes(checked), errors, score, _idle(checked)


def read_diagnosis(path: Path) -> tuple[str, ...]:
    """The problem names in a diagnosis file, in order (`problems: [{problem: <name>, ...}, ...]`).

    Raises:
        ValueError: If the file is too large, not YAML, or not in the answer format.
    """
    import yaml  # noqa: PLC0415

    try:
        data = yaml.safe_load(_read(path, MAX_YAML_BYTES))
    except yaml.YAMLError as error:
        msg = f"it is not YAML ({error})"
        raise ValueError(msg) from error
    problems = data.get("problems") if isinstance(data, dict) else None
    if not isinstance(problems, list):
        msg = "it has no `problems:` list"
        raise ValueError(msg)
    names = []
    for k, entry in enumerate(problems, start=1):
        name = entry.get("problem") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name.strip():
            msg = f"entry {k} of `problems:` has no `problem:` name"
            raise ValueError(msg)
        names.append(name.strip())
    return tuple(names)


def measure_diagnosis(project: Path, hand_in: Path) -> tuple[Measured, Measured]:
    """Measure `diagnosis_correct` and `diagnosis_wrong` against the exam's planted problems."""
    from benchtop_lab.checkers.p2_exam import EXAM_FILE, draw_problems, load_exam  # noqa: PLC0415

    ids = ("diagnosis_correct", "diagnosis_wrong")
    path = hand_in / DIAGNOSIS
    if not path.is_file():
        why = f"no `{DIAGNOSIS}`: diagnose the exam dataset (chapter 7) and write your answer there"
        return Measured(ids[0], None, why), Measured(ids[1], None, why)
    try:
        names = read_diagnosis(path)
    except (OSError, ValueError, RecursionError) as error:
        why = f"`{DIAGNOSIS}` cannot be graded: {error}. Use chapter 7's format"
        return Measured(ids[0], None, why), Measured(ids[1], None, why)
    try:
        planted = draw_problems(load_exam(project / EXAM_FILE))
    except BenchtopError as error:
        why = f"the exam's answer key cannot be drawn: {_say(error)}"
        return Measured(ids[0], None, why), Measured(ids[1], None, why)
    named = set(names)
    right = len(named & planted)
    wrong = sorted(named - planted)
    repeated = " (a name given twice counts once)" if len(named) != len(names) else ""
    correct = Measured(
        ids[0], float(right), f"{right} of the {len(planted)} planted problems named{repeated}"
    )
    return correct, Measured(ids[1], float(len(wrong)), _wrong_detail(wrong))


def _wrong_detail(wrong: list[str]) -> str:
    """How many named problems were not planted, without saying which real problem names those were.

    Naming them would give the answer away: list every problem and the rest is the key. Entries that are not
    problem names at all (check ids, typos) can be named, since they are never planted.
    """
    from benchtop_data.broken import PROBLEMS  # noqa: PLC0415

    detail = f"{len(wrong)} named that were not planted"
    unknown = [name for name in wrong if name not in PROBLEMS]
    if unknown:
        detail += (
            f"; not problem names: {', '.join(unknown)} (use the names in `uv run benchtop data broken "
            "--list`; a check id belongs in `check:`)"
        )
    return detail


def measure(project: Path, hand_in: Path) -> Measurement:
    """Measure every P2 check from a hand-in.

    Args:
        project: The project folder (`projects/p2_demonstrations`), which holds the exam's `exam.yaml`.
        hand_in: The folder with `outputs/` (the project folder when learners grade their own work).

    Returns:
        The ten checks in the rubric's order; a value is `None` when it could not be measured.
    """
    return Measurement(
        (*measure_expert(hand_in), *measure_diagnosis(project, hand_in), *measure_teleop(hand_in))
    )
