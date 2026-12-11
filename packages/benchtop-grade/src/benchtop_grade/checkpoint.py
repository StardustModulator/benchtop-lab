# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Resume file for a suite run: one plan line, then one episode per line.

A [SuiteResult][benchtop_grade.models.SuiteResult] cannot be saved until every seed has run, because its
counts and Wilson interval are checked against the episodes. The checkpoint is the partial file: a JSON
line for the [RunPlan][benchtop_grade.checkpoint.RunPlan], then one JSON line per finished
[EpisodeRecord][benchtop_grade.models.EpisodeRecord]. Each line is flushed and `fsync`ed before the next
episode starts, so a killed process loses at most the episode that was in flight.

A last line that was cut off mid-write (no newline, and not valid JSON) is dropped on the next load. Any
earlier line that does not parse is an error. Resuming with a different suite, salt, seed list, policy or
environment is refused; the message names the fields that differ.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Annotated

from pydantic import Field, ValidationError

from benchtop_core.schema import StrictModel
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import (
    EpisodeRecord,
    Identifier,
    InstructionSet,
    PerturbationSpec,
    PolicyKind,
    Region,
    Split,
    TaskName,
)

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["Checkpoint", "RunPlan"]

_SALT_MAX: int = 200
"""Same limit as `Results.exam_salt`."""


class RunPlan(StrictModel):
    """Everything that decides which episodes a suite run will produce.

    Two runs with the same plan and the same policy produce the same records. A checkpoint resumes only
    when its plan still matches the call.

    Attributes:
        schema_version: Version of this checkpoint format.
        suite_id: Rubric suite id.
        task: Task that was run.
        split: Seed split.
        region: Workspace region objects were placed in.
        perturbation: Perturbation applied to every episode, if any.
        instructions: `sort` only: the instruction wordings, `train` or `held_out` (`None`: the default).
        exam_salt: Salt the exam seeds were derived from. Stored for every split so the file says which
            project the run belonged to; train and val seeds do not depend on it.
        seeds: Every seed this run will execute, in report order.
        stages: The task's stages, in order. The funnel is counted against this list.
        policy_kind: How the policy was loaded.
        policy_ref: What was loaded (a short name, an import path or a relative path).
        fps: Control rate, steps per second.
        episode_length: Step limit used for every episode.
        cameras: Cameras observed, in order. Empty for a state-only run.
        image_height: Image height in pixels.
        image_width: Image width in pixels.
        environment_state: Whether observations included object poses.
        joint_noise: Half-width of the initial joint noise, in LeRobot units.
        camera_jitter_m: Half-width of the camera-position jitter, in metres.
    """

    schema_version: Annotated[int, Field(ge=1, le=1)] = 1
    suite_id: Identifier
    task: TaskName
    split: Split
    region: Region
    perturbation: PerturbationSpec | None = None
    instructions: InstructionSet | None = None
    exam_salt: Annotated[str, Field(min_length=1, max_length=_SALT_MAX)]
    seeds: list[Annotated[int, Field(ge=0, lt=2**63)]]
    stages: list[Identifier]
    policy_kind: PolicyKind
    policy_ref: Annotated[str, Field(min_length=1, max_length=500)]
    fps: Annotated[int, Field(ge=1)]
    episode_length: Annotated[int, Field(ge=1)]
    cameras: list[Annotated[str, Field(min_length=1, max_length=64)]]
    image_height: Annotated[int, Field(ge=1)]
    image_width: Annotated[int, Field(ge=1)]
    environment_state: bool
    joint_noise: Annotated[float, Field(ge=0)]
    camera_jitter_m: Annotated[float, Field(ge=0)]


class Checkpoint:
    """Episodes of one plan, in memory and optionally on disk.

    Args:
        plan: The run this file belongs to.
        path: Where to read and append episodes. `None` keeps them in memory only (no resume).

    Raises:
        SuiteRunnerError: If `path` exists and is not a checkpoint of `plan`.
    """

    def __init__(self, plan: RunPlan, path: Path | None = None) -> None:
        self.plan = plan
        self.path = path
        self._episodes: dict[int, EpisodeRecord] = {}
        self._allowed = frozenset(plan.seeds)
        if path is not None:
            self._load_or_create(path)

    def pending(self) -> list[int]:
        """Seeds in the plan that have no record yet, in plan order."""
        return [seed for seed in self.plan.seeds if seed not in self._episodes]

    def ordered(self) -> list[EpisodeRecord]:
        """Records written so far, in plan order (not the order they finished)."""
        return [self._episodes[seed] for seed in self.plan.seeds if seed in self._episodes]

    def append(self, record: EpisodeRecord) -> None:
        """Store one finished episode and, when a path is set, append it to the file.

        Args:
            record: The episode. Its seed must be in the plan and not already stored.

        Raises:
            SuiteRunnerError: If the seed is unknown or already recorded, or the file cannot be written.
        """
        if record.seed not in self._allowed:
            raise SuiteRunnerError(
                f"Episode seed {record.seed} is not in this suite's seed list.",
                cause="The runner only records seeds from the plan.",
                fix="This is a bug in the suite runner; keep the checkpoint and report it.",
            )
        if record.seed in self._episodes:
            raise SuiteRunnerError(
                f"Seed {record.seed} is already in the checkpoint.",
                cause="The episode was written twice.",
                fix="This is a bug in the suite runner; keep the checkpoint and report it.",
            )
        if self.path is not None:
            _append_line(self.path, record.model_dump(mode="json"))
        self._episodes[record.seed] = record

    def _load_or_create(self, path: Path) -> None:
        if path.exists() and path.is_dir():
            raise SuiteRunnerError(
                f"Checkpoint path {path} is a directory.",
                cause="The resume file has to be a file of JSON lines.",
                fix="Pass a file path, for example outputs/grade/nominal.jsonl.",
            )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SuiteRunnerError(
                f"Could not create the directory for checkpoint {path}: {exc}.",
                cause="The path is not writable.",
                fix="Choose a checkpoint path in a directory you can write to.",
            ) from exc
        if not path.exists() or path.stat().st_size == 0:
            _create(path, self.plan)
        loaded = _read(path)
        if loaded is None:  # the plan line itself was cut off, so nothing was recorded yet
            _create(path, self.plan)
            loaded = _read(path)
        if loaded is None:  # pragma: no cover  (_create just wrote the plan line)
            raise SuiteRunnerError(
                f"Checkpoint {path} is still empty after writing its plan line.",
                cause="Another process truncated the file while this run opened it.",
                fix="Make sure only one run uses this checkpoint path, then rerun.",
            )
        plan, episodes = loaded
        if plan != self.plan:
            fields = _differing(plan, self.plan)
            listed = ", ".join(fields) if fields else "the plan"
            raise SuiteRunnerError(
                f"Checkpoint {path} does not match this run ({listed} differ).",
                cause="The file was written for a different suite, salt, seed list, policy or environment.",
                fix=(
                    "Resume with the same arguments, or choose a new checkpoint path. "
                    "Deleting this file starts the suite over."
                ),
            )
        self._episodes = episodes


def _differing(found: RunPlan, expected: RunPlan) -> list[str]:
    """Field names whose values differ, in the model's field order."""
    found_dump = found.model_dump()
    expected_dump = expected.model_dump()
    return [name for name in expected_dump if found_dump.get(name) != expected_dump[name]]


def _create(path: Path, plan: RunPlan) -> None:
    """Write the plan as the file's first line.

    An empty file left from a failed start is replaced. A file that already has content is left for
    the caller to read (another process won the race to create it).
    """
    line = _dumps(plan.model_dump(mode="json")) + "\n"
    try:
        handle = path.open("x", encoding="utf-8")
    except FileExistsError:
        if path.stat().st_size != 0:
            return
        handle = path.open("w", encoding="utf-8")
    with handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)


def _fsync_directory(directory: Path) -> None:
    """Make the new file's directory entry durable. Skipped where a directory cannot be opened (Windows)."""
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _append_line(path: Path, payload: object) -> None:
    try:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(_dumps(payload) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise SuiteRunnerError(
            f"Could not append to checkpoint {path}: {exc}.",
            cause="The file cannot be written (permissions, a full disk, or a directory in the way).",
            fix="Choose a checkpoint path you can write to and rerun; finished episodes stay in the file.",
        ) from exc


def _dumps(payload: object) -> str:
    # ASCII only: every byte is a whole character, so a write cut off anywhere still leaves valid UTF-8.
    return json.dumps(payload, allow_nan=False, ensure_ascii=True, separators=(",", ":"))


def _read(path: Path) -> tuple[RunPlan, dict[int, EpisodeRecord]] | None:
    """Return the plan and the episodes, or `None` when the file is empty once a torn tail is cut off.

    A truncated final line is removed from the file.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SuiteRunnerError(
            f"Could not read checkpoint {path}: {exc}.",
            cause="The file is not readable.",
            fix="Check the path and the permissions, then rerun.",
        ) from exc
    except UnicodeDecodeError as exc:
        raise SuiteRunnerError(
            f"Checkpoint {path} is not UTF-8 text ({exc.reason} at byte {exc.start}).",
            cause="The file was edited, or it is not a suite checkpoint (they are plain ASCII JSON lines).",
            fix="Delete the file and rerun, or pass the path of the run's own checkpoint.",
        ) from exc
    raw = _drop_truncated_tail(path, raw)
    lines = raw.splitlines()
    if not lines:
        return None
    if not lines[0].strip():
        raise SuiteRunnerError(
            f"Checkpoint {path} has no plan line.",
            cause="Its first line is blank, so it is not a checkpoint this runner wrote.",
            fix="Delete the file and rerun. Nothing in it can be resumed.",
        )
    plan = _parse_plan(lines[0], path)
    episodes: dict[int, EpisodeRecord] = {}
    allowed = set(plan.seeds)
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        record = _parse_episode(line, path, number)
        if record.seed not in allowed:
            raise SuiteRunnerError(
                f"Checkpoint {path} line {number} records seed {record.seed}, which is not in the plan.",
                cause="The file was edited, or two runs wrote to it.",
                fix="Delete the file and rerun, or restore it from a copy that matches the plan.",
            )
        if record.seed in episodes:
            raise SuiteRunnerError(
                f"Checkpoint {path} records seed {record.seed} more than once (line {number}).",
                cause="The file was edited, or an episode was appended twice.",
                fix="Delete the file and rerun. Do not edit a checkpoint by hand.",
            )
        episodes[record.seed] = record
    return plan, episodes


def _drop_truncated_tail(path: Path, raw: str) -> str:
    """Drop a final line that was cut off mid-write, or finish a complete one with its newline.

    The file is never rewritten in place: a torn tail is cut with `os.truncate` at the end of the last
    complete line (whose bytes are already durable), and a complete last value only gains its newline. Both
    are `fsync`ed, so a second kill during the repair can lose at most the torn line, never a finished
    episode.
    """
    if not raw or raw.endswith("\n"):
        return raw
    head, newline, last = raw.rpartition("\n")
    try:
        json.loads(last)
    except json.JSONDecodeError:
        _truncate_after_last_newline(path)
        return f"{head}{newline}" if head else ""
    # A complete JSON value with no trailing newline is still a finished line.
    _append_newline(path)
    return raw + "\n"


def _truncate_after_last_newline(path: Path) -> None:
    try:
        data = path.read_bytes()
        os.truncate(path, data.rfind(b"\n") + 1)
        _fsync(path)
    except OSError as exc:
        raise _repair_error(path, exc) from exc


def _append_newline(path: Path) -> None:
    try:
        with path.open("ab") as handle:
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise _repair_error(path, exc) from exc


def _fsync(path: Path) -> None:
    with path.open("rb+") as handle:
        os.fsync(handle.fileno())


def _repair_error(path: Path, exc: OSError) -> SuiteRunnerError:
    return SuiteRunnerError(
        f"Could not repair the cut-off last line of checkpoint {path}: {exc}.",
        cause="The file cannot be written (permissions, a full disk, or a read-only mount).",
        fix="Make the checkpoint writable and rerun; finished episodes stay in the file.",
    )


def _parse_plan(line: str, path: Path) -> RunPlan:
    try:
        payload = json.loads(line)
    except json.JSONDecodeError as exc:
        raise SuiteRunnerError(
            f"Checkpoint {path} does not start with a JSON plan: {exc}.",
            cause="The first line was cut off or the file is not a suite checkpoint.",
            fix="Delete the file and rerun. Nothing in it can be resumed.",
        ) from exc
    version = payload.get("schema_version") if isinstance(payload, dict) else None
    if version != 1:
        raise SuiteRunnerError(
            f"Checkpoint {path} has schema_version {version!r}; this Benchtop Lab reads version 1.",
            cause=(
                "The file was written by a different version of the suite runner, or it is not a checkpoint."
            ),
            fix="Finish that run with the version that wrote the file, or start a new checkpoint path.",
        )
    try:
        return RunPlan.model_validate(payload)
    except ValidationError as exc:
        raise SuiteRunnerError(
            f"Checkpoint {path} has a plan this version cannot read.",
            cause=str(exc),
            fix="Delete the file and rerun, or finish the run with the Benchtop Lab that wrote it.",
        ) from exc


def _parse_episode(line: str, path: Path, number: int) -> EpisodeRecord:
    try:
        return EpisodeRecord.model_validate_json(line)
    except (ValidationError, ValueError) as exc:
        raise SuiteRunnerError(
            f"Checkpoint {path} line {number} is not an episode record.",
            cause=str(exc),
            fix="Delete the file and rerun. Do not edit a checkpoint by hand.",
        ) from exc
