# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint files: a damaged or foreign file is refused with a plain message, never resumed silently."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest

import benchtop_grade.checkpoint as checkpoint_module
from benchtop_grade.checkpoint import Checkpoint, RunPlan
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import EpisodeRecord

if TYPE_CHECKING:
    from pathlib import Path


def _plan(**overrides: object) -> RunPlan:
    values: dict[str, object] = {
        "suite_id": "nominal",
        "task": "reach",
        "split": "train",
        "region": "in_distribution",
        "exam_salt": "p3-2026",
        "seeds": [0, 1],
        "stages": ["reach", "hold"],
        "policy_kind": "callable",
        "policy_ref": "hold",
        "fps": 30,
        "episode_length": 2,
        "cameras": [],
        "image_height": 128,
        "image_width": 128,
        "environment_state": False,
        "joint_noise": 0.0,
        "camera_jitter_m": 0.0,
    }
    values.update(overrides)
    return RunPlan(**values)  # type: ignore[arg-type]


def _record(seed: int) -> EpisodeRecord:
    return EpisodeRecord(seed=seed, success=False, stage_reached=None, steps=2)


def _plan_line(plan: RunPlan | None = None) -> str:
    return checkpoint_module._dumps((plan or _plan()).model_dump(mode="json")) + "\n"


def _record_line(seed: int) -> str:
    return _record(seed).model_dump_json() + "\n"


def test_in_memory_checkpoint_tracks_pending_and_orders_by_plan() -> None:
    checkpoint = Checkpoint(_plan(seeds=[5, 3, 9]))
    checkpoint.append(_record(9))
    checkpoint.append(_record(5))
    assert checkpoint.pending() == [3]
    assert [record.seed for record in checkpoint.ordered()] == [5, 9]


def test_append_refuses_a_seed_outside_the_plan() -> None:
    with pytest.raises(SuiteRunnerError, match="seed 7 is not in this suite's seed list"):
        Checkpoint(_plan()).append(_record(7))


def test_append_refuses_a_seed_twice_and_leaves_the_file_alone(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    checkpoint = Checkpoint(_plan(), path)
    checkpoint.append(_record(0))
    before = path.read_text(encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match="Seed 0 is already in the checkpoint"):
        checkpoint.append(_record(0))
    assert path.read_text(encoding="utf-8") == before
    assert before.count("\n") == 2


def test_a_new_checkpoint_creates_its_folder_and_writes_the_plan(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "er" / "run.jsonl"
    Checkpoint(_plan(), path)
    assert path.read_text(encoding="utf-8") == _plan_line()


def test_an_empty_file_is_replaced_by_the_plan(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text("", encoding="utf-8")
    assert Checkpoint(_plan(), path).pending() == [0, 1]
    assert path.read_text(encoding="utf-8") == _plan_line()


def test_a_cut_off_plan_line_is_rewritten(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(_plan_line()[:40], encoding="utf-8")
    assert Checkpoint(_plan(), path).pending() == [0, 1]
    assert path.read_text(encoding="utf-8") == _plan_line()


def test_a_complete_last_line_without_newline_is_kept_and_finished(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(_plan_line() + _record_line(1).rstrip("\n"), encoding="utf-8")
    assert Checkpoint(_plan(), path).pending() == [0]
    assert path.read_text(encoding="utf-8").endswith("}\n")


def test_blank_episode_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(_plan_line() + "\n   \n" + _record_line(0), encoding="utf-8")
    assert Checkpoint(_plan(), path).pending() == [1]


def test_a_directory_is_not_a_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(SuiteRunnerError, match="is a directory"):
        Checkpoint(_plan(), tmp_path)


def test_an_unwritable_parent_is_reported(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match="Could not create the directory for checkpoint"):
        Checkpoint(_plan(), blocker / "run.jsonl")


def test_a_file_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_bytes(b"\xff\xfe not text\n")
    with pytest.raises(SuiteRunnerError, match="is not UTF-8 text"):
        Checkpoint(_plan(), path)


def test_an_unreadable_file_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(_plan_line(), encoding="utf-8")

    def denied(self: Path, *args: object, **kwargs: object) -> str:
        raise PermissionError("denied")

    monkeypatch.setattr(type(path), "read_text", denied)
    with pytest.raises(SuiteRunnerError, match=r"Could not read checkpoint .*denied"):
        Checkpoint(_plan(), path)


def test_a_blank_first_line_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text("\n" + _plan_line(), encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match="has no plan line"):
        Checkpoint(_plan(), path)


def test_a_first_line_that_is_not_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text("seed,success\n", encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match="does not start with a JSON plan"):
        Checkpoint(_plan(), path)


@pytest.mark.parametrize("payload", [[1, 2], {"schema_version": 2}, {"suite_id": "x"}])
def test_a_plan_of_another_schema_version_is_refused(tmp_path: Path, payload: object) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match="this Benchtop Lab reads version 1"):
        Checkpoint(_plan(), path)


def test_a_version_1_plan_missing_fields_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps({"schema_version": 1, "suite_id": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match="has a plan this version cannot read") as info:
        Checkpoint(_plan(), path)
    assert "task" in str(info.value.cause)


def test_a_line_that_is_not_an_episode_is_refused_with_its_number(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(_plan_line() + _record_line(0) + '{"seed": -1}\n', encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match="line 3 is not an episode record"):
        Checkpoint(_plan(), path)


def test_an_episode_outside_the_plan_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(_plan_line() + _record_line(42), encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match="line 2 records seed 42, which is not in the plan"):
        Checkpoint(_plan(), path)


def test_an_episode_recorded_twice_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(_plan_line() + _record_line(1) + _record_line(1), encoding="utf-8")
    with pytest.raises(SuiteRunnerError, match=r"records seed 1 more than once \(line 3\)"):
        Checkpoint(_plan(), path)


def test_a_different_plan_lists_the_fields_that_differ(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    Checkpoint(_plan(), path)
    with pytest.raises(SuiteRunnerError, match=r"\(exam_salt, seeds differ\)"):
        Checkpoint(_plan(exam_salt="other", seeds=[0, 1, 2]), path)


def test_create_keeps_a_file_another_process_already_wrote(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    other = _plan_line(_plan(suite_id="other"))
    path.write_text(other, encoding="utf-8")
    checkpoint_module._create(path, _plan())
    assert path.read_text(encoding="utf-8") == other


def test_directory_fsync_tolerates_a_folder_it_cannot_open_or_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_open(*args: object, **kwargs: object) -> int:
        raise OSError("cannot open a directory here")

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", no_open)
        checkpoint_module._fsync_directory(tmp_path)

    closed: list[int] = []
    real_close = os.close

    def no_fsync(descriptor: int) -> None:
        raise OSError("fsync not supported")

    def spy_close(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)

    monkeypatch.setattr(os, "fsync", no_fsync)
    monkeypatch.setattr(os, "close", spy_close)
    checkpoint_module._fsync_directory(tmp_path)
    assert len(closed) == 1


def test_a_torn_tail_that_cannot_be_repaired_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(_plan_line() + '{"seed": 0, "succ', encoding="utf-8")

    def read_only(*args: object, **kwargs: object) -> None:
        raise OSError("read-only file system")

    monkeypatch.setattr(os, "truncate", read_only)
    with pytest.raises(SuiteRunnerError, match="Could not repair the cut-off last line") as info:
        Checkpoint(_plan(), path)
    assert "read-only" in str(info.value)


def test_a_missing_newline_that_cannot_be_added_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(_plan_line() + _record_line(0).rstrip("\n"), encoding="utf-8")

    def no_sync(descriptor: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", no_sync)
    with pytest.raises(SuiteRunnerError, match=r"Could not repair the cut-off last line.*disk full"):
        Checkpoint(_plan(), path)
