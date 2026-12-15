# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What a results file may record as a policy ref, what counts as an action, and batch-grading refusals."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from benchtop_core.errors import BenchtopError
from benchtop_grade import batch as batch_module
from benchtop_grade.batch import grade_batch, submission_policies
from benchtop_grade.documents import load_rubric
from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_grade.policy_adapter import act_failed, as_action, check_ref

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_grade.models import Rubric

RUBRIC = """\
schema_version: 1
project: p0_batch
title: "Batch test"
task: reach
policies: [fast, slow]
policy_inputs: [state]
suites:
  - {id: nominal, episodes: 1}
grades:
  pass:
    - {suite: nominal, metric: success_rate, op: ">=", value: 0.5, policy: fast}
"""


# --- check_ref ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ref", ["replay", "recs/episodes.npz", "p1.expert:PickLiftFSM", "a" * 500, "ab:c"])
def test_check_ref_accepts_short_relative_names(ref: str) -> None:
    assert check_ref(ref) == ref


@pytest.mark.parametrize("ref", ["", "   ", " replay", "replay\t", None, 3, b"replay"])
def test_check_ref_refuses_empty_padded_or_non_string_refs(ref: object) -> None:
    with pytest.raises(SuiteRunnerError, match="must be a non-empty string without surrounding spaces"):
        check_ref(ref)


@pytest.mark.parametrize("ref", ["a\nb", "a\x00b", "a\x1bb", "a\x7fb"])
def test_check_ref_refuses_control_characters(ref: str) -> None:
    with pytest.raises(SuiteRunnerError, match="contains a control character"):
        check_ref(ref)


@pytest.mark.parametrize(
    "ref", ["/home/me/run", "~/run", "\\\\server\\share", "file:///tmp/x", "C:\\Users\\me", "d:/data", "x:"]
)
def test_check_ref_refuses_absolute_paths_on_every_platform(ref: str) -> None:
    with pytest.raises(SuiteRunnerError, match="is an absolute path"):
        check_ref(ref)


def test_check_ref_refuses_more_than_500_characters() -> None:
    with pytest.raises(SuiteRunnerError, match="Policy ref is 501 characters; the maximum is 500"):
        check_ref("a" * 501)


# --- as_action and act_failed ------------------------------------------------------------------------------


def test_as_action_returns_a_float32_copy() -> None:
    source = np.arange(6, dtype=np.float64)
    action = as_action(source)
    assert action.dtype == np.float32
    action[0] = 99
    assert source[0] == 0
    as_list = as_action([1, 2, 3, 4, 5, 6])
    assert as_list.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


@pytest.mark.parametrize("value", ["home", {"a": 1}, object(), [[1, 2], [3]]])
def test_as_action_refuses_values_that_are_not_numbers(value: object) -> None:
    with pytest.raises(PolicyActError, match="which is not a joint target"):
        as_action(value)


@pytest.mark.parametrize(
    "value",
    [[1.0] * 5, [1.0] * 7, np.zeros((1, 6)), [0, 0, 0, 0, 0, np.nan], [0, 0, np.inf, 0, 0, 0], 3.0, None],
)
def test_as_action_refuses_the_wrong_shape_or_non_finite_targets(value: object) -> None:
    with pytest.raises(PolicyActError, match="not six finite joint targets"):
        as_action(value)


def test_act_failed_names_the_exception() -> None:
    error = act_failed(KeyError("camera"))
    assert isinstance(error, PolicyActError)
    assert error.what == "The policy raised KeyError: 'camera'"
    assert "other seeds still run" in error.fix


# --- batch grading -----------------------------------------------------------------------------------------


@pytest.fixture
def rubric(tmp_path: Path) -> tuple[Rubric, Path]:
    path = tmp_path / "rubric.yaml"
    path.write_text(RUBRIC, encoding="utf-8")
    return load_rubric(path), path


def _checkpoint(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")


def test_submission_policies_finds_each_named_folder_in_either_layout(
    tmp_path: Path, rubric: tuple[Rubric, Path]
) -> None:
    folder = tmp_path / "alice"
    _checkpoint(folder / "policies" / "fast")
    _checkpoint(folder / "policies" / "slow" / "pretrained_model")
    found = submission_policies(folder, rubric[0])
    assert list(found) == ["fast", "slow"]
    assert found["slow"].endswith("policies/slow")


def test_submission_policies_lists_every_missing_folder(tmp_path: Path, rubric: tuple[Rubric, Path]) -> None:
    folder = tmp_path / "bob"
    (folder / "policies" / "fast").mkdir(parents=True)  # a folder without config.json is not a checkpoint
    with pytest.raises(BenchtopError, match="has no checkpoint at policies/fast/, policies/slow/") as info:
        submission_policies(folder, rubric[0])
    assert "at policies/fast/" in str(info.value.fix)


def test_a_linked_submission_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "carol"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(BenchtopError, match="Submission carol is a symbolic link"):
        batch_module._refuse_unsafe(link)


def test_pickles_are_listed_five_at_a_time(tmp_path: Path) -> None:
    folder = tmp_path / "dave"
    folder.mkdir()
    for index in range(7):
        (folder / f"weights{index}.pkl").write_bytes(b"\x80\x04")
    with pytest.raises(BenchtopError, match=r"weights4\.pkl and 2 more\.") as info:
        batch_module._refuse_unsafe(folder)
    assert "weights5.pkl" not in str(info.value)


def test_a_single_pickle_is_named_without_a_count(tmp_path: Path) -> None:
    folder = tmp_path / "erin"
    folder.mkdir()
    (folder / "model.pt").write_bytes(b"\x80\x04")
    with pytest.raises(BenchtopError) as info:
        batch_module._refuse_unsafe(folder)
    assert info.value.what.endswith("refuses: model.pt.")


def test_batch_refuses_an_output_folder_inside_the_submissions(
    tmp_path: Path, rubric: tuple[Rubric, Path]
) -> None:
    submissions = tmp_path / "submissions"
    _checkpoint(submissions / "alice" / "policies" / "fast")
    with pytest.raises(BenchtopError, match="is inside the submissions folder"):
        grade_batch(rubric[0], rubric[1], submissions, submissions / "grades")
    assert not (submissions / "grades").exists()
