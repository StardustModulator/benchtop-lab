# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scaling hand-in evidence: paths that escape the hand-in, and every way a run's training can disagree."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from benchtop_lab.scaling import evidence
from benchtop_lab.scaling.commands import POLICY_TYPE, Recipe
from benchtop_lab.scaling.evidence import inside, same_checkpoint, training_problem

if TYPE_CHECKING:
    from pathlib import Path

RECIPE = Recipe()
CHECKPOINT = "outputs/train/d10/checkpoints/last/pretrained_model"
DATASET = "outputs/data/d10"


def _hand_in(tmp_path: Path, *, episodes: int = 10, **config: object) -> Path:
    """A hand-in with a checkpoint trained by `config` (defaults: the recipe) on a dataset of `episodes`."""
    hand_in = tmp_path / "hand_in"
    checkpoint = hand_in / CHECKPOINT
    checkpoint.mkdir(parents=True)
    values: dict[str, object] = {
        "dataset": {"root": DATASET},
        "policy": {"type": POLICY_TYPE},
        "steps": RECIPE.steps,
        "batch_size": RECIPE.batch_size,
    }
    values.update(config)
    (checkpoint / "train_config.json").write_text(json.dumps(values), encoding="utf-8")
    meta = hand_in / DATASET / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps({"total_episodes": episodes, "total_frames": episodes * 30}), encoding="utf-8"
    )
    return hand_in


# --- inside and same_checkpoint ----------------------------------------------------------------------------


def test_inside_accepts_a_relative_path_and_refuses_escapes(tmp_path: Path) -> None:
    (tmp_path / "base" / "a").mkdir(parents=True)
    base = tmp_path / "base"
    assert inside(base, "a/b.json") == base / "a" / "b.json"
    assert inside(base, "a/../a/b.json") is not None
    assert inside(base, "../secret.json") is None
    assert inside(base, "/etc/passwd") is None


def test_inside_refuses_a_link_that_leaves_the_folder(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    (tmp_path / "outside").mkdir()
    (base / "link").symlink_to(tmp_path / "outside", target_is_directory=True)
    assert inside(base, "link/data.json") is None


def test_inside_refuses_a_link_loop(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    (base / "loop").symlink_to(base / "loop")
    result = inside(base, "loop/x")
    assert result is None or result == base / "loop" / "x"  # strict loop detection differs by Python


def test_same_checkpoint_compares_resolved_paths(tmp_path: Path) -> None:
    run = tmp_path / "checkpoints"
    (run / "020000" / "pretrained_model").mkdir(parents=True)
    (run / "last").symlink_to(run / "020000", target_is_directory=True)
    assert same_checkpoint(
        tmp_path, "checkpoints/020000/pretrained_model", "checkpoints/last/pretrained_model"
    )
    assert not same_checkpoint(
        tmp_path, "checkpoints/010000/pretrained_model", "checkpoints/last/pretrained_model"
    )


def test_same_checkpoint_is_false_when_a_path_cannot_be_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self: Path, strict: bool = False) -> Path:
        raise RuntimeError("symlink loop")

    monkeypatch.setattr(type(tmp_path), "resolve", broken)
    assert same_checkpoint(tmp_path, "a", "a") is False


# --- oversized and unreadable JSON -------------------------------------------------------------------------


def test_a_json_file_over_the_limit_is_not_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "info.json"
    path.write_text('{"total_episodes": 1, "total_frames": 1}', encoding="utf-8")
    monkeypatch.setattr(evidence, "MAX_JSON_BYTES", 8)
    with pytest.raises(ValueError, match="is larger than 8 bytes"):
        evidence._read_json(path)


def test_a_missing_file_is_not_too_large_so_the_read_reports_it(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    assert evidence._too_large(missing) is False
    with pytest.raises(ValueError, match="cannot be read as JSON"):
        evidence._read_json(missing)


@pytest.mark.parametrize(("content", "match"), [(b"\xff\xfe", "cannot be read"), (b"[1]", "JSON object")])
def test_json_that_is_not_an_object_is_refused(tmp_path: Path, content: bytes, match: str) -> None:
    path = tmp_path / "x.json"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=match):
        evidence._read_json(path)


# --- training_problem --------------------------------------------------------------------------------------


def test_a_run_trained_with_the_recipe_on_the_right_size_has_no_problem(tmp_path: Path) -> None:
    assert training_problem(_hand_in(tmp_path), CHECKPOINT, 10, RECIPE) is None


def test_a_checkpoint_outside_the_hand_in_is_a_problem(tmp_path: Path) -> None:
    hand_in = _hand_in(tmp_path)
    problem = training_problem(hand_in, "../elsewhere/pretrained_model", 10, RECIPE)
    assert problem == "its files point outside the hand-in folder"


def test_a_checkpoint_without_train_config_is_a_problem(tmp_path: Path) -> None:
    hand_in = _hand_in(tmp_path)
    (hand_in / CHECKPOINT / "train_config.json").unlink()
    assert (
        training_problem(hand_in, CHECKPOINT, 10, RECIPE) == f"{CHECKPOINT} has no readable train_config.json"
    )


@pytest.mark.parametrize(
    ("config", "shown"),
    [
        ({"steps": 5_000}, f"`{POLICY_TYPE}`, trained for 5,000 steps of 256"),
        ({"batch_size": 64}, "trained for 20,000 steps of 64"),
        ({"policy": {"type": "act"}}, "policy type is `act`"),
        ({"policy": "act"}, "policy type is unknown"),
    ],
)
def test_a_checkpoint_trained_with_another_recipe_is_a_problem(
    tmp_path: Path, config: dict[str, object], shown: str
) -> None:
    problem = training_problem(_hand_in(tmp_path, **config), CHECKPOINT, 10, RECIPE)  # type: ignore[arg-type]
    assert problem is not None
    assert shown in problem
    assert f"not chapter 2's {POLICY_TYPE} recipe (20,000 steps of 256)" in problem


def test_a_training_dataset_outside_the_hand_in_is_a_problem(tmp_path: Path) -> None:
    hand_in = _hand_in(tmp_path, dataset={"root": "../../shared/d10"})
    problem = training_problem(hand_in, CHECKPOINT, 10, RECIPE)
    assert problem == "its training dataset ../../shared/d10 is outside the hand-in folder"


def test_a_dataset_whose_info_links_out_is_a_problem(tmp_path: Path) -> None:
    hand_in = _hand_in(tmp_path)
    meta = hand_in / DATASET / "meta"
    outside = tmp_path / "outside.json"
    outside.write_text('{"total_episodes": 10, "total_frames": 300}', encoding="utf-8")
    (meta / "info.json").unlink()
    (meta / "info.json").symlink_to(outside)
    assert training_problem(hand_in, CHECKPOINT, 10, RECIPE) == (
        f"its training dataset {DATASET} is outside the hand-in folder"
    )


def test_a_missing_or_unreadable_dataset_is_a_problem(tmp_path: Path) -> None:
    hand_in = _hand_in(tmp_path)
    info = hand_in / DATASET / "meta" / "info.json"
    info.write_text('{"total_episodes": "ten"}', encoding="utf-8")
    assert training_problem(hand_in, CHECKPOINT, 10, RECIPE) == f"its training dataset {DATASET} is missing"
    info.unlink()
    assert training_problem(hand_in, CHECKPOINT, 10, RECIPE) == f"its training dataset {DATASET} is missing"


def test_a_dataset_of_another_size_is_a_problem(tmp_path: Path) -> None:
    problem = training_problem(_hand_in(tmp_path, episodes=50), CHECKPOINT, 10, RECIPE)
    assert problem == f"its checkpoint was trained on 50 demonstrations ({DATASET})"
