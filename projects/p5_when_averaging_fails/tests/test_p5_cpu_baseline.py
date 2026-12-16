# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P5's CPU baseline (S52x, ADR-064 §6) is recorded as it was run, with chapter 5's CPU-path settings.

`reference/cpu-baseline/run.json` records the two `lerobot-train` runs: their config files, steps, times,
losses and every checkpoint file's SHA-256. The config files must hold exactly the policy flags of
chapter 5's CPU commands (only the number of steps is the run's own choice, as chapter 5 tells learners),
and the checkpoint hash must be the grader's (`benchtop_grade.policy_spec`) over the listed files, so a
graded `results.json` can be matched to the run that made it.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from pathlib import Path
from typing import Any, Final

import pytest

PROJECT: Final = Path(__file__).resolve().parents[1]
RECORD: Final = PROJECT / "reference" / "cpu-baseline"
CHAPTER_5: Final = PROJECT / "lesson" / "05-train-both.md"
POLICIES: Final = ("diffusion", "act")
SHA256: Final = re.compile(r"[0-9a-f]{64}")

# S52x is PARTIAL until the training run is recorded; the session that records run.json removes this mark.
pytestmark = pytest.mark.skipif(not (RECORD / "run.json").is_file(), reason="S52x: run.json not recorded yet")


def _json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _run() -> dict[str, Any]:
    return _json(RECORD / "run.json")


def _cpu_commands() -> dict[str, list[str]]:
    """Chapter 5's CPU-path `lerobot-train` commands, as argument lists keyed by policy type."""
    text = CHAPTER_5.read_text(encoding="utf-8")
    block = text[text.index("## The CPU path") :]
    block = block[block.index("```bash") + len("```bash") : block.index("```\n", block.index("```bash") + 7)]
    commands: dict[str, list[str]] = {}
    for line in block.replace("\\\n", " ").splitlines():
        args = shlex.split(line)
        if args[:3] == ["uv", "run", "lerobot-train"]:
            kind = next(a.split("=", 1)[1] for a in args if a.startswith("--policy.type="))
            commands[kind] = args[3:]
    return commands


def _flags(args: list[str], prefix: str) -> dict[str, str]:
    return {
        key.removeprefix(prefix): value
        for key, value in (arg.split("=", 1) for arg in args if arg.startswith(prefix))
    }


def _value(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _tree_sha256(files: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0" + files[name].encode() + b"\n")
    return digest.hexdigest()


def test_the_record_lists_both_policies_with_their_configs() -> None:
    run = _run()
    assert tuple(run["policies"]) == POLICIES
    for record in run["policies"].values():
        assert (RECORD / record["config"]).is_file()
        assert f"--config_path=outputs/cfg/{record['config']}" in record["command"]


def test_chapter_5_has_one_cpu_command_per_policy() -> None:
    assert set(_cpu_commands()) == set(POLICIES)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_config_holds_chapter_5s_policy_flags(policy: str) -> None:
    record = _run()["policies"][policy]
    config = _json(RECORD / record["config"])["policy"]
    wanted = {key: _value(value) for key, value in _flags(_cpu_commands()[policy], "--policy.").items()}
    assert config == wanted


@pytest.mark.parametrize("policy", POLICIES)
def test_the_command_keeps_chapter_5s_data_seed_batch_and_folders(policy: str) -> None:
    record = _run()["policies"][policy]
    chapter = _flags(_cpu_commands()[policy], "--")
    ran = _flags(shlex.split(record["command"]), "--")
    for key in ("dataset.repo_id", "dataset.root", "batch_size", "seed", "output_dir", "job_name"):
        assert ran[key] == chapter[key], key
    assert int(ran["steps"]) == record["steps"] <= int(chapter["steps"])
    assert int(ran["batch_size"]) == record["batch_size"]
    assert int(ran["seed"]) == record["seed"]


@pytest.mark.parametrize("policy", POLICIES)
def test_the_checkpoint_hash_is_the_graders_over_the_listed_files(policy: str) -> None:
    record = _run()["policies"][policy]
    files: dict[str, str] = record["checkpoint_files"]
    assert {"config.json", "model.safetensors"} <= set(files)
    assert all(SHA256.fullmatch(digest) for digest in files.values())
    assert record["checkpoint_sha256"] == _tree_sha256(files)


def test_the_tree_hash_matches_the_graders_function(tmp_path: Path) -> None:
    from benchtop_grade.policy_spec import _tree_sha256 as graders

    (tmp_path / "sub").mkdir()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "sub" / "model.safetensors").write_bytes(b"\x00weights")
    files = {
        p.relative_to(tmp_path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    assert _tree_sha256(files) == graders(tmp_path)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_run_finished_and_its_loss_fell(policy: str) -> None:
    record = _run()["policies"][policy]
    assert record["train_seconds"] > 0
    losses = [point["loss"] for point in record["loss"]]
    assert len(losses) >= 2
    assert losses[-1] < losses[0]


def test_the_demonstrations_are_chapter_5s() -> None:
    demos = _run()["demonstrations"]
    chapter = CHAPTER_5.read_text(encoding="utf-8")
    command = " ".join(demos["command"].split())
    assert command in " ".join(chapter.replace("\\\n", " ").split())
    assert demos["episodes"] == 200 == sum(demos["routes"].values())
