# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`LeRobotCheckpointAdapter` with a fake loaded policy: fast, no torch (S26, ADR-034).

The real ACT and Diffusion checkpoints run in `test_checkpoint_adapter_e2e.py` (slow).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest

import benchtop_grade.checkpoint_adapter as module
from benchtop_core.compat import PolicyCard, PolicyInputFeature
from benchtop_core.errors import BenchtopError
from benchtop_grade.adapters import LeRobotCheckpointAdapter
from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_grade.models import Suite
from benchtop_grade.policy_spec import _summary
from benchtop_grade.runner import SuiteRunner
from benchtop_sim.env import EnvConfig
from benchtop_sim.so101 import HOME

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

STATE_CARD = PolicyCard("act", (PolicyInputFeature("observation.state", "state", (6,)),), (6,), 4)
ENV_CARD = PolicyCard(
    "diffusion",
    (
        PolicyInputFeature("observation.state", "state", (6,)),
        PolicyInputFeature("observation.environment_state", "environment_state", (7,)),
    ),
    (6,),
    8,
)


@dataclass
class FakePolicy:
    """A `LoadedPolicy` that holds the arm still and records what it was given."""

    card: PolicyCard = STATE_CARD
    device: str = "cpu"
    seeds: list[int | None] = field(default_factory=list)
    observations: list[dict[str, object]] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    fail_act: Exception | None = None
    fail_reset: Exception | None = None
    action: object = None

    def reset(self, seed: int | None = None) -> None:
        if self.fail_reset is not None:
            raise self.fail_reset
        self.seeds.append(seed)

    def act(self, observation: Mapping[str, object], task: str = "") -> npt.NDArray[np.float32]:
        if self.fail_act is not None:
            raise self.fail_act
        self.observations.append(dict(observation))
        self.tasks.append(task)
        if self.action is not None:
            return self.action  # type: ignore[return-value]
        return np.asarray(HOME, dtype=np.float32)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakePolicy:
    policy = FakePolicy()
    loads: list[tuple[str, str, dict[str, str], int | None]] = []

    def load(source: str, device: str, *, rename_map: Mapping[str, str], threads: int | None) -> FakePolicy:
        loads.append((source, device, dict(rename_map), threads))
        return policy

    monkeypatch.setattr(module, "read_policy_card", lambda source: policy.card)
    monkeypatch.setattr(module, "resolve_device", lambda device: device)
    monkeypatch.setattr(module, "_load_policy", load)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ckpt").mkdir()
    policy.loads = loads  # type: ignore[attr-defined]
    return policy


def _adapter(**options: object) -> LeRobotCheckpointAdapter:
    values: dict[str, object] = {"policy_inputs": ["state"]}
    values.update(options)
    return LeRobotCheckpointAdapter("ckpt", **values)  # type: ignore[arg-type]


def _run(adapter: LeRobotCheckpointAdapter, task: str = "reach", n: int = 2, **config: object) -> object:
    values: dict[str, object] = {"cameras": (), "episode_length": 3}
    values.update(config)
    runner = SuiteRunner("s26", env_config=EnvConfig(**values), workers=1, progress=False)  # type: ignore[arg-type]
    return runner.run(Suite(id="nominal", task=task, split="train", episodes=n), adapter)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------------------- running


def test_a_suite_runs_the_checkpoint_and_seeds_every_episode(fake: FakePolicy) -> None:
    adapter = _adapter()
    run = _run(adapter)
    assert run.complete  # type: ignore[attr-defined]
    assert [record.seed for record in run.episodes] == fake.seeds  # type: ignore[attr-defined]
    assert all(set(obs) == {"agent_pos"} for obs in fake.observations)
    assert set(fake.tasks) == {""}
    assert fake.loads == [(str(Path("ckpt").resolve()), "cpu", {}, 1)]  # type: ignore[attr-defined]
    assert adapter.describe("reach") == ("lerobot_checkpoint", "ckpt")


def test_environment_state_is_turned_on_for_a_policy_that_reads_it(fake: FakePolicy) -> None:
    fake.card = ENV_CARD
    adapter = _adapter(policy_inputs=["state", "environment_state"])
    assert adapter.needs_environment_state
    _run(adapter)
    assert all(set(obs) == {"agent_pos", "environment_state"} for obs in fake.observations)


def test_language_policies_get_the_episode_instruction(fake: FakePolicy) -> None:
    _run(_adapter(policy_inputs=["state", "language"]), task="sort", n=1)
    assert fake.tasks
    assert all(task.startswith("Put the ") for task in fake.tasks)


@pytest.mark.parametrize(
    "failure",
    [
        {"fail_act": RuntimeError("CUDA out of memory")},
        {"fail_act": BenchtopError("bad image", cause="c", fix="f")},
        {"action": np.zeros(5, np.float32)},
        {"action": np.full(6, np.nan, np.float32)},
        {"fail_reset": ValueError("no queue")},
    ],
)
def test_a_policy_failure_fails_the_episode_not_the_suite(
    fake: FakePolicy, failure: dict[str, object]
) -> None:
    for name, value in failure.items():
        setattr(fake, name, value)
    run = _run(_adapter())
    assert run.complete  # type: ignore[attr-defined]
    assert not any(record.success for record in run.episodes)  # type: ignore[attr-defined]


@pytest.mark.parametrize("error", [MemoryError(), type("OutOfMemoryError", (RuntimeError,), {})("CUDA OOM")])
def test_running_out_of_memory_stops_the_suite(fake: FakePolicy, error: Exception) -> None:
    fake.fail_act = error
    with pytest.raises(SuiteRunnerError, match="ran out of memory") as caught:
        _run(_adapter())
    assert "--workers" in caught.value.fix


def test_policy_act_errors_pass_through_unchanged(fake: FakePolicy) -> None:
    error = PolicyActError("own", cause="c", fix="f")
    fake.fail_act = error
    adapter = _adapter()
    adapter.bind(SimpleNamespace(observation_space=_space()))  # type: ignore[arg-type]
    with pytest.raises(PolicyActError) as caught:
        adapter.act({"agent_pos": np.zeros(6, np.float32)}, {"seed": 1})
    assert caught.value is error


def test_reset_seed_is_none_when_the_runner_gives_none(fake: FakePolicy) -> None:
    adapter = _adapter()
    adapter.bind(SimpleNamespace(observation_space=_space()))  # type: ignore[arg-type]
    adapter.reset({}, {})
    adapter.reset({}, {"seed": np.int64(5)})
    assert fake.seeds == [None, 5]


# ----------------------------------------------------------------------------------------- refusing


def _space() -> object:
    from gymnasium import spaces

    return spaces.Dict({"agent_pos": spaces.Box(-1, 1, (6,), np.float32)})


def test_an_environment_without_the_camera_stops_the_suite(fake: FakePolicy) -> None:
    fake.card = PolicyCard(
        "act", (PolicyInputFeature("observation.images.front", "image", (3, 8, 8)),), (6,), 4
    )
    with pytest.raises(SuiteRunnerError, match="does not render the `front` camera"):
        _run(_adapter(policy_inputs=["front"]))
    assert not fake.loads  # type: ignore[attr-defined]


def test_a_load_failure_stops_the_suite_with_the_original_advice(
    fake: FakePolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise BenchtopError("no weights", cause="missing file", fix="re-save it")

    monkeypatch.setattr(module, "_load_policy", broken)
    with pytest.raises(SuiteRunnerError) as caught:
        _run(_adapter())
    assert (caught.value.what, caught.value.cause, caught.value.fix) == (
        "no weights",
        "missing file",
        "re-save it",
    )


def test_card_and_device_errors_are_raised_when_the_adapter_is_built(
    fake: FakePolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_card(source: str) -> None:
        raise BenchtopError("not a checkpoint", cause="c", fix="f")

    monkeypatch.setattr(module, "read_policy_card", no_card)
    with pytest.raises(SuiteRunnerError, match="not a checkpoint"):
        _adapter()

    def no_gpu(device: str) -> None:
        raise SuiteRunnerError("no gpu", cause="c", fix="f")

    monkeypatch.setattr(module, "resolve_device", no_gpu)
    with pytest.raises(SuiteRunnerError, match="no gpu"):
        _adapter(device="cuda")


def test_a_gpu_runs_with_one_worker(fake: FakePolicy) -> None:
    adapter = _adapter(device="cuda")
    adapter.ensure_workers(1)
    with pytest.raises(SuiteRunnerError, match="runs with one worker, not 3"):
        adapter.ensure_workers(3)
    _adapter().ensure_workers(3)


def test_a_gpu_defaults_to_one_worker(fake: FakePolicy, monkeypatch: pytest.MonkeyPatch) -> None:
    import benchtop_grade.runner as runner_module

    assert _adapter().default_workers_limit is None
    gpu = _adapter(device="cuda")
    assert gpu.default_workers_limit == 1
    monkeypatch.setattr(runner_module, "default_worker_count", lambda: 8)
    assert runner_module._worker_count(None, 5, gpu) == 1
    assert runner_module._worker_count(None, 5, _adapter()) == 5
    assert runner_module._worker_count(3, 5, gpu) == 3  # explicit: ensure_workers refuses it


def test_threads_must_be_positive(fake: FakePolicy) -> None:
    with pytest.raises(SuiteRunnerError, match="threads must be at least 1"):
        _adapter(threads=0)
    assert _adapter(threads=None).threads is None


def test_act_before_bind_is_a_runner_error(fake: FakePolicy) -> None:
    with pytest.raises(SuiteRunnerError, match="before bind"):
        _adapter().act({}, {})


# ----------------------------------------------------------------------------------------- refs


def test_refs_are_relative_or_hub_ids(fake: FakePolicy, tmp_path: Path) -> None:
    assert _adapter().ref == "ckpt"
    assert LeRobotCheckpointAdapter(tmp_path / "ckpt", policy_inputs=["state"]).ref == "ckpt"
    assert LeRobotCheckpointAdapter("someone/act-so101", policy_inputs=["state"]).ref == "someone/act-so101"
    assert _adapter(ref="act-v2").ref == "act-v2"


def test_a_checkpoint_outside_the_project_needs_an_explicit_ref(fake: FakePolicy, tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    with pytest.raises(SuiteRunnerError, match="outside the working directory") as caught:
        LeRobotCheckpointAdapter(outside, policy_inputs=["state"])
    assert str(tmp_path.parent) not in caught.value.what
    assert LeRobotCheckpointAdapter(outside, policy_inputs=["state"], ref="mine").ref == "mine"


def test_a_relative_path_above_the_project_needs_an_explicit_ref(fake: FakePolicy, tmp_path: Path) -> None:
    (tmp_path.parent / f"{tmp_path.name}-up").mkdir()
    with pytest.raises(SuiteRunnerError, match="outside the working directory"):
        LeRobotCheckpointAdapter(f"../{tmp_path.name}-up", policy_inputs=["state"])


def test_a_missing_path_object_is_not_taken_for_a_hub_id(fake: FakePolicy) -> None:
    adapter = LeRobotCheckpointAdapter(Path("ckpts/act"), policy_inputs=["state"], ref="act")
    assert isinstance(adapter.source, Path)
    assert LeRobotCheckpointAdapter("someone/act", policy_inputs=["state"]).source == "someone/act"


def test_an_absolute_ref_is_refused(fake: FakePolicy) -> None:
    with pytest.raises(SuiteRunnerError, match="absolute path"):
        _adapter(ref="/home/someone/ckpt")


# ----------------------------------------------------------------------------------------- lifecycle


def test_pickling_sends_the_recipe_not_the_model(fake: FakePolicy) -> None:
    adapter = _adapter(rename_map={"observation.state": "observation.state"})
    adapter.bind(SimpleNamespace(observation_space=_space()))  # type: ignore[arg-type]
    copy = pickle.loads(pickle.dumps(adapter))  # noqa: S301  (our own object)
    assert copy._policy is None
    assert copy.rename_map == adapter.rename_map
    assert copy.inputs == adapter.inputs
    adapter.close()
    adapter.close()
    with pytest.raises(SuiteRunnerError, match="before bind"):
        adapter.reset({}, {"seed": 1})


def test_for_rubric_takes_the_rubric_inputs_and_image_size(fake: FakePolicy) -> None:
    rubric = SimpleNamespace(policy_inputs=["state", "front"], image_size=(96, 96))
    adapter = LeRobotCheckpointAdapter.for_rubric("ckpt", rubric, ref="act")  # type: ignore[arg-type]
    assert adapter.inputs.state
    assert adapter.ref == "act"


def test_the_report_summary_records_the_cameras_fed_after_a_rename_map(fake: FakePolicy) -> None:
    fake.card = PolicyCard(
        "act",
        (
            PolicyInputFeature("observation.state", "state", (6,)),
            PolicyInputFeature("observation.images.front", "image", (3, 64, 64)),
            PolicyInputFeature("observation.images.cam2", "image", (3, 64, 64)),
        ),
        (6,),
        4,
    )
    renamed = _adapter(
        policy_inputs=["state", "front", "wrist"],
        image_size=(64, 64),
        rename_map={"observation.images.wrist": "observation.images.cam2"},
    )
    summary = _summary(renamed)
    # ADR-063's ablation check reads `cameras`: the environment's cameras, after the rename map.
    assert summary["cameras"] == ["front", "wrist"]
    assert summary["inputs"] == ["observation.state", "observation.images.front", "observation.images.cam2"]
    fake.card = STATE_CARD
    assert _summary(_adapter())["cameras"] == []
