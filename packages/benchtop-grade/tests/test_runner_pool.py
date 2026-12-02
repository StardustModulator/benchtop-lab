# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Suite runner: the pool stops promptly, setup errors keep their message, policy errors fail one
episode, checkpoint I/O errors are explained, and an episode does not depend on the ones before it."""

from __future__ import annotations

import os
import textwrap
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest

import benchtop_grade.adapters as adapters_module
from benchtop_grade.adapters import CallableAdapter, ExpertAdapter, PolicyAdapter
from benchtop_grade.checkpoint import Checkpoint, RunPlan
from benchtop_grade.episode import build_env, resolved_config, run_episode
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import EpisodeRecord, PerturbationSpec, Suite
from benchtop_grade.runner import SuiteRunner
from benchtop_sim.env import EnvConfig
from benchtop_sim.experts import PlanError

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy.typing as npt

    from benchtop_sim.env import BenchtopEnv

SALT = "p3-2026"


def _runner(episode_length: int = 2, **overrides: object) -> SuiteRunner:
    overrides.setdefault("workers", 1)
    overrides.setdefault("progress", False)
    config = EnvConfig(cameras=(), episode_length=episode_length)
    return SuiteRunner(SALT, env_config=config, **overrides)  # type: ignore[arg-type]


def _suite(n: int, task: str = "reach", **overrides: object) -> Suite:
    values: dict[str, object] = {"id": "nominal", "task": task, "split": "train", "episodes": n}
    values.update(overrides)
    return Suite(**values)  # type: ignore[arg-type]


def _plan(**overrides: object) -> RunPlan:
    values: dict[str, object] = {
        "suite_id": "nominal",
        "task": "reach",
        "split": "train",
        "region": "in_distribution",
        "exam_salt": SALT,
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


# The pool -----------------------------------------------------------------------------------------

_STOPPING_POLICY = textwrap.dedent(
    """
    import os

    import numpy as np

    from benchtop_grade.errors import SuiteRunnerError


    def act(obs, info):
        seed = info["seed"]
        with open(os.environ["S25_POOL_LOG"], "a", encoding="utf-8") as log:
            log.write(f"{seed}\\n")
        if seed == 5:
            raise SuiteRunnerError("stop here", cause="The test stops the suite.", fix="None needed.")
        return np.asarray(obs["agent_pos"], dtype=np.float32)
    """
)


def test_a_failing_seed_stops_the_pool_without_running_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "s25_stopping_policy.py").write_text(_STOPPING_POLICY, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    log = tmp_path / "started.txt"
    monkeypatch.setenv("S25_POOL_LOG", str(log))

    with pytest.raises(SuiteRunnerError, match="stop here"):
        _runner(workers=2).run(_suite(200), CallableAdapter("s25_stopping_policy:act"))

    started = set(log.read_text(encoding="utf-8").split())
    # Seeds run in plan order with at most two jobs per worker submitted, so only a handful start.
    assert "5" in started
    assert len(started) <= 5 + 1 + 2 * 2, sorted(started, key=int)
    size = log.stat().st_size
    time.sleep(1.0)
    assert log.stat().st_size == size  # nothing keeps running after run() has raised


def test_a_worker_setup_error_keeps_its_message_in_a_pool(capfd: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SuiteRunnerError, match="Could not import") as caught:
        _runner(workers=2).run(_suite(4), CallableAdapter("s25_no_such_module:act"))
    assert "python -c" in caught.value.fix
    assert "Exception in initializer" not in capfd.readouterr().err


class _BrokenBind(PolicyAdapter):
    kind = "callable"
    ref = "broken"

    def bind(self, env: BenchtopEnv) -> None:
        del env
        raise RuntimeError("no device")

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        del obs, info

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        raise AssertionError("never reached")


def test_a_setup_error_in_process_is_explained() -> None:
    with pytest.raises(SuiteRunnerError, match="no device") as caught:
        _runner().run(_suite(2), _BrokenBind())
    assert "workers=1" in caught.value.fix


def test_a_user_bind_error_is_a_suite_runner_error() -> None:
    class Policy:
        def bind(self, env: object) -> None:
            raise RuntimeError("no camera")

        def act(self, obs: Mapping[str, object]) -> npt.NDArray[np.float32]:
            raise AssertionError("never reached")

    with pytest.raises(SuiteRunnerError, match="bind"):
        _runner().run(_suite(1), CallableAdapter.from_callable(Policy(), ref="policy"))


# Policy errors fail one episode -------------------------------------------------------------------


def test_an_expert_plan_error_fails_only_that_episode(monkeypatch: pytest.MonkeyPatch) -> None:
    class Unreachable:
        def __init__(self, fail_reset: bool) -> None:
            self.fail_reset = fail_reset

        def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
            if self.fail_reset and info["seed"] == 0:
                raise PlanError("no IK solution at reset", position_error_m=0.05, orientation_error_rad=0.1)

        def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
            if info["seed"] == 1:
                raise PlanError("no IK solution", position_error_m=0.05, orientation_error_rad=0.1)
            return np.asarray(obs["agent_pos"], dtype=np.float32)

    for fail_reset in (False, True):
        monkeypatch.setattr(adapters_module, "make_expert", lambda env, f=fail_reset: Unreachable(f))
        run = _runner().run(_suite(3), ExpertAdapter("reach"))
        assert run.complete
        assert [episode.seed for episode in run.episodes] == [0, 1, 2]
        assert run.episodes[1].steps < 2  # stopped at the failing step
        assert run.episodes[2].steps == 2
        assert (run.episodes[0].steps == 0) is fail_reset


def test_a_callable_reset_error_fails_only_that_episode() -> None:
    class Policy:
        def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
            if info["seed"] == 0:
                raise KeyError("missing state")

        def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
            return np.asarray(obs["agent_pos"], dtype=np.float32)

    run = _runner().run(_suite(2), CallableAdapter.from_callable(Policy(), ref="policy"))
    assert run.complete
    assert [(episode.seed, episode.steps) for episode in run.episodes] == [(0, 0), (1, 2)]


# Checkpoint I/O -----------------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file permissions that bind root")
def test_checkpoint_write_errors_are_explained(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    checkpoint = Checkpoint(_plan(), path)
    path.chmod(0o444)
    try:
        with pytest.raises(SuiteRunnerError, match="Could not append"):
            checkpoint.append(EpisodeRecord(seed=0, success=False, stage_reached=None, steps=2))
        path.chmod(0o644)
        path.write_bytes(path.read_bytes().rstrip(b"\n"))
        path.chmod(0o444)
        with pytest.raises(SuiteRunnerError, match="cut-off last line"):
            Checkpoint(_plan(), path)
    finally:
        path.chmod(0o644)


def test_checkpoints_are_ascii_and_a_non_utf8_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    record = EpisodeRecord(seed=0, success=False, stage_reached=None, steps=2, instruction="put it — there ✓")
    Checkpoint(_plan(), path).append(record)
    assert path.read_bytes().isascii()  # a cut at any byte still leaves valid UTF-8
    assert Checkpoint(_plan(), path).ordered() == [record]

    path.write_bytes(path.read_bytes() + b'{"seed":1,"instruction":"\xe2\x80')
    with pytest.raises(SuiteRunnerError, match="not UTF-8"):
        Checkpoint(_plan(), path)


def test_a_torn_plan_line_starts_the_checkpoint_over(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_bytes(b'{"schema_version":1,"suite_id":"nom')
    assert Checkpoint(_plan(), path).pending() == [0, 1]
    assert path.read_text(encoding="utf-8").count("\n") == 1


# An episode does not depend on the ones before it ------------------------------------------------


@pytest.mark.parametrize(
    "perturbation",
    [
        None,
        PerturbationSpec(family="action_noise", severity=3),
        PerturbationSpec(family="latency", severity=3),
        PerturbationSpec(family="object_mass", severity=3),
        PerturbationSpec(family="friction", severity=3),
    ],
    ids=["nominal", "action_noise", "latency", "object_mass", "friction"],
)
def test_an_episode_is_the_same_after_others_or_alone(perturbation: PerturbationSpec | None) -> None:
    config = resolved_config(
        EnvConfig(cameras=(), episode_length=8),
        region="in_distribution",
        task="push",
        environment_state=False,
    )
    adapter = CallableAdapter("benchtop_grade.adapters:hold_position")
    stages = ("contact", "push", "settle")

    def episodes(seeds: list[int]) -> list[EpisodeRecord]:
        env = build_env("push", config, perturbation)
        try:
            adapter.bind(env)
            return [run_episode(env, adapter, seed, stages) for seed in seeds]
        finally:
            adapter.close()
            env.close()

    after_others = episodes([0, 1, 2])[-1]
    alone = episodes([2])[0]
    assert after_others.model_dump() == alone.model_dump()


@pytest.mark.slow
def test_the_reach_expert_succeeds_identically_on_one_and_two_workers() -> None:
    config = EnvConfig(cameras=())
    one = SuiteRunner(SALT, env_config=config, workers=1, progress=False).run(
        _suite(3), ExpertAdapter("reach")
    )
    two = SuiteRunner(SALT, env_config=config, workers=2, progress=False).run(
        _suite(3), ExpertAdapter("reach")
    )
    assert one.result is not None
    assert two.result is not None
    assert one.result.successes >= 2
    assert one.result.model_dump(mode="json") == two.result.model_dump(mode="json")
