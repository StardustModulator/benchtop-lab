# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The classifier on real MuJoCo episodes: scripted experts made to fail in known ways.

Each adversarial policy wraps a scripted expert and breaks one thing (it freezes, never closes the gripper,
opens it mid-carry, shakes). The episode must get the category that names that one thing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from benchtop_grade.adapters import CallableAdapter, ExpertAdapter, hold_position
from benchtop_grade.episode import run_episode
from benchtop_grade.errors import PolicyActError
from benchtop_grade.models import Suite
from benchtop_grade.runner import SuiteRunner
from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.perturbations import PerturbationSpec
from benchtop_sim.tasks import make_task

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy.typing as npt

    Action = npt.NDArray[np.float32]


class _Broken(ExpertAdapter):
    """The task's expert, with `tweak(step, action)` applied to every action it returns."""

    def __init__(self, tweak: Callable[[int, Action], Action]) -> None:
        super().__init__()
        self._tweak = tweak
        self._step = 0

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        super().reset(obs, info)
        self._step = 0

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> Action:
        action = np.asarray(super().act(obs, info), dtype=np.float32).copy()
        self._step += 1
        return self._tweak(self._step, action)


def _episode(
    task: str, adapter: ExpertAdapter | CallableAdapter, seed: int = 0, perturbation: str | None = None
) -> tuple[str | None, bool]:
    sim = None
    if perturbation is not None:
        family, severity = perturbation.split(":")
        sim = PerturbationSpec(family, int(severity)).build()
    env = BenchtopEnv(make_task(task), EnvConfig(cameras=(), environment_state=True), perturbation=sim)
    try:
        adapter.bind(env)
        record = run_episode(
            env, adapter, seed, make_task(task).stages, perturbation=None if perturbation is None else family
        )
    finally:
        env.close()
    return record.failure_category, record.success


def test_a_still_policy_hesitates() -> None:
    category, success = _episode("reach", CallableAdapter.from_callable(hold_position, ref="hold"))
    assert not success
    assert category == "timeout_hesitation"


def test_a_policy_error_gets_no_category() -> None:
    def refuse(obs: Mapping[str, object], info: Mapping[str, object]) -> Action:
        raise PolicyActError("no", cause="test", fix="none")

    category, success = _episode("reach", CallableAdapter.from_callable(refuse, ref="refuse"))
    assert (category, success) == (None, False)


def test_a_successful_expert_gets_no_category() -> None:
    assert _episode("reach", ExpertAdapter()) == (None, True)


def test_suite_result_counts_the_categories() -> None:
    runner = SuiteRunner("p-2026", env_config=EnvConfig(cameras=()), workers=1, progress=False)
    run = runner.run(
        Suite(id="still", task="reach", split="train", episodes=2),
        CallableAdapter.from_callable(hold_position, ref="hold"),
    )
    assert run.result is not None
    assert run.result.taxonomy_counts == {"timeout_hesitation": 2}
    assert [episode.failure_category for episode in run.episodes] == ["timeout_hesitation"] * 2
    assert all(episode.video is None for episode in run.episodes)


@pytest.mark.slow
def test_frozen_after_reaching_hesitates() -> None:
    frozen: dict[str, Action] = {}

    def freeze(step: int, action: Action) -> Action:
        if step >= 90:
            return frozen.setdefault("pose", action)
        return action

    assert _episode("pick_lift", _Broken(freeze)) == ("timeout_hesitation", False)


@pytest.mark.slow
def test_hovering_without_closing_the_gripper_hesitates() -> None:
    # The expert waits over the cube for a grasp that never comes: it hovers, never trying.
    def keep_open(step: int, action: Action) -> Action:
        action[5] = 50.0
        return action

    assert _episode("pick_lift", _Broken(keep_open)) == ("timeout_hesitation", False)


@pytest.mark.slow
def test_closing_on_nothing_is_a_missed_grasp_even_if_the_arm_then_stalls() -> None:
    def shut(step: int, action: Action) -> Action:
        action[5] = 0.0
        return action

    assert _episode("pick_lift", _Broken(shut)) == ("missed_grasp", False)


@pytest.mark.slow
def test_shaking_is_jitter_but_not_under_action_noise() -> None:
    def shake(step: int, action: Action) -> Action:
        return action + np.float32(8.0 if step % 2 else -8.0)

    category, success = _episode("pick_lift", _Broken(shake))
    assert (category, success) == ("jitter", False)
    noisy, _ = _episode("pick_lift", _Broken(shake), perturbation="action_noise:1")
    assert noisy not in ("jitter", None)


@pytest.mark.slow
def test_opening_the_gripper_mid_lift_drops_the_cube() -> None:
    lifted: dict[str, int] = {}

    def let_go(step: int, action: Action) -> Action:
        # The expert closes on the cube, then lifts; open the jaws once it has lifted for a while.
        if action[5] < 25.0:
            lifted["since"] = lifted.get("since", step)
        if "since" in lifted and step - lifted["since"] > 45:
            action[5] = 60.0
        return action

    category, success = _episode("pick_lift", _Broken(let_go))
    assert not success
    assert category in ("dropped_in_transport", "unstable_grasp")
