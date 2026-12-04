# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Deploying a clinic case: the hidden conditions, the observation and the environment."""

import numpy as np
import pytest

from benchtop_lab.clinic import FAULTS, AssignedCase, CaseFile, Deployment, assign
from benchtop_lab.clinic.deploy import (
    VISION_PERTURBATION,
    Conditions,
    assigned_case,
    conditions,
    deployment_env,
    observe,
)
from benchtop_lab.clinic.record import TRACKER, place_names, rest_tracker
from benchtop_sim import make_expert
from benchtop_sim.demo import record_episode


def _case(fault: str) -> AssignedCase:
    return AssignedCase("case-1", 1, FAULTS[fault], 0, FAULTS[fault].vision, 0)


@pytest.mark.parametrize("fault", list(FAULTS))
def test_only_two_faults_hide_in_the_deployment(fault: str) -> None:
    case, clean = conditions(_case(fault)), conditions(_case(fault), clean=True)
    if fault == "camera-moved":
        assert case == Conditions(perturbation=VISION_PERTURBATION)
        assert clean == Conditions()
    else:  # every state case reads the parked leader, in both variants, so no case stands out
        assert case == clean == Conditions(appended=rest_tracker())
    assert (FAULTS[fault].where == "deployment") == (case.perturbation is not None)


def test_the_parked_leader_reads_a_point_above_the_table_in_front_of_the_arm() -> None:
    x, y, z = rest_tracker()
    assert 0.0 < z < 0.4
    assert np.hypot(x, y) < 0.5


def test_observe_appends_the_hidden_readings_as_float32() -> None:
    obs = {"agent_pos": np.zeros(6, np.float32), "environment_state": np.arange(14, dtype=np.float32)}
    seen = observe(obs, Conditions(appended=(1.0, 2.0, 3.0)))
    assert seen["environment_state"].dtype == np.float32
    np.testing.assert_array_equal(seen["environment_state"], [*range(14), 1.0, 2.0, 3.0])
    assert obs["environment_state"].shape == (14,)  # the simulator's observation is left alone
    plain = observe(obs, Conditions())
    assert plain == obs
    assert plain is not obs


def _file(case: AssignedCase, *, variant: str = "case", cameras: tuple[str, ...] = ()) -> CaseFile:
    return CaseFile(
        label=case.label,
        seed=case.seed,
        vision=case.vision,
        variant=variant,  # type: ignore[arg-type]
        instruction="Put the red cube in the box.",
        episodes=10,
        digest="0" * 64,
        deployment=Deployment(
            task="pick_place",
            cameras=cameras,
            image_size=(96, 96) if cameras else None,
            environment_state=() if cameras else (*place_names(), *TRACKER),
        ),
        generator="benchtop-lab 0.0.0",
    )


@pytest.mark.parametrize(("seed", "vision"), [(0, False), (7, False), (7, True), (99, True)])
def test_a_case_file_leads_back_to_its_answer_key(seed: int, vision: bool) -> None:
    for case in assign(seed, vision=vision):
        assert assigned_case(_file(case)) == case


def test_the_expert_still_succeeds_in_a_state_deployment_and_the_policy_sees_the_tracker() -> None:
    leader = next(case for case in assign(0) if case.fault.id == "leader-in-view")
    env = deployment_env(_file(leader))
    try:
        assert env.perturbation is None
        assert env.config.cameras == ()
        frames: list[dict[str, object]] = []
        summary = record_episode(env, make_expert(env), 123, frames.append)
        assert summary.success  # the deployment is the recording's world: the scripted expert still works
        obs, _ = env.reset(seed=124)
        seen = observe(obs, conditions(assigned_case(_file(leader))))
        assert seen["environment_state"].shape == (14 + len(TRACKER),)
        np.testing.assert_allclose(seen["environment_state"][14:], rest_tracker(), rtol=1e-6)
    finally:
        env.close()


@pytest.mark.render
@pytest.mark.parametrize("variant", ["case", "clean"])
def test_the_vision_deployment_knocks_the_front_camera_only_in_the_case(variant: str) -> None:
    filmed = next(case for case in assign(7, vision=True) if case.fault.vision)
    env = deployment_env(_file(filmed, variant=variant, cameras=("front",)), render_mode="rgb_array")
    try:
        obs, _ = env.reset(seed=5)
        assert obs["pixels"]["front"].shape == (96, 96, 3)
        assert "environment_state" not in obs
        assert (env.perturbation is None) == (variant == "clean")
    finally:
        env.close()
