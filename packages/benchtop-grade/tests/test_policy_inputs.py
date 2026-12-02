# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Matching a checkpoint's inputs to a rubric's `policy_inputs` (S26, ARCHITECTURE §8)."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium import spaces

from benchtop_core.compat import PolicyCard, PolicyInputFeature
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.policy_inputs import InputPlan, plan_policy_inputs

STATE = PolicyInputFeature("observation.state", "state", (6,))
ENV = PolicyInputFeature("observation.environment_state", "environment_state", (14,))


def _image(camera: str, height: int = 64, width: int = 64) -> PolicyInputFeature:
    return PolicyInputFeature(f"observation.images.{camera}", "image", (3, height, width))


def _card(*inputs: PolicyInputFeature, action: tuple[int, ...] = (6,)) -> PolicyCard:
    return PolicyCard("act", inputs, action, 4)


def _space(*, cameras: dict[str, tuple[int, int]] | None = None, env: int | None = None) -> spaces.Dict:
    entries: dict[str, spaces.Space[object]] = {"agent_pos": spaces.Box(-1, 1, (6,), np.float32)}
    if cameras:
        entries["pixels"] = spaces.Dict(
            {name: spaces.Box(0, 255, (h, w, 3), np.uint8) for name, (h, w) in cameras.items()}
        )
    if env is not None:
        entries["environment_state"] = spaces.Box(-1, 1, (env,), np.float32)
    return spaces.Dict(entries)


# ------------------------------------------------------------------------------------------ accepted


def test_state_and_environment_state_are_passed_when_the_rubric_grants_them() -> None:
    plan = plan_policy_inputs(_card(STATE, ENV), ["state", "environment_state"])
    assert plan == InputPlan(True, 14, (), None, language=False)


def test_cameras_come_in_environment_order_with_the_rubric_size() -> None:
    card = _card(_image("wrist"), STATE, _image("front"))
    plan = plan_policy_inputs(card, ["wrist", "front", "state", "language"], image_size=(64, 64))
    assert plan.cameras == ("front", "wrist")
    assert plan.image_size == (64, 64)
    assert plan.language


def test_a_rubric_may_grant_more_than_the_policy_reads() -> None:
    plan = plan_policy_inputs(_card(STATE), ["state", "environment_state", "front", "wrist"])
    assert plan == InputPlan(True, None, (), None, language=False)


def test_a_renamed_camera_is_read_from_the_environment_camera() -> None:
    card = _card(_image("top", 48, 64))
    plan = plan_policy_inputs(
        card,
        ["front"],
        image_size=(48, 64),
        rename_map={"observation.images.front": "observation.images.top"},
    )
    assert plan.cameras == ("front",)
    assert plan.image_size == (48, 64)


# ------------------------------------------------------------------------------------------ refused


@pytest.mark.parametrize(
    ("card", "inputs", "message"),
    [
        (_card(STATE, ENV), ["state"], "do not grant `environment_state`"),
        (_card(_image("front")), ["state", "wrist"], "do not grant `front`"),
        (_card(STATE), ["front"], "do not grant `state`"),
        (_card(_image("top")), ["front"], "observation.images.top, which no Benchtop environment provides"),
        (_card(STATE, action=(7,)), ["state"], r"actions of shape \(7,\)"),
        (_card(PolicyInputFeature("observation.state", "state", (5,))), ["state"], "joint state is state"),
        (_card(PolicyInputFeature("observation.state", "image", (6,))), ["state"], "joint state is state"),
        (
            _card(PolicyInputFeature("observation.environment_state", "environment_state", (2, 7))),
            ["environment_state"],
            "flat vector",
        ),
        (
            _card(PolicyInputFeature("observation.images.front", "image", (1, 64, 64))),
            ["front"],
            r"image \(3, H, W\)",
        ),
        (_card(STATE), ["state", "smell"], "unknown inputs"),
    ],
)
def test_mismatches_are_errors(card: PolicyCard, inputs: list[str], message: str) -> None:
    with pytest.raises(SuiteRunnerError, match=message) as caught:
        plan_policy_inputs(card, inputs)
    assert "never changes it" in caught.value.cause
    assert "policy_inputs grant" in caught.value.fix


def test_every_problem_is_listed_at_once() -> None:
    with pytest.raises(SuiteRunnerError) as caught:
        plan_policy_inputs(_card(STATE, ENV, _image("wrist"), action=(2,)), ["front"])
    what = caught.value.what
    for needle in ("`state`", "`environment_state`", "`wrist`", "actions of shape"):
        assert needle in what


def test_camera_size_must_match_the_rubric() -> None:
    with pytest.raises(SuiteRunnerError, match="front camera input is 96x96; the rubric renders 128x128"):
        plan_policy_inputs(_card(_image("front", 96, 96)), ["front"], image_size=(128, 128))


def test_cameras_of_different_sizes_cannot_share_one_environment() -> None:
    card = _card(_image("front", 64, 64), _image("wrist", 32, 32))
    with pytest.raises(SuiteRunnerError, match="different sizes"):
        plan_policy_inputs(card, ["front", "wrist"])


@pytest.mark.parametrize(
    ("card", "rename_map", "message"),
    [
        (
            _card(_image("front")),
            {"observation.images.front": "observation.images.top"},
            "would never receive it",
        ),
        (
            _card(_image("front"), _image("wrist")),
            {"observation.images.front": "observation.images.wrist"},
            "renames observation.images.front to observation.images.wrist, so the policy would never",
        ),
        (
            _card(STATE),
            {"observation.images.front": "observation.images.top"},
            "which the checkpoint does not read",
        ),
    ],
)
def test_renames_must_agree_with_what_the_checkpoint_reads(
    card: PolicyCard, rename_map: dict[str, str], message: str
) -> None:
    with pytest.raises(SuiteRunnerError, match=message) as caught:
        plan_policy_inputs(card, ["state", "front", "wrist"], rename_map=rename_map)
    assert "rename_map" in caught.value.fix


def test_swapping_two_cameras_is_allowed() -> None:
    swap = {
        "observation.images.front": "observation.images.wrist",
        "observation.images.wrist": "observation.images.front",
    }
    plan = plan_policy_inputs(_card(_image("front"), _image("wrist")), ["front", "wrist"], rename_map=swap)
    assert plan.cameras == ("front", "wrist")


def test_the_fix_names_rename_map_only_when_it_helps() -> None:
    with pytest.raises(SuiteRunnerError) as caught:
        plan_policy_inputs(_card(STATE, action=(7,)), ["state"])
    assert "rename_map" not in caught.value.fix


@pytest.mark.parametrize(
    ("rename_map", "message"),
    [
        ({"observation.images.top": "observation.images.front"}, "which the environment does not provide"),
        ({"observation.images.front": "top"}, "must map observation keys"),
        ({"observation.images.front": 3}, "must map observation keys"),
        (
            {
                "observation.images.front": "observation.images.cam",
                "observation.images.wrist": "observation.images.cam",
            },
            "maps two keys onto",
        ),
    ],
)
def test_bad_rename_maps_are_errors(rename_map: dict[str, object], message: str) -> None:
    with pytest.raises(SuiteRunnerError, match=message):
        plan_policy_inputs(_card(STATE), ["state", "front", "wrist"], rename_map=rename_map)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------------- the observation


def test_select_passes_only_what_the_policy_may_see() -> None:
    plan = InputPlan(True, None, ("front",), (8, 8), language=False)
    front = np.zeros((8, 8, 3), np.uint8)
    obs = {
        "agent_pos": np.ones(6, np.float32),
        "environment_state": np.ones(14, np.float32),
        "pixels": {"front": front, "wrist": front},
    }
    chosen = plan.select(obs)
    assert set(chosen) == {"agent_pos", "pixels"}
    pixels = chosen["pixels"]
    assert isinstance(pixels, dict)
    assert set(pixels) == {"front"}


def test_select_refuses_pixels_that_are_not_a_camera_dict() -> None:
    plan = InputPlan(False, None, ("front",), (8, 8), language=False)
    with pytest.raises(TypeError, match="dict of camera images"):
        plan.select({"pixels": np.zeros((8, 8, 3), np.uint8)})


def test_check_space_accepts_a_matching_environment() -> None:
    plan = InputPlan(True, 14, ("front",), (48, 64), language=False)
    assert plan.check_space(_space(cameras={"front": (48, 64), "wrist": (48, 64)}, env=14)) == []


def test_check_space_names_every_gap() -> None:
    plan = InputPlan(True, 14, ("front", "wrist"), (48, 64), language=False)
    problems = plan.check_space(_space(cameras={"front": (32, 32)}, env=7))
    assert any("has 7 values; the checkpoint reads 14" in p for p in problems)
    assert any("renders 32x32; the checkpoint reads 48x64" in p for p in problems)
    assert any("does not render the `wrist` camera" in p for p in problems)
    missing = plan.check_space(spaces.Dict({}))
    assert any("no `agent_pos`" in p for p in missing)
    assert any("no `environment_state`" in p for p in missing)
