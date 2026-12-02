# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The carrying experts (`pick_place`, `sort`, `stack`): planning, instruction reading and validation.

Success rates and golden seeds live in `test_expert_rollouts.py`; these tests check the plan itself, the
inputs the experts accept and that they act on what the observation and the instruction say.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim import TASKS, BenchtopEnv, EnvConfig, PickPlaceTask, SortTask, StackTask
from benchtop_sim._oracle_geometry import clear_heading as oracle_clear_heading
from benchtop_sim.carry_oracles import StackOracle
from benchtop_sim.experts import (
    EXPERT_TASKS,
    NEAR_OBSTACLE_M,
    CarryExpert,
    CarryPlan,
    CarryTiming,
    ExpertError,
    PickPlaceExpert,
    SortExpert,
    StackExpert,
    clear_heading,
    jaw_heading,
    make_expert,
    named_colour,
    onto,
)
from benchtop_sim.experts.observe import read_objects
from benchtop_sim.kinematics import arm_radians, so101_chain
from benchtop_sim.oracles import PlaceOracle
from benchtop_sim.tasks.sort import SORT_COLOURS, SORT_HELD_OUT_INSTRUCTIONS, SORT_INSTRUCTIONS

if TYPE_CHECKING:
    from collections.abc import Mapping

CHAIN = so101_chain()
PLACE_NAMES = ("cube", "box")
SORT_NAMES = ("cube_red", "cube_green", "cube_blue", "cube_yellow", "box")
STACK_NAMES = ("cube_red", "cube_blue")


def _env(task: PickPlaceTask | SortTask | StackTask) -> BenchtopEnv:
    return BenchtopEnv(task, EnvConfig(cameras=(), environment_state=True))


def _phase_lengths(expert: CarryExpert, obs: Mapping[str, object], info: Mapping[str, Any]) -> list[int]:
    """Steps spent in each scripted phase, playing the script without stepping the simulator."""
    expert.reset(obs, info)
    lengths: list[int] = []
    phase = expert.phase
    count = 0
    while expert.phase != "hold":
        expert.act(obs, info)
        count += 1
        if expert.phase != phase:
            lengths.append(count)
            phase, count = expert.phase, 0
    return lengths


# --- named_colour -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("template", SORT_INSTRUCTIONS + SORT_HELD_OUT_INSTRUCTIONS)
@pytest.mark.parametrize("colour", SORT_COLOURS)
def test_named_colour_reads_every_template_and_paraphrase(template: str, colour: str) -> None:
    assert named_colour(template.format(colour=colour)) == colour
    assert named_colour(template.format(colour=colour.upper())) == colour


@pytest.mark.parametrize(
    ("instruction", "match"),
    [
        ("Put the cube in the box.", "names no colour"),
        ("Put the purple cube in the box.", "names no colour"),
        ("Redo the bluest stack; reddish cubes go in the box.", "names no colour"),
        ("Put the red cube on the blue cube.", r"several colours \(blue, red\)"),
        ("", "names no colour"),
    ],
)
def test_named_colour_refuses_an_instruction_without_exactly_one_colour(instruction: str, match: str) -> None:
    with pytest.raises(ExpertError, match=match):
        named_colour(instruction)


@pytest.mark.parametrize("instruction", [None, 3, b"Put the red cube in the box."])
def test_named_colour_refuses_what_is_not_text(instruction: object) -> None:
    with pytest.raises(ExpertError, match="must be text"):
        named_colour(instruction)  # type: ignore[arg-type]


def test_named_colour_accepts_a_repeated_colour() -> None:
    assert named_colour("The red cube, the red one, goes in the box.") == "red"


# --- clear_heading ----------------------------------------------------------------------------------------


def test_clear_heading_keeps_radial_for_a_far_or_sideways_obstacle() -> None:
    cube = (0.2, 0.0)
    assert clear_heading(0.0, cube, (0.2 + NEAR_OBSTACLE_M + 1e-3, 0.0)) == pytest.approx(0.0)
    assert clear_heading(0.0, cube, (0.2, 0.08)) == pytest.approx(0.0)  # beside the cube, across the jaws
    assert clear_heading(0.0, cube, (0.27, 0.075)) == pytest.approx(0.0)  # 47° off the jaw axis


@pytest.mark.parametrize("obstacle", [(0.28, 0.0), (0.12, 0.0), (0.26, 0.05)])
def test_clear_heading_turns_the_jaws_across_a_close_obstacle_on_the_jaw_axis(
    obstacle: tuple[float, float],
) -> None:
    heading = clear_heading(math.radians(10.0), (0.2, 0.0), obstacle)
    radial = jaw_heading(math.radians(10.0), 0.0)
    assert abs(math.remainder(heading - radial, math.pi)) == pytest.approx(math.pi / 2.0)
    # Still a face normal of the cube, and of 100° and -80° the one closer to the radial direction (0°).
    assert math.remainder(heading - math.radians(10.0), math.pi / 2.0) == pytest.approx(0.0, abs=1e-12)
    assert math.remainder(heading, 2.0 * math.pi) == pytest.approx(math.radians(-80.0))


def test_clear_heading_matches_the_validated_oracle_rule() -> None:
    """The experts use the rule `PlaceOracle` and `StackOracle` measured, on any pose."""
    rng = np.random.default_rng(19)
    for _ in range(2000):
        cube = np.array([rng.uniform(0.1, 0.35), rng.uniform(-0.25, 0.25), 0.015])
        box = cube + np.array([*rng.uniform(-0.15, 0.15, size=2), 0.0])
        yaw = float(rng.uniform(-math.pi, math.pi))
        assert clear_heading(yaw, cube[:2], box[:2]) == pytest.approx(oracle_clear_heading(yaw, cube, box))


# --- CarryPlan, CarryTiming and argument checks -----------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"pick_xy": (math.nan, 0.0)},
        {"place_xy": (0.2, math.inf)},
        {"grasp_heading": math.nan},
        {"place_heading": -math.inf},
        {"pick_xy": (0.2,)},
        {"pick_xy": ("a", "b")},
        {"grasp_heading": "north"},
    ],
)
def test_carry_plan_refuses_non_finite_or_malformed_values(fields: dict[str, Any]) -> None:
    good: dict[str, Any] = {
        "pick_xy": (0.2, 0.0),
        "grasp_heading": 0.0,
        "place_xy": (0.25, 0.1),
        "place_heading": 0.0,
    }
    with pytest.raises(ValueError, match="CarryPlan"):
        CarryPlan(**{**good, **fields})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"carry_height_m": 0.0}, "carry_height_m"),
        ({"carry_height_m": True}, "carry_height_m"),
        ({"release_height_m": -0.01}, "release_height_m"),
        ({"release_height_m": math.nan}, "release_height_m"),
        ({"release_height_m": 0.07}, "must not be above"),
        ({"timing": CarryTiming(lower=0.001)}, "shorter than one control step"),
    ],
)
def test_pick_place_expert_refuses_bad_heights_and_timings(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PickPlaceExpert(CHAIN, fps=30, object_names=PLACE_NAMES, **kwargs)


@pytest.mark.parametrize("value", [0.0, -0.5, math.inf, math.nan, True, "1"])
def test_carry_timing_names_the_bad_duration(value: object) -> None:
    with pytest.raises(ValueError, match=r"CarryTiming: `lower` must be a positive finite duration.*Next"):
        CarryTiming(lower=value)  # type: ignore[arg-type]


def test_a_timing_shorter_than_a_step_names_the_field() -> None:
    with pytest.raises(ValueError, match=r"`timing\.settle_low` is 0\.01 s.*Next: CarryTiming\(settle_low="):
        StackExpert(CHAIN, fps=30, object_names=STACK_NAMES, timing=CarryTiming(settle_low=0.01))


def test_stack_expert_retreat_may_be_zero_but_not_negative() -> None:
    assert StackExpert(CHAIN, fps=30, object_names=STACK_NAMES, retreat_m=0.0).retreat_m == 0.0
    with pytest.raises(ValueError, match="non-negative"):
        StackExpert(CHAIN, fps=30, object_names=STACK_NAMES, retreat_m=-0.01)
    with pytest.raises(ValueError, match="non-negative"):
        StackExpert(CHAIN, fps=30, object_names=STACK_NAMES, retreat_m="up")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("make", "wrong"),
    [
        (lambda names: PickPlaceExpert(CHAIN, fps=30, object_names=names), ("box", "cube")),
        (lambda names: StackExpert(CHAIN, fps=30, object_names=names), ("cube_blue", "cube_red")),
        (
            lambda names: SortExpert(CHAIN, fps=30, object_names=names, instruction=lambda: "red"),
            SORT_NAMES[:4],
        ),
    ],
)
def test_carry_experts_refuse_another_tasks_objects(make: Any, wrong: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match=r"expects environment_state to list.*Next: make_expert\(env\)"):
        make(wrong)


def test_sort_expert_needs_a_callable_instruction() -> None:
    with pytest.raises(ValueError, match=r"instruction=lambda: env\.task_description"):
        SortExpert(CHAIN, fps=30, object_names=SORT_NAMES, instruction="Put the red cube in the box.")  # type: ignore[arg-type]


def test_the_script_at_30_fps_is_the_oracle_timing_and_lasts_as_long_at_60_fps() -> None:
    env = _env(PickPlaceTask())
    try:
        obs, info = env.reset(seed=0)
        at_30 = _phase_lengths(PickPlaceExpert(CHAIN, fps=30, object_names=PLACE_NAMES), obs, info)
        at_60 = _phase_lengths(PickPlaceExpert(CHAIN, fps=60, object_names=PLACE_NAMES), obs, info)
    finally:
        env.close()
    # PlaceOracle.SEGMENTS, grouped by phase: approach+settle, descend+settle, close+squeeze, lift,
    # carry+settle, lower+settle, open, back away (its last entry is the hold).
    s = PlaceOracle.SEGMENTS
    oracle = [s[0] + s[1], s[2] + s[3], s[4] + s[5], s[6], s[7] + s[8], s[9] + s[10], s[11], s[12]]
    # The phase label lags the sample by one step (`PlaybackExpert.tick`): the first phase is one step
    # longer and the last one step shorter than its segments, and the total is the same.
    lagged = [oracle[0] + 1, *oracle[1:-1], oracle[-1] - 1]
    assert at_30 == lagged
    doubled = [2 * steps for steps in oracle]
    assert at_60 == [doubled[0] + 1, *doubled[1:-1], doubled[-1] - 1]


def test_stack_uses_the_place_timing_which_lowers_faster_than_stack_oracle() -> None:
    """ADR-033: `StackExpert` keeps the default timing (200/200), not `StackOracle`'s slower lower."""
    env = _env(StackTask())
    try:
        obs, info = env.reset(seed=0)
        lengths = _phase_lengths(StackExpert(CHAIN, fps=30, object_names=STACK_NAMES), obs, info)
    finally:
        env.close()
    place, stack = PlaceOracle.SEGMENTS, StackOracle.SEGMENTS
    lower = lengths[5]
    assert lower == place[9] + place[10] == 25
    assert stack[9] + stack[10] == 33
    # Everything else matches StackOracle step for step (the lag moves one step from the last phase).
    assert lengths[:5] == [stack[0] + stack[1] + 1, stack[2] + stack[3], stack[4] + stack[5], stack[6], 70]
    assert lengths[6:] == [stack[11], stack[12] - 1]


# --- make_expert and the observation-only contract --------------------------------------------------------


def test_make_expert_builds_the_carrying_experts() -> None:
    assert EXPERT_TASKS == ("reach", "push", "pick_lift", "pick_place", "sort", "stack", "obstacle_place")
    assert set(EXPERT_TASKS) == set(TASKS), "the docs say every task has a scripted expert"
    envs = [_env(PickPlaceTask()), _env(SortTask()), _env(StackTask())]
    try:
        kinds = [type(make_expert(env)) for env in envs]
    finally:
        for env in envs:
            env.close()
    assert kinds == [PickPlaceExpert, SortExpert, StackExpert]


@pytest.mark.parametrize("instructions", ["train", "held_out"])
def test_the_sort_expert_moves_the_cube_the_instruction_names(instructions: str) -> None:
    """Over many seeds the target read from the text is the task's drawn cube, for both template sets."""
    env = _env(SortTask(instructions=instructions))  # type: ignore[arg-type]
    expert = make_expert(env)
    assert isinstance(expert, SortExpert)
    assert expert.target == ""
    try:
        seen = set()
        for seed in range(24):
            obs, info = env.reset(seed=seed)
            expert.reset(obs, info)
            task = env.task_def
            assert isinstance(task, SortTask)
            assert expert.target == task.target
            seen.add(expert.target)
    finally:
        env.close()
    assert seen == set(SORT_COLOURS)


def _first_tip(
    expert: CarryExpert, obs: Mapping[str, object], info: Mapping[str, Any], wanted: str
) -> npt.NDArray[Any]:
    """The tool position of the first action the script plays in phase `wanted`."""
    expert.reset(obs, info)
    while True:
        phase = expert.phase
        action = expert.act(obs, info)
        if phase == wanted:
            tip, _rotation = CHAIN.site_pose(arm_radians(action))
            return tip
        assert phase != "hold"


def test_the_grasp_follows_the_observed_cube() -> None:
    """Move the cube in `environment_state` only: the jaws close where the expert was shown it."""
    env = _env(PickPlaceTask())
    expert = make_expert(env)
    assert isinstance(expert, CarryExpert)
    try:
        obs, info = env.reset(seed=4)
        real = np.asarray(obs["environment_state"], dtype=np.float64)
        true_xy = real[:2].copy()
        shown_state = real.copy()
        shown_state[:2] = true_xy + 0.03 * np.array([0.0, 1.0])
        tip_true = _first_tip(expert, obs, info, "close")
        tip_shown = _first_tip(expert, {**obs, "environment_state": shown_state}, info, "close")
    finally:
        env.close()
    assert np.linalg.norm(tip_true[:2] - true_xy) < 5e-3
    assert np.linalg.norm(tip_shown[:2] - shown_state[:2]) < 5e-3


def test_onto_is_the_plan_both_place_experts_use() -> None:
    env = _env(StackTask())
    try:
        obs, info = env.reset(seed=2)
        expert = make_expert(env)
        assert isinstance(expert, StackExpert)
        poses = read_objects(obs, STACK_NAMES)
        assert expert.plan_carry(obs, info) == onto(poses["cube_red"], poses["cube_blue"])
    finally:
        env.close()


def _release_tip(expert: CarryExpert, obs: Mapping[str, object], info: Mapping[str, Any]) -> npt.NDArray[Any]:
    """The tool position where the script opens the jaws (the first `release` action)."""
    expert.reset(obs, info)
    while True:
        phase = expert.phase
        action = expert.act(obs, info)
        if phase == "release":
            tip, _rotation = CHAIN.site_pose(arm_radians(action))
            return tip
        assert phase != "hold"


@pytest.mark.parametrize(
    ("task", "destination"),
    [(PickPlaceTask(), "box"), (SortTask(), "box"), (StackTask(), "cube_blue")],
)
def test_the_release_follows_the_observed_destination(
    task: PickPlaceTask | SortTask | StackTask, destination: str
) -> None:
    """Move the destination in `environment_state` only: the jaws open over the shown pose."""
    env = _env(task)
    expert = make_expert(env)
    assert isinstance(expert, CarryExpert)
    try:
        obs, info = env.reset(seed=4)
        index = expert.object_names.index(destination)
        real = np.asarray(obs["environment_state"], dtype=np.float64)
        true_xy = real[7 * index : 7 * index + 2].copy()
        shown_state = real.copy()
        toward_base = -true_xy / np.linalg.norm(true_xy)
        shown_state[7 * index : 7 * index + 2] = true_xy + 0.03 * toward_base
        shown = {**obs, "environment_state": shown_state}
        tip_true = _release_tip(expert, obs, info)
        tip_shown = _release_tip(expert, shown, info)
    finally:
        env.close()
    assert np.linalg.norm(tip_true[:2] - true_xy) < 5e-3
    assert np.linalg.norm(tip_shown[:2] - shown_state[7 * index : 7 * index + 2]) < 5e-3
    assert np.linalg.norm(tip_shown[:2] - true_xy) > 0.025


def _rollout(env: BenchtopEnv, expert: CarryExpert, seed: int, *, instruction: str | None = None) -> Any:
    obs, info = env.reset(seed=seed)
    if instruction is not None:
        env.task_description = instruction
    expert.reset(obs, info)
    while True:
        obs, _reward, terminated, truncated, info = env.step(expert.act(obs, info))
        if terminated or truncated:
            return info


def test_the_sort_expert_obeys_the_text_so_a_wrong_instruction_moves_the_wrong_cube() -> None:
    """Adversarial: the instruction names another cube than the task drew. The expert puts that cube in."""
    env = _env(SortTask())
    expert = make_expert(env)
    assert isinstance(expert, SortExpert)
    try:
        honest = _rollout(env, expert, 5)
        task = env.task_def
        assert isinstance(task, SortTask)
        drawn = task.target
        other = next(colour for colour in SORT_COLOURS if colour != drawn)
        lied = _rollout(env, expert, 5, instruction=f"Put the {other} cube in the box.")
    finally:
        env.close()
    assert honest["is_success"]
    assert honest["metrics"][f"{drawn}_in_box"] == 1.0
    assert expert.target == other
    assert not lied["is_success"]
    assert lied["metrics"]["wrong_object"] == 1.0
    assert lied["metrics"][f"{other}_in_box"] == 1.0
    assert lied["metrics"][f"{drawn}_in_box"] == 0.0


def test_the_sort_expert_refuses_an_instruction_that_names_no_cube() -> None:
    env = _env(SortTask())
    expert = make_expert(env)
    try:
        obs, info = env.reset(seed=0)
        expert.reset(obs, info)  # a good episode first, so there is a plan that must not survive
        for _ in range(5):
            obs, _reward, _terminated, _truncated, info = env.step(expert.act(obs, info))
        obs, info = env.reset(seed=1)
        env.task_description = "Tidy up the table."
        with pytest.raises(ExpertError, match="names no colour"):
            expert.reset(obs, info)
        # A failed reset leaves no plan behind: act refuses instead of replaying the last episode.
        assert isinstance(expert, SortExpert)
        assert expert.target == ""
        with pytest.raises(RuntimeError, match="before reset"):
            expert.act(obs, info)
    finally:
        env.close()
