# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Key events → actions: the key map, the jog deltas, the gamepad mapping and scripted key events."""

from __future__ import annotations

import math

import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, PickPlaceTask, PushTask, ReachTask
from benchtop_sim.teleop import (
    AXES,
    EVENTS,
    KEY_HELP,
    KEYMAP,
    STEP_LEVELS,
    GamepadLayout,
    GamepadSpeeds,
    Jog,
    ToolDelta,
    gamepad_input,
    keys_for_move,
    lookup,
)
from benchtop_sim.teleop.script import HOLD_STEPS, PAUSE_STEPS, pick_place_key_script, reach_key_script

NO_BUTTONS = [False] * 15
RESTING = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # sticks centred, triggers released


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("w", Jog("x", 1)),
        ("s", Jog("x", -1)),
        ("up", Jog("x", 1)),
        ("down", Jog("x", -1)),
        ("a", Jog("y", 1)),
        ("d", Jog("y", -1)),
        ("left", Jog("y", 1)),
        ("right", Jog("y", -1)),
        ("r", Jog("z", 1)),
        ("f", Jog("z", -1)),
        ("t", Jog("pitch", 1)),
        ("g", Jog("pitch", -1)),
        ("q", Jog("roll", 1)),
        ("e", Jog("roll", -1)),
        ("o", Jog("gripper", 1)),
        ("c", Jog("gripper", -1)),
        ("enter", "episode"),
        ("space", "episode"),
        ("backspace", "discard"),
        ("x", "discard"),
        ("h", "home"),
        ("-", "finer"),
        ("=", "coarser"),
        ("+", "coarser"),
        ("escape", "quit"),
    ],
)
def test_each_key_maps_to_its_action(key: str, expected: object) -> None:
    assert lookup(key) == expected


def test_upper_case_letters_act_like_lower_case_and_unknown_keys_do_nothing() -> None:
    assert lookup("W") == Jog("x", 1)
    assert lookup("ENTER") is None  # only single characters are folded
    for key in ("z", "1", "F1", "tab", ""):
        assert lookup(key) is None


def test_every_axis_has_both_directions_and_every_event_a_key() -> None:
    jogs = {action for action in KEYMAP.values() if isinstance(action, Jog)}
    assert jogs == {Jog(axis, sign) for axis in AXES for sign in (1, -1)}
    assert {action for action in KEYMAP.values() if isinstance(action, str)} == set(EVENTS)


def test_the_help_names_every_letter_key() -> None:
    letters = {key for key in KEYMAP if len(key) == 1 and key.isalpha()}
    shown = " ".join(keys for keys, _ in KEY_HELP).lower()
    assert all(letter in shown.replace("/", " ").split() for letter in letters)


def test_keys_for_move_rounds_to_whole_steps_and_orders_x_y_z() -> None:
    assert keys_for_move((0.012, -0.004, 0.0021), step_m=0.004) == ("w", "w", "w", "d", "r")
    assert keys_for_move((-0.0059, 0.0, -0.0061), step_m=0.002) == ("s", "s", "s", "f", "f", "f")
    assert keys_for_move((0.0009, 0.0, 0.0), step_m=0.002) == ()


@pytest.mark.parametrize(("delta", "step"), [((0.1, 0.0), 0.002), ((0.1, 0.0, 0.0), 0.0), ((0, 0, 0), -1.0)])
def test_keys_for_move_rejects_bad_input(delta: tuple[float, ...], step: float) -> None:
    with pytest.raises(ValueError, match="keys_for_move"):
        keys_for_move(delta, step_m=step)


@pytest.mark.parametrize(
    ("jog", "field", "size"),
    [
        (Jog("x", 1), "dx", 0.005),
        (Jog("y", -1), "dy", -0.005),
        (Jog("z", 1), "dz", 0.005),
        (Jog("pitch", -1), "dpitch", -math.radians(5)),
        (Jog("roll", 1), "droll", math.radians(5)),
        (Jog("gripper", -1), "dgripper", -10.0),
    ],
)
def test_a_press_moves_one_axis_by_the_normal_step(jog: Jog, field: str, size: float) -> None:
    delta = STEP_LEVELS[1].delta(jog)
    assert getattr(delta, field) == pytest.approx(size)
    others = {name: value for name, value in vars_of(delta).items() if name != field}
    assert all(value == 0.0 for value in others.values())


def vars_of(delta: ToolDelta) -> dict[str, float]:
    return {name: getattr(delta, name) for name in ("dx", "dy", "dz", "dpitch", "droll", "dgripper")}


def test_step_levels_grow_from_fine_to_coarse() -> None:
    sizes = [(level.position_m, level.angle_rad, level.gripper) for level in STEP_LEVELS]
    assert sizes == sorted(sizes)
    assert ToolDelta().is_zero
    assert not ToolDelta(dgripper=1.0).is_zero


# ---------------------------------------------------------------------------------------------- gamepad


def pad(
    axes: list[float] | None = None,
    pressed: tuple[int, ...] = (),
    before: tuple[int, ...] = (),
    level: int = 1,
) -> tuple[ToolDelta, tuple[str, ...]]:
    buttons = [i in pressed for i in range(15)]
    previous = [i in before for i in range(15)]
    return gamepad_input(axes or RESTING, buttons, previous, steps=STEP_LEVELS[level], fps=30)


def test_resting_gamepad_does_nothing() -> None:
    delta, events = pad()
    assert delta.is_zero
    assert events == ()


def test_sticks_move_the_tip_in_the_robot_frame() -> None:
    speed = GamepadSpeeds().tip_m_s / 30
    delta, _ = pad([0.0, -1.0, 0.0, 0.0, 0.0, 0.0])  # left stick up
    assert delta.dx == pytest.approx(speed)
    delta, _ = pad([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # left stick left
    assert delta.dy == pytest.approx(speed)
    delta, _ = pad([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])  # right stick down
    assert delta.dz == pytest.approx(-speed)
    delta, _ = pad([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])  # right stick right
    assert delta.droll == pytest.approx(-GamepadSpeeds().turn_rad_s / 30)


def test_dead_zone_is_ignored_and_the_rest_rescaled() -> None:
    delta, _ = pad([0.0, -0.1, 0.0, 0.0, 0.0, 0.0])
    assert delta.is_zero
    half, _ = pad([0.0, -0.575, 0.0, 0.0, 0.0, 0.0])  # halfway between the dead zone and the edge
    assert half.dx == pytest.approx(GamepadSpeeds().tip_m_s / 30 / 2)
    clipped, _ = pad([0.0, -3.0, 0.0, 0.0, 0.0, 0.0])
    assert clipped.dx == pytest.approx(GamepadSpeeds().tip_m_s / 30)


def test_triggers_close_and_open_the_gripper_and_the_dpad_tilts() -> None:
    delta, _ = pad([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])  # right trigger
    assert delta.dgripper == pytest.approx(100 / 30)
    delta, _ = pad([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])  # left trigger
    assert delta.dgripper == pytest.approx(-100 / 30)
    layout = GamepadLayout()
    delta, _ = pad(pressed=(layout.dpad_down,))
    assert delta.dpitch > 0
    delta, _ = pad(pressed=(layout.dpad_up,))
    assert delta.dpitch < 0


def test_buttons_fire_events_on_the_press_only() -> None:
    _, events = pad(pressed=(0, 1, 3, 4, 9, 10))
    assert events == ("episode", "discard", "home", "quit", "finer", "coarser")
    _, held = pad(pressed=(0,), before=(0,))
    assert held == ()


def test_gamepad_speed_follows_the_step_level_and_missing_axes_rest() -> None:
    fast, _ = pad([0.0, -1.0, 0.0, 0.0, 0.0, 0.0], level=2)
    slow, _ = pad([0.0, -1.0, 0.0, 0.0, 0.0, 0.0], level=0)
    assert fast.dx == pytest.approx(2 * GamepadSpeeds().tip_m_s / 30)
    assert slow.dx == pytest.approx(0.4 * GamepadSpeeds().tip_m_s / 30)
    delta, events = gamepad_input([0.0, -1.0], [], [], steps=STEP_LEVELS[1], fps=30)
    assert delta.dx > 0
    assert delta.dgripper == 0.0
    assert events == ()
    with pytest.raises(ValueError, match="fps"):
        gamepad_input([], [], [], steps=STEP_LEVELS[1], fps=0)


# ---------------------------------------------------------------------------------------------- scripts


def test_reach_key_script_frames_each_episode() -> None:
    env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        lines = reach_key_script(env, [3, 4])
    finally:
        env.close()
    starts = [i for i, line in enumerate(lines) if line == "enter"]
    assert len(starts) == 2
    assert lines.count(f"wait {HOLD_STEPS}") == 2
    assert all(lookup(line) is not None for line in lines if not line.startswith("wait"))


def test_reach_key_script_needs_reach_with_object_poses() -> None:
    env = BenchtopEnv(ReachTask(), EnvConfig(cameras=()))
    try:
        with pytest.raises(ValueError, match="environment_state"):
            reach_key_script(env, [0])
    finally:
        env.close()
    env = BenchtopEnv(PushTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        with pytest.raises(ValueError, match="reach"):
            reach_key_script(env, [0])
    finally:
        env.close()


def _pick_place_env(**config: object) -> BenchtopEnv:
    return BenchtopEnv(PickPlaceTask(), EnvConfig(cameras=(), environment_state=True, **config))  # type: ignore[arg-type]


def test_pick_place_key_script_discards_failed_attempts_and_stops_at_the_target() -> None:
    env = _pick_place_env()
    try:
        lines = pick_place_key_script(env, 2)
    finally:
        env.close()
    seeds = [line for line in lines if line.startswith("# seed")]
    # Seed 1's jaws reach the cube but miss the grasp; the attempt is discarded and seed 2 is tried.
    assert seeds == ["# seed 0: succeeds", "# seed 1: fails, discarded", "# seed 2: succeeds"]
    assert lines.count("enter") == 3
    assert lines.count("x") == 1
    assert lines.index("x") < lines.index("# seed 2: succeeds")
    keys = [line for line in lines if not line.startswith(("wait", "#"))]
    assert all(lookup(key) is not None for key in keys)
    assert {"o", "t", "c", "w", "f", "r"} <= set(keys)
    assert not any(line == f"wait {PAUSE_STEPS}" for line in lines)


def test_pick_place_key_script_pauses_after_enter_on_the_chosen_seeds() -> None:
    env = _pick_place_env()
    try:
        lines = pick_place_key_script(env, 1, first_seed=3, pause_every=3, pause_steps=20)
    finally:
        env.close()
    assert "a 20-step pause after Enter on seeds divisible by 3" in lines[0]
    start = lines.index("enter")
    assert lines[start - 1] == "# seed 3: succeeds"
    assert lines[start + 1] == "wait 20"


def test_pick_place_key_script_refuses_what_it_cannot_script() -> None:
    reach = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
    no_poses = BenchtopEnv(PickPlaceTask(), EnvConfig(cameras=()))
    short = _pick_place_env(episode_length=60)
    env = _pick_place_env()
    try:
        for wrong in (reach, no_poses):
            with pytest.raises(ValueError, match="pick_place"):
                pick_place_key_script(wrong, 1)
        with pytest.raises(ValueError, match="must be at least `episodes`"):
            pick_place_key_script(env, 2, max_attempts=1)
        with pytest.raises(ValueError, match="at least 1"):
            pick_place_key_script(env, 0)
        with pytest.raises(ValueError, match="outlasts"):
            pick_place_key_script(short, 1)
        with pytest.raises(ValueError, match="only 1 of 2 attempts"):
            pick_place_key_script(env, 2, max_attempts=2)
    finally:
        for each in (reach, no_poses, short, env):
            each.close()
