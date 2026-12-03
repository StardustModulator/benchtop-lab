# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `obstacle_place` expert: the seeded route draw, the plan around the wall, validation and rollouts.

Golden seeds for the default suite are in `test_expert_rollouts.py`. Here: the route draw's balance and
determinism, that the route never depends on the scene, that the detour follows the observed wall, and
(`slow`) the S20 acceptance over 200 seeds in each region: at least 95% success and a route balance within
45-55%.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, ObstaclePlaceTask
from benchtop_sim.carry_oracles import ObstacleOracle
from benchtop_sim.experts import (
    CarryTiming,
    DetourTiming,
    ExpertError,
    ObstaclePlaceExpert,
    PlanError,
    draw_route,
    make_expert,
    yaw_of,
)
from benchtop_sim.experts.obstacle import OBSTACLE_TIMING, SIDES, along_wall
from benchtop_sim.kinematics import arm_radians, so101_chain
from benchtop_sim.route import WallFrame, route_name
from benchtop_sim.tasks._wall import WALL_HALF_EXTENTS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_sim.regions import Region

CHAIN = so101_chain()
NAMES = ("cube", "wall", "goal")
WALL_SLICE = slice(7, 14)  # environment_state: cube (7 numbers), wall (7), goal (7)


def _env(region: Region = "in_distribution") -> BenchtopEnv:
    return BenchtopEnv(ObstaclePlaceTask(), EnvConfig(cameras=(), environment_state=True, region=region))


def _expert(**kwargs: Any) -> ObstaclePlaceExpert:
    return ObstaclePlaceExpert(CHAIN, fps=30, object_names=NAMES, **kwargs)


def _rollout(env: BenchtopEnv, expert: ObstaclePlaceExpert, seed: int) -> dict[str, Any]:
    obs, info = env.reset(seed=seed)
    expert.reset(obs, info)
    while True:
        obs, _reward, terminated, truncated, info = env.step(expert.act(obs, info))
        if terminated or truncated:
            return info


def _tips(expert: ObstaclePlaceExpert, obs: Mapping[str, object], info: Mapping[str, Any]) -> dict[str, Any]:
    """The planned tool position at the end of each phase, playing the script without the simulator."""
    expert.reset(obs, info)
    ends: dict[str, Any] = {}
    chain = expert.chain
    while expert.phase != "hold":
        phase = expert.phase
        action = expert.act(obs, info)
        ends[phase] = chain.site_pose(arm_radians(action))[0]
    return ends


# --- draw_route -------------------------------------------------------------------------------------------


def test_each_pair_of_seeds_takes_both_routes_so_any_run_is_balanced() -> None:
    for start in (0, 1, 7, 1_000_000):
        routes = Counter(draw_route(0, episode) for episode in range(start, start + 200))
        assert routes == {"left": 100, "right": 100}, start
    odd_run = Counter(draw_route(3, episode) for episode in range(11, 11 + 51))
    assert abs(odd_run["left"] - odd_run["right"]) == 1
    for pair in range(500):
        assert {draw_route(5, 2 * pair), draw_route(5, 2 * pair + 1)} == set(SIDES)


def test_the_draw_is_a_fair_coin_per_episode_and_the_seed_changes_it() -> None:
    """Even seeds alone (one per pair) are a fair coin, and another expert seed is another assignment."""
    evens = [draw_route(0, 2 * pair) for pair in range(2000)]
    share = evens.count("left") / len(evens)
    assert 0.47 < share < 0.53  # 2000 fair flips: 3 standard deviations is about 0.034
    other = [draw_route(1, 2 * pair) for pair in range(2000)]
    agreement = sum(a == b for a, b in zip(evens, other, strict=True)) / len(evens)
    assert 0.45 < agreement < 0.55
    # Large episode seeds (the grader's exam seeds) are valid and stay deterministic.
    big = 2**63 - 1
    assert draw_route(0, big) == draw_route(0, big)
    assert {draw_route(0, big - 1), draw_route(0, big)} == set(SIDES)


@pytest.mark.parametrize(("seed", "episode"), [(-1, 0), (0, -1), (True, 0), (0, 2**63), (0, 1.5)])
def test_draw_route_refuses_bad_seeds(seed: Any, episode: Any) -> None:
    with pytest.raises(ValueError, match="seed must be"):
        draw_route(seed, episode)


def test_along_wall_points_to_the_walls_minus_v_end() -> None:
    frame = WallFrame(centre=(0.2, 0.05), yaw=0.3, half_length=WALL_HALF_EXTENTS[1])
    heading = along_wall(frame.yaw)
    tip = frame.to_world(0.0, -1.0)[:2] - np.asarray(frame.centre)
    assert math.isclose(heading, math.atan2(tip[1], tip[0]), abs_tol=1e-12)


# --- the route in an episode ------------------------------------------------------------------------------


def test_make_expert_draws_each_episodes_route_from_its_seed_in_any_order() -> None:
    env = _env()
    try:
        expert = make_expert(env)
        assert isinstance(expert, ObstaclePlaceExpert)
        forward = {}
        for seed in (4, 5, 9, 123_456):
            obs, info = env.reset(seed=seed)
            expert.reset(obs, info)
            forward[seed] = expert.route
            assert expert.route == draw_route(0, seed)
        fresh = make_expert(env)
        assert isinstance(fresh, ObstaclePlaceExpert)
        for seed in (123_456, 9, 5, 4):
            obs, info = env.reset(seed=seed)
            fresh.reset(obs, info)
            assert fresh.route == forward[seed]
        assert {forward[4], forward[5]} == set(SIDES)
    finally:
        env.close()


def test_without_an_episode_seed_the_expert_counts_its_resets() -> None:
    env = _env()
    try:
        obs, info = env.reset(seed=0)
        expert = _expert(seed=2)
        routes = []
        for _ in range(6):
            expert.reset(obs, info)
            routes.append(expert.route)
        assert routes == [draw_route(2, index) for index in range(6)]
        unseeded = _expert(seed=2, episode_seed=lambda: None)
        unseeded.reset(obs, info)
        assert unseeded.route == draw_route(2, 0)
    finally:
        env.close()


def test_the_route_ignores_the_scene() -> None:
    """Same episode seed, a mirrored and shifted scene: the route stays. Only the coin decides it."""
    env = _env()
    try:
        obs, info = env.reset(seed=6)
        state = np.asarray(obs["environment_state"], dtype=np.float64)
        mirrored = state.copy()
        for start in (0, 7, 14):
            mirrored[start + 1] = -mirrored[start + 1]
        shifted = state.copy()
        shifted[[0, 7, 14]] += 0.015  # every object 1.5 cm further out
        routes = set()
        for shown in (state, mirrored, shifted):
            expert = _expert(episode_seed=lambda: 6)
            expert.reset({**obs, "environment_state": shown}, info)
            routes.add(expert.route)
        assert routes == {draw_route(0, 6)}
    finally:
        env.close()


@pytest.mark.parametrize("side", SIDES)
def test_a_fixed_route_is_always_taken(side: str) -> None:
    env = _env()
    try:
        expert = _expert(route=side, episode_seed=lambda: env.episode_seed)
        for seed in range(4):
            obs, info = env.reset(seed=seed)
            expert.reset(obs, info)
            assert expert.route == side
    finally:
        env.close()


def test_a_bad_episode_seed_source_is_an_expert_error_and_leaves_the_expert_unready() -> None:
    env = _env()
    try:
        obs, info = env.reset(seed=0)
        expert = _expert(episode_seed=lambda: -3)
        with pytest.raises(ExpertError, match=r"returned -3.*make_expert\(env\)"):
            expert.reset(obs, info)
        assert expert.route == ""
        with pytest.raises(RuntimeError, match="before reset"):
            expert.act(obs, info)
    finally:
        env.close()


def test_a_plan_error_leaves_no_route_behind() -> None:
    """A reset that cannot solve its poses must not report the previous (or a fresh) route."""
    env = _env()
    try:
        obs, info = env.reset(seed=0)
        expert = _expert(episode_seed=lambda: env.episode_seed)
        expert.reset(obs, info)
        drawn = expert.route  # a local, so mypy does not narrow `expert.route` itself
        assert drawn in SIDES
        state = np.asarray(obs["environment_state"], dtype=np.float64).copy()
        state[0] += 2.0  # the cube 2 m out: far beyond the arm's reach
        with pytest.raises(PlanError):
            expert.reset({**obs, "environment_state": state}, info)
        assert expert.route == ""
    finally:
        env.close()


# --- the plan ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("side", SIDES)
def test_the_detour_passes_beyond_the_chosen_end_below_the_walls_top(side: str) -> None:
    env = _env()
    try:
        obs, info = env.reset(seed=3)
        expert = _expert(route=side)
        ends = _tips(expert, obs, info)
    finally:
        env.close()
    state = np.asarray(obs["environment_state"], dtype=np.float64)
    wall = state[WALL_SLICE]
    frame = WallFrame(centre=(wall[0], wall[1]), yaw=yaw_of(wall[3:]), half_length=WALL_HALF_EXTENTS[1])
    u, v = frame.to_local(ends["around"])[0]
    beyond = WALL_HALF_EXTENTS[1] + expert.clearance_m
    assert v == pytest.approx(beyond if side == "left" else -beyond, abs=3e-3)
    assert u > 0.0  # on the goal's side when the detour ends
    assert ends["around"][2] == pytest.approx(expert.carry_height_m, abs=3e-3)
    # The held cube's centre is 7 mm above the pinch, so its bottom (-1.5 cm) is far below the wall's 5 cm
    # top: the cube cannot pass over the wall, only around it.
    assert expert.carry_height_m + 0.007 - 0.015 < 2 * WALL_HALF_EXTENTS[2] - 0.02
    goal = state[14:16]
    assert np.linalg.norm(ends["lower"][:2] - goal) < 3e-3


def test_the_detour_follows_the_observed_wall() -> None:
    """Slide the wall 2 cm along itself in `environment_state` only: the detour slides with it."""
    env = _env()
    try:
        obs, info = env.reset(seed=8)
        state = np.asarray(obs["environment_state"], dtype=np.float64)
        wall = state[WALL_SLICE]
        yaw = yaw_of(wall[3:])
        shift = 0.02 * np.array([-math.sin(yaw), math.cos(yaw)])
        shown = state.copy()
        shown[7:9] += shift
        expert = _expert(route="left")
        true_end = _tips(expert, obs, info)["around"]
        shown_end = _tips(expert, {**obs, "environment_state": shown}, info)["around"]
    finally:
        env.close()
    assert np.linalg.norm((shown_end - true_end)[:2] - shift) < 3e-3


def test_the_script_matches_the_oracle_timing_at_30_fps() -> None:
    env = _env()
    try:
        obs, info = env.reset(seed=0)
        expert = _expert(route="right")
        expert.reset(obs, info)
        phases: list[str] = []
        while expert.phase != "hold":
            phases.append(expert.phase)
            expert.act(obs, info)
    finally:
        env.close()
    counts = Counter(phases)
    s = ObstacleOracle.SEGMENTS
    # The phase label lags the sample by one step (`PlaybackExpert.tick`), so `approach` gains one step
    # and the last phase loses one; every other phase has exactly the oracle's steps.
    assert counts["approach"] == s[0] + s[1] + 1
    assert counts["descend"] == s[2] + s[3]
    assert counts["close"] == s[4] + s[5]
    assert counts["lift"] == s[6]
    assert counts["around"] == s[7] + s[8]
    assert counts["carry"] == s[9] + s[10]
    assert counts["lower"] == s[11] + s[12]
    assert counts["release"] == s[13]
    assert counts["retreat"] == s[14] - 1
    assert sum(counts.values()) < ObstaclePlaceTask.episode_length


# --- validation -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"route": "up"}, "`route` must be 'random', 'left' or 'right'"),
        ({"seed": -1}, "`seed` is invalid"),
        ({"seed": True}, "`seed` is invalid"),
        ({"clearance_m": 0.0}, "`clearance_m` must be a positive"),
        ({"clearance_m": True}, "`clearance_m` must be a positive"),
        ({"clearance_m": math.inf}, "`clearance_m` must be a positive"),
        ({"opening": 120.0}, "opening"),
        ({"episode_seed": 3}, "`episode_seed` must be a callable"),
        ({"carry_height_m": 0.01}, "`release_height_m`"),
        ({"detour": DetourTiming(aside=0.01)}, r"`detour.aside` is 0.01 s, shorter than one control step"),
    ],
)
def test_the_expert_refuses_bad_settings(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _expert(**kwargs)


@pytest.mark.parametrize("value", [0, -1.0, math.inf, math.nan, True, "1"])
def test_detour_timing_names_the_bad_duration(value: object) -> None:
    with pytest.raises(ValueError, match=r"DetourTiming: `past` must be a positive finite duration"):
        DetourTiming(past=value)  # type: ignore[arg-type]


def test_the_expert_refuses_another_tasks_objects() -> None:
    with pytest.raises(ValueError, match="obstacle_place"):
        ObstaclePlaceExpert(CHAIN, fps=30, object_names=("cube", "box"))


def test_custom_timing_replaces_the_oracle_defaults() -> None:
    expert = _expert(timing=CarryTiming(), detour=DetourTiming(aside=1.0, past=1.0))
    assert expert.timing == CarryTiming()
    assert _expert().timing == OBSTACLE_TIMING


# --- rollouts ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("side", SIDES)
def test_a_forced_route_succeeds_without_touching_the_wall(side: str) -> None:
    env = _env()
    try:
        expert = _expert(route=side)
        info = _rollout(env, expert, seed=2)
    finally:
        env.close()
    assert info["is_success"], info
    assert route_name(info["metrics"]["route"]) == side
    assert info["metrics"]["collisions_with_obstacle"] == 0
    assert info["metrics"]["drops"] == 0


@pytest.mark.slow
@pytest.mark.parametrize("route", ["random", *SIDES])
@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_obstacle_place_acceptance_over_200_seeds(region: Region, route: str) -> None:
    """S20 acceptance: at least 190/200 successes and the routes within 45-55%, in each region.

    With a forced route every episode must take it, at the same success bar: both modes are solid on their
    own, not only on the seeds the coin gives them. The assertion lists every seed that missed, the route it
    was given and the stage it reached. Measured on 2026-12-02 (S20, MuJoCo 4.0.1): 200/200 in both regions
    for the drawn and for each forced route; drawn, 100 `left` and 100 `right`, every episode on the route
    it drew; no step touching the wall (ADR-037).
    """
    env = _env(region)
    if route == "random":
        expert = make_expert(env)
    else:
        expert = _expert(route=route, episode_seed=lambda: env.episode_seed)
    assert isinstance(expert, ObstaclePlaceExpert)
    failures: list[tuple[int, str, str]] = []
    routes: Counter[str] = Counter()
    touching = 0
    try:
        for seed in range(200):
            info = _rollout(env, expert, seed)
            taken = route_name(info["metrics"]["route"])
            routes[taken] += 1
            touching += info["metrics"]["collisions_with_obstacle"] > 0
            if not info["is_success"] or taken != expert.route:
                failures.append((seed, expert.route, info["stage"] or "none"))
    finally:
        env.close()
    wins = 200 - len(failures)
    assert wins >= 190, (region, f"{wins}/200", failures)
    if route == "random":
        left_share = routes["left"] / (routes["left"] + routes["right"])
        assert 0.45 <= left_share <= 0.55, (region, dict(routes))
    else:
        assert routes[route] >= wins, (region, route, dict(routes))
    assert touching <= 10, (region, touching)
