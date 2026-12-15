# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `reach` task: the hold check, target sampling, metrics and the acceptance policies (S07)."""

from __future__ import annotations

import itertools
import math
import pickle
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import pytest

from benchtop_sim import EnvConfig, make_task
from benchtop_sim.regions import REGIONS, Sector, Workspace
from benchtop_sim.so101 import HOME, NUM_JOINTS
from benchtop_sim.tasks import TASKS, ReachTask
from benchtop_sim.tasks import reach as reach_module
from benchtop_sim.tasks.reach import REACH_WORKSPACE, TARGET, TIP_SITE, reach_check
from benchtop_sim.testing import JointSpaceOracle, make_probe_env, make_reach_env
from benchtop_sim.units import LEROBOT_MAX, LEROBOT_MIN, lerobot_to_ctrl

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from benchtop_sim.env import BenchtopEnv
    from benchtop_sim.regions import Region

STATE_ONLY = EnvConfig(cameras=())
DT = 1.0 / 30.0
HOLD_STEPS = 15  # 0.5 s at 30 fps (ADR-012)


# --- reach_check: the pure success condition --------------------------------------------------------------


def _run_check(distances: list[float], *, radius: float = 0.02, hold: float = 0.5) -> list[bool]:
    """Feed a sequence of tip-to-target distances (one per control step) through the hold bookkeeping."""
    entered: float | None = None
    successes = []
    for step, distance in enumerate(distances):
        check, entered = reach_check(
            (distance, 0, 0), (0, 0, 0), step * DT, entered, radius_m=radius, hold_s=hold
        )
        successes.append(check.success)
    return successes


def test_holding_inside_for_the_whole_window_succeeds_on_the_last_step() -> None:
    successes = _run_check([0.05] + [0.01] * (HOLD_STEPS + 1))
    # Entered at step 1; 15 steps later (0.5 s) the hold is complete.
    assert successes.index(True) == 1 + HOLD_STEPS
    assert not any(successes[: 1 + HOLD_STEPS])


def test_one_step_short_of_the_window_is_not_success() -> None:
    assert not any(_run_check([0.05] + [0.01] * HOLD_STEPS))


def test_passing_through_the_sphere_is_rejected() -> None:
    # A fast sweep: approaching, five steps inside (one of them dead centre), then leaving for good.
    sweep = [0.08, 0.05, 0.03, 0.019, 0.01, 0.0, 0.01, 0.019, 0.03, 0.05] + [0.08] * 30
    assert not any(_run_check(sweep))


def test_leaving_for_a_single_step_restarts_the_hold() -> None:
    almost = [0.01] * HOLD_STEPS  # 14 intervals inside, one short of the window
    assert not any(_run_check([*almost, 0.021, *almost]))
    assert any(_run_check([*almost, 0.021, *almost, 0.01]))


def test_the_boundary_counts_as_inside_and_just_beyond_does_not() -> None:
    inside, _ = reach_check((0.02, 0, 0), (0, 0, 0), 0.0, None, radius_m=0.02, hold_s=0.5)
    outside, entered = reach_check((0.0200001, 0, 0), (0, 0, 0), 0.0, None, radius_m=0.02, hold_s=0.5)
    assert inside.inside
    assert not outside.inside
    assert outside.held_s == 0.0
    assert entered is None


def test_the_hold_forgives_floating_point_time_but_not_a_real_shortfall() -> None:
    # Simulation time is a sum of 1/210 s substeps, so 15 control steps can fall a few ulps short of 0.5 s.
    nearly, _ = reach_check((0, 0, 0), (0, 0, 0), 0.5 - 1e-12, 0.0, radius_m=0.02, hold_s=0.5)
    short, _ = reach_check((0, 0, 0), (0, 0, 0), 0.5 - 1e-6, 0.0, radius_m=0.02, hold_s=0.5)
    assert nearly.success
    assert not short.success


def test_check_reports_the_distance_and_hold_time() -> None:
    check, entered = reach_check((0.0, 0.003, 0.004), (0, 0, 0), 2.0, 1.75, radius_m=0.02, hold_s=0.5)
    assert check.distance_m == pytest.approx(0.005)
    assert check.held_s == pytest.approx(0.25)
    assert entered == 1.75
    assert not check.success


# --- ReachTask: construction, scene and sampling ----------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"radius_m": 0.0}, "radius_m"),
        ({"radius_m": -0.01}, "radius_m"),
        ({"radius_m": math.nan}, "radius_m"),
        ({"hold_s": 0.0}, "hold_s"),
        ({"hold_s": math.inf}, "hold_s"),
        ({"min_start_distance_m": 0.02}, "must exceed `radius_m`"),
        ({"radius_m": 0.1}, "must exceed `radius_m`"),
        ({"min_start_distance_m": math.nan}, "must exceed `radius_m`"),
    ],
)
def test_invalid_options_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ReachTask(**kwargs)


def test_task_registry() -> None:
    assert TASKS["reach"] is ReachTask
    assert isinstance(make_task("reach"), ReachTask)
    message = (
        "Unknown task 'nope'; available tasks: "
        "\\['obstacle_place', 'pick_lift', 'pick_place', 'push', 'reach', 'sort', 'stack'\\]"
    )
    with pytest.raises(ValueError, match=message):
        make_task("nope")


def test_a_key_error_inside_a_task_constructor_is_not_reported_as_an_unknown_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken() -> ReachTask:
        raise KeyError("missing option")

    monkeypatch.setattr("benchtop_sim.tasks.TASKS", {"reach": broken})
    with pytest.raises(KeyError, match="missing option"):
        make_task("reach")


def test_scene_has_a_mocap_target_that_nothing_touches() -> None:
    task = ReachTask()
    (target,) = task.scene_spec().objects
    assert target is TARGET
    assert target.mocap
    assert not target.movable
    assert not target.collide
    bigger = ReachTask(radius_m=0.03).scene_spec().objects[0]
    assert bigger.size == (0.03,)
    assert (bigger.name, bigger.mocap, bigger.collide, bigger.rgba) == ("target", True, False, TARGET.rgba)
    model = task.scene_spec().build()
    geom = model.body("target").geomadr[0]
    assert model.geom_contype[geom] == 0
    assert model.geom_conaffinity[geom] == 0


def test_instruction_comes_from_the_language_stream() -> None:
    task = ReachTask()
    wordings = {task.instruction(np.random.default_rng(seed)) for seed in range(40)}
    assert len(wordings) == 3
    assert all("hold" in w or "keep it still" in w for w in wordings)


def _fk_tip(task: ReachTask, joints: tuple[float, ...]) -> tuple[npt.NDArray[np.float64], int]:
    """Tip position and contact count of a configuration, in an independent copy of the scene."""
    model = task.scene_spec().build()
    data = mujoco.MjData(model)
    data.qpos[:NUM_JOINTS] = lerobot_to_ctrl(np.asarray(joints))
    mujoco.mj_forward(model, data)
    return data.site(TIP_SITE).xpos.copy(), int(data.ncon)


@pytest.mark.parametrize("region", REGIONS)
def test_targets_are_reachable_collision_free_in_region_and_away_from_home(region: Region) -> None:
    task = ReachTask()
    home_tip, _ = _fk_tip(task, HOME)
    for seed in range(25):
        init = task.sample_init(np.random.default_rng(seed), region)
        assert task.target_joints is not None
        assert task.target_pos is not None
        assert init.objects[TARGET.name].pos == task.target_pos
        assert init.joints == HOME
        tip, contacts = _fk_tip(task, task.target_joints)
        np.testing.assert_allclose(tip, task.target_pos, atol=1e-9)
        assert contacts == 0
        assert REACH_WORKSPACE.region_of(task.target_pos) == region
        assert math.dist(task.target_pos, home_tip) >= task.min_start_distance_m
        # Wrist roll and gripper are not part of the target.
        assert task.target_joints[4:] == HOME[4:]


def test_sampling_is_a_function_of_the_stream_alone() -> None:
    a, b = ReachTask(), ReachTask()
    a.sample_init(np.random.default_rng(123), "in_distribution")
    a.sample_init(np.random.default_rng(7), "extrapolation")  # history must not matter
    a_init = a.sample_init(np.random.default_rng(5), "in_distribution")
    b_init = b.sample_init(np.random.default_rng(5), "in_distribution")
    assert a_init == b_init
    assert a.target_joints == b.target_joints


def test_an_unreachable_workspace_explains_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reach_module, "_MAX_ATTEMPTS", 50)
    far = Workspace(
        in_distribution=Sector(radius=(0.9, 1.0), yaw_deg=(-10, 10), height=(0.1, 0.2)),
        outer=Sector(radius=(0.8, 1.1), yaw_deg=(-20, 20), height=(0.05, 0.3)),
    )
    with pytest.raises(RuntimeError, match="no reachable target in the 'in_distribution' region after 50"):
        ReachTask(workspace=far).sample_init(np.random.default_rng(0), "in_distribution")


@pytest.mark.parametrize("sign", [1, -1])
def test_a_one_sided_workspace_samples_targets_on_its_own_side(sign: int) -> None:
    # Regression: the pan range was the yaw range unmirrored (a positive pan turns the tip to -y), so a
    # workspace on one side sampled the other and gave up with "no reachable target".
    def sector(radius: tuple[float, float], yaw: tuple[float, float], height: tuple[float, float]) -> Sector:
        low, high = sorted((sign * yaw[0], sign * yaw[1]))
        return Sector(radius=radius, yaw_deg=(low, high), height=height)

    side = Workspace(
        in_distribution=sector((0.16, 0.28), (25, 45), (0.04, 0.14)),
        outer=sector((0.12, 0.33), (20, 50), (0.03, 0.18)),
    )
    init = ReachTask(workspace=side).sample_init(np.random.default_rng(0), "in_distribution")
    x, y, _ = init.objects["target"].pos
    assert 25 <= sign * math.degrees(math.atan2(y, x)) <= 45


def test_the_task_pickles_without_its_kinematics_cache() -> None:
    task = ReachTask()
    first = task.sample_init(np.random.default_rng(3), "in_distribution")
    clone = pickle.loads(pickle.dumps(task))  # noqa: S301 (our own object)
    assert clone._kinematics is None
    assert clone.sample_init(np.random.default_rng(3), "in_distribution") == first
    assert task._kinematics is not None  # the original keeps its cache


# --- ReachTask inside BenchtopEnv -------------------------------------------------------------------------


def _episode(
    env: BenchtopEnv, seed: int, policy: Callable[[dict[str, Any], int], npt.NDArray[np.float32]]
) -> list[tuple[bool, bool, dict[str, Any]]]:
    """Run one episode; return `(terminated, truncated, info)` per step."""
    obs, _ = env.reset(seed=seed)
    steps = []
    for k in range(1, env.task_def.episode_length + 1):
        obs, _, terminated, truncated, info = env.step(policy(obs, k))
        steps.append((terminated, truncated, info))
        if terminated or truncated:
            break
    return steps


def _oracle(env: BenchtopEnv) -> Callable[[dict[str, Any], int], npt.NDArray[np.float32]]:
    oracle = JointSpaceOracle(env)

    def act(obs: dict[str, Any], k: int) -> npt.NDArray[np.float32]:
        if k == 1:
            oracle.reset(obs)
        return oracle.act(obs)

    return act


def _reach(env: BenchtopEnv) -> ReachTask:
    task = env.task_def
    assert isinstance(task, ReachTask)
    return task


def _towards_target(
    env: BenchtopEnv, fraction: Callable[[int], float]
) -> Callable[[dict[str, Any], int], npt.NDArray[np.float32]]:
    """A policy commanding `start + fraction(k) * (target_joints - start)` at step `k`."""
    start = np.zeros(NUM_JOINTS)

    def act(obs: dict[str, Any], k: int) -> npt.NDArray[np.float32]:
        if k == 1:
            start[:] = obs["agent_pos"]
        goal = np.asarray(_reach(env).target_joints)
        return (start + fraction(k) * (goal - start)).astype(np.float32)

    return act


def test_episodes_never_start_successful() -> None:
    env = make_reach_env(STATE_ONLY)
    for seed in range(20):
        _, info = env.reset(seed=seed)
        assert not info["is_success"]
        assert info["stage"] == ""
        # Even with the ±3° initial joint noise the tip starts well outside the target.
        assert env.task_def.metrics(env._model, env._data)["final_object_error_m"] > 0.04


def test_environment_state_reports_the_target_pose() -> None:
    env = make_reach_env(EnvConfig(cameras=(), environment_state=True))
    obs, _ = env.reset(seed=4)
    assert obs["environment_state"].shape == (7,)
    target = _reach(env).target_pos
    assert target is not None
    np.testing.assert_allclose(obs["environment_state"][:3], target, atol=1e-6)
    np.testing.assert_allclose(obs["environment_state"][3:], (1, 0, 0, 0))


def test_the_oracle_terminates_exactly_one_hold_window_after_entering() -> None:
    env = make_reach_env(STATE_ONLY)
    steps = _episode(env, 0, _oracle(env))
    terminated, truncated, info = steps[-1]
    assert terminated
    assert not truncated
    assert info["is_success"]
    assert info["stage"] == "hold"
    assert info["metrics"]["stage_reached"] == 2.0
    stages = [step_info["stage"] for _, _, step_info in steps]
    first_inside = stages.index("reach")
    assert len(steps) - 1 - first_inside == HOLD_STEPS
    assert info["metrics"]["time_to_success"] == pytest.approx(len(steps) / 30)
    assert info["metrics"]["final_object_error_m"] <= _reach(env).radius_m
    assert not any(step_info["is_success"] for _, _, step_info in steps[:-1])


def test_checks_and_metrics_read_the_state_after_the_step() -> None:
    """Regression (S07 review): `mj_step` leaves sites one substep behind `qpos`; the env refreshes them."""
    env = make_reach_env(STATE_ONLY)
    act = _oracle(env)
    obs, _ = env.reset(seed=3)
    fresh = mujoco.MjData(env._model)
    for k in range(1, 30):
        obs, _, _, _, info = env.step(act(obs, k))
        fresh.qpos[:] = env._data.qpos
        fresh.mocap_pos[:] = env._data.mocap_pos
        mujoco.mj_kinematics(env._model, fresh)
        tip = fresh.site(TIP_SITE).xpos
        np.testing.assert_array_equal(env._data.site(TIP_SITE).xpos, tip)
        assert info["metrics"]["final_object_error_m"] == math.dist(tip, fresh.mocap_pos[0])


def test_metrics_describe_the_episode() -> None:
    env = make_reach_env(STATE_ONLY)
    steps = _episode(env, 2, _oracle(env))
    metrics = [step_info["metrics"] for _, _, step_info in steps]
    final = metrics[-1]
    assert set(final) >= {"final_object_error_m", "min_distance_m", "path_length_m", "joint_jerk"}
    assert final["min_distance_m"] <= final["final_object_error_m"] + 1e-12
    assert all(m["min_distance_m"] >= n["min_distance_m"] for m, n in itertools.pairwise(metrics))
    assert all(m["path_length_m"] <= n["path_length_m"] for m, n in itertools.pairwise(metrics))
    # The tip travels at least as far as the straight line it closed (start distance minus final distance).
    env.reset(seed=2)
    start_distance = env.task_def.metrics(env._model, env._data)["final_object_error_m"]
    assert final["path_length_m"] >= start_distance - final["final_object_error_m"]
    assert 0.0 < final["joint_jerk"] < 1e6
    assert all(math.isfinite(v) for v in final.values())


def test_a_sweep_through_the_target_never_succeeds() -> None:
    """Pass-through rejection end to end: the tip enters the sphere at speed and leaves without holding."""
    env = make_reach_env(STATE_ONLY)
    entered = 0
    for seed in range(20):
        steps = _episode(env, seed, _towards_target(env, lambda k: min(3.0, k / 15)))
        final = steps[-1][2]
        entered += final["metrics"]["min_distance_m"] <= _reach(env).radius_m
        assert not any(info["is_success"] for _, _, info in steps)
        assert steps[-1][1]  # truncated: the episode ran out
    assert entered >= 15  # the sweep really did pass through the target in most episodes


def test_stopping_short_of_the_target_never_succeeds() -> None:
    env = make_reach_env(STATE_ONLY)
    for seed in range(5):
        steps = _episode(env, seed, _towards_target(env, lambda k: 0.7))
        assert not any(info["is_success"] for _, _, info in steps)
        assert steps[-1][2]["metrics"]["final_object_error_m"] > _reach(env).radius_m


def _oracle_success(region: Region, seeds: range) -> list[int]:
    env = make_reach_env(EnvConfig(cameras=(), region=region))
    return [seed for seed in seeds if not _episode(env, seed, _oracle(env))[-1][2]["is_success"]]


def _random_successes(region: Region, seeds: range) -> int:
    env = make_reach_env(EnvConfig(cameras=(), region=region))
    rng = np.random.default_rng(2026)

    def random(obs: dict[str, Any], k: int) -> npt.NDArray[np.float32]:
        return np.asarray(rng.uniform(LEROBOT_MIN, LEROBOT_MAX), dtype=np.float32)

    return sum(bool(_episode(env, seed, random)[-1][2]["is_success"]) for seed in seeds)


@pytest.mark.parametrize("region", REGIONS)
def test_the_joint_space_oracle_solves_every_seed(region: Region) -> None:
    assert _oracle_success(region, range(40)) == []


@pytest.mark.parametrize("region", REGIONS)
def test_a_random_policy_does_not_succeed(region: Region) -> None:
    assert _random_successes(region, range(1000, 1020)) == 0


@pytest.mark.slow
@pytest.mark.parametrize("region", REGIONS)
def test_the_oracle_solves_500_seeds(region: Region) -> None:
    """Acceptance: a joint-space oracle succeeds on 100% of episodes."""
    assert _oracle_success(region, range(10_000, 10_500)) == []


@pytest.mark.slow
@pytest.mark.parametrize("region", REGIONS)
def test_a_random_policy_succeeds_under_two_percent_of_500_episodes(region: Region) -> None:
    """Acceptance: a uniformly random policy rarely succeeds (< 2%)."""
    assert _random_successes(region, range(20_000, 20_500)) < 10


# --- JointSpaceOracle -------------------------------------------------------------------------------------


def test_the_oracle_needs_a_reach_env_and_a_reset() -> None:
    with pytest.raises(TypeError, match="needs a ReachTask environment, got task 'probe'"):
        JointSpaceOracle(make_probe_env(STATE_ONLY))
    env = make_reach_env(STATE_ONLY)
    with pytest.raises(ValueError, match="`move_steps` must be at least 1"):
        JointSpaceOracle(env, move_steps=0)
    with pytest.raises(RuntimeError, match="reset the environment first"):
        JointSpaceOracle(env).reset({"agent_pos": np.zeros(NUM_JOINTS)})


def test_the_oracle_moves_in_a_straight_joint_space_line() -> None:
    env = make_reach_env(STATE_ONLY)
    obs, _ = env.reset(seed=9)
    oracle = JointSpaceOracle(env, move_steps=4)
    oracle.reset(obs)
    start = obs["agent_pos"].astype(np.float64)
    goal = np.asarray(_reach(env).target_joints)
    actions = [oracle.act(obs) for _ in range(6)]
    np.testing.assert_allclose(actions[1], start + 0.5 * (goal - start), rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(actions[3], goal, atol=1e-4)
    np.testing.assert_array_equal(actions[5], actions[3])
    assert all(a.dtype == np.float32 and a.shape == (NUM_JOINTS,) for a in actions)
