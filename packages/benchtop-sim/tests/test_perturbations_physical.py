# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical perturbations: `object_mass`, `friction`, `action_noise` and `latency` (state only, no rendering).

They must change the dynamics, measurably and by exactly what they claim, while leaving the episode's
initial state, instruction and every other model field untouched.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import pickle
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim.builder import TABLE_GEOM
from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.perturbations import (
    PHYSICAL_FAMILIES,
    SEVERITIES,
    ActionNoise,
    Friction,
    Latency,
    ObjectMass,
    Perturbation,
    compile_scene,
)
from benchtop_sim.perturbations import action_noise as action_noise_module
from benchtop_sim.perturbations import friction as friction_module
from benchtop_sim.perturbations import latency as latency_module
from benchtop_sim.perturbations import object_mass as object_mass_module
from benchtop_sim.perturbations.action_noise import ACTION_NOISE_BANDS, GRIPPER_UNITS_PER_DEG
from benchtop_sim.perturbations.friction import FRICTION_BANDS
from benchtop_sim.perturbations.latency import LATENCY_STEPS
from benchtop_sim.perturbations.object_mass import DERIVED_FIELDS, OBJECT_MASS_BANDS, free_bodies
from benchtop_sim.so101 import NUM_JOINTS
from benchtop_sim.tasks import TASKS, make_task
from benchtop_sim.testing import changed_model_fields, model_arrays
from benchtop_sim.units import CTRL_MAX, CTRL_MIN, LEROBOT_MAX, LEROBOT_MIN, ctrl_to_lerobot, lerobot_to_ctrl

if TYPE_CHECKING:
    from collections.abc import Iterator

NO_JITTER = EnvConfig(cameras=(), camera_jitter_m=0.0)
JITTER = EnvConfig(cameras=())  # the nominal ±1 cm camera jitter, which mj_setConst must not leak
CONFIGS = {"no_jitter": NO_JITTER, "jitter": JITTER}
FAMILIES = [pytest.param(family, id=family.family) for family in PHYSICAL_FAMILIES]
MODEL_FAMILIES = [pytest.param(family, id=family.family) for family in (ObjectMass, Friction)]
SET_BY_ENV = {"opt_timestep", "opt.timestep"}  # the env sets the timestep from the fps (ADR-012)


@functools.lru_cache(maxsize=4)  # an env holds ~175 MB (model and data): keep only a few
def env_for(task: str, family: type[Perturbation] | None, severity: int, config: EnvConfig) -> BenchtopEnv:
    """One environment per combination (scene compiles are slow); every test resets it before use."""
    return BenchtopEnv(make_task(task), config, perturbation=None if family is None else family(severity))


@functools.lru_cache(maxsize=1)
def pristine_for(task: str) -> mujoco.MjModel:
    return compile_scene(make_task(task).scene_spec())


@pytest.fixture(autouse=True, scope="module")
def _release_cached_envs() -> Iterator[None]:
    """Free this module's environments when it is done: the whole suite runs in one process."""
    yield
    env_for.cache_clear()
    pristine_for.cache_clear()


def random_actions(seed: int, count: int) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    return rng.uniform(LEROBOT_MIN, LEROBOT_MAX, size=(count, NUM_JOINTS))


def held_actions(env: BenchtopEnv, count: int) -> npt.NDArray[np.float64]:
    """`count` copies of the joint targets the episode started with (the arm just holds still)."""
    return np.tile(ctrl_to_lerobot(env.data.ctrl[:NUM_JOINTS]), (count, 1))


def gains(family: type[Perturbation], severity: int) -> tuple[float, float]:
    band = (OBJECT_MASS_BANDS if family is ObjectMass else FRICTION_BANDS)[severity]
    return math.exp(band.low), math.exp(band.high)


def gain_of(perturbation: Perturbation) -> float:
    key = "mass_gain" if isinstance(perturbation, ObjectMass) else "friction_gain"
    return float(perturbation.params[key])


# ------------------------------------------------------------------------------------------ independence


def combinations(*, configs: tuple[str, ...] = ("jitter",)) -> list[Any]:
    """Every task x family x severity (x camera jitter); the full product is `slow` (an env per case).

    The default run keeps the cases that cover the most: severity 3 with jitter, on `reach` (no movable
    objects), `pick_lift` (one cube) and `sort` (four cubes and a fixed box).
    """
    cases = []
    for task in TASKS:
        for family in PHYSICAL_FAMILIES:
            for severity in SEVERITIES:
                for config in configs:
                    fast = severity == 3 and config == "jitter" and task in ("reach", "pick_lift", "sort")
                    cases.append(
                        pytest.param(
                            task,
                            family,
                            severity,
                            *([CONFIGS[config]] if len(configs) > 1 else []),
                            id=f"{task}-{family.family}-{severity}"
                            + (f"-{config}" if len(configs) > 1 else ""),
                            marks=() if fast else pytest.mark.slow,
                        )
                    )
    return cases


@pytest.mark.parametrize(("task", "family", "severity"), combinations())
def test_initial_state_and_instruction_are_identical_with_and_without_the_perturbation(
    task: str, family: type[Perturbation], severity: int
) -> None:
    nominal = env_for(task, None, 1, JITTER)
    perturbed = env_for(task, family, severity, JITTER)
    for seed in (0, 7):
        obs_a, _ = nominal.reset(seed=seed)
        obs_b, _ = perturbed.reset(seed=seed)
        np.testing.assert_array_equal(obs_a["agent_pos"], obs_b["agent_pos"])
        # Camera and light world poses too: `object_mass` recomputes their `*0` reference fields, which is
        # harmless only because every camera and light is fixed (asserted below).
        names = ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "xpos")
        for name in (*names, "cam_xpos", "cam_xmat", "light_xpos", "light_xdir"):
            np.testing.assert_array_equal(getattr(nominal.data, name), getattr(perturbed.data, name), name)
        np.testing.assert_array_equal(nominal.model.cam_pos, perturbed.model.cam_pos)  # same camera jitter
        assert nominal.task_description == perturbed.task_description
    assert np.all(perturbed.model.cam_mode == mujoco.mjtCamLight.mjCAMLIGHT_FIXED)
    assert np.all(perturbed.model.light_mode == mujoco.mjtCamLight.mjCAMLIGHT_FIXED)


@pytest.mark.parametrize(
    ("task", "family", "severity", "config"), combinations(configs=("no_jitter", "jitter"))
)
def test_apply_model_writes_only_the_declared_fields(
    task: str, family: type[Perturbation], severity: int, config: EnvConfig
) -> None:
    env = env_for(task, family, severity, config)
    assert env.perturbation is not None
    pristine = pristine_for(task)
    jitter = {"cam_pos"} if config.camera_jitter_m else set()
    for seed in range(2):
        env.reset(seed=seed)
        changed = changed_model_fields(env.model, pristine) - SET_BY_ENV - jitter
        assert changed <= set(family.model_fields), (
            f"{family.family} also wrote {changed - set(family.model_fields)}"
        )
        if family is Friction or (family is ObjectMass and free_bodies(env.model).size):
            assert changed, f"{family.family}:{severity} changed nothing on {task}"
        env.perturbation.restore_model(env.model, env.perturbation.snapshot(pristine))
        assert changed_model_fields(env.model, pristine) <= SET_BY_ENV | jitter


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("severity", SEVERITIES)
def test_episodes_do_not_leak_into_each_other(family: type[Perturbation], severity: int) -> None:
    reused = env_for("push", family, severity, JITTER)
    reused.reset(seed=1)
    actions = random_actions(0, 12)
    for action in actions:
        reused.step(action)
    reused.reset(seed=2)
    fresh = BenchtopEnv(make_task("push"), JITTER, perturbation=family(severity))
    try:
        fresh.reset(seed=2)
        assert changed_model_fields(reused.model, fresh.model) <= SET_BY_ENV
        assert reused.perturbation is not None
        assert fresh.perturbation is not None
        assert dict(reused.perturbation.params) == dict(fresh.perturbation.params)
        for action in actions:  # step-level buffers and noise start afresh too
            reused.step(action)
            fresh.step(action)
        np.testing.assert_array_equal(reused.data.qpos, fresh.data.qpos)
    finally:
        fresh.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_episodes_are_reproducible_per_seed_and_draws_vary_across_seeds(family: type[Perturbation]) -> None:
    env = env_for("pick_lift", family, 2, NO_JITTER)
    assert env.perturbation is not None
    actions = random_actions(1, 15)
    draws, finals = [], []
    for seed in range(8):
        env.reset(seed=seed)
        draws.append(dict(env.perturbation.params))
        for action in actions:
            env.step(action)
        finals.append(env.data.qpos.copy())
    env.reset(seed=3)
    assert dict(env.perturbation.params) == draws[3]
    for action in actions:
        env.step(action)
    np.testing.assert_array_equal(env.data.qpos, finals[3])
    distinct = len({repr(sorted(d.items())) for d in draws})
    assert distinct == (1 if family is Latency else len(draws))


@pytest.mark.parametrize("family", FAMILIES)
def test_a_physical_perturbation_pickles_small_and_carries_on_identically(family: type[Perturbation]) -> None:
    env = env_for("pick_lift", family, 3, NO_JITTER)
    env.reset(seed=4)
    original = env.perturbation
    assert original is not None
    blob = pickle.dumps(original)
    assert len(blob) < 100_000  # the scratch MjData of `object_mass` (tens of MB) is not pickled
    clone = pickle.loads(blob)  # noqa: S301 (our own object)
    assert dict(clone.params) == dict(original.params)
    for action in random_actions(2, 10):
        np.testing.assert_array_equal(clone.apply_step(action), original.apply_step(action))
    params = dict(original.params)
    env.perturbation = pickle.loads(blob)  # noqa: S301  (a fresh clone runs the next episode)
    try:
        env.reset(seed=5)
        env.reset(seed=4)
        assert dict(env.perturbation.params) == params
    finally:
        env.perturbation = original


# ----------------------------------------------------------------------------------- object_mass, friction


@pytest.mark.parametrize("family", MODEL_FAMILIES)
@pytest.mark.parametrize("severity", SEVERITIES)
def test_gains_stay_in_their_bands_and_go_both_ways(family: type[Perturbation], severity: int) -> None:
    env = env_for("pick_lift", family, severity, NO_JITTER)
    assert env.perturbation is not None
    low, high = gains(family, severity)
    seen = []
    for seed in range(24):
        env.reset(seed=seed)
        gain = gain_of(env.perturbation)
        assert low - 1e-12 <= gain <= high + 1e-12 or low - 1e-12 <= 1 / gain <= high + 1e-12, gain
        seen.append(gain)
    assert min(seen) < 1 < max(seen), "both lighter/slippery and heavier/grippy episodes occur"


@pytest.mark.parametrize("family", MODEL_FAMILIES)
def test_gain_bands_grow_with_severity(family: type[Perturbation]) -> None:
    bands = [gains(family, severity) for severity in SEVERITIES]
    assert bands[0][0] > 1.0
    for weaker, stronger in itertools.pairwise(bands):
        assert weaker[1] == pytest.approx(stronger[0])  # adjacent, never overlapping


@pytest.mark.parametrize("task", ["pick_lift", "sort", "pick_place"])
@pytest.mark.parametrize("severity", SEVERITIES)
def test_object_mass_gives_the_model_mujoco_would_compile_with_those_masses(task: str, severity: int) -> None:
    env = env_for(task, ObjectMass, severity, NO_JITTER)
    assert env.perturbation is not None
    env.reset(seed=severity)
    gain = gain_of(env.perturbation)
    scene = make_task(task).scene_spec()
    heavier = tuple(dataclasses.replace(o, mass=o.mass * gain) if o.movable else o for o in scene.objects)
    reference = dataclasses.replace(scene, objects=heavier).build()
    reference.opt.timestep = env.model.opt.timestep
    ours, theirs = model_arrays(env.model), model_arrays(reference)
    differs = {name for name in ours if not np.array_equal(ours[name], theirs[name])}
    assert differs <= set(ObjectMass.model_fields)  # and these only by rounding:
    for name in differs:
        np.testing.assert_allclose(ours[name], theirs[name], rtol=1e-9, atol=1e-15, err_msg=name)
    changed = changed_model_fields(env.model, pristine_for(task))
    assert {"body_mass", "body_inertia", "body_subtreemass", "body_invweight0", "dof_invweight0"} <= changed
    movable = sum(o.movable for o in scene.objects)
    assert env.perturbation.params["objects"] == movable == free_bodies(env.model).size


def test_object_mass_leaves_the_arm_and_fixed_bodies_alone() -> None:
    env = env_for("pick_place", ObjectMass, 3, NO_JITTER)
    env.reset(seed=0)
    pristine = pristine_for("pick_place")
    moved = np.flatnonzero(env.model.body_mass != pristine.body_mass)
    np.testing.assert_array_equal(moved, free_bodies(env.model))
    assert mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, int(moved[0])) == "cube"


def test_object_mass_on_a_task_without_movable_objects_changes_nothing() -> None:
    env = env_for("reach", ObjectMass, 3, NO_JITTER)
    env.reset(seed=0)
    assert env.perturbation is not None
    assert env.perturbation.params["objects"] == 0
    assert changed_model_fields(env.model, pristine_for("reach")) <= SET_BY_ENV


@pytest.mark.parametrize("severity", SEVERITIES)
def test_a_heavier_or_lighter_cube_accelerates_by_one_over_the_gain(severity: int) -> None:
    """F = m a: the same push accelerates the cube `1 / gain` times as fast."""

    def acceleration(env: BenchtopEnv, seed: int) -> float:
        env.reset(seed=seed)
        cube = int(free_bodies(env.model)[0])
        adr = env.model.jnt_qposadr[env.model.body_jntadr[cube]]
        env.data.qpos[adr + 2] += 0.15  # lift it clear of the table and the arm: only the force and gravity
        mujoco.mj_forward(env.model, env.data)
        env.data.xfrc_applied[cube, 0] = 0.02  # newtons along +x
        dt = float(env.model.opt.timestep) * env.substeps
        mujoco.mj_step(env.model, env.data, nstep=env.substeps)
        env.data.xfrc_applied[cube] = 0.0
        velocity: float = float(env.data.qvel[env.model.jnt_dofadr[env.model.body_jntadr[cube]]])
        return velocity / float(dt)

    perturbed = env_for("pick_lift", ObjectMass, severity, NO_JITTER)
    for seed in range(3):
        a_perturbed = acceleration(perturbed, seed)
        a_nominal = acceleration(env_for("pick_lift", None, 1, NO_JITTER), seed)
        assert perturbed.perturbation is not None
        assert a_nominal / a_perturbed == pytest.approx(gain_of(perturbed.perturbation), rel=1e-6)


@pytest.mark.parametrize("severity", SEVERITIES)
def test_friction_scales_every_contact_by_exactly_the_gain(severity: int) -> None:
    for task in ("pick_lift", "sort"):
        nominal, perturbed = env_for(task, None, 1, NO_JITTER), env_for(task, Friction, severity, NO_JITTER)
        nominal.reset(seed=5)
        perturbed.reset(seed=5)
        assert perturbed.perturbation is not None
        gain = gain_of(perturbed.perturbation)
        assert nominal.data.ncon == perturbed.data.ncon > 0
        for a, b in zip(nominal.data.contact, perturbed.data.contact, strict=True):
            np.testing.assert_allclose(b.friction, gain * a.friction, rtol=1e-12)
        np.testing.assert_allclose(
            perturbed.model.geom_friction, gain * nominal.model.geom_friction, rtol=1e-12
        )


def _slide_distance(env: BenchtopEnv, speed: float) -> float:
    """Flick the cube along the table at `speed` m/s and return how far it slides before it stops."""
    env.reset(seed=0)
    cube = int(free_bodies(env.model)[0])
    jnt = env.model.body_jntadr[cube]
    qadr, dadr = env.model.jnt_qposadr[jnt], env.model.jnt_dofadr[jnt]
    env.data.qpos[qadr : qadr + 2] = (0.0, 0.32)  # off to the side, well clear of the arm
    env.data.qpos[qadr + 3 : qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(env.model, env.data)
    start = env.data.qpos[qadr : qadr + 2].copy()
    env.data.qvel[dadr] = speed
    for _ in range(4 * env.substeps * 30):  # up to 4 s
        mujoco.mj_step(env.model, env.data)
        if abs(env.data.qvel[dadr]) < 1e-4:
            break
    return float(np.linalg.norm(env.data.qpos[qadr : qadr + 2] - start))


@pytest.mark.parametrize("severity", SEVERITIES)
def test_a_flicked_cube_slides_one_over_the_gain_as_far(severity: int) -> None:
    """Coulomb friction: a cube sliding at v stops after v**2 / (2 mu g): the distance scales as 1 / gain."""
    nominal = _slide_distance(env_for("pick_lift", None, 1, NO_JITTER), 0.6)
    perturbed_env = env_for("pick_lift", Friction, severity, NO_JITTER)
    perturbed = _slide_distance(perturbed_env, 0.6)
    assert perturbed_env.perturbation is not None
    gain = gain_of(perturbed_env.perturbation)
    expected = 0.6**2 / (2 * 1.0 * 9.81)  # sliding friction 1.0 between the cube and the table
    assert nominal == pytest.approx(expected, rel=0.1)
    assert nominal / perturbed == pytest.approx(gain, rel=0.05)


def test_friction_includes_the_table_and_the_gripper() -> None:
    env = env_for("pick_lift", Friction, 2, NO_JITTER)
    env.reset(seed=0)
    pristine = pristine_for("pick_lift")
    table = env.model.geom(TABLE_GEOM).id
    assert env.perturbation is not None
    gain = gain_of(env.perturbation)
    assert env.model.geom_friction[table, 0] == pytest.approx(gain * pristine.geom_friction[table, 0])
    assert np.all(
        env.model.geom_friction[pristine.geom_friction > 0]
        != pristine.geom_friction[pristine.geom_friction > 0]
    )


# ----------------------------------------------------------------------------------------- action_noise


@pytest.mark.parametrize("severity", SEVERITIES)
def test_action_noise_is_zero_mean_with_the_drawn_spread(severity: int) -> None:
    noise = ActionNoise(severity)
    noise.reset(np.random.default_rng(severity))
    sigma = float(noise.params["sigma_deg"])
    band = ACTION_NOISE_BANDS[severity]
    assert band.low <= sigma <= band.high
    action = np.array([10.0, -20.0, 30.0, 0.0, 5.0, 50.0])
    before = action.copy()
    offsets = np.array([noise.apply_step(action) - action for _ in range(4000)])
    np.testing.assert_array_equal(action, before)  # never edited in place
    expected = np.array([sigma] * (NUM_JOINTS - 1) + [sigma * GRIPPER_UNITS_PER_DEG])
    np.testing.assert_allclose(offsets.std(axis=0), expected, rtol=0.06)
    np.testing.assert_allclose(offsets.mean(axis=0), 0.0, atol=4 * expected.max() / math.sqrt(4000))
    corr = np.corrcoef(offsets.T)
    assert np.all(np.abs(corr[np.triu_indices(NUM_JOINTS, 1)]) < 0.1), "joints are independent"


def test_action_noise_spread_grows_with_severity_and_matches_the_documented_gripper_scale() -> None:
    for weaker, stronger in itertools.pairwise(SEVERITIES):
        assert ACTION_NOISE_BANDS[weaker].high == ACTION_NOISE_BANDS[stronger].low
    assert pytest.approx(100.0 / math.degrees(float(CTRL_MAX[-1] - CTRL_MIN[-1]))) == GRIPPER_UNITS_PER_DEG
    assert 0.85 < GRIPPER_UNITS_PER_DEG < 0.95  # the jaw opens about 110 degrees


def test_action_noise_needs_a_reset_first() -> None:
    with pytest.raises(RuntimeError, match=r"before reset\(\)"):
        ActionNoise(1).apply_step(np.zeros(NUM_JOINTS))


def test_action_noise_centres_targets_beyond_a_limit_on_the_limit() -> None:
    """A target past a stop is clipped first, so the noise jitters around the stop, not around the request."""
    noise = ActionNoise(3)
    noise.reset(np.random.default_rng(0))
    beyond = np.array([*(LEROBOT_MAX[:3] + 30.0), *(LEROBOT_MIN[3:5] - 30.0), 120.0])
    offsets = np.array([noise.apply_step(beyond) for _ in range(2000)]) - np.concatenate(
        [LEROBOT_MAX[:3], LEROBOT_MIN[3:5], LEROBOT_MAX[5:]]
    )
    sigma = float(noise.params["sigma_deg"])
    np.testing.assert_allclose(offsets.mean(axis=0), 0.0, atol=4 * 2 * sigma / math.sqrt(2000))


@pytest.mark.parametrize(
    "limit",
    [
        pytest.param(np.array([*LEROBOT_MAX[:5], 100.0]), id="at-upper-limits"),
        pytest.param(np.array([*LEROBOT_MIN[:5], 0.0]), id="at-lower-limits"),
        pytest.param(np.array([*(LEROBOT_MAX[:5] + 45.0), 120.0]), id="beyond-upper-limits"),
        pytest.param(np.array([*(LEROBOT_MIN[:5] - 45.0), -20.0]), id="beyond-lower-limits"),
    ],
)
def test_action_noise_at_or_beyond_a_limit_only_moves_targets_inward(limit: npt.NDArray[np.float64]) -> None:
    """In the env, noisy targets never leave the actuator range, and a target at a stop still jitters."""
    env = env_for("reach", ActionNoise, 3, NO_JITTER)
    env.reset(seed=3)
    stop = lerobot_to_ctrl(limit)  # the clipped stop each joint is held at
    inward = np.sign((CTRL_MIN + CTRL_MAX)[:NUM_JOINTS] / 2 - stop)
    targets = []
    for _ in range(40):
        env.step(limit)
        targets.append(env.data.ctrl[:NUM_JOINTS].copy())
    ctrl = np.array(targets)
    assert np.all(ctrl >= CTRL_MIN[:NUM_JOINTS])
    assert np.all(ctrl <= CTRL_MAX[:NUM_JOINTS])
    assert np.all((ctrl - stop) * inward >= 0.0), "noise only pushes a target at a stop back inside"
    assert np.all((ctrl != stop).any(axis=0)), "every joint at a stop still gets noise"


def test_action_noise_jitters_the_arm_and_the_jitter_grows_with_severity() -> None:
    """Holding still: the nominal arm stays put; with noise it wanders, more at a higher severity."""
    nominal = env_for("reach", None, 1, NO_JITTER)
    nominal.reset(seed=0)
    hold = held_actions(nominal, 30)
    for action in hold:
        nominal.step(action)
    still = ctrl_to_lerobot(nominal.data.qpos[:NUM_JOINTS])
    spreads = []
    for level in SEVERITIES:
        env = env_for("reach", ActionNoise, level, NO_JITTER)
        env.reset(seed=0)
        path = []
        for action in hold:
            env.step(action)
            path.append(ctrl_to_lerobot(env.data.qpos[:NUM_JOINTS]))
        spreads.append(float(np.abs(np.array(path)[10:, :5] - still[:5]).mean()))
    assert min(spreads) > 0.02  # degrees: measurable at every severity
    assert spreads == sorted(spreads)


# ---------------------------------------------------------------------------------------------- latency


@pytest.mark.parametrize("severity", SEVERITIES)
def test_latency_delivers_each_action_k_steps_late_and_holds_until_then(severity: int) -> None:
    latency = Latency(severity)
    latency.reset(np.random.default_rng(0))
    assert latency.params == {"delay_steps": LATENCY_STEPS[severity]} == {"delay_steps": severity}
    hold = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, 10.0])  # inside every joint limit
    start = SimpleNamespace(ctrl=lerobot_to_ctrl(hold))  # the only part of MjData apply_model reads
    latency.apply_model(None, start, np.random.default_rng(0))
    sent = [np.full(NUM_JOINTS, float(t)) for t in range(10)]
    received = [latency.apply_step(action) for action in sent]
    for t, action in enumerate(received):
        expected = hold if t < severity else sent[t - severity]
        np.testing.assert_allclose(action, expected, rtol=0, atol=1e-12)  # the hold went through radians


def test_latency_copies_actions_so_a_reused_buffer_does_not_change_what_arrives() -> None:
    latency = Latency(2)
    latency.reset(np.random.default_rng(0))
    buffer = np.zeros(NUM_JOINTS)
    received = []
    for t in range(6):
        buffer[:] = t  # a policy that writes every action into the same array
        arrived = latency.apply_step(buffer)
        received.append(float(arrived[0]))
        arrived[:] = -99.0  # and a caller that edits what it got back
    assert received == [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]  # no apply_model: the first action is held


def test_latency_reset_drops_actions_in_flight() -> None:
    latency = Latency(3)
    latency.reset(np.random.default_rng(0))
    for t in range(5):
        latency.apply_step(np.full(NUM_JOINTS, float(t)))
    latency.reset(np.random.default_rng(1))
    first = latency.apply_step(np.full(NUM_JOINTS, 42.0))
    np.testing.assert_array_equal(first, np.full(NUM_JOINTS, 42.0))  # no apply_model: the first action holds


@pytest.mark.parametrize("severity", SEVERITIES)
def test_an_episode_under_latency_is_the_nominal_episode_with_actions_shifted(severity: int) -> None:
    """Bitwise: latency k with actions a_0..a_n is the nominal env fed k held targets, then a_0..a_{n-k}."""
    nominal = env_for("push", None, 1, NO_JITTER)
    delayed = env_for("push", Latency, severity, NO_JITTER)
    actions = random_actions(3, 25)
    for seed in (0, 1):
        nominal.reset(seed=seed)
        delayed.reset(seed=seed)
        shifted = np.concatenate([held_actions(nominal, severity), actions[: len(actions) - severity]])
        for sent, late in zip(actions, shifted, strict=True):
            nominal.step(late)
            delayed.step(sent)
            np.testing.assert_array_equal(delayed.data.qpos, nominal.data.qpos)
        moved = np.abs(nominal.data.qpos[:NUM_JOINTS] - nominal.model.qpos0[:NUM_JOINTS]).max()
        assert moved > 0.1  # the random actions really moved the arm


def test_latency_changes_the_trajectory_measurably() -> None:
    nominal = env_for("reach", None, 1, NO_JITTER)
    delayed = env_for("reach", Latency, 1, NO_JITTER)
    nominal.reset(seed=0)
    delayed.reset(seed=0)
    for action in random_actions(4, 6):
        nominal.step(action)
        delayed.step(action)
    gap = np.abs(
        ctrl_to_lerobot(nominal.data.qpos[:NUM_JOINTS]) - ctrl_to_lerobot(delayed.data.qpos[:NUM_JOINTS])
    )
    assert gap.max() > 1.0  # degrees


# ------------------------------------------------------------------------------------ documented tables


def _table_rows(module: object) -> list[list[float]]:
    doc = str(module.__doc__)
    rows = [line for line in doc.splitlines() if re.match(r"\| [123] \|", line)]
    assert len(rows) == 3
    return [[float(v) for v in re.findall(r"\d+(?:\.\d+)?", row)] for row in rows]


def test_the_documented_severity_tables_match_the_bands() -> None:
    for module, family in ((object_mass_module, ObjectMass), (friction_module, Friction)):
        for severity, row in zip(SEVERITIES, _table_rows(module), strict=True):
            low, high = gains(family, severity)
            assert row[0] == severity
            assert row[1] == pytest.approx(low, abs=0.006)
            assert row[2] == pytest.approx(high, abs=0.006)
            assert row[3] == pytest.approx(1 / high, abs=0.006)
            assert row[4] == pytest.approx(1 / low, abs=0.006)
    for severity, row in zip(SEVERITIES, _table_rows(action_noise_module), strict=True):
        band = ACTION_NOISE_BANDS[severity]
        assert row[1:3] == [band.low, band.high]
        assert row[3] == pytest.approx(band.low * GRIPPER_UNITS_PER_DEG, abs=0.006)
        assert row[4] == pytest.approx(band.high * GRIPPER_UNITS_PER_DEG, abs=0.06)
    for severity, row in zip(SEVERITIES, _table_rows(latency_module), strict=True):
        assert row[1] == LATENCY_STEPS[severity]
        assert row[2] == pytest.approx(1000 * LATENCY_STEPS[severity] / 30, abs=0.5)


def test_derived_fields_are_everything_mj_set_const_writes() -> None:
    """Change every input mj_setConst reads that a perturbation might touch; it writes nothing undeclared."""
    model = pristine_for("sort")
    before = {name: value.copy() for name, value in model_arrays(model).items()}
    edited = compile_scene(make_task("sort").scene_spec())
    edited.body_mass[free_bodies(edited)] *= 2.5
    edited.body_inertia[free_bodies(edited)] *= 2.5
    edited.cam_pos[:] += 0.01
    mujoco.mj_setConst(edited, mujoco.MjData(edited))
    after = model_arrays(edited)
    written = {name for name, value in before.items() if not np.array_equal(value, after[name])}
    assert written - {"body_mass", "body_inertia", "cam_pos"} <= set(DERIVED_FIELDS)
