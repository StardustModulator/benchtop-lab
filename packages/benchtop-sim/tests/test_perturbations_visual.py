# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Visual perturbations change only what they claim.

- Object placement, joint noise, camera jitter and the instruction are the same for a seed with or without
  any visual perturbation, and so is the whole physical trajectory under the same actions.
- `apply_model` writes only the `MjModel` fields its family declares; variants add elements without
  changing existing ones; nothing leaks from one episode into the next.
- Each family's draws stay in its severity's bands, and the scene changes by exactly what `params` says.
"""

from __future__ import annotations

import colorsys
import functools
import itertools
import math
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim.builder import TABLE_GEOM
from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.geometry import quat_to_matrix, rotation_angle
from benchtop_sim.perturbations import (
    NAME_PREFIX,
    SEVERITIES,
    VISUAL_FAMILIES,
    CameraPose,
    Distractors,
    Lighting,
    Perturbation,
    Textures,
    compile_scene,
)
from benchtop_sim.perturbations.camera_pose import CAMERA_POSE_BANDS, scene_camera_ids
from benchtop_sim.perturbations.distractors import (
    ANGLE_DEG,
    DISTRACTOR_CLEARANCE_M,
    OBJECT_CLEARANCE_M,
    RADIUS_M,
    distractor_name,
)
from benchtop_sim.perturbations.lighting import LIGHTING_BANDS
from benchtop_sim.perturbations.procedural import pattern, pattern_rgb
from benchtop_sim.perturbations.textures import TEXTURE_LEVELS, TEXTURE_SEED, free_object_geoms
from benchtop_sim.scene import FRONT_CAMERA, WRIST_CAMERA
from benchtop_sim.tasks import TASKS, make_task
from benchtop_sim.units import LEROBOT_MAX, LEROBOT_MIN

NO_JITTER = EnvConfig(cameras=(), camera_jitter_m=0.0)
FAMILIES = [pytest.param(family, id=family.family) for family in VISUAL_FAMILIES]
SEEDS = range(40)


@functools.lru_cache(maxsize=6)  # an env holds a ~45 MB model: keep only a few
def env_for(task: str, family: type[Perturbation] | None, severity: int, config: EnvConfig) -> BenchtopEnv:
    """One environment per combination (scene compiles are slow); every test resets it before use."""
    return BenchtopEnv(make_task(task), config, perturbation=None if family is None else family(severity))


@functools.lru_cache(maxsize=4)
def pristine_for(task: str, family: type[Perturbation], severity: int) -> mujoco.MjModel:
    return compile_scene(make_task(task).scene_spec(), family(severity))


def array_fields(model: mujoco.MjModel) -> dict[str, npt.NDArray[Any]]:
    fields = {name: getattr(model, name) for name in dir(model) if not name.startswith("_")}
    arrays = {name: value for name, value in fields.items() if isinstance(value, np.ndarray)}
    # Settings that are not arrays: physics options, statistics and every visual setting.
    structs = {
        "opt": model.opt,
        "stat": model.stat,
        **{
            f"vis.{part}": getattr(model.vis, part)
            for part in ("global_", "quality", "headlight", "map", "scale", "rgba")
        },
    }
    for prefix, struct in structs.items():
        for name in dir(struct):
            value = getattr(struct, name)
            if not name.startswith("_") and isinstance(value, int | float | np.ndarray):
                arrays[f"{prefix}.{name}"] = np.asarray(value)
    return arrays


def changed_fields(model: mujoco.MjModel, reference: mujoco.MjModel) -> set[str]:
    ours, theirs = array_fields(model), array_fields(reference)
    return {name for name, value in ours.items() if not np.array_equal(value, theirs[name], equal_nan=True)}


def hue_deg(rgb: Any) -> float:
    return 360.0 * colorsys.rgb_to_hsv(*(float(v) for v in rgb[:3]))[0]


def hue_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


# ------------------------------------------------------------------------------------------ independence


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("severity", SEVERITIES)
def test_placement_and_physics_are_identical_with_and_without_the_perturbation(
    task: str, family: type[Perturbation], severity: int
) -> None:
    config = EnvConfig(cameras=())
    nominal, perturbed = env_for(task, None, 1, config), env_for(task, family, severity, config)
    for seed in (0, 11):
        _, info_a = nominal.reset(seed=seed)
        _, info_b = perturbed.reset(seed=seed)
        assert np.array_equal(nominal.data.qpos, perturbed.data.qpos)
        assert np.array_equal(nominal.data.mocap_pos, perturbed.data.mocap_pos)
        assert np.array_equal(nominal.data.mocap_quat, perturbed.data.mocap_quat)
        assert nominal.task_description == perturbed.task_description
        if family is not CameraPose:  # the nominal camera jitter is the same too
            assert np.array_equal(nominal.model.cam_pos, perturbed.model.cam_pos)
        assert info_a == info_b
        rng = np.random.default_rng(seed)
        low, high = LEROBOT_MIN, LEROBOT_MAX
        for _ in range(25):
            action = rng.uniform(low, high).astype(np.float32)
            obs_a, reward_a, term_a, trunc_a, step_a = nominal.step(action)
            obs_b, reward_b, term_b, trunc_b, step_b = perturbed.step(action)
            assert np.array_equal(obs_a["agent_pos"], obs_b["agent_pos"])
            assert np.array_equal(nominal.data.qpos, perturbed.data.qpos)
            assert np.array_equal(nominal.data.qvel, perturbed.data.qvel)
            assert (reward_a, term_a, trunc_a) == (reward_b, term_b, trunc_b)
            assert step_a == step_b
            if term_a or trunc_a:
                break


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("severity", SEVERITIES)
def test_apply_model_writes_only_the_declared_fields(
    task: str, family: type[Perturbation], severity: int
) -> None:
    env = env_for(task, family, severity, NO_JITTER)
    pristine = pristine_for(task, family, severity)
    touched: set[str] = set()
    for seed in range(3):
        env.reset(seed=seed)
        changed = changed_fields(env.model, pristine) - {"opt_timestep", "opt.timestep"}
        assert changed <= set(family.model_fields), (
            f"{family.family} also wrote {changed - set(family.model_fields)}"
        )
        touched |= changed
        assert env.perturbation is not None
        env.perturbation.restore_model(env.model, env.perturbation.snapshot(pristine))
        assert changed_fields(env.model, pristine) <= {"opt_timestep", "opt.timestep"}  # set by the env
    reach_without_objects = task == "reach" and family is Textures
    assert touched or reach_without_objects, f"{family.family}:{severity} changed nothing on {task}"


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("family", [Textures, Distractors])
@pytest.mark.parametrize("severity", SEVERITIES)
def test_variants_add_elements_without_changing_existing_ones(
    task: str, family: type[Perturbation], severity: int
) -> None:
    nominal = make_task(task).scene_spec().build()
    variant = pristine_for(task, family, severity)
    for size in ("nq", "nv", "nu", "na", "njnt", "nmocap", "ncam", "nlight", "nsensor"):
        assert getattr(variant, size) == getattr(nominal, size), size
    counts = {"body": "nbody", "geom": "ngeom", "mat": "nmat", "tex": "ntex", "jnt": "njnt", "dof": "nv"}
    counts |= {"actuator": "nu", "cam": "ncam", "light": "nlight", "site": "nsite"}
    checked = 0
    for name, value in array_fields(nominal).items():
        prefix = name.split("_")[0]
        if prefix not in counts or name in {"tex_data"}:
            continue
        n = getattr(nominal, counts[prefix])
        if value.shape[:1] != (n,):
            continue
        assert np.array_equal(getattr(variant, name)[:n], value, equal_nan=True), name
        checked += 1
    assert checked > 50
    for field in ("qpos0", "body_mass", "opt_timestep"):
        if hasattr(nominal, field):
            assert np.array_equal(
                getattr(variant, field)[: len(getattr(nominal, field))], getattr(nominal, field)
            )
    added = [
        mujoco.mj_id2name(variant, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(nominal.ngeom, variant.ngeom)
    ]
    added += [
        mujoco.mj_id2name(variant, mujoco.mjtObj.mjOBJ_MATERIAL, m) for m in range(nominal.nmat, variant.nmat)
    ]
    added += [
        mujoco.mj_id2name(variant, mujoco.mjtObj.mjOBJ_TEXTURE, t) for t in range(nominal.ntex, variant.ntex)
    ]
    assert added
    assert all(name and name.startswith(NAME_PREFIX) for name in added)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("severity", SEVERITIES)
def test_episodes_do_not_leak_into_each_other(family: type[Perturbation], severity: int) -> None:
    reused = env_for("push", family, severity, NO_JITTER)
    reused.reset(seed=1)
    params_after_one = dict(reused.perturbation.params)  # type: ignore[union-attr]
    reused.reset(seed=2)
    fresh = BenchtopEnv(make_task("push"), NO_JITTER, perturbation=family(severity))
    fresh.reset(seed=2)
    assert changed_fields(reused.model, fresh.model) <= {"opt_timestep", "opt.timestep"}
    assert dict(reused.perturbation.params) == dict(fresh.perturbation.params)  # type: ignore[union-attr]
    assert dict(reused.perturbation.params) != params_after_one  # type: ignore[union-attr]
    fresh.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_draws_are_deterministic_per_seed_and_vary_across_seeds(family: type[Perturbation]) -> None:
    env = env_for("pick_lift", family, 2, NO_JITTER)
    assert env.perturbation is not None
    draws = []
    for seed in range(8):
        env.reset(seed=seed)
        draws.append(dict(env.perturbation.params))
    env.reset(seed=3)
    assert dict(env.perturbation.params) == draws[3]
    assert len({repr(sorted(d.items())) for d in draws}) == len(draws)


# -------------------------------------------------------------------------------------------- lighting


@pytest.mark.parametrize("severity", SEVERITIES)
def test_lighting_draws_stay_in_their_bands_and_change_the_lights_by_exactly_that(severity: int) -> None:
    env = env_for("pick_lift", Lighting, severity, NO_JITTER)
    pristine = pristine_for("pick_lift", Lighting, severity)
    gain_band, tilt_band, tint_band = LIGHTING_BANDS[severity]
    signs = set()
    for seed in SEEDS:
        env.reset(seed=seed)
        params = env.perturbation.params  # type: ignore[union-attr]
        gain, tilt, tint = (float(params[k]) for k in ("intensity_gain", "tilt_deg", "tint"))
        assert gain_band.low - 1e-12 <= abs(math.log(gain)) <= gain_band.high + 1e-12
        assert tilt_band.low <= tilt <= tilt_band.high
        assert tint_band.low <= abs(tint) <= tint_band.high
        signs.add((gain > 1, tint > 0))
        colour = gain * np.array([1 + tint, 1, 1 - tint])
        model = env.model
        assert np.allclose(model.light_diffuse, pristine.light_diffuse * colour)
        assert np.allclose(model.light_specular, pristine.light_specular * gain)
        assert np.allclose(model.vis.headlight.ambient, pristine.vis.headlight.ambient * colour)
        assert np.allclose(model.vis.headlight.diffuse, pristine.vis.headlight.diffuse * colour)
        assert np.allclose(np.linalg.norm(model.light_dir, axis=1), 1.0)
        assert np.all(model.light_dir[:, 2] < -0.2)  # still shining down onto the table
        for new, old in zip(model.light_dir, pristine.light_dir, strict=True):
            angle = math.degrees(math.acos(np.clip(np.dot(new, old) / np.linalg.norm(old), -1, 1)))
            # The axis is horizontal and the lights point nearly straight down, so each turns by almost
            # the full tilt (by exactly the tilt only if it pointed straight down).
            assert 0.85 * tilt - 1e-6 <= angle <= tilt + 1e-6
    assert signs == {(True, True), (True, False), (False, True), (False, False)}


def test_lighting_bands_grow_with_severity() -> None:
    for weaker, stronger in itertools.pairwise(SEVERITIES):
        for low_band, high_band in zip(LIGHTING_BANDS[weaker], LIGHTING_BANDS[stronger], strict=True):
            assert low_band.high <= high_band.low
    for weaker, stronger in itertools.pairwise(SEVERITIES):
        for low_band, high_band in zip(CAMERA_POSE_BANDS[weaker], CAMERA_POSE_BANDS[stronger], strict=True):
            assert low_band.high <= high_band.low


# ----------------------------------------------------------------------------------------- camera pose


@pytest.mark.parametrize("severity", SEVERITIES)
def test_camera_pose_moves_the_front_camera_by_exactly_its_params(severity: int) -> None:
    env = env_for("push", CameraPose, severity, NO_JITTER)
    pristine = pristine_for("push", CameraPose, severity)
    shift_band, rotation_band = CAMERA_POSE_BANDS[severity]
    front = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, FRONT_CAMERA)
    wrist = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, WRIST_CAMERA)
    assert scene_camera_ids(env.model) == (front,)
    for seed in SEEDS:
        env.reset(seed=seed)
        params = env.perturbation.params  # type: ignore[union-attr]
        assert set(params) == {"front.shift_m", "front.rotation_deg"}
        shift, turn = float(params["front.shift_m"]), float(params["front.rotation_deg"])
        assert shift_band.low <= shift <= shift_band.high
        assert rotation_band.low <= turn <= rotation_band.high
        moved = float(np.linalg.norm(env.model.cam_pos[front] - pristine.cam_pos[front]))
        assert moved == pytest.approx(shift, abs=1e-12)
        turned = rotation_angle(
            quat_to_matrix(pristine.cam_quat[front]), quat_to_matrix(env.model.cam_quat[front])
        )
        assert math.degrees(turned) == pytest.approx(turn, abs=1e-6)
        assert np.linalg.norm(env.model.cam_quat[front]) == pytest.approx(1.0)
        assert np.array_equal(env.model.cam_pos[wrist], pristine.cam_pos[wrist])
        assert np.array_equal(env.model.cam_quat[wrist], pristine.cam_quat[wrist])


def test_camera_pose_adds_to_the_nominal_jitter() -> None:
    config = EnvConfig(cameras=())
    plain, perturbed = env_for("push", None, 1, config), env_for("push", CameraPose, 2, config)
    pristine = pristine_for("push", CameraPose, 2)
    front = mujoco.mj_name2id(plain.model, mujoco.mjtObj.mjOBJ_CAMERA, FRONT_CAMERA)
    plain.reset(seed=5)
    perturbed.reset(seed=5)
    jitter = plain.model.cam_pos[front] - pristine.cam_pos[front]
    assert 0 < np.abs(jitter).max() <= 0.01
    shift = perturbed.model.cam_pos[front] - plain.model.cam_pos[front]
    assert np.linalg.norm(shift) == pytest.approx(perturbed.perturbation.params["front.shift_m"])  # type: ignore[union-attr]


# -------------------------------------------------------------------------------------------- textures


@pytest.mark.parametrize("severity", SEVERITIES)
def test_textures_swap_materials_but_keep_object_colours(severity: int) -> None:
    env = env_for("pick_lift", Textures, severity, NO_JITTER)
    pristine = pristine_for("pick_lift", Textures, severity)
    level = TEXTURE_LEVELS[severity]
    table = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, TABLE_GEOM)
    cube = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    assert free_object_geoms(env.model) == (cube,)
    seen = set()
    for seed in SEEDS:
        env.reset(seed=seed)
        params = env.perturbation.params  # type: ignore[union-attr]
        material = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_MATERIAL, env.model.geom_matid[table])
        assert material == f"{NAME_PREFIX}table_{level.table_patterns.index(params['table_pattern'])}"
        seen.add(params["table_pattern"])
        rgb = env.model.mat_rgba[env.model.geom_matid[table]][:3]
        assert params["table_colour"] == "#" + "".join(f"{round(float(v) * 255):02x}" for v in rgb)
        if level.table_colour == "nominal":
            nominal = pristine.mat_rgba[pristine.geom_matid[table]][:3]
            assert np.all(np.abs(rgb / nominal - 1) <= 0.06 + 1e-9)
        assert np.array_equal(env.model.geom_rgba, pristine.geom_rgba)  # colours untouched
        if level.object_patterns:
            name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_MATERIAL, env.model.geom_matid[cube])
            assert name == f"{NAME_PREFIX}object_{level.object_patterns.index(params['cube.pattern'])}"
        else:
            assert env.model.geom_matid[cube] == pristine.geom_matid[cube] == -1
            assert "cube.pattern" not in params
    assert seen == set(level.table_patterns)


@pytest.mark.parametrize("severity", SEVERITIES)
def test_texture_pixels_are_generated_from_the_fixed_seed(severity: int) -> None:
    model = pristine_for("push", Textures, severity)
    level = TEXTURE_LEVELS[severity]
    for stream, (kind, patterns, contrast) in enumerate(
        (
            ("table", level.table_patterns, level.table_contrast),
            ("object", level.object_patterns, level.object_contrast),
        )
    ):
        for index, kind_name in enumerate(patterns):
            tex = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_TEXTURE, f"{NAME_PREFIX}{kind}_texture_{index}"
            )
            size = int(model.tex_width[tex])
            start = int(model.tex_adr[tex])
            pixels = model.tex_data[start : start + size * size * 3].reshape(size, size, 3)
            rng = np.random.default_rng([TEXTURE_SEED, severity, stream, index])
            assert np.array_equal(pixels, pattern_rgb(pattern(kind_name, size, rng), contrast))


def test_texture_contrast_grows_with_severity() -> None:
    contrasts = [TEXTURE_LEVELS[s].table_contrast for s in SEVERITIES]
    assert contrasts == sorted(contrasts)
    assert len(set(contrasts)) == len(contrasts)
    assert TEXTURE_LEVELS[1].object_patterns == ()
    assert TEXTURE_LEVELS[2].object_contrast < TEXTURE_LEVELS[3].object_contrast


def test_textures_leave_a_scene_without_movable_objects_with_only_a_new_table() -> None:
    env = env_for("reach", Textures, 3, NO_JITTER)
    env.reset(seed=0)
    assert set(env.perturbation.params) == {"table_pattern", "table_colour"}  # type: ignore[union-attr]


# ----------------------------------------------------------------------------------------- distractors


def _distractor_geoms(model: mujoco.MjModel, count: int) -> list[int]:
    bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, distractor_name(k)) for k in range(count)]
    assert all(b >= 0 for b in bodies)
    return [int(model.body_geomadr[b]) for b in bodies]


def _extent(model: mujoco.MjModel, geom: int) -> tuple[float, float]:
    """Footprint radius and half-height of a box, cylinder or sphere geom."""
    size = model.geom_size[geom]
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        return float(np.hypot(size[0], size[1])), float(size[2])
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return float(size[0]), float(size[1])
    return float(size[0]), float(size[0])


def _in_front_view(model: mujoco.MjModel, data: mujoco.MjData, point: npt.NDArray[np.float64]) -> bool:
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, FRONT_CAMERA)
    local = data.cam_xmat[cam].reshape(3, 3).T @ (point - data.cam_xpos[cam])
    depth = -local[2]
    limit = math.tan(math.radians(model.cam_fovy[cam] / 2)) * depth
    return bool(depth > 0 and abs(local[0]) < limit and abs(local[1]) < limit)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("severity", SEVERITIES)
@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_distractors_sit_on_the_table_in_view_and_clear_of_the_task(
    task: str, severity: int, region: str
) -> None:
    env = env_for(task, Distractors, severity, EnvConfig(cameras=(), region=region))  # type: ignore[arg-type]
    model, data = env.model, env.data
    geoms = _distractor_geoms(model, severity)
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, TABLE_GEOM)
    scene = make_task(task).scene_spec()
    objects = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.name) for obj in scene.objects]
    for geom in geoms:
        assert model.geom_contype[geom] == 0
        assert model.geom_conaffinity[geom] == 0
        assert model.body_jntnum[model.geom_bodyid[geom]] == 0
    for seed in range(25):
        env.reset(seed=seed)
        params = env.perturbation.params  # type: ignore[union-attr]
        assert params["count"] == severity
        centres: list[tuple[npt.NDArray[np.float64], float]] = []
        for k, geom in enumerate(geoms):
            body = int(model.geom_bodyid[geom])
            xy = data.xpos[body][:2]
            assert (params[f"distractor_{k}.x"], params[f"distractor_{k}.y"]) == (xy[0], xy[1])
            radius, half_height = _extent(model, geom)
            assert data.geom_xpos[geom][2] - half_height == pytest.approx(0.0, abs=1e-9)  # on the table top
            assert np.all(np.abs(xy - model.geom_pos[table][:2]) + radius <= model.geom_size[table][:2])
            base_distance = float(np.linalg.norm(xy))
            assert RADIUS_M[0] - 1e-9 <= base_distance <= RADIUS_M[1] + 1e-9
            assert abs(math.degrees(math.atan2(xy[1], xy[0]))) <= ANGLE_DEG + 1e-9
            assert _in_front_view(model, data, data.xpos[body])
            for obj in objects:
                obj_radius = max(
                    float(model.geom_rbound[g])
                    for g in range(model.body_geomadr[obj], model.body_geomadr[obj] + model.body_geomnum[obj])
                )
                gap = float(np.linalg.norm(xy - data.xpos[obj][:2])) - radius - obj_radius
                assert gap >= OBJECT_CLEARANCE_M - 1e-9
            for other_xy, other_radius in centres:
                assert (
                    float(np.linalg.norm(xy - other_xy)) - radius - other_radius
                    >= DISTRACTOR_CLEARANCE_M - 1e-9
                )
            centres.append((xy.copy(), radius))


@pytest.mark.parametrize("task", TASKS)
def test_severity_three_adds_a_lookalike_of_the_first_task_object(task: str) -> None:
    env = env_for(task, Distractors, 3, NO_JITTER)
    model = env.model
    objects = make_task(task).scene_spec().objects
    first = next((obj for obj in objects if obj.movable), objects[0])  # the cube, not the box
    lookalike = _distractor_geoms(model, 3)[0]
    reference = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, first.name)
    assert model.geom_type[lookalike] == model.geom_type[reference]
    assert np.array_equal(model.geom_size[lookalike], model.geom_size[reference])
    for seed in range(20):
        env.reset(seed=seed)
        gap = hue_gap(hue_deg(model.geom_rgba[lookalike]), hue_deg(model.geom_rgba[reference]))
        assert 6.0 - 1e-6 <= gap <= 15.0 + 1e-6
        assert model.geom_rgba[lookalike][3] == 1.0


@pytest.mark.parametrize("severity", [2, 3])
def test_saturated_distractors_keep_their_hue_away_from_the_task_and_each_other(severity: int) -> None:
    env = env_for("pick_lift", Distractors, severity, NO_JITTER)
    model = env.model
    cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    geoms = _distractor_geoms(model, severity)
    vivid = geoms[1:] if severity == 3 else geoms
    for seed in range(20):
        env.reset(seed=seed)
        hues = [hue_deg(model.geom_rgba[g]) for g in vivid]
        for geom, hue in zip(vivid, hues, strict=True):
            assert hue_gap(hue, hue_deg(model.geom_rgba[cube])) >= 45.0 - 1e-6
            assert colorsys.rgb_to_hsv(*model.geom_rgba[geom][:3])[1] >= 0.6 - 1e-9
        if len(hues) == 2:
            assert hue_gap(*hues) >= 45.0 - 1e-6


def test_severity_one_distractor_is_muted() -> None:
    env = env_for("pick_lift", Distractors, 1, NO_JITTER)
    geom = _distractor_geoms(env.model, 1)[0]
    for seed in range(20):
        env.reset(seed=seed)
        assert colorsys.rgb_to_hsv(*env.model.geom_rgba[geom][:3])[1] < 0.35


def test_distractors_fall_back_to_the_roomiest_spot_when_nothing_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from benchtop_sim.perturbations import distractors

    monkeypatch.setattr(distractors, "OBJECT_CLEARANCE_M", 5.0)  # impossible: every candidate breaks it
    env = BenchtopEnv(make_task("push"), NO_JITTER, perturbation=Distractors(1))
    env.reset(seed=0)
    first = dict(env.perturbation.params)  # type: ignore[union-attr]
    xy = np.array([first["distractor_0.x"], first["distractor_0.y"]])
    assert RADIUS_M[0] <= float(np.linalg.norm(xy)) <= RADIUS_M[1]  # a real candidate, not the arm's base
    cube = env.data.xpos[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "cube")][:2]
    env.reset(seed=0)
    assert dict(env.perturbation.params) == first  # type: ignore[union-attr]  # still deterministic
    # The roomiest of 200 candidates is far from the cube: farther than a typical candidate would be.
    assert float(np.linalg.norm(xy - cube)) > 0.2
    env.close()


def test_points_behind_the_front_camera_are_never_in_view() -> None:
    from benchtop_sim.perturbations.distractors import _Layout

    env = env_for("push", Distractors, 1, NO_JITTER)
    env.reset(seed=0)
    layout = _Layout.of(env.model, env.data)
    behind = layout.camera_pos + layout.camera_mat[:, 2]  # the camera looks along its -z axis
    assert layout._view_slack(behind) == -math.inf
    assert layout._view_slack(env.data.xpos[env.model.body("cube").id]) > 0


def test_saturated_colours_stay_vivid_when_no_hue_is_free() -> None:
    from benchtop_sim.perturbations.distractors import _saturated

    every_hue = [k / 8 for k in range(8)]  # every hue within 22.5° of a taken one
    rgb = _saturated(every_hue, np.random.default_rng(0))
    assert colorsys.rgb_to_hsv(*rgb)[1] >= 0.6


def test_the_documented_severity_tables_match_the_bands() -> None:
    from benchtop_sim.perturbations import camera_pose, distractors, lighting, textures

    for severity, (gain, tilt, tint) in LIGHTING_BANDS.items():
        row = (
            f"| {severity} | ×{math.exp(-gain.high):.2f}–{math.exp(-gain.low):.2f} or "
            f"×{math.exp(gain.low):.2f}–{math.exp(gain.high):.2f} | {tilt.low:g}–{tilt.high:g}° | "
            f"{tint.low:.2f}–{tint.high:.2f} |"
        )
        assert row in (lighting.__doc__ or ""), row
    for severity, (shift, turn) in CAMERA_POSE_BANDS.items():
        row = f"| {severity} | {100 * shift.low:g}–{100 * shift.high:g} cm | {turn.low:g}–{turn.high:g}° |"
        assert row in (camera_pose.__doc__ or ""), row
    for level in TEXTURE_LEVELS.values():
        patterns = ", ".join(level.table_patterns)
        assert f"{patterns} ({round(100 * level.table_contrast)}%)" in (textures.__doc__ or "")
        if level.object_patterns:
            objects = ", ".join(level.object_patterns)
            assert f"{objects} ({round(100 * level.object_contrast)}%)" in (textures.__doc__ or "")
    text = " ".join((distractors.__doc__ or "").split())
    for claim in (
        f"{100 * RADIUS_M[0]:g}–{100 * RADIUS_M[1]:g} cm from its base",
        f"±{ANGLE_DEG:g}°",
        f"at least {100 * OBJECT_CLEARANCE_M:g} cm clear of every task object",
        f"{100 * DISTRACTOR_CLEARANCE_M:g} cm clear of each other",
    ):
        assert claim in text, claim


def test_a_lookalike_never_copies_a_box_and_falls_back_to_a_cylinder() -> None:
    import dataclasses

    scene = make_task("pick_place").scene_spec()
    tray = next(obj for obj in scene.objects if obj.shape == "bin")
    cube = next(obj for obj in scene.objects if obj.movable)
    for objects, expected in (
        ((tray, cube), mujoco.mjtGeom.mjGEOM_BOX),
        ((tray,), mujoco.mjtGeom.mjGEOM_CYLINDER),
    ):
        variant = dataclasses.replace(scene, objects=objects)
        model = compile_scene(variant, Distractors(3))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        Distractors(3).apply_model(model, data, np.random.default_rng(0))
        lookalike = _distractor_geoms(model, 3)[0]
        assert model.geom_type[lookalike] == expected
