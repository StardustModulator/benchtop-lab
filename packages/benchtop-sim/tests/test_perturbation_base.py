# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `Perturbation` contract, the variant cache, the env hooks and the procedural textures."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, ClassVar

import mujoco
import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim.builder import build_spec as real_build_spec
from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.perturbations import (
    SEVERITIES,
    VISUAL_FAMILIES,
    Band,
    Distractors,
    Lighting,
    Perturbation,
    Textures,
    clear_variant_cache,
    compile_scene,
    model_field,
)
from benchtop_sim.perturbations import base as base_module
from benchtop_sim.perturbations.procedural import PATTERNS, _normalised, pattern, pattern_rgb
from benchtop_sim.tasks import make_task

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_sim.scene import SceneSpec

STATE_ONLY = EnvConfig(cameras=())


# ---------------------------------------------------------------------------------------------- base class


@pytest.mark.parametrize("family", VISUAL_FAMILIES)
@pytest.mark.parametrize("severity", SEVERITIES)
def test_valid_severities_build_and_name_themselves(family: type[Perturbation], severity: int) -> None:
    perturbation = family(severity)
    assert perturbation.severity == severity
    assert perturbation.spec == f"{family.family}:{severity}"
    assert repr(perturbation) == f"{family.__name__}(severity={severity})"
    assert dict(perturbation.params) == {}


def test_numpy_integer_severities_are_accepted() -> None:
    assert Lighting(np.int64(3)).severity == 3  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0, 4, -1, True, 2.0, "2", None])
def test_invalid_severities_are_rejected_with_an_example(bad: Any) -> None:
    with pytest.raises(ValueError, match=r"`severity` must be 1, 2 or 3.*Lighting\(severity=2\)"):
        Lighting(bad)


def test_the_base_class_and_family_less_subclasses_cannot_be_instantiated() -> None:
    class Nameless(Perturbation):
        pass

    with pytest.raises(TypeError, match="has no `family`"):
        Perturbation(1)
    with pytest.raises(TypeError, match="has no `family`"):
        Nameless(1)


def test_params_are_read_only() -> None:
    params = Lighting(1).params
    with pytest.raises(TypeError):
        params["intensity_gain"] = 2.0  # type: ignore[index]


def test_default_hooks_do_nothing() -> None:
    class Inert(Perturbation):
        family: ClassVar[str] = "inert"

    inert = Inert(2)
    action = np.arange(6, dtype=np.float64)
    assert inert.apply_step(action) is action
    assert inert.variant_key is None
    scene = make_task("reach").scene_spec()
    model = compile_scene(scene, inert)
    snapshot = inert.snapshot(model)
    pristine = copy.copy(model)
    data = mujoco.MjData(model)
    inert.reset(np.random.default_rng(0))
    inert.apply_model(model, data, np.random.default_rng(0))
    inert.restore_model(model, snapshot)
    assert snapshot == {}
    assert np.array_equal(model.geom_rgba, pristine.geom_rgba)


@pytest.mark.parametrize(("low", "high"), [(-0.1, 1.0), (2.0, 1.0), (0.0, float("nan")), (0.0, float("inf"))])
def test_bands_reject_bad_intervals(low: float, high: float) -> None:
    with pytest.raises(ValueError, match="Band"):
        Band(low, high)


def test_band_draws_stay_inside() -> None:
    rng = np.random.default_rng(0)
    draws = [Band(0.2, 0.3).draw(rng) for _ in range(500)]
    assert 0.2 <= min(draws) < 0.21
    assert 0.29 < max(draws) <= 0.3
    assert Band(1.0, 1.0).draw(rng) == 1.0


def test_model_field_resolves_dotted_names_and_rejects_others() -> None:
    model = make_task("reach").scene_spec().build()
    assert model_field(model, "light_diffuse") is not None
    model_field(model, "vis.headlight.ambient")[:] = 0.5
    assert np.all(model.vis.headlight.ambient == 0.5)
    for bad in ("no_such_field", "vis.headlight", "nbody", "vis.headlight.nope"):
        with pytest.raises(ValueError, match="not an array field"):
            model_field(model, bad)


# --------------------------------------------------------------------------------------- variant cache


def test_variants_compile_once_and_hand_out_independent_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_variant_cache()
    calls: list[SceneSpec] = []

    def counting_build_spec(scene: SceneSpec) -> mujoco.MjSpec:
        calls.append(scene)
        return real_build_spec(scene)

    monkeypatch.setattr(base_module, "build_spec", counting_build_spec)
    scene = make_task("push").scene_spec()
    first = compile_scene(scene, Textures(2))
    second = compile_scene(scene, Textures(2))
    assert len(calls) == 1
    assert first is not second
    original = int(second.geom_matid[0])
    first.geom_matid[0] = original + 1  # editing one copy touches neither the others nor the cache
    assert second.geom_matid[0] == original
    assert compile_scene(scene, Textures(2)).geom_matid[0] == original
    compile_scene(scene, Textures(3))
    assert len(calls) == 2
    clear_variant_cache()
    compile_scene(scene, Textures(2))
    assert len(calls) == 3


def test_subclasses_with_the_same_family_get_their_own_variant() -> None:
    class Plainer(Textures):
        def edit_spec(self, spec: mujoco.MjSpec, scene: SceneSpec) -> None:
            del spec, scene  # same family and severity, but adds nothing

    scene = make_task("reach").scene_spec()
    assert Plainer(2).variant_key == Textures(2).variant_key
    assert compile_scene(scene, Plainer(2)).nmat == scene.build().nmat
    assert compile_scene(scene, Textures(2)).nmat > scene.build().nmat


def test_the_variant_cache_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_variant_cache()
    monkeypatch.setattr(base_module, "_VARIANT_CACHE_SIZE", 2)
    scene = make_task("reach").scene_spec()
    for severity in SEVERITIES:
        compile_scene(scene, Textures(severity))
    assert [key[2] for key in base_module._VARIANTS] == [("textures", 2), ("textures", 3)]
    compile_scene(scene, Textures(2))  # a hit moves the entry to the back
    assert [key[2] for key in base_module._VARIANTS] == [("textures", 3), ("textures", 2)]
    clear_variant_cache()


def test_families_without_spec_edits_compile_the_plain_scene() -> None:
    scene = make_task("reach").scene_spec()
    assert Lighting(1).variant_key is None
    assert compile_scene(scene, Lighting(1)).ngeom == compile_scene(scene).ngeom == scene.build().ngeom


# ------------------------------------------------------------------------------------------- env hooks


class Recorder(Perturbation):
    """Records every hook call, and doubles each action's gripper target."""

    family: ClassVar[str] = "recorder"
    model_fields: ClassVar[tuple[str, ...]] = ("geom_rgba",)

    def __init__(self, severity: int = 1) -> None:
        super().__init__(severity)
        self.calls: list[str] = []
        self.actions: list[npt.NDArray[np.float64]] = []
        self.cube_at_apply: npt.NDArray[np.float64] | None = None

    def reset(self, rng: np.random.Generator) -> None:
        super().reset(rng)
        self.calls.append("reset")

    def restore_model(self, model: mujoco.MjModel, snapshot: Mapping[str, npt.NDArray[np.generic]]) -> None:
        super().restore_model(model, snapshot)
        self.calls.append("restore")

    def apply_model(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        self.calls.append("apply")
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.cube_at_apply = data.xpos[body].copy()
        model.geom_rgba[:, 0] = rng.random()

    def apply_step(self, action: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        self.actions.append(action.copy())
        return np.asarray(action * np.array([1, 1, 1, 1, 1, 0.5]), dtype=np.float64)


def test_env_calls_the_hooks_in_order_after_placing_the_objects() -> None:
    recorder = Recorder()
    env = BenchtopEnv(make_task("pick_lift"), STATE_ONLY, perturbation=recorder)
    assert env.perturbation is recorder
    env.reset(seed=3)
    assert recorder.calls == ["restore", "reset", "apply"]
    cube = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    assert recorder.cube_at_apply is not None
    assert np.array_equal(recorder.cube_at_apply, env.data.xpos[cube])
    first_red = env.model.geom_rgba[0, 0]
    env.reset(seed=4)
    assert recorder.calls == ["restore", "reset", "apply"] * 2
    assert env.model.geom_rgba[0, 0] != first_red
    env.close()


def test_env_passes_each_action_through_apply_step_in_lerobot_units() -> None:
    recorder = Recorder()
    env = BenchtopEnv(make_task("reach"), STATE_ONLY, perturbation=recorder)
    plain = BenchtopEnv(make_task("reach"), STATE_ONLY)
    env.reset(seed=0)
    plain.reset(seed=0)
    action = np.array([10.0, -20.0, 30.0, 5.0, 0.0, 80.0], dtype=np.float32)
    env.step(action)
    plain.step(action * np.array([1, 1, 1, 1, 1, 0.5], dtype=np.float32))
    assert len(recorder.actions) == 1
    assert recorder.actions[0].dtype == np.float64
    assert np.allclose(recorder.actions[0], action)
    assert np.allclose(env.data.ctrl, plain.data.ctrl)
    with pytest.raises(ValueError, match="NaN or infinity"):
        env.step(np.full(6, np.nan))
    assert len(recorder.actions) == 1  # invalid actions are rejected before the perturbation sees them
    env.close()
    plain.close()


def test_a_broken_apply_step_is_blamed_on_the_perturbation_not_the_policy() -> None:
    class Broken(Perturbation):
        family: ClassVar[str] = "broken"

        def apply_step(self, action: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            return np.append(action, np.nan)

    env = BenchtopEnv(make_task("reach"), STATE_ONLY, perturbation=Broken())
    env.reset(seed=0)
    with pytest.raises(RuntimeError, match=r"Broken\(severity=1\)\.apply_step\(\) returned .*perturbation"):
        env.step(np.zeros(6, dtype=np.float32))
    env.close()


def test_env_rejects_objects_that_are_not_perturbations() -> None:
    with pytest.raises(TypeError, match=r"`perturbation` must be .*Lighting\(severity=2\).*got str"):
        BenchtopEnv(make_task("reach"), STATE_ONLY, perturbation="lighting:2")  # type: ignore[arg-type]


def test_a_variant_without_its_spec_edits_explains_how_to_build_it() -> None:
    model = make_task("push").scene_spec().build()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for perturbation in (Textures(3), Distractors(3)):
        with pytest.raises(RuntimeError, match="compile_scene"):
            perturbation.apply_model(model, data, np.random.default_rng(0))


# ------------------------------------------------------------------------------------ procedural textures


@pytest.mark.parametrize("kind", PATTERNS)
def test_patterns_are_unit_range_deterministic_and_varied(kind: Any) -> None:
    image = pattern(kind, 64, np.random.default_rng(7))
    assert image.shape == (64, 64)
    assert image.dtype == np.float64
    assert image.min() == 0.0
    assert image.max() == 1.0
    assert np.array_equal(image, pattern(kind, 64, np.random.default_rng(7)))
    assert image.std() > 0.05


@pytest.mark.parametrize("kind", PATTERNS)
def test_patterns_tile_without_seams(kind: Any) -> None:
    image = pattern(kind, 128, np.random.default_rng(1))
    # The jump across the wrap-around seam is no larger than the largest jump inside the image.
    for axis in (0, 1):
        inside = np.abs(np.diff(image, axis=axis)).max()
        seam = np.abs(np.take(image, 0, axis=axis) - np.take(image, -1, axis=axis)).max()
        assert seam <= inside + 1e-9


def test_different_seeds_give_different_patterns() -> None:
    a = pattern("noise", 32, np.random.default_rng(0))
    b = pattern("noise", 32, np.random.default_rng(1))
    assert not np.array_equal(a, b)


@pytest.mark.parametrize(("kind", "size"), [("plaid", 32), ("noise", 4), ("noise", 32.0), ("noise", True)])
def test_bad_pattern_requests_are_rejected(kind: Any, size: Any) -> None:
    with pytest.raises(ValueError, match=r"pattern|size"):
        pattern(kind, size, np.random.default_rng(0))


@pytest.mark.parametrize("contrast", [0.0, 0.25, 1.0])
def test_pattern_rgb_spans_exactly_the_contrast(contrast: float) -> None:
    rgb = pattern_rgb(pattern("checker", 32, np.random.default_rng(0)), contrast)
    assert rgb.shape == (32, 32, 3)
    assert rgb.dtype == np.uint8
    assert np.array_equal(rgb[..., 0], rgb[..., 2])  # grey: the material supplies the colour
    assert rgb.max() == 255
    assert rgb.min() == round(255 * (1 - contrast))


@pytest.mark.parametrize("contrast", [-0.1, 1.5])
def test_pattern_rgb_rejects_contrast_outside_unit_range(contrast: float) -> None:
    with pytest.raises(ValueError, match="contrast"):
        pattern_rgb(np.zeros((8, 8)), contrast)


def test_flat_images_normalise_to_zero() -> None:
    assert np.array_equal(_normalised(np.full((4, 4), 0.3)), np.zeros((4, 4)))
