# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Image statistics of the visual perturbations: each changes the pictures in the way it claims, only.

Segmentation and depth images (which geom each pixel shows, and how far away) are the geometry a camera
sees. Lighting and textures must leave them identical; camera pose must change the front camera's and not
the wrist camera's; distractors must add their own geoms to the picture.

Needs an offscreen OpenGL context (`MUJOCO_GL=egl` or `osmesa`); small images keep software rendering fast.
"""

from __future__ import annotations

import colorsys
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import numpy.typing as npt
import pytest

from benchtop_sim.builder import TABLE_GEOM
from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.perturbations import CameraPose, Distractors, Lighting, Perturbation, Textures
from benchtop_sim.perturbations.distractors import distractor_name
from benchtop_sim.scene import FRONT_CAMERA, WRIST_CAMERA
from benchtop_sim.tasks import make_task

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.render

SIZE = 96
CONFIG = EnvConfig(cameras=(FRONT_CAMERA, WRIST_CAMERA), image_size=(SIZE, SIZE))
SEEDS = range(6)
Image = npt.NDArray[np.uint8]


class Views:
    """An environment plus renderers for the geometry of what each camera sees."""

    def __init__(self, task: str, perturbation: Perturbation | None) -> None:
        self.env = BenchtopEnv(make_task(task), CONFIG, perturbation=perturbation)
        self._segment = mujoco.Renderer(self.env.model, SIZE, SIZE)
        self._segment.enable_segmentation_rendering()
        self._depth = mujoco.Renderer(self.env.model, SIZE, SIZE)
        self._depth.enable_depth_rendering()

    def reset(self, seed: int) -> dict[str, Image]:
        obs, _ = self.env.reset(seed=seed)
        return dict(obs["pixels"])

    def segmentation(self, camera: str) -> npt.NDArray[np.int32]:
        """Geom id per pixel (-1 where no geom is seen)."""
        self._segment.update_scene(self.env.data, camera)
        seg = self._segment.render()
        return np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1).astype(np.int32)

    def depth(self, camera: str) -> npt.NDArray[np.float32]:
        self._depth.update_scene(self.env.data, camera)
        return np.asarray(self._depth.render(), dtype=np.float32)

    def geom(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, name))

    def close(self) -> None:
        self._segment.close()
        self._depth.close()
        self.env.close()


@pytest.fixture
def views() -> Iterator[Any]:
    opened: list[Views] = []

    def make(task: str, perturbation: Perturbation | None = None) -> Views:
        opened.append(Views(task, perturbation))
        return opened[-1]

    yield make
    for view in opened:
        view.close()


def brightness(image: Image) -> float:
    return float(image.astype(np.float64).mean())


def mean_hue_deg(image: Image, mask: npt.NDArray[np.bool_]) -> float:
    rgb = image[mask].astype(np.float64).mean(axis=0) / 255.0
    return 360.0 * colorsys.rgb_to_hsv(*rgb)[0]


# ---------------------------------------------------------------------------------------------- lighting


def test_lighting_shifts_brightness_in_the_drawn_direction_and_more_at_higher_severity(views: Any) -> None:
    nominal = views("pick_lift")
    levels = {severity: views("pick_lift", Lighting(severity)) for severity in (1, 2, 3)}
    shift: dict[int, list[float]] = {severity: [] for severity in levels}
    for seed in SEEDS:
        base = nominal.reset(seed)
        for severity, view in levels.items():
            image = view.reset(seed)
            gain = float(view.env.perturbation.params["intensity_gain"])
            for camera in (FRONT_CAMERA, WRIST_CAMERA):
                delta = brightness(image[camera]) - brightness(base[camera])
                shift[severity].append(abs(delta))
                if severity >= 2:
                    assert np.sign(delta) == np.sign(gain - 1.0), (seed, severity, camera, gain, delta)
    means = [float(np.mean(shift[severity])) for severity in (1, 2, 3)]
    assert means[0] > 1.0
    assert means == sorted(means), means


@pytest.mark.parametrize("family", [Lighting, Textures])
def test_lighting_and_textures_leave_the_geometry_of_every_view_unchanged(views: Any, family: Any) -> None:
    nominal, perturbed = views("pick_lift"), views("pick_lift", family(3))
    for seed in (0, 1):
        base, image = nominal.reset(seed), perturbed.reset(seed)
        for camera in (FRONT_CAMERA, WRIST_CAMERA):
            # The picture changes, but not what is where.
            assert not np.array_equal(base[camera], image[camera])
            assert np.array_equal(nominal.segmentation(camera), perturbed.segmentation(camera))
            assert np.array_equal(nominal.depth(camera), perturbed.depth(camera))


# ------------------------------------------------------------------------------------------- camera pose


def test_camera_pose_moves_the_front_view_and_leaves_the_wrist_view_alone(views: Any) -> None:
    nominal, perturbed = views("push"), views("push", CameraPose(3))
    for seed in SEEDS:
        base, image = nominal.reset(seed), perturbed.reset(seed)
        assert np.array_equal(base[WRIST_CAMERA], image[WRIST_CAMERA])
        moved = nominal.segmentation(FRONT_CAMERA) != perturbed.segmentation(FRONT_CAMERA)
        assert moved.mean() > 0.02
        cube = perturbed.geom("cube")
        assert (perturbed.segmentation(FRONT_CAMERA) == cube).any()  # the workspace stays in view


def test_stronger_camera_pose_moves_the_front_view_more(views: Any) -> None:
    nominal = views("push")
    changed = {}
    for severity in (1, 3):
        view = views("push", CameraPose(severity))
        fractions = []
        for seed in SEEDS:
            nominal.reset(seed)
            view.reset(seed)
            moved = nominal.segmentation(FRONT_CAMERA) != view.segmentation(FRONT_CAMERA)
            fractions.append(float(moved.mean()))
        changed[severity] = float(np.mean(fractions))
    assert changed[3] > changed[1] > 0


# ---------------------------------------------------------------------------------------------- textures


def test_textures_repaint_the_table_but_keep_the_cube_its_colour(views: Any) -> None:
    nominal, perturbed = views("pick_lift"), views("pick_lift", Textures(3))
    table, cube = nominal.geom(TABLE_GEOM), nominal.geom("cube")
    for seed in SEEDS:
        base, image = nominal.reset(seed)[FRONT_CAMERA], perturbed.reset(seed)[FRONT_CAMERA]
        seg = nominal.segmentation(FRONT_CAMERA)
        on_table = seg == table
        table_change = np.abs(base[on_table].astype(float) - image[on_table].astype(float)).mean()
        assert table_change > 10.0
        on_cube = seg == cube
        assert on_cube.sum() >= 4
        hue_gap = abs(mean_hue_deg(base, on_cube) - mean_hue_deg(image, on_cube))
        assert min(hue_gap, 360 - hue_gap) < 12.0


def test_mild_textures_change_the_table_less_than_strong_ones(views: Any) -> None:
    nominal = views("push")
    table = nominal.geom(TABLE_GEOM)
    change = {}
    for severity in (1, 3):
        view = views("push", Textures(severity))
        diffs = []
        for seed in SEEDS:
            base, image = nominal.reset(seed)[FRONT_CAMERA], view.reset(seed)[FRONT_CAMERA]
            on_table = nominal.segmentation(FRONT_CAMERA) == table
            diffs.append(np.abs(base[on_table].astype(float) - image[on_table].astype(float)).mean())
        change[severity] = float(np.mean(diffs))
    assert 0 < change[1] < change[3]


# ------------------------------------------------------------------------------------------- distractors


@pytest.mark.parametrize("task", ["push", "pick_lift"])
def test_every_distractor_shows_up_in_the_front_view(views: Any, task: str) -> None:
    view = views(task, Distractors(3))
    geoms = [view.geom(distractor_name(k)) for k in range(3)]
    for seed in SEEDS:
        view.reset(seed)
        seg = view.segmentation(FRONT_CAMERA)
        for geom in geoms:
            assert (seg == geom).sum() >= 4, (seed, geom)
        assert (seg == view.geom("cube")).any()  # and the task object is not hidden behind one


def test_object_patterns_show_on_the_cube_at_policy_resolution(views: Any) -> None:
    nominal = views("pick_lift")
    spread = {}
    for severity in (1, 3):
        view = views("pick_lift", Textures(severity))
        cube = view.geom("cube")
        spreads = []
        for seed in range(4):
            base, image = nominal.reset(seed)[FRONT_CAMERA], view.reset(seed)[FRONT_CAMERA]
            on_cube = nominal.segmentation(FRONT_CAMERA) == cube
            red = (image[on_cube][:, 0].astype(float) + 1) / (base[on_cube][:, 0].astype(float) + 1)
            spreads.append(float(red.std()))
        spread[severity] = min(spreads)
    assert spread[1] < 0.01
    assert spread[3] > 0.03
