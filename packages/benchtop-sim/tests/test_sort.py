# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`sort`: only the named cube in the box succeeds (wrong cube, two cubes, held above, stacked)."""

from __future__ import annotations

import collections
import math
import re
import string

import mujoco
import numpy as np
import pytest

from benchtop_sim import BenchtopEnv, EnvConfig, SortTask, make_task
from benchtop_sim.builder import mocap_id
from benchtop_sim.constructed import (
    CONTROL_DT,
    RESTING_SINK,
    control_steps,
    grasp_in_air,
    set_arm,
    set_object_pose,
)
from benchtop_sim.ik import DampedLeastSquaresIK, IKTarget
from benchtop_sim.kinematics import so101_chain
from benchtop_sim.oracles import top_down_rotation
from benchtop_sim.rng import RngStreams
from benchtop_sim.so101 import HOME
from benchtop_sim.tasks._box import BOX, BOX_FLOOR_TOP
from benchtop_sim.tasks._shared import yaw_quat
from benchtop_sim.tasks.sort import (
    SORT_COLOURS,
    SORT_CUBES,
    SORT_HELD_OUT_INSTRUCTIONS,
    SORT_INSTRUCTIONS,
    SORT_WORKSPACE,
    Colour,
    sort_check,
)

BOX_AT = (0.24, 0.0, BOX.pos[2])
FLOOR_Z = BOX_AT[2] + BOX_FLOOR_TOP + 0.015 - RESTING_SINK  # a cube's centre resting on the box's floor
ON_TABLE = {
    "red": (0.20, 0.13),
    "green": (0.15, -0.12),
    "blue": (0.30, -0.12),
    "yellow": (0.31, 0.13),
}
SETTLED = 11  # the resting window (10 steps) starts one step after a cube is teleported


def name(colour: str) -> str:
    return SORT_CUBES[colour].name


class Bench:
    """A `SortTask` naming the red cube, evaluated on hand-built states."""

    def __init__(self, target: Colour = "red") -> None:
        self.task = SortTask(target=target)
        self.model = self.task.scene_spec().build()
        self.data = mujoco.MjData(self.model)
        self.data.mocap_pos[mocap_id(self.model, BOX.name)] = BOX_AT
        self.data.mocap_quat[mocap_id(self.model, BOX.name)] = yaw_quat(0.2)
        set_arm(self.model, self.data, HOME)
        for colour, (x, y) in ON_TABLE.items():
            set_object_pose(self.model, self.data, name(colour), (x, y, 0.015 - RESTING_SINK))
        self.task.begin_episode(self.model, self.data)

    def put(self, colour: str, pos: tuple[float, float, float]) -> None:
        set_object_pose(self.model, self.data, name(colour), pos, yaw_quat(0.2))

    def grasp(self, colour: str, tcp: tuple[float, float, float]) -> None:
        ik = DampedLeastSquaresIK(so101_chain(self.model))
        pose = ik.solve(IKTarget(np.asarray(tcp), rotation=top_down_rotation(math.pi / 2)))
        assert pose.converged
        time = self.data.time
        grasp_in_air(self.model, self.data, name(colour), tuple(pose.lerobot(50.0)))
        self.data.time = time

    def tick(self, steps: int = 1) -> list[tuple[bool, str | None, frozenset[str]]]:
        out = []
        for _ in range(steps):
            self.data.time += CONTROL_DT
            mujoco.mj_forward(self.model, self.data)
            status = self.task.evaluate(self.model, self.data)
            out.append((status.success, status.stage, status.failure_flags))
        return out

    def metrics(self) -> dict[str, float]:
        return dict(self.task.metrics(self.model, self.data))


@pytest.fixture
def bench() -> Bench:
    return Bench()


# --- the pure check ----------------------------------------------------------------------------------------


def test_check_needs_the_named_cube_placed_and_no_other_cube_in_the_box() -> None:
    assert sort_check(in_box=True, resting=True, released=True, wrong_in_box=()).success
    assert not sort_check(in_box=True, resting=True, released=True, wrong_in_box=("green",)).success
    for missing in ("in_box", "resting", "released"):
        flags = {"in_box": True, "resting": True, "released": True, missing: False}
        assert not sort_check(**flags, wrong_in_box=()).success


# --- constructed states ------------------------------------------------------------------------------------


def test_the_named_cube_alone_in_the_box_succeeds(bench: Bench) -> None:
    bench.put("red", (BOX_AT[0], BOX_AT[1], FLOOR_Z))
    results = bench.tick(SETTLED)
    assert [r[0] for r in results] == [False] * (SETTLED - 1) + [True]
    metrics = bench.metrics()
    assert metrics["wrong_object"] == 0.0
    assert [metrics[f"{c}_in_box"] for c in SORT_COLOURS] == [1.0, 0.0, 0.0, 0.0]
    assert metrics["final_object_error_m"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("wrong", ["green", "blue", "yellow"])
def test_the_wrong_cube_in_the_box_fails_and_is_reported(bench: Bench, wrong: str) -> None:
    bench.put(wrong, (BOX_AT[0], BOX_AT[1], FLOOR_Z))
    results = bench.tick(SETTLED + 5)
    assert not any(r[0] for r in results)
    assert all("wrong_object" in r[2] for r in results)
    metrics = bench.metrics()
    assert metrics["wrong_object"] == 1.0
    assert metrics[f"{wrong}_in_box"] == 1.0
    assert metrics["red_in_box"] == 0.0


def test_two_cubes_in_the_box_fail_until_the_wrong_one_is_taken_out(bench: Bench) -> None:
    bench.put("red", (BOX_AT[0] - 0.016, BOX_AT[1], FLOOR_Z))
    bench.put("blue", (BOX_AT[0] + 0.018, BOX_AT[1], FLOOR_Z))
    results = bench.tick(SETTLED + 5)
    assert not any(r[0] for r in results)
    assert results[-1][2] == {"wrong_object"}
    bench.put("blue", (*ON_TABLE["blue"], 0.015 - RESTING_SINK))  # take it out again
    ((success, _, flags),) = bench.tick()
    assert success  # the red cube rested all along
    assert flags == frozenset()
    assert bench.metrics()["wrong_object"] == 1.0  # it was in the box: the metric remembers
    assert bench.metrics()["blue_in_box"] == 0.0


def test_the_named_cube_held_above_the_box_fails(bench: Bench) -> None:
    bench.grasp("red", (BOX_AT[0], BOX_AT[1], 0.07))
    results = bench.tick(SETTLED + 5)
    assert not any(r[0] for r in results)
    assert results[-1][1] == "transport"
    assert bench.metrics()["red_in_box"] == 0.0


def test_a_wrong_cube_stacked_on_the_named_cube_in_the_box_fails(bench: Bench) -> None:
    bench.put("red", (BOX_AT[0], BOX_AT[1], FLOOR_Z))
    bench.put("green", (BOX_AT[0], BOX_AT[1], FLOOR_Z + 0.03 - RESTING_SINK))  # resting on top of red
    results = bench.tick(SETTLED + 5)
    assert not any(r[0] for r in results)
    assert bench.metrics()["green_in_box"] == 1.0
    assert bench.metrics()["wrong_object"] == 1.0


def test_a_wrong_cube_wedged_beside_the_named_cube_is_in_the_box(bench: Bench) -> None:
    rot = bench.data.body(BOX.name).xmat.reshape(3, 3)
    bench.put("red", tuple(np.asarray((*BOX_AT[:2], FLOOR_Z)) + rot @ (-0.018, 0.0, 0.0)))
    tilt = (math.cos(0.4), 0.0, math.sin(0.4), 0.0)  # turned about y, so it lands on an edge
    blue = np.asarray((*BOX_AT[:2], 0.07)) + rot @ (0.022, 0.0, 0.0)
    set_object_pose(bench.model, bench.data, name("blue"), blue, tilt)
    bench.data.ctrl[:] = bench.data.qpos[: bench.model.nu]  # hold the arm where it is
    control_steps(bench.model, bench.data, 60)  # 2 s: blue falls in and settles
    contacts = bench.data.contact[: bench.data.ncon]
    assert min(contacts.dist, default=0.0) > -1e-3, "a physical state: nothing interpenetrates"
    assert not bench.tick(SETTLED)[-1][0]
    assert bench.metrics()["blue_in_box"] == 1.0


def test_setting_the_named_cube_down_on_another_cube_is_not_a_drop(bench: Bench) -> None:
    bench.grasp("red", (0.16, -0.16, 0.08))
    bench.tick(2)
    green = ON_TABLE["green"]
    bench.put("red", (green[0], green[1], 0.045 - 2 * RESTING_SINK))  # resting on the green cube
    assert "dropped" not in bench.tick()[0][2]
    assert bench.metrics()["drops"] == 0.0


def test_a_wrong_cube_carried_over_the_box_is_not_in_it(bench: Bench) -> None:
    bench.grasp("yellow", (BOX_AT[0], BOX_AT[1], 0.08))
    bench.put("red", (BOX_AT[0] + 0.01, BOX_AT[1] - 0.01, FLOOR_Z))
    results = bench.tick(SETTLED)
    assert results[-1][0]  # red placed and let go; yellow is only over the box, touching nothing there
    assert bench.metrics()["yellow_in_box"] == 0.0
    assert bench.metrics()["wrong_object"] == 0.0


def test_grasping_another_cube_is_not_the_grasp_stage(bench: Bench) -> None:
    bench.grasp("green", (0.16, -0.16, 0.08))
    results = bench.tick(3)
    assert {r[1] for r in results} == {None}


def test_drops_count_only_the_named_cube(bench: Bench) -> None:
    bench.grasp("red", (0.16, -0.16, 0.08))
    bench.tick(2)
    bench.put("red", (0.30, 0.0, 0.10))
    assert "dropped" in bench.tick()[0][2]
    assert bench.metrics()["drops"] == 1.0


def test_any_cube_off_the_table_is_flagged(bench: Bench) -> None:
    bench.put("yellow", (0.70, 0.0, -0.10))
    assert "off_table" in bench.tick()[0][2]


def test_evaluate_before_begin_episode_says_what_to_do() -> None:
    task = SortTask()
    model = task.scene_spec().build()
    with pytest.raises(RuntimeError, match=r"call begin_episode\(\) first"):
        task.evaluate(model, mujoco.MjData(model))


# --- instructions and the named cube -----------------------------------------------------------------------


def _fields(template: str) -> list[str | None]:
    return [field for _, field, _, _ in string.Formatter().parse(template) if field is not None]


def test_templates_name_the_colour_once_and_held_out_paraphrases_are_new() -> None:
    for template in (*SORT_INSTRUCTIONS, *SORT_HELD_OUT_INSTRUCTIONS):
        assert _fields(template) == ["colour"], template
    assert not set(SORT_INSTRUCTIONS) & set(SORT_HELD_OUT_INSTRUCTIONS)
    train_words = {w for t in SORT_INSTRUCTIONS for w in re.findall(r"[a-z]+", t.lower())}
    for template in SORT_HELD_OUT_INSTRUCTIONS:
        new = set(re.findall(r"[a-z]+", template.lower())) - train_words
        assert new, f"{template!r} reuses only training words"


@pytest.mark.parametrize(
    ("instructions", "templates"), [("train", SORT_INSTRUCTIONS), ("held_out", SORT_HELD_OUT_INSTRUCTIONS)]
)
def test_each_episode_names_its_cube_with_a_template_of_the_chosen_set(
    instructions: str, templates: tuple[str, ...]
) -> None:
    env = BenchtopEnv(SortTask(instructions=instructions), EnvConfig(cameras=()))  # type: ignore[arg-type]
    seen: collections.Counter[str] = collections.Counter()
    wordings = set()
    for seed in range(200):
        env.reset(seed=seed)
        target = env.task_def.target  # type: ignore[attr-defined]
        assert env.task_description in {t.format(colour=target) for t in templates}
        seen[target] += 1
        wordings.add(env.task_description.replace(target, "{colour}"))
    env.close()
    assert set(seen) == set(SORT_COLOURS)
    assert min(seen.values()) >= 30  # about 50 each
    assert wordings == set(templates)


def test_the_template_set_changes_only_the_wording() -> None:
    train = BenchtopEnv(SortTask(), EnvConfig(cameras=(), environment_state=True))
    held = BenchtopEnv(SortTask(instructions="held_out"), EnvConfig(cameras=(), environment_state=True))
    for seed in range(5):
        a, _ = train.reset(seed=seed)
        b, _ = held.reset(seed=seed)
        assert np.array_equal(a["environment_state"], b["environment_state"])
        assert train.task_def.target == held.task_def.target  # type: ignore[attr-defined]
    train.close()
    held.close()


def test_a_fixed_target_keeps_the_in_distribution_layout() -> None:
    for seed in range(10):
        drawn = SortTask().sample_init(RngStreams.from_seed(seed).objects, "in_distribution")
        fixed = SortTask(target="yellow").sample_init(RngStreams.from_seed(seed).objects, "in_distribution")
        assert drawn == fixed


@pytest.mark.parametrize("target", SORT_COLOURS)
def test_extrapolation_puts_the_box_and_the_named_cube_in_the_ring(target: Colour) -> None:
    task = SortTask(target=target)
    rng = np.random.default_rng(1)
    for _ in range(50):
        init = task.sample_init(rng, "extrapolation")
        assert SORT_WORKSPACE.region_of(init.objects[BOX.name].pos) == "extrapolation"
        assert SORT_WORKSPACE.region_of(init.objects[name(target)].pos) == "extrapolation"
        assert all(SORT_WORKSPACE.region_of(init.objects[name(c)].pos) is not None for c in SORT_COLOURS)


def test_registry_defaults_and_scene() -> None:
    task = make_task("sort")
    assert isinstance(task, SortTask)
    assert task.episode_length == 450
    assert task.stages == ("reach", "grasp", "transport", "place")
    assert task.instructions == "train"
    assert [obj.name for obj in task.scene_spec().objects] == [*(name(c) for c in SORT_COLOURS), "box"]
    assert "wrong_object" in task.metric_help


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"instructions": "test"}, "`instructions` must be one of"),
        ({"target": "purple"}, "`target` must be one of"),
        ({"cube_gap_m": 0.0}, "`cube_gap_m` must be a positive number"),
        ({"box_gap_m": -0.01}, "`box_gap_m` must be a positive number"),
        ({"max_height_m": 0.01}, "SortTask: `max_height_m` must exceed"),
    ],
)
def test_rejects_bad_options(options: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SortTask(**options)  # type: ignore[arg-type]


def test_env_observes_every_cube_and_the_box() -> None:
    env = BenchtopEnv(SortTask(), EnvConfig(cameras=(), environment_state=True))
    obs, _ = env.reset(seed=2)
    assert obs["environment_state"].shape == (35,)  # four cubes, then the box: position and quaternion each
    _, _, _, _, info = env.step(obs["agent_pos"])
    assert set(SortTask.metric_help) <= set(info["metrics"])
    env.close()
