# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/spikes/spike_a_grasp.py: trajectory helpers, the success judge, GO logic and the spike itself."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import pytest

from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.ik import DampedLeastSquaresIK
from benchtop_sim.kinematics import so101_chain
from spikes.spike_a_grasp import (
    BASELINE,
    DEFAULT_OUT,
    HOLD_STEPS,
    MIN_LIFT_M,
    SEGMENTS,
    SpikeGraspTask,
    Variant,
    apply_physics,
    interpolate,
    jaw_heading,
    judge,
    main,
    min_jerk,
    run_episode,
    run_variant,
    summarise,
    tool_rotation,
    yaw_of,
)

if TYPE_CHECKING:
    from pathlib import Path

# ----------------------------------------------------------------------------- trajectory helpers


def test_min_jerk_starts_and_ends_at_rest_and_is_monotone() -> None:
    s = np.linspace(0.0, 1.0, 101)
    y = min_jerk(s)
    assert y[0] == 0.0
    assert y[-1] == 1.0
    assert np.all(np.diff(y) >= 0.0)
    assert min_jerk(np.array([-1.0, 2.0])).tolist() == [0.0, 1.0]
    # Zero velocity at both ends: the first and last increments are tiny compared with the middle one.
    assert np.diff(y)[0] < 1e-3
    assert np.diff(y)[-1] < 1e-3
    assert np.diff(y)[50] > 1e-2


def test_interpolate_ends_each_segment_on_its_waypoint() -> None:
    start = np.zeros(6)
    a, b = np.full(6, 10.0), np.arange(6.0)
    path = interpolate(start, [(a, 5), (a, 3), (b, 4)])
    assert path.shape == (12, 6)
    np.testing.assert_allclose(path[4], a)
    np.testing.assert_allclose(path[5:8], np.repeat(a[None], 3, axis=0))  # a hold segment stays put
    np.testing.assert_allclose(path[-1], b)


def test_interpolate_rejects_an_empty_segment() -> None:
    with pytest.raises(ValueError, match="at least one step"):
        interpolate(np.zeros(6), [(np.ones(6), 0)])


@pytest.mark.parametrize(
    ("cube_yaw_deg", "radial_deg", "expected_deg"),
    [(0, 0, 0), (80, 0, -10), (135, 10, 45), (-170, 20, 10), (45, -44, -45), (30, 179, 210)],
)
def test_jaw_heading_is_the_cube_face_normal_nearest_the_radial_direction(
    cube_yaw_deg: float, radial_deg: float, expected_deg: float
) -> None:
    heading = jaw_heading(math.radians(cube_yaw_deg), math.radians(radial_deg))
    assert math.degrees(heading) == pytest.approx(expected_deg)
    assert abs(math.degrees(heading) - radial_deg) <= 45.0 + 1e-9


def test_tool_rotation_points_down_with_the_jaw_axis_horizontal() -> None:
    rot = tool_rotation(0.3)
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
    assert np.linalg.det(rot) == pytest.approx(1.0)
    np.testing.assert_allclose(rot[:, 0], (0.0, 0.0, -1.0))
    np.testing.assert_allclose(rot[:, 2], (math.cos(0.3), math.sin(0.3), 0.0))


@pytest.mark.parametrize("yaw", [-3.0, -1.0, 0.0, 0.7, 3.1])
def test_yaw_of_inverts_a_yaw_quaternion(yaw: float) -> None:
    assert yaw_of((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))) == pytest.approx(yaw)


# ----------------------------------------------------------------------------- success judge and GO logic


def test_judge_accepts_a_full_hold_window() -> None:
    lift = np.r_[np.zeros(10), np.full(HOLD_STEPS, MIN_LIFT_M + 0.01)]
    assert judge(lift, lift > 0) == 10 + HOLD_STEPS - 1


def test_judge_rejects_passing_through_for_one_step_short_of_the_hold() -> None:
    lift = np.r_[np.full(HOLD_STEPS - 1, 0.06), np.zeros(5), np.full(HOLD_STEPS - 1, 0.06)]
    assert judge(lift, np.ones(lift.size, dtype=bool)) is None


def test_judge_rejects_a_cube_that_is_high_but_not_grasped() -> None:
    # e.g. tossed or carried on top of the gripper: high enough, but the jaws never pinch it.
    assert judge(np.full(60, 0.08), np.zeros(60, dtype=bool)) is None


def test_judge_rejects_a_grasped_cube_lifted_less_than_five_centimetres() -> None:
    assert judge(np.full(60, MIN_LIFT_M - 1e-3), np.ones(60, dtype=bool)) is None


def test_judge_rejects_a_cube_pushed_along_the_table() -> None:
    assert judge(np.zeros(60), np.zeros(60, dtype=bool)) is None


def test_summarise_needs_nine_of_ten() -> None:
    def seeds(n: int, total: int) -> list[dict[str, object]]:
        return [{"success": i < n} for i in range(total)]

    assert summarise("x", seeds(9, 10))["verdict"] == "GO"
    assert summarise("x", seeds(8, 10))["verdict"] == "NO-GO"
    assert summarise("x", seeds(180, 200))["go"] is True
    assert summarise("x", seeds(179, 200))["go"] is False
    assert summarise("x", [])["go"] is False


# ----------------------------------------------------------------------------- task, physics, episodes


def test_sample_init_stays_in_the_variant_region() -> None:
    variant = Variant(x_range=(0.2, 0.21), y_range=(0.01, 0.02), yaw_range=(0.5, 0.6))
    task = SpikeGraspTask(variant)
    for seed in range(20):
        pose = task.sample_init(np.random.default_rng(seed), "in_distribution").objects["cube"]
        assert 0.2 <= pose.pos[0] <= 0.21
        assert 0.01 <= pose.pos[1] <= 0.02
        assert 0.5 <= yaw_of(pose.quat) <= 0.6


def test_apply_physics_writes_overrides_and_keeps_defaults_otherwise() -> None:
    env = BenchtopEnv(SpikeGraspTask(), EnvConfig(cameras=()))
    try:
        model = env.model
        cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
        before = model.actuator_forcerange[act].copy()
        apply_physics(model, env.data, BASELINE)
        np.testing.assert_array_equal(model.actuator_forcerange[act], before)
        apply_physics(model, env.data, Variant(cube_mass_kg=0.1, gripper_force_nm=0.5, gripper_kp=50.0))
        assert model.body_mass[cube] == pytest.approx(0.1)
        assert model.actuator_forcerange[act].tolist() == [-0.5, 0.5]
        assert model.actuator_gainprm[act, 0] == 50.0
        assert model.actuator_biasprm[act, 1] == -50.0
    finally:
        env.close()


def _episode(variant: Variant, seed: int = 0) -> dict[str, object]:
    env = BenchtopEnv(SpikeGraspTask(variant), EnvConfig(cameras=()))
    try:
        apply_physics(env.model, env.data, variant)
        return run_episode(env, DampedLeastSquaresIK(so101_chain(env.model)), seed, variant)
    finally:
        env.close()


def test_the_baseline_trajectory_grasps_lifts_and_holds_one_seed() -> None:
    result = _episode(BASELINE, seed=3)
    assert result["success"] is True
    assert isinstance(result["max_lift_mm"], float)
    assert result["max_lift_mm"] >= 1e3 * MIN_LIFT_M
    assert result["final_contacts"] == {"fixed_jaw": True, "moving_jaw": True, "pinched": True}
    assert isinstance(result["time_to_success_s"], float)
    assert result["time_to_success_s"] < sum(SEGMENTS) / 30


def test_a_trajectory_that_never_closes_the_gripper_is_not_a_success() -> None:
    result = _episode(Variant("never_closes", close_to=50.0))
    assert result["success"] is False
    assert result["grasped_steps"] == 0


def test_a_grasp_that_is_never_lifted_is_not_a_success() -> None:
    result = _episode(Variant("no_lift", lift_m=0.0))
    assert result["success"] is False
    assert isinstance(result["max_lift_mm"], float)
    assert result["max_lift_mm"] < 1e3 * MIN_LIFT_M


def test_main_writes_a_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "spike.json"
    assert main(["--baseline-only", "--seeds", "2", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["result"] == "2/2 GO"
    assert {"mujoco", "platform"} <= report["machine"].keys()
    assert [r["seed"] for r in report["runs"][0]["per_seed"]] == [0, 1]
    assert "baseline" in capsys.readouterr().out


def test_the_committed_result_records_go_and_failing_controls() -> None:
    report = json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))
    runs = {r["variant"]: r for r in report["runs"]}
    assert runs["baseline"]["go"] is True
    assert runs["baseline"]["seeds"] == 10
    assert runs["control_never_closes"]["successes"] == 0
    assert runs["control_no_lift"]["successes"] == 0


@pytest.mark.slow
def test_the_spike_grasps_and_lifts_in_at_least_nine_of_ten_seeds_with_default_physics() -> None:
    run = run_variant(BASELINE, range(10))
    assert run["successes"] >= 9, run["per_seed"]
