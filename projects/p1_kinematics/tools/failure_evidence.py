# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The measurements behind the reference solution's failure analysis (solution/reflections.md).

Run from the project folder (it takes a few seconds); the output is recorded in reference/failure-evidence.txt
and a test keeps the two in step:

    PYTHONPATH=solution uv run python tools/failure_evidence.py

1. Millimetres per degree at a grasp pose, from the solution's own jacobian() and fk().
2. How far apart the jaws' pads are at a few gripper readings, and how far each jaw is from the cube when
   the expert starts to close on the same three cubes without noise (nearest points, measured by MuJoCo).
3. A census of every failed noise-suite episode of the recorded grade: does each replay match the grade, and
   how far was the cube pushed before the first close?
4. Three of those failures replayed outside the grader. The seed seeds the noise and the actions are sent as
   float32, as the grader sends them, so each replay is the graded episode step for step. It prints each
   state the expert enters with the gripper reading, the TCP's distance from the grasp point, and how far
   the cube has moved from where it started.
"""

import json
import math
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np
from p1.expert import HELD, PickLiftFSM, cube_pose, top_down_rotation
from p1.ik import ik
from p1.kinematics import ARM_JOINTS, fk, jacobian

from benchtop_sim import BenchtopEnv, EnvConfig, PickLiftTask
from benchtop_sim.perturbations import ActionNoise
from benchtop_sim.so101 import HOME

GRASP_M = np.array([0.22, 0.0, 0.008])  # a grasp point 22 cm in front of the base, 8 mm above the table
SEEDS = (6171956578112714468, 5384452776497663855, 5812285623445564188)
"""Noise-suite failures of the recorded grade: missed_grasp, dropped_in_transport, timeout_hesitation."""
RESULTS = Path(__file__).resolve().parents[1] / "reference" / "results.json"
READINGS = (50.0, 16.7, 0.0)  # open (the expert's approach), the replay's pinch, closed


def millimetres_per_degree() -> None:
    """Print how far the TCP moves per degree of each joint at the grasp pose."""
    q = ik(GRASP_M, np.zeros(5), top_down_rotation(0.0))
    jac = jacobian(q) * math.radians(1.0) * 1000.0  # mm at the TCP per degree of each joint
    print(f"grasp pose (degrees): {np.round(q, 1).tolist()}")
    for name, column in zip(ARM_JOINTS, jac.T, strict=True):
        print(f"  {name:<14} {float(np.linalg.norm(column)):4.1f} mm per degree")
    print(f"  independent 1-degree errors on all five (root-sum-square): {float(np.linalg.norm(jac)):.1f} mm")
    print(f"  all five +1 degree together: {float(np.linalg.norm(fk(q + 1.0) - fk(q))) * 1000:.1f} mm")


def _pads(model: mujoco.MjModel, prefix: str) -> list[int]:
    """The ids of one jaw's pad geoms (`fixed` or `moving`), leaving out the jaws' larger frame boxes."""
    frames = {"fixed_jaw_box1", "fixed_jaw_box2", "moving_jaw_box1"}
    names = (model.geom(i).name for i in range(model.ngeom))
    return [model.geom(n).id for n in names if n.startswith(f"{prefix}_jaw_") and n not in frames]


def _gap_mm(model: mujoco.MjModel, data: mujoco.MjData, first: list[int], second: list[int]) -> float:
    """The distance between the nearest points of two sets of geoms, in millimetres."""
    return 1000.0 * min(mujoco.mj_geomDistance(model, data, a, b, 0.2, None) for a in first for b in second)


def jaw_clearance() -> None:
    """Print the gap between the jaws at a few readings, and each jaw's clearance at a nominal grasp."""
    with closing(BenchtopEnv(PickLiftTask(), EnvConfig(cameras=(), environment_state=True))) as env:
        model, data = env.model, env.data
        fixed, moving = _pads(model, "fixed"), _pads(model, "moving")
        cube = [i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name == "cube"]
        print(
            "jaw pads, nearest points, at the home pose with nothing between them (the cube is 30 mm across):"
        )
        for reading in READINGS:
            env.reset(seed=0)
            hold = np.array([*HOME[:5], reading], dtype=np.float32)
            for _ in range(40):  # long enough for the gripper to settle
                obs, *_ = env.step(hold)
            print(f"  gripper {_reading(obs):4.1f}  {_gap_mm(model, data, fixed, moving):5.1f} mm")
        for seed in SEEDS:  # the same cubes without noise: where the jaws are when the expert starts to close
            expert = PickLiftFSM()
            obs, info = env.reset(seed=seed)
            expert.reset(obs, info)
            for _ in range(PickLiftTask().episode_length):  # bounded: a broken expert must not hang the tool
                if expert.state == "close":
                    break
                obs, *_, info = env.step(np.asarray(expert.act(obs, info), dtype=np.float32))
            print(
                f"  seed {seed} without noise, as the jaws start to close: fixed jaw "
                f"{_gap_mm(model, data, fixed, cube):.1f} mm from the cube, moving jaw "
                f"{_gap_mm(model, data, moving, cube):.1f} mm"
            )


def _reading(obs: dict[str, np.ndarray]) -> float:
    """The gripper reading, 0 (closed) to 100 (open), with -0.0 shown as 0.0."""
    return round(float(obs["agent_pos"][5]), 1) + 0.0


def _moved_mm(obs: dict[str, np.ndarray], start: np.ndarray) -> float:
    """How far the cube's centre is from `start`, in millimetres."""
    return float(np.linalg.norm(cube_pose(obs)[0] - start)) * 1000


def _noise_env() -> BenchtopEnv:
    """The rubric's `noise` suite: pick_lift under action noise at severity 2."""
    return BenchtopEnv(
        PickLiftTask(), EnvConfig(cameras=(), environment_state=True), perturbation=ActionNoise(severity=2)
    )


def census() -> None:
    """Replay every failed `noise` episode of the recorded grade: does it match, and was the cube pushed?"""
    record = json.loads(RESULTS.read_text(encoding="utf-8"))
    suite = next(s for s in record["policies"][0]["suites"] if s["suite_id"] == "noise")
    failures = [episode for episode in suite["episodes"] if not episode["success"]]
    print(f"every failed noise episode of reference/results.json replayed ({len(failures)}):")
    with closing(_noise_env()) as env:
        for episode in failures:
            expert = PickLiftFSM()
            obs, info = env.reset(seed=episode["seed"])
            expert.reset(obs, info)
            start, moved, steps, done = cube_pose(obs)[0], math.nan, 0, False
            while not done and steps < PickLiftTask().episode_length:  # bounded like replay() and the grader
                action = np.asarray(expert.act(obs, info), dtype=np.float32)
                if expert.state == "close" and math.isnan(moved):
                    moved = _moved_mm(obs, start)
                obs, _, terminated, truncated, info = env.step(action)
                steps, done = steps + 1, terminated or truncated
            same = (info["stage"], steps, bool(info["is_success"])) == (
                episode["stage_reached"],
                episode["steps"],
                episode["success"],
            )
            print(
                f"  {episode['seed']:>19}  {episode['failure_category']:<20}  "
                f"replay matches the grade: {same}  cube moved {moved:5.1f} mm before the first close"
            )


def replay(seed: int) -> None:
    """Replay one graded noise episode and print the expert's state changes."""
    with closing(_noise_env()) as env:
        expert = PickLiftFSM()
        obs, info = env.reset(seed=seed)
        expert.reset(obs, info)
        previous = None
        dropped = False
        start = cube_pose(obs)[0]
        print(f"seed {seed}")
        for step in range(PickLiftTask().episode_length):
            action = np.asarray(expert.act(obs, info), dtype=np.float32)  # as the grader sends it
            if expert.state != previous:
                gap = float(np.linalg.norm(fk(obs["agent_pos"][:5]) - expert.grasp_m)) * 1000
                moved = _moved_mm(obs, start)
                print(
                    f"  step {step:3d}  {expert.state:<8} attempt {expert.attempts}  "
                    f"gripper {_reading(obs):5.1f}  TCP to grasp point {gap:5.1f} mm  "
                    f"cube moved {moved:5.1f} mm"
                )
                previous = expert.state
            # Only "lift" carries the cube: "hold" is where the expert gives up, its jaws closed on air.
            if expert.state == "lift" and not dropped and _reading(obs) < HELD:
                dropped = True
                height = cube_pose(obs)[0][2] * 1000
                print(
                    f"  step {step:3d}  gripper reading fell to {_reading(obs):.1f}, below {HELD:g}: "
                    f"the cube is out of the jaws, its centre {height:.1f} mm above the table"
                )
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        print(
            f"  ended at step {step + 1}: stage {info['stage']!r}, success {info['is_success']}, "
            f"gripper {_reading(obs):.1f}, cube moved {_moved_mm(obs, start):.1f} mm, "
            f"cube centre {cube_pose(obs)[0][2] * 1000:.1f} mm above the table"
        )


if __name__ == "__main__":
    millimetres_per_degree()
    jaw_clearance()
    census()
    for seed in SEEDS:
        replay(seed)
