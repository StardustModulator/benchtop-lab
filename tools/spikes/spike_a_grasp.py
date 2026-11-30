# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Spike A (S09): can a hand-written joint-space trajectory grasp and lift a 3 cm cube?

The question `pick_lift` (PLAN §6.2: grasp a cube, lift it 5 cm, hold 1 s, 300 steps at 30 fps) depends on:
does the vendored Menagerie SO-101, with its own contact and actuator parameters, hold a 3 cm cube through a
lift? Each seed resets a `BenchtopEnv` (no cameras) whose cube is placed by the episode's `objects` stream,
solves three top-down tool poses with `DampedLeastSquaresIK` (pre-grasp, grasp, lift; the jaw axis turned
to a cube face), and plays a min-jerk joint-space trajectory through `env.step` in LeRobot units.

Success per seed: for `HOLD_STEPS` consecutive steps (1 s) the cube is at least `MIN_LIFT_M` above its
resting height *and* `benchtop_sim.grasp.grasp_check` says it is grasped (both jaws pinch it, off the table).
GO when at least 90% of the seeds succeed. Variants change spike parameters only (cube region, approach,
contact and actuator values on the compiled model); the package's defaults are never touched.

Run: `uv run python tools/spikes/spike_a_grasp.py [--seeds 10] [--out PATH] [--baseline-only]`; the default
result path is `tools/spikes/results/spike_a_grasp.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final

import mujoco
import numpy as np

from benchtop_sim.contacts import GRIPPER, MOVING_JAW, TABLE, normal_force, resolve
from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.grasp import grasp_check
from benchtop_sim.ik import DampedLeastSquaresIK, IKTarget
from benchtop_sim.kinematics import TCP_SITE, arm_lerobot, so101_chain
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from benchtop_sim.regions import Region

    FloatArray = npt.NDArray[np.float64]

CUBE: Final[ObjectSpec] = ObjectSpec(
    "cube", "box", (0.015, 0.015, 0.015), pos=(0.22, 0.0, 0.015), rgba=(0.84, 0.37, 0.0, 1.0)
)
FPS: Final[int] = 30
MIN_LIFT_M: Final[float] = 0.05
HOLD_STEPS: Final[int] = 30  # 1 s at 30 fps
GO_FRACTION: Final[float] = 0.9
DEFAULT_OUT: Final[Path] = Path(__file__).parent / "results" / "spike_a_grasp.json"
# Segment lengths in steps: to pre-grasp, settle, descend, settle, close, squeeze, lift, hold.
SEGMENTS: Final[tuple[int, ...]] = (45, 5, 30, 8, 15, 10, 45, 45)


@dataclass(frozen=True, slots=True)
class Variant:
    """One spike configuration: where the cube goes, how the trajectory approaches, physics overrides.

    `None` physics fields keep the vendored model's value. Region: x 0.18-0.26 m, y +-0.06 m (inside the
    reach workspace's 0.16-0.28 m, +-35 degree sector, where `pick_lift` will plausibly sample), any yaw.
    """

    name: str = "baseline"
    x_range: tuple[float, float] = (0.18, 0.26)
    y_range: tuple[float, float] = (-0.06, 0.06)
    yaw_range: tuple[float, float] = (-math.pi, math.pi)
    open_to: float = 50.0  # gripper opening on approach (LeRobot 0-100)
    close_to: float = 0.0  # gripper command when closed
    tcp_height_m: float = 0.008  # tool-centre point (fingertips) above the table at the grasp
    jaw_offset_m: float = 0.0  # cube centre along the jaw axis from the TCP (+ towards the moving jaw)
    pregrasp_m: float = 0.06  # pre-grasp height above the grasp pose
    lift_m: float = 0.07  # commanded lift of the TCP
    friction: float | None = None  # sliding friction of the cube and every gripper geom
    cube_mass_kg: float | None = None
    cube_solref: tuple[float, float] | None = None
    gripper_kp: float | None = None
    gripper_force_nm: float | None = None


class SpikeGraspTask(Task):
    """The default table and one 3 cm cube placed from the `objects` stream; never terminates early.

    Success is judged outside the environment (`judge`), so the whole trajectory, hold included, is recorded.
    """

    name: ClassVar[str] = "spike_grasp"
    stages: ClassVar[tuple[str, ...]] = ("grasp", "lift")
    episode_length: ClassVar[int] = 300

    def __init__(self, variant: Variant = Variant()) -> None:
        self.variant = variant

    def scene_spec(self) -> SceneSpec:
        """The default scene with the cube."""
        return SceneSpec(objects=(CUBE,))

    def instruction(self, rng: np.random.Generator) -> str:
        """A fixed instruction."""
        del rng
        return "Pick up the cube and lift it."

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        """The cube at a uniform position and yaw from the variant's ranges."""
        del region
        v = self.variant
        x = rng.uniform(*v.x_range)
        y = rng.uniform(*v.y_range)
        yaw = rng.uniform(*v.yaw_range)
        quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        return InitState(objects={CUBE.name: ObjectPose((x, y, CUBE.pos[2]), quat)})

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Report the stage only (`grasp` when pinched, `lift` when also 5 cm up); never success."""
        check = grasp_check(model, data, CUBE.name)
        if not check.grasped:
            return TaskStatus(success=False)
        lifted = float(data.body(CUBE.name).xpos[2]) - CUBE.pos[2] >= MIN_LIFT_M
        return TaskStatus(success=False, stage="lift" if lifted else "grasp")


# ----------------------------------------------------------------------------- pure helpers


def min_jerk(s: npt.ArrayLike) -> FloatArray:
    """The min-jerk profile 10s^3 - 15s^4 + 6s^5 on [0, 1] (zero velocity and acceleration at both ends)."""
    x = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    return np.asarray(x**3 * (10.0 - 15.0 * x + 6.0 * x**2), dtype=np.float64)


def interpolate(start: npt.ArrayLike, waypoints: Sequence[tuple[npt.ArrayLike, int]]) -> FloatArray:
    """Min-jerk joint-space interpolation: one row per step, ending exactly on each waypoint.

    Args:
        start: The six joint values the trajectory starts from (LeRobot units).
        waypoints: `(target, steps)` pairs; each segment moves from the previous target over `steps` steps.

    Returns:
        Shape `(sum(steps), 6)`.

    Raises:
        ValueError: If a segment has fewer than one step.
    """
    prev = np.asarray(start, dtype=np.float64)
    rows: list[FloatArray] = []
    for target, steps in waypoints:
        if steps < 1:
            raise ValueError(f"interpolate: every segment needs at least one step, got {steps}.")
        goal = np.asarray(target, dtype=np.float64)
        s = min_jerk(np.arange(1, steps + 1) / steps)[:, None]
        rows.append(prev + s * (goal - prev))
        prev = goal
    return np.concatenate(rows, axis=0)


def jaw_heading(cube_yaw: float, radial: float) -> float:
    """The world heading of the jaw axis: a cube face normal (cube yaw mod 90 degrees) nearest `radial`."""
    quarter = math.pi / 2
    k = round((radial - cube_yaw) / quarter)
    return cube_yaw + k * quarter


def tool_rotation(heading: float) -> FloatArray:
    """Rotation of `gripperframe` for a top-down grasp: x (approach) down, z (jaw axis) along `heading`."""
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([math.cos(heading), math.sin(heading), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def yaw_of(quat: npt.ArrayLike) -> float:
    """Yaw (rotation about world z) of a unit quaternion `(w, x, y, z)`, radians."""
    w, x, y, z = (float(v) for v in np.asarray(quat, dtype=np.float64))
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def judge(lift_m: npt.ArrayLike, grasped: npt.ArrayLike, hold_steps: int = HOLD_STEPS) -> int | None:
    """First step that completes `hold_steps` consecutive lifted-and-grasped steps, or `None`."""
    ok = (np.asarray(lift_m, dtype=np.float64) >= MIN_LIFT_M) & np.asarray(grasped, dtype=bool)
    run = 0
    for i, flag in enumerate(ok):
        run = run + 1 if flag else 0
        if run >= hold_steps:
            return i
    return None


def summarise(name: str, seeds: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Overall n/N and the GO verdict (at least `GO_FRACTION` of the seeds succeed)."""
    n = sum(1 for r in seeds if r["success"])
    total = len(seeds)
    go = total > 0 and n >= math.ceil(GO_FRACTION * total - 1e-9)
    return {"variant": name, "successes": n, "seeds": total, "go": go, "verdict": "GO" if go else "NO-GO"}


# ----------------------------------------------------------------------------- simulation


def apply_physics(model: mujoco.MjModel, data: mujoco.MjData, v: Variant) -> None:
    """Write the variant's physics overrides into the compiled model (spike-local, not package defaults)."""
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, CUBE.name)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, CUBE.name)
    act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    if v.friction is not None:  # MuJoCo takes the larger of two geoms' frictions, so set both sides
        model.geom_friction[geom, 0] = v.friction
        model.geom_friction[resolve(model, GRIPPER).ids, 0] = v.friction
    if v.cube_solref is not None:
        model.geom_solref[geom] = v.cube_solref
    if v.cube_mass_kg is not None:
        scale = v.cube_mass_kg / float(model.body_mass[body])
        model.body_mass[body] = v.cube_mass_kg
        model.body_inertia[body] *= scale
    if v.gripper_kp is not None:
        model.actuator_gainprm[act, 0] = v.gripper_kp
        model.actuator_biasprm[act, 1] = -v.gripper_kp
    if v.gripper_force_nm is not None:
        model.actuator_forcerange[act] = (-v.gripper_force_nm, v.gripper_force_nm)
    # Recompute the mass-dependent constants (invweight0, ...); without this a heavier cube blows up.
    mujoco.mj_setConst(model, data)


def plan(
    ik: DampedLeastSquaresIK, start: FloatArray, cube_pos: FloatArray, cube_yaw: float, v: Variant
) -> tuple[FloatArray, tuple[float, float]]:
    """The joint trajectory for one episode and the worst IK position (mm) and orientation (deg) errors."""
    heading = jaw_heading(cube_yaw, math.atan2(cube_pos[1], cube_pos[0]))
    rot = tool_rotation(heading)
    jaw = rot[:, 2]
    grasp = np.array([cube_pos[0], cube_pos[1], v.tcp_height_m]) - v.jaw_offset_m * jaw
    up = np.array([0.0, 0.0, 1.0])
    q_grasp = ik.solve(IKTarget(grasp, rotation=rot))
    q_pre = ik.solve(IKTarget(grasp + v.pregrasp_m * up, rotation=rot), start=q_grasp.q)
    q_lift = ik.solve(IKTarget(grasp + v.lift_m * up, rotation=rot), start=q_grasp.q)
    pre_open, grasp_open = q_pre.lerobot(v.open_to), q_grasp.lerobot(v.open_to)
    grasp_closed = q_grasp.lerobot(v.close_to)
    lift_closed = arm_lerobot(q_lift.q, v.close_to)
    targets = (
        pre_open,
        pre_open,
        grasp_open,
        grasp_open,
        grasp_closed,
        grasp_closed,
        lift_closed,
        lift_closed,
    )
    trajectory = interpolate(start, list(zip(targets, SEGMENTS, strict=True)))
    solves = (q_grasp, q_pre, q_lift)
    worst = (
        1e3 * max(r.position_error for r in solves),
        math.degrees(max(r.orientation_error for r in solves)),
    )
    return trajectory, worst


def penetration(data: mujoco.MjData, geom: int, others: npt.NDArray[np.bool_]) -> float:
    """Deepest penetration (m, >= 0) of any contact between `geom` and a geom in the mask `others`."""
    n = data.ncon
    if n == 0:
        return 0.0
    g1, g2 = data.contact.geom1[:n], data.contact.geom2[:n]
    pair = ((g1 == geom) & others[g2]) | ((g2 == geom) & others[g1])
    dist = data.contact.dist[:n][pair]
    return float(max(0.0, -dist.min())) if dist.size else 0.0


def run_episode(env: BenchtopEnv, ik: DampedLeastSquaresIK, seed: int, v: Variant) -> dict[str, Any]:
    """Play one seed and return its metrics (lengths in mm, times in s)."""
    obs, _ = env.reset(seed=seed)
    model, data = env.model, env.data
    cube = data.body(CUBE.name)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, CUBE.name)
    cube_pos, cube_yaw = cube.xpos.copy(), yaw_of(cube.xquat)
    trajectory, ik_err = plan(ik, np.asarray(obs["agent_pos"], np.float64), cube_pos, cube_yaw, v)
    jaws, table = resolve(model, GRIPPER).mask, resolve(model, TABLE).mask
    z, grasped, in_tool, jaw_pen, table_pen = [], [], [], 0.0, 0.0
    for action in trajectory:
        env.step(action.astype(np.float32))
        z.append(float(cube.xpos[2]))
        grasped.append(grasp_check(model, data, CUBE.name).grasped)
        rot = data.site_xmat[site].reshape(3, 3)
        in_tool.append(rot.T @ (cube.xpos - data.site_xpos[site]))
        jaw_pen = max(jaw_pen, penetration(data, geom, jaws))
        table_pen = max(table_pen, penetration(data, geom, table))
    rest_z = z[SEGMENTS[0] - 1]  # after the move to pre-grasp, before anything touches the cube
    lift = np.asarray(z) - rest_z
    done = judge(lift, grasped)
    rel = np.asarray(in_tool)
    closed_at, lifted_at = sum(SEGMENTS[:6]) - 1, sum(SEGMENTS[:7]) - 1
    check = grasp_check(model, data, CUBE.name)
    return {
        "seed": seed,
        "success": done is not None,
        "time_to_success_s": None if done is None else round((done + 1) / FPS, 3),
        "cube_init": {
            "x_m": round(float(cube_pos[0]), 4),
            "y_m": round(float(cube_pos[1]), 4),
            "yaw_deg": round(math.degrees(cube_yaw), 1),
        },
        "ik_max_error": {"position_mm": round(ik_err[0], 3), "orientation_deg": round(ik_err[1], 3)},
        "max_lift_mm": round(1e3 * float(lift.max()), 2),
        "final_lift_mm": round(1e3 * float(lift[-1]), 2),
        "final_cube_z_mm": round(1e3 * z[-1], 2),
        "grasped_steps": int(np.sum(grasped)),
        "slip_lift_mm": round(1e3 * float(np.linalg.norm(rel[lifted_at] - rel[closed_at])), 2),
        "slip_hold_mm": round(1e3 * float(np.linalg.norm(rel[lifted_at:] - rel[lifted_at], axis=1).max()), 2),
        "final_contacts": {
            "fixed_jaw": check.fixed_jaw,
            "moving_jaw": check.moving_jaw,
            "pinched": check.pinched,
        },
        "final_grip_force_n": round(normal_force(model, data, CUBE.name, MOVING_JAW), 2),
        "max_jaw_penetration_mm": round(1e3 * jaw_pen, 2),
        "max_table_penetration_mm": round(1e3 * table_pen, 2),
    }


def run_variant(v: Variant, seeds: Sequence[int]) -> dict[str, Any]:
    """Run `seeds` sequentially in one environment and summarise them."""
    env = BenchtopEnv(SpikeGraspTask(v), EnvConfig(cameras=(), fps=FPS))
    try:
        apply_physics(env.model, env.data, v)
        ik = DampedLeastSquaresIK(so101_chain(env.model))
        results = [run_episode(env, ik, seed, v) for seed in seeds]
    finally:
        env.close()
    return {**summarise(v.name, results), "params": asdict(v), "per_seed": results}


BASELINE: Final[Variant] = Variant()
VARIANTS: Final[tuple[Variant, ...]] = (
    BASELINE,
    # Harder placements (same physics): yaw 45 degrees off the radial direction, region edges and corners.
    Variant("yaw_45_centre", y_range=(-0.01, 0.01), yaw_range=(math.pi / 4, math.pi / 4)),
    Variant("near_edge", x_range=(0.18, 0.185), y_range=(-0.06, 0.06)),
    Variant("far_corners", x_range=(0.255, 0.26), y_range=(0.05, 0.06)),
    Variant("wide_region", x_range=(0.16, 0.28), y_range=(-0.10, 0.10)),
    # Physics margins: a heavier cube, slipperier contacts, a weaker gripper, then all at once.
    Variant("heavy_100g", cube_mass_kg=0.1),
    Variant("friction_0.3", friction=0.3),
    Variant("weak_gripper_0.5nm", gripper_force_nm=0.5),
    Variant("stress_100g_mu0.3_0.5nm", cube_mass_kg=0.1, friction=0.3, gripper_force_nm=0.5),
    Variant("stress_100g_mu0.2_0.2nm", cube_mass_kg=0.1, friction=0.2, gripper_force_nm=0.2),
    # Approach sensitivity: a shallow grasp (fingertips 18 mm up) and a 5 mm jaw-axis offset.
    Variant("shallow_grasp", tcp_height_m=0.018),
    Variant("offset_5mm", jaw_offset_m=0.005),
    # Adversarial controls that must fail: the gripper never closes; the arm never lifts.
    Variant("control_never_closes", close_to=50.0),
    Variant("control_no_lift", lift_m=0.0),
)


def machine_info() -> dict[str, str]:
    """Versions that decide the physics."""
    return {
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: run every variant, print a table, write the JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--seeds", type=int, default=10, help="seeds 0..N-1 per variant (default 10)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="JSON output path")
    parser.add_argument("--baseline-only", action="store_true", help="skip the variants")
    args = parser.parse_args(argv)
    seeds = list(range(args.seeds))
    variants = (BASELINE,) if args.baseline_only else VARIANTS
    started = time.perf_counter()
    runs = []
    print(f"{'variant':<22} {'n/N':>6} {'verdict':>7} {'lift mm':>8} {'slip mm':>8} {'force N':>8}")
    for v in variants:
        run = run_variant(v, seeds)
        runs.append(run)
        per = run["per_seed"]
        lift = min(r["max_lift_mm"] for r in per)
        slip = max(r["slip_hold_mm"] for r in per)
        force = min(r["final_grip_force_n"] for r in per)
        print(
            f"{v.name:<22} {run['successes']:>2}/{run['seeds']:<3} {run['verdict']:>7} "
            f"{lift:>8.1f} {slip:>8.2f} {force:>8.2f}"
        )
    base = runs[0]
    report = {
        "spike": "A: grasp physics (S09)",
        "question": "Does a hand-written joint-space trajectory grasp and lift a 3 cm cube in >= 9/10 seeds?",
        "criterion": f"lift >= {MIN_LIFT_M * 100:.0f} cm and grasp_check.grasped for {HOLD_STEPS} steps",
        "result": f"{base['successes']}/{base['seeds']} {base['verdict']}",
        "machine": machine_info(),
        "columns": "table: min max_lift_mm, max slip_hold_mm, min final_grip_force_n over seeds",
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"baseline {report['result']}; wrote {args.out} in {time.perf_counter() - started:.0f} s")
    return 0 if base["go"] else 1


if __name__ == "__main__":
    sys.exit(main())
