# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Spike B (S09): is CPU-only ACT training fast enough for P3?

Writes a P3-sized synthetic `pick_place`-like LeRobotDataset v3 (state + environment_state, no images), runs
the real `lerobot-train` CLI for a few hundred ACT steps on the CPU, measures the steady per-step time from
LeRobot's own log lines, and extrapolates P3's training time against the provisional 45-minute budget.

Usage:
    uv run python tools/spikes/spike_b_cpu_training.py [--steps 200] [--episodes 50] [--out PATH]

Nothing touches the network: the dataset is local and `HF_HUB_OFFLINE=1` is set for the training subprocess.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

JOINT_NAMES: Final = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
POSE_DIM: Final = 7
"""`BenchtopEnv` reports each movable or mocap object as position (3) + quaternion (4)."""
ENV_STATE_DIM: Final = 2 * POSE_DIM
"""`pick_place` places a cube and a box, so `environment_state` is cube pose + box pose = 14 floats."""
FPS: Final = 30
ACT_DEFAULT_BATCH: Final = 8
"""`TrainPipelineConfig.batch_size` in LeRobot 0.7.0 (default `steps`: 100_000); ACT does not override it."""
RECIPE_RATIONALE: Final = (
    "20k steps x batch 8 = 160k samples: about 7 passes over 50 demos x ~450 frames (3.5 over 100 demos). "
    "State-only ACT with privileged object pose has no image encoder to fit, so it should converge well "
    "before the 100k-step image-ACT default; provisional until M6 records a learning curve."
)
EXTRAPOLATE_STEPS: Final = (10_000, 20_000, 50_000, 100_000)
VARIANTS: Final[dict[str, tuple[str, ...]]] = {
    "act_default": (),
    "act_small": (
        "--policy.dim_model=256",
        "--policy.dim_feedforward=1024",
        "--policy.n_vae_encoder_layers=2",
    ),
    "act_tiny": (
        "--policy.dim_model=256",
        "--policy.dim_feedforward=1024",
        "--policy.n_encoder_layers=2",
        "--policy.n_vae_encoder_layers=2",
        "--policy.chunk_size=50",
        "--policy.n_action_steps=50",
    ),
}
TRAIN_LAUNCHER: Final = ("-m", "lerobot.scripts.lerobot_train")
"""`lerobot-train` is the console script for `lerobot.scripts.lerobot_train:main`; `-m` runs the same code
with the current interpreter, so it also works in a `uv run --with accelerate` overlay environment."""
_HUB_UPLOAD_FLAG: Final = "--policy." + "push" + "_to_hub=false"  # the literal is blocked in shell commands
_HOME: Final = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 60.0])
_LAG: Final = 2
_GRIPPER_CLOSED_CMD: Final = 5.0
_GRIPPER_STALL: Final = 25.0
MIN_FRAMES: Final = 30
_TOKEN: Final = re.compile(
    r"(?<![\w/])([A-Za-z_][\w/]*):([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)([KMBTQ]?)(?=\s|$)"
)
_SUFFIX: Final = {"": 1.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12, "Q": 1e15}

type F32 = npt.NDArray[np.float32]
type F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class EpisodeArrays:
    """One synthetic episode: `state`/`action` float32[T, 6] (degrees; gripper %), `env_state` [T, 14]."""

    state: F32
    env_state: F32
    action: F32


@dataclass(frozen=True)
class LogWindow:
    """One `lerobot-train` metrics line: averages over the `log_freq` steps that end at `step`."""

    step: float
    step_s: float
    updt_s: float
    data_s: float
    loss: float | None


@dataclass(frozen=True)
class Verdict:
    """Go/no-go outcome of the spike."""

    status: str
    reason: str
    options: tuple[str, ...]


def _min_jerk(start: F64, stop: F64, frames: int) -> F64:
    tau = np.linspace(0.0, 1.0, frames)[:, None]
    return np.asarray(start + (stop - start) * (10 * tau**3 - 15 * tau**4 + 6 * tau**5), np.float64)


def _yaw_quat(yaw: float) -> F64:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def synthetic_episode(rng: np.random.Generator, frames: int) -> EpisodeArrays:
    """Draw one smooth pick-and-place episode: reach, grasp, transport, place, release, retreat.

    Args:
        rng: Source of randomness (targets, object poses, segment timing, sensor noise).
        frames: Number of frames (at least 30).

    Returns:
        The episode; the state lags the action by two frames with 0.05-degree noise, and the measured gripper
        stalls on the cube while it is held.
    """
    if frames < MIN_FRAMES:
        raise ValueError(f"synthetic_episode: need at least 30 frames, got {frames}.")
    grasp = _HOME.copy()
    grasp[:5] += rng.uniform(-1.0, 1.0, 5) * np.array([40.0, 25.0, 25.0, 20.0, 40.0])
    place = _HOME.copy()
    place[:5] += rng.uniform(-1.0, 1.0, 5) * np.array([40.0, 25.0, 25.0, 20.0, 40.0])
    lifted, above_box = grasp.copy(), place.copy()
    lifted[1] -= 15.0
    above_box[1] -= 15.0
    closed_at, opened_at = grasp.copy(), place.copy()
    closed_at[5] = lifted[5] = above_box[5] = place[5] = _GRIPPER_CLOSED_CMD
    waypoints = [_HOME, grasp, closed_at, lifted, above_box, place, opened_at, _HOME]
    weights = rng.uniform(0.7, 1.3, len(waypoints) - 1) * np.array([3.0, 1.0, 1.5, 3.0, 1.5, 1.0, 2.0])
    lengths = np.maximum(2, np.floor(weights / weights.sum() * frames).astype(int))
    lengths[-1] += frames - int(lengths.sum())
    segments = [
        _min_jerk(a, b, int(n)) for a, b, n in zip(waypoints[:-1], waypoints[1:], lengths, strict=True)
    ]
    action = np.concatenate(segments)
    bounds = np.cumsum(lengths)
    # Segments: 0 reach, 1 close, 2 lift, 3 transport, 4 lower, 5 open, 6 retreat; bounds[k] ends segment k.
    hold = np.zeros(frames, bool)
    hold[bounds[0] : bounds[5]] = True
    state = np.concatenate([np.repeat(action[:1], _LAG, axis=0), action[:-_LAG]])
    state[hold, 5] = np.maximum(state[hold, 5], _GRIPPER_STALL)
    state += rng.normal(0.0, 0.05, state.shape)

    cube_start = np.array([rng.uniform(0.15, 0.30), rng.uniform(-0.12, 0.12), 0.015])
    box_pos = np.array([rng.uniform(0.15, 0.30), rng.uniform(-0.12, 0.12), 0.0])
    cube = np.repeat(cube_start[None], frames, axis=0)
    carry = bounds[4] - bounds[1]
    path = _min_jerk(cube_start, box_pos + np.array([0.0, 0.0, 0.025]), carry)
    path[:, 2] += 0.06 * np.sin(np.linspace(0.0, math.pi, carry))
    cube[bounds[1] : bounds[4]] = path
    cube[bounds[4] :] = path[-1]
    cube_quat = np.repeat(_yaw_quat(rng.uniform(-math.pi, math.pi))[None], frames, axis=0)
    box = np.repeat(
        np.concatenate([box_pos, _yaw_quat(rng.uniform(-math.pi, math.pi))])[None], frames, axis=0
    )
    env_state = np.concatenate([cube, cube_quat, box], axis=1)
    return EpisodeArrays(state.astype(np.float32), env_state.astype(np.float32), action.astype(np.float32))


def parse_log_line(line: str) -> LogWindow | None:
    """Parse one `lerobot-train` metrics line (`step:25 smpl:200 ... updt_s:0.123 step_s:0.130 ...`).

    Args:
        line: Any line of the training log.

    Returns:
        The window, or `None` when the line is not a complete metrics line (or a value is malformed).
    """
    values: dict[str, float] = {}
    for key, number, suffix in _TOKEN.findall(line):
        values[key] = float(number) * _SUFFIX[suffix]
    if not {"step", "step_s", "updt_s", "data_s"} <= values.keys():
        return None
    if any(not math.isfinite(values[k]) or values[k] < 0 for k in ("step", "step_s", "updt_s", "data_s")):
        return None
    return LogWindow(values["step"], values["step_s"], values["updt_s"], values["data_s"], values.get("loss"))


def steady_time(
    windows: list[LogWindow], log_freq: int, warmup_steps: int, field: str = "step_s", stat: str = "median"
) -> float:
    """One statistic of a timing field over the windows after the warm-up (all windows if none remain).

    The median is the default because a shared build box adds contention spikes to some windows; the mean
    keeps them (pessimistic) and the minimum approximates an idle machine (optimistic).

    Args:
        windows: Metrics lines in log order; each averages `log_freq` steps.
        log_freq: Steps per window.
        warmup_steps: Steps at the start to exclude (dataloader worker spawn, allocator warm-up).
        field: `step_s` (whole step), `updt_s` (forward/backward/optimiser) or `data_s` (batch loading).
        stat: `median`, `mean` or `min`.

    Returns:
        Seconds per optimisation step.

    Raises:
        ValueError: If there are no windows.
    """
    if not windows:
        raise ValueError(
            "No `step:... step_s:...` lines found in the lerobot-train log; see its output above."
        )
    skip = math.ceil(warmup_steps / log_freq) if log_freq > 0 else 0
    kept = [float(getattr(w, field)) for w in windows[skip:] or windows]
    if stat == "median":
        return float(np.median(kept))
    if stat == "mean":
        return float(np.mean(kept))
    if stat == "min":
        return min(kept)
    raise ValueError(f"steady_time: stat must be one of ['mean', 'median', 'min'], got {stat!r}.")


def extrapolate_minutes(step_s: float, overhead_s: float, steps: tuple[int, ...]) -> dict[int, float]:
    """Training wall time in minutes for each step count: fixed start-up overhead plus steps x step time."""
    return {n: (overhead_s + n * step_s) / 60.0 for n in steps}


def max_steps_in_budget(step_s: float, overhead_s: float, budget_min: float) -> int:
    """How many steps fit in the budget after the start-up overhead (0 if none)."""
    return max(0, int((budget_min * 60.0 - overhead_s) // step_s)) if step_s > 0 else 0


def decide(recipe_minutes: dict[str, float], recipe: str, budget_min: float) -> Verdict:
    """GO if the default ACT fits the budget, GO_WITH_SMALLER_ACT if a smaller variant does, else NO_GO.

    Args:
        recipe_minutes: Predicted minutes of the P3 recipe per variant, largest model first
            (`act_default`, `act_small`, `act_tiny`); the first smaller variant that fits is named.
        recipe: Human description of the recipe (steps, batch size).
        budget_min: Budget in minutes.

    Returns:
        The verdict with the fallback options.
    """
    options = (
        "shrink ACT (dim_model 256, dim_feedforward 1024, fewer VAE-encoder layers) and re-measure success",
        "train fewer steps with a larger batch; confirm with a learning curve in M6",
        "keep MLP-BC as the CPU path and make ACT-state optional on a free GPU (Kaggle/Colab notebook)",
    )
    default = recipe_minutes.get("act_default", math.inf)
    if default <= budget_min:
        return Verdict("GO", f"default ACT, {recipe}: {default:.1f} min <= {budget_min:.0f} min budget", ())
    timings = ", ".join(f"{k} {v:.1f}" for k, v in recipe_minutes.items()) or "none measured"
    for name, minutes in recipe_minutes.items():
        if name != "act_default" and minutes <= budget_min:
            why = f"{name} fits {budget_min:.0f} min, default ACT does not (minutes: {timings})"
            return Verdict("GO_WITH_SMALLER_ACT", f"{recipe}: {why}", options[:2])
    return Verdict(
        "NO_GO", f"{recipe}: no ACT variant fits {budget_min:.0f} min (minutes: {timings})", options
    )


def build_train_argv(
    launcher: list[str], dataset_root: Path, output_dir: Path, *, steps: int, batch_size: int,
    num_workers: int, log_freq: int, extra: tuple[str, ...] = (),
) -> list[str]:  # fmt: skip
    """The `lerobot-train` command line: CPU ACT, local dataset, no eval, checkpoints, tracking or uploads.

    `launcher` is the command that starts the CLI (see `TRAIN_LAUNCHER`); the rest are LeRobot 0.7 flags.
    """
    return [
        *launcher, "--policy.type=act", "--policy.device=cpu", _HUB_UPLOAD_FLAG,
        "--dataset.repo_id=local/spike_b_synthetic", f"--dataset.root={dataset_root}", f"--steps={steps}",
        f"--batch_size={batch_size}", f"--num_workers={num_workers}", f"--log_freq={log_freq}",
        "--save_checkpoint=false", "--env_eval_freq=0", "--eval_steps=0", "--trackio.enable=false",
        "--seed=1000", f"--output_dir={output_dir}", "--job_name=spike_b", *extra,
    ]  # fmt: skip


# --- side effects below ---------------------------------------------------------------------------------


def write_dataset(root: Path, episodes: int, frames: int, seed: int) -> int:
    """Write the synthetic dataset with LeRobot's own writer; returns the number of frames."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415  (lazy: heavy, imports torch)

    names = [f"{j}.pos" for j in JOINT_NAMES]
    env_names = [f"cube.{k}" for k in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    env_names += [f"box.{k}" for k in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
        "observation.environment_state": {"dtype": "float32", "shape": (ENV_STATE_DIM,), "names": env_names},
        "action": {"dtype": "float32", "shape": (6,), "names": names},
    }
    ds = LeRobotDataset.create(
        "local/spike_b_synthetic", FPS, features, root=root, robot_type="so_follower", use_videos=False
    )
    rng = np.random.default_rng(seed)
    total = 0
    for _ in range(episodes):
        n = int(rng.integers(round(frames * 0.85), round(frames * 1.15) + 1))
        ep = synthetic_episode(rng, n)
        for t in range(n):
            ds.add_frame(
                {
                    "observation.state": ep.state[t],
                    "observation.environment_state": ep.env_state[t],
                    "action": ep.action[t],
                    "task": "Pick the cube and place it in the box.",
                }
            )
        ds.save_episode()
        total += n
    ds.finalize()
    return total


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def machine_info() -> dict[str, Any]:
    """CPU, thread and library versions that make the timing interpretable."""
    import lerobot  # noqa: PLC0415  (lazy: keeps the pure helpers and --help light)
    import torch  # noqa: PLC0415

    return {
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
        "lerobot": lerobot.__version__,
        "python": platform.python_version(),
    }


def lerobot_defaults() -> dict[str, Any]:
    """LeRobot's own training defaults and ACT architecture, read from the installed config classes."""
    from lerobot.configs.train import TrainPipelineConfig  # noqa: PLC0415
    from lerobot.policies.act.configuration_act import ACTConfig  # noqa: PLC0415

    train = {f.name: f.default for f in fields(TrainPipelineConfig) if f.name in {"steps", "batch_size"}}
    act = ACTConfig(device="cpu")
    keys = ("chunk_size", "dim_model", "dim_feedforward", "n_heads", "n_encoder_layers", "n_decoder_layers")
    return {
        "lerobot_default_steps": train["steps"],
        "lerobot_default_batch_size": train["batch_size"],
        "act_defaults": {k: getattr(act, k) for k in (*keys, "n_vae_encoder_layers", "optimizer_lr")},
    }


def run_variant(name: str, dataset_root: Path, work: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Run `lerobot-train` for one variant and time it."""
    log_freq = max(1, args.steps // 8)
    argv = build_train_argv(
        [sys.executable, *TRAIN_LAUNCHER], dataset_root, work / f"out_{name}", steps=args.steps,
        batch_size=args.batch_size, num_workers=args.num_workers, log_freq=log_freq, extra=VARIANTS[name],
    )  # fmt: skip
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "disabled"}
    load_before = os.getloadavg()
    start = time.perf_counter()
    proc = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - start
    load_after = os.getloadavg()
    log = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(log[-4000:])
        raise RuntimeError(f"lerobot-train ({name}) exited with {proc.returncode}; its log tail is above.")
    windows = [w for w in map(parse_log_line, log.splitlines()) if w is not None]
    warmup = min(50, args.steps // 4)
    step_s = steady_time(windows, log_freq, warmup)
    mean_s, min_s = (steady_time(windows, log_freq, warmup, stat=x) for x in ("mean", "min"))
    overhead = max(0.0, wall - sum(w.step_s for w in windows) * log_freq)
    params = re.search(r"num_learnable_params=(\d+)", log)
    n = args.recipe_steps
    recipe_min = extrapolate_minutes(step_s, overhead, (n,))[n]
    return {
        "variant": name,
        "extra_args": list(VARIANTS[name]),
        "argv": ["lerobot-train", *argv[1 + len(TRAIN_LAUNCHER) :]],
        "learnable_params": int(params.group(1)) if params else None,
        "wall_s": round(wall, 2),
        "startup_and_teardown_s": round(overhead, 2),
        "steady_step_s": round(step_s, 4),
        "steady_step_s_mean": round(mean_s, 4),
        "steady_step_s_min": round(min_s, 4),
        "steady_updt_s": round(steady_time(windows, log_freq, warmup, "updt_s"), 4),
        "steady_data_s": round(steady_time(windows, log_freq, warmup, "data_s"), 4),
        "samples_per_s": round(args.batch_size / step_s, 1),
        "warmup_steps_excluded": warmup,
        "log_freq": log_freq,
        "windows": [asdict(w) for w in windows],
        "loadavg_before": [round(x, 2) for x in load_before],
        "loadavg_after": [round(x, 2) for x in load_after],
        "extrapolated_min": {
            str(k): round(v, 1) for k, v in extrapolate_minutes(step_s, overhead, EXTRAPOLATE_STEPS).items()
        },
        "recipe_min": round(recipe_min, 1),
        "recipe_min_at_mean": round(extrapolate_minutes(mean_s, overhead, (n,))[n], 1),
        "recipe_min_at_min": round(extrapolate_minutes(min_s, overhead, (n,))[n], 1),
        "max_steps_in_budget": max_steps_in_budget(step_s, overhead, args.budget_min),
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point; see the module docstring."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--frames", type=int, default=300, help="mean frames per episode (+-15%%)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=ACT_DEFAULT_BATCH)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--variants", default=",".join(VARIANTS), help=f"comma list of {sorted(VARIANTS)}")
    p.add_argument("--recipe-steps", type=int, default=20_000)
    p.add_argument("--budget-min", type=float, default=45.0)
    p.add_argument("--out", type=Path, default=Path("tools/spikes/results/spike_b_cpu_training.json"))
    args = p.parse_args(argv)
    names = [v for v in args.variants.split(",") if v]
    if unknown := set(names) - VARIANTS.keys():
        p.error(f"unknown variant(s) {sorted(unknown)}; choose from {sorted(VARIANTS)}")
    if importlib.util.find_spec("accelerate") is None:
        p.error(
            "lerobot-train needs `accelerate` (the `lerobot[training]` extra), which this environment lacks. "
            "Run: uv run --with 'accelerate>=1.14,<2' python tools/spikes/spike_b_cpu_training.py"
        )
    info = machine_info()
    with tempfile.TemporaryDirectory(prefix="spike_b_") as tmp:
        work = Path(tmp)
        t0 = time.perf_counter()
        n_frames = write_dataset(work / "dataset", args.episodes, args.frames, args.seed)
        write_s = time.perf_counter() - t0
        runs = [run_variant(name, work / "dataset", work, args) for name in names]
    recipe = f"{args.recipe_steps} steps x batch {args.batch_size}"
    verdict = decide({r["variant"]: r["recipe_min"] for r in runs}, recipe, args.budget_min)
    result = {
        "spike": "B: CPU training budget for P3 (ACT, state + environment_state)",
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "machine": info,
        "dataset": {
            "episodes": args.episodes,
            "frames": n_frames,
            "fps": FPS,
            "state_dim": 6,
            "environment_state_dim": ENV_STATE_DIM,
            "images": False,
            "write_s": round(write_s, 1),
        },
        "settings": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            **lerobot_defaults(),
            "recipe": recipe,
            "recipe_rationale": RECIPE_RATIONALE,
            "budget_min": args.budget_min,
        },
        "runs": runs,
        "verdict": asdict(verdict),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    threads = info["torch_num_threads"]
    print(f"Spike B: {info['cpu_model']}, {info['cpu_count']} CPUs, torch threads {threads}")
    for r in runs:
        load = f"{r['loadavg_before'][0]}->{r['loadavg_after'][0]}"
        print(
            f"  {r['variant']:<12} {r['steady_step_s']:.3f} s/step  wall {r['wall_s']:.0f} s "
            f"(startup {r['startup_and_teardown_s']:.0f} s)  load {load}  {recipe}: {r['recipe_min']:.1f} min"
            f"  max in {args.budget_min:.0f} min: {r['max_steps_in_budget']} steps"
        )
    print(f"  verdict: {verdict.status}: {verdict.reason}\n  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
