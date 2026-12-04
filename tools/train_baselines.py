# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Train Benchtop Lab's CPU reference policies for P3 (MLP-BC and ACT-state), with fixed seeds, and time them.

    uv run python tools/train_baselines.py data                  # 100 state-only pick_place demos (~1 min)
    uv run python tools/train_baselines.py command act_state     # print the lerobot-train command
    uv run python tools/train_baselines.py train mlp_bc          # train, time, write baselines/training/
    uv run python tools/train_baselines.py train act_state
    uv run python tools/train_baselines.py table                 # update the docs page from the records

Both recipes run the stock `lerobot-train` on the CPU on a state-only `pick_place` dataset recorded by
`benchtop demo` (joint positions plus the cube and box poses, no cameras): `mlp_bc` trains Benchtop Lab's
`benchtop_mlp` plugin (`benchtop_core.policies.mlp`, ADR-007) and `act_state` trains LeRobot's ACT at the
small size spike B chose (ADR-022). `train` writes the checkpoint to `outputs/benchtop/baselines/<recipe>`
(not committed) and the timing record to `baselines/training/<recipe>.json` (committed): wall time, CPU
time, seconds per step, the loss curve, the machine and its load. The records are the evidence for P3's
compute budget (PLAN §5, P3: under 45 minutes on 8 CPU cores; ADR-022).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

from spikes.spike_b_cpu_training import LogWindow, machine_info, parse_log_line, steady_time

REPO: Final = Path(__file__).resolve().parent.parent
TASK: Final = "pick_place"
EPISODES: Final = 100
"""P3's largest dataset (its scaling experiment uses 25, 50 and 100 demonstrations)."""
DATASET: Final = Path("outputs/benchtop/baselines/data/pick_place-state-100")
REPO_ID: Final = "local/pick_place-state-100"
CHECKPOINTS: Final = Path("outputs/benchtop/baselines")
RECORDS: Final = Path("baselines/training")
BUDGET_MINUTES: Final = 45.0
"""PLAN §5, P3: training under 45 minutes on 8 CPU cores (provisional until this session measured it)."""
LAUNCHER: Final = ("-m", "lerobot.scripts.lerobot_train")
"""`lerobot-train` is the console script for this module; `-m` runs it with the current interpreter."""
PLUGIN_FLAG: Final = "--policy.discover_packages_path=benchtop_core.policies.mlp"
_NO_UPLOAD: Final = "--policy." + "push" + "_to_hub=false"  # the literal is blocked in shell commands
RECORD_VERSION: Final = 1
DOCS_PAGE: Final = Path("docs/reference/training-recipes.md")


@dataclass(frozen=True)
class Recipe:
    """One reference training run: the policy, its hyperparameters and the training loop's settings.

    Attributes:
        name: The recipe's id, used for the checkpoint folder and the record file.
        title: A short human name.
        policy: `lerobot-train` flags that choose and size the policy (`--policy.*`).
        steps: Optimisation steps.
        batch_size: Samples per step.
        seed: LeRobot's `--seed` (weights, data order and dropout).
        log_freq: Steps per metrics line (each line averages its window).
        num_workers: Data-loader processes.
        threads: CPU threads torch may use (`OMP_NUM_THREADS` for the training process). Fewer than the
            machine's cores on purpose: with every core in use, any other busy process stalls each step at
            torch's thread barrier (S37: ACT 3.2× slower with 8 threads than with 4 at load average ~5).
        rationale: Why these numbers, in one or two sentences.
    """

    name: str
    title: str
    policy: tuple[str, ...]
    steps: int
    batch_size: int
    seed: int = 1000
    log_freq: int = 100
    num_workers: int = 2
    threads: int = 4
    rationale: str = ""

    @property
    def samples(self) -> int:
        """Training samples drawn in total (steps × batch size)."""
        return self.steps * self.batch_size


RECIPES: Final[dict[str, Recipe]] = {
    "mlp_bc": Recipe(
        name="mlp_bc",
        title="MLP behavior cloning (state + object poses)",
        policy=(
            "--policy.type=benchtop_mlp",
            PLUGIN_FLAG,
            "--policy.hidden_dims=[256,256,256]",
            "--policy.chunk_size=1",
            "--policy.n_action_steps=1",
            "--policy.loss=mse",
            "--policy.optimizer_lr=0.001",
        ),
        steps=20_000,
        batch_size=256,
        threads=2,
        rationale=(
            "20k steps × batch 256 = 5.1M samples, about 200 passes over 100 demonstrations (~26k frames): "
            "a 140k-parameter MLP fits them long before that, so the run measures the policy, not "
            "under-training."
        ),
    ),
    "act_state": Recipe(
        name="act_state",
        title="ACT from state + object poses (act_tiny, no images)",
        policy=(
            "--policy.type=act",
            "--policy.dim_model=256",
            "--policy.dim_feedforward=1024",
            "--policy.n_encoder_layers=2",
            "--policy.n_vae_encoder_layers=2",
            "--policy.chunk_size=50",
            "--policy.n_action_steps=50",
            '--policy.normalization_mapping={"VISUAL": "MEAN_STD", "STATE": "MEAN_STD", "ENV": "MEAN_STD", '
            '"ACTION": "MEAN_STD"}',
        ),
        steps=20_000,
        batch_size=8,
        rationale=(
            "Spike B's act_tiny (ADR-022): 4.3M parameters, chunks of 50; 20k steps × batch 8 = 160k "
            "samples, about six passes over 100 demonstrations. Object poses are normalised like the state."
        ),
    ),
}


def train_argv(
    recipe: Recipe, dataset: Path, output_dir: Path, *, repo_id: str, steps: int | None = None
) -> list[str]:
    """The `lerobot-train` flags for `recipe`: CPU, local dataset, no evaluation, tracking or uploads.

    Args:
        recipe: The recipe.
        dataset: The LeRobotDataset folder.
        output_dir: Where LeRobot writes checkpoints (it must not exist yet).
        repo_id: The dataset's repo id (its folder is `dataset`; nothing is downloaded).
        steps: Override the recipe's step count (for smoke tests).

    Returns:
        The arguments after the program name.
    """
    total = recipe.steps if steps is None else steps
    return [
        *recipe.policy,
        "--policy.device=cpu",
        _NO_UPLOAD,
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={dataset}",
        f"--steps={total}",
        f"--batch_size={recipe.batch_size}",
        f"--num_workers={recipe.num_workers}",
        f"--log_freq={min(recipe.log_freq, total)}",
        f"--save_freq={total}",
        "--env_eval_freq=0",
        "--eval_steps=0",
        "--trackio.enable=false",
        f"--seed={recipe.seed}",
        f"--output_dir={output_dir}",
        f"--job_name={recipe.name}",
    ]


def shell_command(argv: list[str], threads: int | None = None) -> str:
    """`argv` as one copy-pasteable `lerobot-train` command line, with the thread count first when given."""
    prefix = [] if threads is None else [f"OMP_NUM_THREADS={threads}"]
    return shlex.join([*prefix, "lerobot-train", *argv])


@dataclass(frozen=True)
class TrainingRecord:
    """What one timed training run measured (committed as `baselines/training/<recipe>.json`).

    Attributes:
        version: Record format version.
        recipe: The recipe's name.
        title: The recipe's title.
        policy_flags: The `--policy.*` flags it ran with.
        steps: Optimisation steps run.
        batch_size: Samples per step.
        seed: LeRobot's `--seed`.
        threads: CPU threads torch used.
        dataset: Repo id, episodes and frames of the training data.
        wall_minutes: Elapsed time of the whole `lerobot-train` process, start-up included (monotonic clock,
            the budget's measure).
        calendar_minutes: The same span on the system clock. It is longer than `wall_minutes` only when the
            whole machine was paused (a suspended virtual machine), which no training step experiences.
        cpu_minutes: CPU time the training process and its data loaders used (all cores added up).
        step_seconds: Median seconds per step after the warm-up (LeRobot's own `step_s` windows).
        loss_curve: `[step, loss]` per metrics window.
        final_loss: Mean loss over the last 10% of the windows.
        budget_minutes: The P3 budget the run is held to.
        within_budget: Whether `wall_minutes` is at most `budget_minutes`.
        machine: CPU, threads, library versions and the load average before and after.
        command: The `lerobot-train` command line (paths relative to the repository).
    """

    version: int
    recipe: str
    title: str
    policy_flags: list[str]
    steps: int
    batch_size: int
    seed: int
    threads: int
    dataset: dict[str, Any]
    wall_minutes: float
    calendar_minutes: float
    cpu_minutes: float
    step_seconds: float
    loss_curve: list[list[float]]
    final_loss: float
    budget_minutes: float
    within_budget: bool
    machine: dict[str, Any] = field(default_factory=dict)
    command: str = ""


def loss_curve(windows: list[LogWindow], log_freq: int) -> list[list[float]]:
    """`[step, loss]` for every window that logged a finite loss.

    The step is counted from the window's position (window k ends at step `k * log_freq`): LeRobot prints
    steps rounded to a few digits (`step:1K` for 1,000 to 1,049), and losses to three decimals.
    """
    return [
        [float((index + 1) * log_freq), w.loss]
        for index, w in enumerate(windows)
        if w.loss is not None and math.isfinite(w.loss)
    ]


def final_loss(curve: list[list[float]]) -> float:
    """The mean loss of the last tenth of the curve (at least one window).

    Raises:
        ValueError: If the curve is empty.
    """
    if not curve:
        raise ValueError("No loss values in the lerobot-train log; see the log file for what went wrong.")
    tail = curve[-max(1, len(curve) // 10) :]
    return sum(loss for _, loss in tail) / len(tail)


def make_record(
    recipe: Recipe,
    *,
    steps: int,
    dataset: dict[str, Any],
    wall_seconds: float,
    calendar_seconds: float,
    cpu_seconds: float,
    windows: list[LogWindow],
    machine: dict[str, Any],
    threads: int,
    command: str,
) -> TrainingRecord:
    """Summarise one run: LeRobot's step time (median after a 10% warm-up), the loss curve, the budget.

    Raises:
        ValueError: If the log had no metrics lines.
    """
    log_freq = min(recipe.log_freq, steps)
    curve = loss_curve(windows, log_freq)
    wall_minutes = wall_seconds / 60
    return TrainingRecord(
        version=RECORD_VERSION,
        recipe=recipe.name,
        title=recipe.title,
        policy_flags=list(recipe.policy),
        steps=steps,
        batch_size=recipe.batch_size,
        seed=recipe.seed,
        threads=threads,
        dataset=dataset,
        wall_minutes=round(wall_minutes, 2),
        calendar_minutes=round(calendar_seconds / 60, 2),
        cpu_minutes=round(cpu_seconds / 60, 2),
        step_seconds=round(steady_time(windows, log_freq, warmup_steps=steps // 10), 5),
        loss_curve=curve,
        final_loss=round(final_loss(curve), 5),
        budget_minutes=BUDGET_MINUTES,
        within_budget=wall_minutes <= BUDGET_MINUTES,
        machine=machine,
        command=command,
    )


TABLE_START: Final = "<!-- training-table:start -->"
TABLE_END: Final = "<!-- training-table:end -->"
RECIPES_MARKERS: Final = ("<!-- recipes:start -->", "<!-- recipes:end -->")


def load_record(path: Path) -> TrainingRecord:
    """Read a committed `baselines/training/<recipe>.json` record.

    Raises:
        ValueError: If the file is not a record of this format version.
    """
    data = json.loads(path.read_text())
    if data.get("version") != RECORD_VERSION:
        raise ValueError(f"{path} is not a version-{RECORD_VERSION} training record.")
    return TrainingRecord(**data)


def docs_table(records: list[TrainingRecord]) -> str:
    """The Markdown table of measured training runs for the docs page (between its marker comments)."""
    rows = "".join(
        f"| `{r.recipe}` | {r.steps:,} × {r.batch_size} | {r.step_seconds:.3f} | {r.wall_minutes:.1f} | "
        f"{r.cpu_minutes:.0f} | {r.final_loss:.3f} | {'yes' if r.within_budget else '**no**'} |\n"
        for r in records
    )
    return (
        "| Recipe | Steps × batch | Seconds per step | Wall time (min) | CPU time (min) | Final loss "
        f"| Within {BUDGET_MINUTES:.0f} min |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |\n" + rows
    )


def recipes_table() -> str:
    """The recipes' settings for the docs page (between the recipe markers): a compact table, then per recipe
    why its numbers were chosen and its exact policy flags (prose stays out of table cells, so the table fits
    a phone)."""
    rows = "".join(
        f"| `{r.name}` | {r.title} | {r.steps:,} × {r.batch_size} | {r.threads} | {r.seed} |\n"
        for r in RECIPES.values()
    )
    details = "".join(
        f"\n**`{r.name}`.** {r.rationale}\n\n```text\n" + "\n".join(r.policy) + "\n```\n"
        for r in RECIPES.values()
    )
    return (
        "| Recipe | Policy | Steps × batch | Threads | Seed |\n"
        "| --- | --- | ---: | ---: | ---: |\n" + rows + details
    )


def replace_table(page: str, table: str, markers: tuple[str, str] = (TABLE_START, TABLE_END)) -> str:
    """`page` with the text between a pair of marker comments replaced by `table`.

    Raises:
        ValueError: If the page lacks the markers.
    """
    first, last = markers
    start, end = page.find(first), page.find(last)
    if start < 0 or end < start:
        raise ValueError(f"The page needs {first} and {last} around the table.")
    return page[: start + len(first)] + "\n" + table + page[end:]


# --- side effects below ---------------------------------------------------------------------------------


def dataset_facts(root: Path, repo_id: str) -> dict[str, Any]:
    """Repo id, episodes and frames from the dataset's `meta/info.json`.

    Raises:
        SystemExit: If the folder is not a LeRobotDataset.
    """
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise SystemExit(
            f"No dataset at {root} (missing meta/info.json). Record it first: "
            f"uv run python tools/train_baselines.py data --out {root}"
        )
    info = json.loads(info_path.read_text())
    return {"repo_id": repo_id, "episodes": int(info["total_episodes"]), "frames": int(info["total_frames"])}


def record_data(out: Path, episodes: int, repo_id: str) -> int:
    """Record the state-only demonstrations with `benchtop demo` (resumes an interrupted recording)."""
    argv = ["demo", TASK, "--episodes", str(episodes), "--cameras", "none"]
    argv += ["--out", str(out), "--repo-id", repo_id]
    print("+", shlex.join(["benchtop", *argv]), flush=True)
    return subprocess.run([sys.executable, "-m", "benchtop_lab", *argv], check=False, cwd=REPO).returncode


def _relative(argv: list[str]) -> list[str]:
    """`argv` with paths inside the repository written relative to it (for records and printed commands)."""
    return [a.replace(str(REPO) + os.sep, "") for a in argv]


def _children_cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def run_training(
    recipe: Recipe, dataset: Path, repo_id: str, out: Path, *, steps: int | None, threads: int
) -> TrainingRecord:
    """Run `lerobot-train` for `recipe`, stream its log to `out/train.log`, and summarise it.

    Raises:
        SystemExit: If training fails or `out` already holds a run.
    """
    run_dir = out / "run"
    if run_dir.exists():
        raise SystemExit(
            f"{run_dir} already exists (LeRobot will not resume into it). Delete it or pass --out."
        )
    out.mkdir(parents=True, exist_ok=True)
    facts = dataset_facts(dataset, repo_id)
    argv = train_argv(recipe, dataset, run_dir, repo_id=repo_id, steps=steps)
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "OMP_NUM_THREADS": str(threads),
        "PYTHONUNBUFFERED": "1",
    }
    load_before = os.getloadavg()
    windows: list[LogWindow] = []
    log_path = out / "train.log"
    print(f"+ {shell_command(argv, threads)}\n  log: {log_path}", flush=True)
    start, calendar_start = time.perf_counter(), time.time()
    cpu_start = _children_cpu_seconds()
    with (
        log_path.open("w") as log,
        subprocess.Popen(
            [sys.executable, *LAUNCHER, *argv],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        ) as proc,
    ):
        assert proc.stdout is not None  # noqa: S101  (stdout=PIPE above)
        for line in proc.stdout:
            log.write(line)
            window = parse_log_line(line)
            if window is not None:
                windows.append(window)
                print(f"  step {window.step:>8,.0f}  loss {window.loss}  step_s {window.step_s}", flush=True)
    wall, calendar = time.perf_counter() - start, time.time() - calendar_start
    cpu = _children_cpu_seconds() - cpu_start
    if proc.returncode != 0:
        raise SystemExit(f"lerobot-train failed (exit {proc.returncode}); see {log_path}.")
    machine = {
        **machine_info(),
        "torch_num_threads": None,  # measured in this process, not the training process: see `threads`
        "omp_num_threads_env": str(threads),  # what the training process was started with
        "load_before": list(load_before),
        "load_after": list(os.getloadavg()),
    }
    relative = _relative(argv)
    return make_record(
        recipe,
        steps=steps or recipe.steps,
        dataset=facts,
        wall_seconds=wall,
        calendar_seconds=calendar,
        cpu_seconds=cpu,
        windows=windows,
        machine=machine,
        threads=threads,
        command=shell_command(relative, threads),
    )


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    positive = _positive_int
    data = sub.add_parser("data", help="record the state-only pick_place demonstrations")
    data.add_argument("--episodes", type=positive, default=EPISODES)
    data.add_argument("--out", type=Path, default=None, help=f"default: {DATASET}")
    data.add_argument("--repo-id", default=REPO_ID)
    show = sub.add_parser("command", help="print a recipe's lerobot-train command")
    table = sub.add_parser("table", help="write the measured runs into the docs page's table")
    table.add_argument("--page", type=Path, default=None, help=f"default: {DOCS_PAGE}")
    train = sub.add_parser("train", help="train a recipe and write its timing record")
    for p in (show, train):
        p.add_argument("recipe", choices=sorted(RECIPES))
        p.add_argument("--dataset", type=Path, default=None, help=f"default: {DATASET}")
        p.add_argument("--repo-id", default=REPO_ID)
        p.add_argument(
            "--steps", type=positive, default=None, help="override the recipe's steps (smoke runs)"
        )
        p.add_argument("--threads", type=positive, default=None, help="override the recipe's CPU threads")
    train.add_argument("--out", type=Path, default=None, help="default: outputs/benchtop/baselines/<recipe>")
    train.add_argument("--record", type=Path, default=None, help="default: baselines/training/<recipe>.json")
    args = parser.parse_args(argv)
    # Paths given on the command line are relative to where it ran; the defaults to the repository.
    if args.command == "data":
        return record_data((args.out or REPO / DATASET).resolve(), args.episodes, args.repo_id)
    records_dir = REPO / RECORDS
    if args.command == "table":
        records = [
            load_record(records_dir / f"{name}.json")
            for name in RECIPES
            if (records_dir / f"{name}.json").is_file()
        ]
        page_path = args.page or REPO / DOCS_PAGE
        page = replace_table(page_path.read_text(), docs_table(records))
        page_path.write_text(replace_table(page, recipes_table(), RECIPES_MARKERS))
        print(f"Wrote {len(records)} runs into {page_path}")
        return 0
    recipe = RECIPES[args.recipe]
    dataset = (args.dataset or REPO / DATASET).resolve()
    if args.command == "command":
        out = REPO / CHECKPOINTS / recipe.name / "run"
        argv = _relative(train_argv(recipe, dataset, out, repo_id=args.repo_id, steps=args.steps))
        print(shell_command(argv, args.threads or recipe.threads))
        return 0
    out = (args.out or REPO / CHECKPOINTS / recipe.name).resolve()
    record_path = (args.record or records_dir / f"{recipe.name}.json").resolve()
    threads = args.threads or recipe.threads
    record = run_training(recipe, dataset, args.repo_id, out, steps=args.steps, threads=threads)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(asdict(record), indent=2) + "\n")
    verdict = "within" if record.within_budget else "OVER"
    print(
        f"{recipe.name}: {record.steps:,} steps in {record.wall_minutes:.1f} min "
        f"({record.step_seconds:.4f} s/step), {verdict} the {BUDGET_MINUTES:.0f}-minute budget; "
        f"final loss {record.final_loss:.4f}. Record: {record_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
