# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Check, without a GPU, that each GPU recipe's batch fits a 16 GB T4 (S39, ADR-050).

    uv run python tools/gpu_memory.py measure p4_act_vision --dataset DIR --repo-id ID --batches 8 16 32
    uv run python tools/gpu_memory.py check          # recompute every verdict in baselines/gpu/memory.json

`measure` runs the recipe's real `lerobot-train` for two steps on the CPU at several batch sizes, in fp32,
and reads each run's peak resident memory from the kernel (`ru_maxrss`). Peak memory grows linearly with the
batch, so a least-squares line through the points gives the memory at the recipe's batch. That number is an
upper bound for the GPU in every term but two, which are added:

* fp32 on the CPU vs fp16 autocast on the GPU: autocast keeps fp32 weights, gradients and optimiser state
  (all counted) and stores most activations in fp16 (half of what was counted), but it also caches an fp16
  copy of the weights it casts: + 2 bytes per parameter.
* The CUDA context and cuDNN/cuBLAS workspaces, which the CPU run does not have: + 1 GiB.

The CPU run also counts what never goes to the GPU (the Python process, libraries, the video decoder,
dataset buffers), which keeps the estimate conservative. The notebooks measure the real peak with
`nvidia-smi`; S40's GPU runs replace this estimate.
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from benchtop_lab.notebooks import get_recipe
from benchtop_lab.notebooks.recipes import offline_policy, rename_map_json

REPO: Final = Path(__file__).resolve().parent.parent
EVIDENCE: Final = REPO / "baselines" / "gpu" / "memory.json"
T4_USABLE_GIB: Final = 15.0
"""A 16 GB T4 reports 15,360 MiB to CUDA (Kaggle and Colab both show "15.0 GiB" usable)."""
CUDA_OVERHEAD_GIB: Final = 1.0
"""CUDA context (~0.3–0.5 GiB on a T4) plus cuDNN/cuBLAS workspaces, rounded up."""
CAST_BYTES_PER_PARAM: Final = 2
"""Autocast's cached fp16 copy of each weight it casts."""
_GIB: Final = 1024**3
_PARAMS = re.compile(r"num_learnable_params=(\d+).*?num_total_params=(\d+)", re.DOTALL)
_PARAMS_ALT = re.compile(
    r"learnable params.*?(\d[\d,]*).*?total params.*?(\d[\d,]*)", re.IGNORECASE | re.DOTALL
)


@dataclass(frozen=True)
class Fit:
    """A least-squares line `peak = intercept + slope × batch` in GiB."""

    intercept: float
    slope: float

    def at(self, batch: int) -> float:
        """The line's value at `batch`."""
        return self.intercept + self.slope * batch


def fit_line(points: list[tuple[int, float]]) -> Fit:
    """Least-squares line through `(batch, GiB)` points.

    Raises:
        ValueError: With fewer than two distinct batch sizes.
    """
    xs = [float(x) for x, _ in points]
    if len(set(xs)) < 2:  # noqa: PLR2004
        raise ValueError("need at least two distinct batch sizes")
    n = len(points)
    mean_x = sum(xs) / n
    mean_y = sum(y for _, y in points) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, (_, y) in zip(xs, points, strict=True))
    slope = sxy / sxx
    return Fit(intercept=mean_y - slope * mean_x, slope=slope)


def estimate(fit: Fit, batch: int, total_params: int) -> dict[str, float]:
    """The T4 estimate at `batch`: the fp32 line plus autocast's weight copies and the CUDA overhead."""
    fp32 = fit.at(batch)
    cast = total_params * CAST_BYTES_PER_PARAM / _GIB
    total = fp32 + cast + CUDA_OVERHEAD_GIB
    return {
        "fp32_cpu_peak_gib": round(fp32, 2),
        "fp16_weight_copies_gib": round(cast, 2),
        "cuda_overhead_gib": CUDA_OVERHEAD_GIB,
        "t4_estimate_gib": round(total, 2),
        "headroom_gib": round(T4_USABLE_GIB - total, 2),
    }


def parse_params(log: str) -> tuple[int, int] | None:
    """`(learnable, total)` parameter counts from a `lerobot-train` log, or `None`."""
    found = _PARAMS.search(log)
    return (int(found.group(1)), int(found.group(2))) if found else None


def measured_flags(name: str) -> list[str]:
    """The flags a measurement trains with: the recipe's own, with only its downloads swapped out."""
    recipe = get_recipe(name)
    policy = offline_policy(recipe)
    renames = [f"--rename_map={value}"] if (value := rename_map_json(recipe, policy)) else []
    return [*policy, *renames]


def image_size(dataset: Path) -> list[int]:
    """`[height, width]` of the dataset's `front` camera."""
    info = json.loads((dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    height, width, _ = info["features"]["observation.images.front"]["shape"]
    return [int(height), int(width)]


def _train_once(name: str, dataset: Path, repo_id: str, batch: int) -> tuple[float, str]:
    """Two fp32 CPU training steps of recipe `name` at `batch`; returns (peak RSS in GiB, log)."""
    policy = measured_flags(name)
    with tempfile.TemporaryDirectory() as scratch:
        argv = [
            sys.executable, "-m", "lerobot.scripts.lerobot_train", *policy,
            "--policy.device=cpu", "--policy." + "push" + "_to_hub=false",
            f"--dataset.repo_id={repo_id}", f"--dataset.root={dataset}",
            "--steps=2", f"--batch_size={batch}", "--num_workers=0", "--log_freq=1", "--save_freq=1000",
            "--save_checkpoint=false", "--env_eval_freq=0", "--eval_steps=0", "--trackio.enable=false",
            "--seed=1000", f"--output_dir={Path(scratch) / 'out'}", f"--job_name=memory-{name}",
        ]  # fmt: skip
        done = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"training {name} at batch {batch} failed:\n{done.stdout[-3000:]}")
    # This process has exactly one child (it runs as `measure-one`), so the children's peak is that run's.
    peak_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return peak_kib * 1024 / _GIB, done.stdout


def measure(name: str, dataset: Path, repo_id: str, batches: list[int]) -> dict[str, Any]:
    """Measure recipe `name` at each batch in a fresh process and extrapolate to the recipe's batch.

    Each batch runs in its own `measure-one` child so that `RUSAGE_CHILDREN` reports that run's peak only.
    """
    points: list[tuple[int, float]] = []
    params: tuple[int, int] | None = None
    for batch in batches:
        done = subprocess.run(
            [sys.executable, __file__, "measure-one", name, str(dataset), repo_id, str(batch)],
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(done.stdout.strip().splitlines()[-1])
        points.append((batch, result["peak_gib"]))
        params = params or (tuple(result["params"]) if result["params"] else None)
        print(f"{name}: batch {batch} -> {result['peak_gib']:.2f} GiB", file=sys.stderr)
    if params is None:
        raise RuntimeError("lerobot-train did not log its parameter counts")
    recipe = get_recipe(name)
    fit = fit_line(points)
    return {
        "recipe": name,
        "batch_size": recipe.batch_size,
        "image_size": image_size(dataset),
        "flags": measured_flags(name),
        "learnable_params": params[0],
        "total_params": params[1],
        "measured": [{"batch": b, "peak_rss_gib": round(g, 3)} for b, g in points],
        "fit": {"intercept_gib": round(fit.intercept, 4), "slope_gib_per_sample": round(fit.slope, 5)},
        **estimate(fit, recipe.batch_size, params[1]),
    }


def check(document: dict[str, Any]) -> list[str]:
    """Problems in the evidence: estimates that do not follow from its numbers, or batches that do not fit."""
    problems = []
    for entry in document["recipes"]:
        name = entry["recipe"]
        recipe = get_recipe(name)
        if entry["batch_size"] != recipe.batch_size:
            problems.append(f"{name}: measured for batch {entry['batch_size']}, the recipe uses another")
        if entry.get("image_size") != [recipe.demo.height, recipe.demo.width]:
            problems.append(f"{name}: measured at another image size than the recipe records")
        if entry.get("flags") != measured_flags(name):
            problems.append(f"{name}: measured with other policy flags than the recipe's (measure it again)")
        fit = fit_line([(row["batch"], row["peak_rss_gib"]) for row in entry["measured"]])
        again = estimate(fit, entry["batch_size"], entry["total_params"])
        if abs(again["t4_estimate_gib"] - entry["t4_estimate_gib"]) > 0.02:  # noqa: PLR2004
            problems.append(f"{name}: the estimate does not follow from the measurements")
        if again["t4_estimate_gib"] > T4_USABLE_GIB:
            problems.append(f"{name}: {again['t4_estimate_gib']} GiB does not fit a T4's {T4_USABLE_GIB} GiB")
    return problems


DOCS_PAGE: Final = REPO / "docs" / "guides" / "gpu-notebooks.md"
_LABELS: Final = {"p4_act_vision": "P4 · ACT", "p5_diffusion": "P5 · Diffusion", "p6_smolvla": "P6 · SmolVLA"}
MARKERS: Final = ("<!-- memory:start -->", "<!-- memory:end -->")


def docs_table(document: dict[str, Any]) -> str:
    """The guide's memory table, generated from the evidence."""
    rows = [
        "| Recipe | Batch | Parameters (trained) | CPU fp32 peak | T4 estimate | Headroom |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in document["recipes"]:
        label = _LABELS.get(entry["recipe"], entry["recipe"])
        rows.append(
            f"| {label} | {entry['batch_size']} | {entry['total_params'] / 1e6:,.0f} M "
            f"({entry['learnable_params'] / 1e6:,.0f} M) | {entry['fp32_cpu_peak_gib']:.1f} GiB | "
            f"{entry['t4_estimate_gib']:.1f} GiB | {entry['headroom_gib']:.1f} GiB |"
        )
    return "\n".join(rows)


def replace_table(page: str, table: str) -> str:
    """`page` with the text between the memory markers replaced by `table`.

    Raises:
        ValueError: If the markers are missing.
    """
    start, end = MARKERS
    if start not in page or end not in page:
        raise ValueError(f"the page has no {start} … {end} markers")
    head, _, rest = page.partition(start)
    _, _, tail = rest.partition(end)
    return f"{head}{start}\n{table}\n{end}{tail}"


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("measure-one", help=argparse.SUPPRESS)
    for arg in ("name", "dataset", "repo_id"):
        one.add_argument(arg)
    one.add_argument("batch", type=int)
    many = commands.add_parser("measure", help="measure recipes and merge them into the evidence")
    many.add_argument("names", nargs="+")
    many.add_argument("--dataset", type=Path, required=True)
    many.add_argument("--repo-id", required=True)
    many.add_argument("--batches", type=int, nargs="+", required=True)
    commands.add_parser("check", help="recompute every verdict in the evidence")
    commands.add_parser("table", help="write the evidence table into the GPU notebooks guide")
    args = parser.parse_args(argv)
    if args.command == "measure-one":
        peak, log = _train_once(args.name, Path(args.dataset), args.repo_id, args.batch)
        print(json.dumps({"peak_gib": peak, "params": parse_params(log)}))
        return 0
    if args.command == "measure":
        document = json.loads(EVIDENCE.read_text(encoding="utf-8")) if EVIDENCE.is_file() else {"recipes": []}
        for name in args.names:
            entry = measure(name, args.dataset, args.repo_id, args.batches)
            document["recipes"] = [e for e in document["recipes"] if e["recipe"] != name] + [entry]
        document["recipes"].sort(key=lambda e: e["recipe"])
        EVIDENCE.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCE.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        return 0
    if args.command == "table":
        page = DOCS_PAGE.read_text(encoding="utf-8")
        document = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        DOCS_PAGE.write_text(replace_table(page, docs_table(document)), encoding="utf-8")
        return 0
    problems = check(json.loads(EVIDENCE.read_text(encoding="utf-8")))
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
