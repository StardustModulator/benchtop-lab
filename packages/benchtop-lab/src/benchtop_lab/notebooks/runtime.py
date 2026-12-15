# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What a GPU notebook needs around the commands: where it runs, running a step, and the run's record.

The notebooks run each step as a child process (`benchtop demo`, `lerobot-edit-dataset`, `lerobot-train`,
`benchtop grade`) so that a crash shows the tool's own message and a learner can copy any step into a
terminal.
`run_step` streams the child's output into the notebook and a log file, times it, and samples the GPU's memory
with `nvidia-smi` while it runs: the peak is the measured answer to "does it fit in 16 GB" (ADR-050).
`write_record` saves `notebook-run.json`, which with an exam measurement is the evidence that calibrates a
GPU threshold (ADR-051).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, Self

from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from benchtop_core.compat import AcceleratorInfo, MixedPrecision
    from benchtop_lab.notebooks.recipes import RunPlan

__all__ = [
    "RECORD_VERSION",
    "Platform",
    "StepResult",
    "bundle_checkpoints",
    "default_root",
    "detect_platform",
    "dry_run_requested",
    "gpu_memory_used_mib",
    "grade_summary",
    "run_step",
    "spec_rows",
    "write_record",
]

Platform = Literal["kaggle", "colab", "local"]
RECORD_VERSION: Final = 1
_TAIL_LINES: Final = 25
_TRUE: Final = frozenset({"1", "true", "yes", "on"})


def detect_platform(environ: Mapping[str, str]) -> Platform:
    """Which notebook service this is, from the environment variables each one sets.

    Kaggle sets `KAGGLE_KERNEL_RUN_TYPE` in every notebook session; Colab sets `COLAB_RELEASE_TAG`.

    Examples:
        >>> detect_platform({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"})
        'kaggle'
        >>> detect_platform({})
        'local'
    """
    if environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if environ.get("COLAB_RELEASE_TAG") or environ.get("COLAB_GPU"):
        return "colab"
    return "local"


def dry_run_requested(environ: Mapping[str, str]) -> bool:
    """Whether `BENCHTOP_DRY_RUN` asks for the tiny CPU run (CI sets it to `1`)."""
    return environ.get("BENCHTOP_DRY_RUN", "").strip().lower() in _TRUE


def default_root(platform: Platform, recipe: str) -> Path:
    """Where a run writes: Kaggle's saved output folder, Colab's `/content`, or `outputs/` locally.

    Kaggle keeps `/kaggle/working` as the notebook's output when the session ends; Colab's
    `/content` disappears with the runtime, so the notebook's last cell zips the record for download.
    """
    base = {
        "kaggle": Path("/kaggle/working"),
        "colab": Path("/content"),
        "local": Path("outputs/benchtop/notebooks"),
    }[platform]
    return base / recipe


def gpu_memory_used_mib(runner: Callable[..., Any] = subprocess.run) -> int | None:
    """Memory in use on the busiest NVIDIA GPU, in MiB, from `nvidia-smi`; `None` without one.

    Args:
        runner: `subprocess.run` (tests pass a fake).
    """
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        done = runner(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    values = [int(part) for part in str(done.stdout).split() if part.strip().isdigit()]
    return max(values) if done.returncode == 0 and values else None


@dataclass(frozen=True)
class StepResult:
    """One finished step.

    Attributes:
        name: `record`, `strip`, `train` or `grade`.
        command: The command as a person would type it.
        seconds: Wall time.
        peak_gpu_mib: Highest GPU memory in use while it ran (sampled every few seconds), or `None` without
            an NVIDIA GPU.
        log: The step's full output.
    """

    name: str
    command: str
    seconds: float
    peak_gpu_mib: int | None
    log: str


class _Sampler:
    """Polls a memory probe on a thread and keeps the highest value."""

    def __init__(self, probe: Callable[[], int | None], every: float) -> None:
        self.peak: int | None = None
        self._probe, self._every = probe, every
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while True:
            value = self._probe()
            if value is not None:
                self.peak = value if self.peak is None else max(self.peak, value)
            if self._stop.wait(self._every):
                return

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


def _stop(child: subprocess.Popen[str], grace: float = 10.0) -> None:
    """Terminate `child`, then kill it if it is still running after `grace` seconds."""
    child.terminate()
    try:
        child.wait(grace)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def run_step(
    name: str,
    argv: tuple[str, ...],
    *,
    log_dir: Path,
    display: str,
    echo: Callable[[str], None] = print,
    env: Mapping[str, str] | None = None,
    probe: Callable[[], int | None] = gpu_memory_used_mib,
    sample_every: float = 2.0,
) -> StepResult:
    """Run `python argv...` (`-m module ...`), streaming its output, and time it.

    Args:
        name: The step's name; its log is `log_dir/<name>.log`.
        argv: Arguments after the interpreter.
        log_dir: Folder for the log (created).
        display: The command as a person would type it (shown and recorded).
        echo: Where each output line goes (the notebook's output).
        env: Extra environment variables for the child.
        probe: GPU memory probe (tests pass a fake).
        sample_every: Seconds between memory samples.

    Returns:
        The step's result.

    Raises:
        BenchtopError: If the command fails; the message carries its last lines and the log's path.
        KeyboardInterrupt: If the cell is interrupted; the command is stopped first (terminated, then killed
            after 10 s), so an interrupted training run never keeps holding the GPU.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{name}.log"
    tail: deque[str] = deque(maxlen=_TAIL_LINES)
    echo(f"$ {display}")
    started = time.monotonic()
    with (
        _Sampler(probe, sample_every) as sampler,
        log.open("w", encoding="utf-8") as sink,
        subprocess.Popen(
            [sys.executable, *argv],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env={**os.environ, **(env or {})},
        ) as child,
    ):
        assert child.stdout is not None  # noqa: S101  (PIPE above)
        try:
            for line in child.stdout:
                sink.write(line)
                tail.append(line.rstrip("\n"))
                echo(line.rstrip("\n"))
            code = child.wait()
        except BaseException:
            # An interrupted cell (the notebook's stop button) must not leave training holding the GPU.
            _stop(child)
            raise
    seconds = round(time.monotonic() - started, 1)
    if code != 0:
        last = "\n".join(tail)
        raise BenchtopError(
            f"The {name} step failed (exit status {code}) after {seconds:.0f} s.",
            cause=f"its last lines were:\n{last}",
            fix=f"Read the whole log in {log}, fix the cause, then run this cell again.",
        )
    return StepResult(name, display, seconds, sampler.peak, str(log))


def grade_summary(grade_dir: Path) -> dict[str, Any]:
    """The practice grade's outcome per suite, from `benchtop grade`'s `results.json`.

    Returns:
        `{"grade": ..., "suites": {suite: {episodes, successes, rate, lb95, failure_categories}}, "official",
        "rubric_sha256", "seed_list_sha256", "exam_salt"}`: the grade with every criterion's observed value,
        and what proves which rubric and seeds were graded.

    Raises:
        BenchtopError: If the grade wrote no `results.json`.
    """
    path = grade_dir / "results.json"
    if not path.is_file():
        raise BenchtopError(
            f"No grading results in {grade_dir}.",
            cause="the grade step did not finish, or wrote somewhere else.",
            fix="Run the grade cell again and read its output.",
        )
    results = json.loads(path.read_text(encoding="utf-8"))
    suites: dict[str, Any] = {}
    for policy in results["policies"]:
        for suite in policy["suites"]:
            suites[suite["suite_id"]] = {
                "episodes": suite["n"],
                "successes": suite["successes"],
                "rate": suite["rate"],
                "lb95": round(suite["lb95"], 4),
                "failure_categories": dict(sorted(suite["taxonomy_counts"].items())),
            }
    return {
        "grade": results.get("grade"),
        "suites": suites,
        "official": results.get("official"),
        "rubric_sha256": results.get("rubric_sha256"),
        "seed_list_sha256": results.get("seed_list_sha256"),
        "exam_salt": results.get("exam_salt"),
    }


@dataclass
class _Record:
    schema_version: int
    recipe: str
    dry_run: bool
    platform: str
    created: str
    accelerator: dict[str, Any]
    precision: str
    commands: dict[str, str]
    steps: list[dict[str, Any]]
    peak_gpu_mib: int | None
    grade: dict[str, Any] | None = None
    versions: dict[str, str] = field(default_factory=dict)
    exam: dict[str, Any] | None = None


def write_record(
    path: Path,
    plan: RunPlan,
    *,
    platform: Platform,
    accelerator: AcceleratorInfo,
    precision: MixedPrecision,
    steps: list[StepResult],
    grade: dict[str, Any] | None,
    versions: Mapping[str, str],
    exam: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Write `notebook-run.json` (format v1): what ran, where, how long, the GPU peak and the grade.

    `exam` is the optional reference measurement on exam seeds (`grade_summary` of its folder, ADR-051);
    `None` when the notebook ran with `MEASURE = False`.

    Returns:
        The record as written.
    """
    peaks = [step.peak_gpu_mib for step in steps if step.peak_gpu_mib is not None]
    record = _Record(
        schema_version=RECORD_VERSION,
        recipe=plan.recipe.name,
        dry_run=plan.dry_run,
        platform=platform,
        created=(now or datetime.now(UTC)).isoformat(timespec="seconds"),
        accelerator={**asdict(accelerator), "bf16_native": accelerator.bf16_native},
        precision=precision,
        commands={step.name: step.command for step in steps},
        steps=[
            {"name": step.name, "seconds": step.seconds, "peak_gpu_mib": step.peak_gpu_mib} for step in steps
        ],
        peak_gpu_mib=max(peaks) if peaks else None,
        grade=grade,
        versions=dict(versions),
        exam=exam,
    )
    text = json.dumps(asdict(record), indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    document: dict[str, Any] = json.loads(text)
    return document


def bundle_checkpoints(plan: RunPlan, *, comparison: bool = True) -> Path:
    """Pack the run's trained checkpoints into `plan.bundle`, one folder per policy id the rubric grades.

    The zip's top-level folders are the project's policy ids (P5: `diffusion/` and `act/`), each holding its
    `pretrained_model/` files, so unzipping it into the project's `outputs/` folder is the whole hand-in
    step. The weights are stored uncompressed (they do not compress, and zipping a gigabyte twice over is
    slow); the zip is written next to its final name and renamed, and removed if writing fails, so a failed
    or interrupted cell leaves no half bundle. The notebook bundles the primary policy with its record
    (`comparison=False`), and again with the comparison once that has finished (ADR-064).

    Args:
        plan: The run's plan.
        comparison: Include the comparison policy's checkpoint (if the plan trains one).

    Returns:
        The bundle's path.

    Raises:
        BenchtopError: If the recipe hands in nothing, or a checkpoint is missing.
    """
    checkpoints = dict(plan.hand_in)
    if not comparison and plan.recipe.comparison is not None:
        checkpoints.pop(plan.recipe.comparison.policy_id, None)
    if plan.bundle is None or not checkpoints:
        raise BenchtopError(
            f"Recipe {plan.recipe.name} has no hand-in bundle.",
            cause="only a recipe with a `hand_in` policy id (P4's, P5's) packs its checkpoints for a "
            "project.",
            fix="Download the checkpoint folder from the run's train/checkpoints/last/ instead.",
        )
    for policy_id, checkpoint in checkpoints.items():
        if not (checkpoint / "config.json").is_file():
            raise BenchtopError(
                f"The {policy_id} checkpoint is missing: {checkpoint} has no config.json.",
                cause="its training step did not finish (see its log under the run's logs/ folder).",
                fix="Set ROOT to a new folder and run all cells again (COMPARE = False trains the primary "
                "policy only, enough for Pass and Merit).",
            )
    partial = plan.bundle.with_name(plan.bundle.name + ".partial")
    try:
        with zipfile.ZipFile(partial, "w") as bundle:
            for policy_id, checkpoint in checkpoints.items():
                for path in sorted(checkpoint.rglob("*")):
                    if path.is_file():
                        stored = path.suffix == ".safetensors"
                        bundle.write(
                            path,
                            f"{policy_id}/{path.relative_to(checkpoint).as_posix()}",
                            compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED,
                        )
        partial.replace(plan.bundle)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return plan.bundle


def spec_rows(rows: list[tuple[str, str]]) -> str:
    """Label/value rows aligned on the labels, the notebooks' summary style.

    Examples:
        >>> print(spec_rows([("Device", "Tesla T4"), ("Precision", "fp16")]))
        Device     Tesla T4
        Precision  fp16
    """
    width = max((len(label) for label, _ in rows), default=0)
    return "\n".join(f"{label.ljust(width)}  {value}" for label, value in rows)
