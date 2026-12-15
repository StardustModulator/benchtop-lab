# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Fresh-machine run: install as the docs say, time the quickstart, then do P0→P3 end to end (S63, ADR-068).

    uv run --no-project --python 3.12 tools/fresh_machine.py --record DIR [--source REPO --workdir DIR]
        [--allow-no-render]

It is what a learner does on a machine that has never seen Benchtop Lab, without a person at the keyboard:

1. **setup** (downloads; not timed against the budget): `git clone` (with `--source`) and the exact
   `uv sync` of `docs/start/install.md`;
2. **quickstart** (budget: 10 minutes): `benchtop --version`, `benchtop doctor`, and the first graded result,
   the built-in scripted expert graded on P1's practice exam with a report card (`QUICKSTART`);
3. **projects**: the end-to-end test of each of P0–P3, which runs the lesson's own commands and grades the
   reference hand-in (`PROJECTS`).

Every later command runs with `UV_NO_SYNC=1`, as install.md tells learners to export. The driver itself uses
only the standard library, because it runs before anything is installed. It writes `fresh-machine.json` (each
step's command, status and wall-clock seconds) and `fresh-machine.md` (a summary table for CI) to `--record`,
with every step's output in `logs/`. Exit status 0 when every step that ran passed and the quickstart fit the
budget, 1 otherwise.

`--allow-no-render` is for machines with no offscreen OpenGL at all (GitHub's macOS VMs give CGL no pixel
format). If the doctor's only failing required check is offscreen rendering, the run goes on state-only and
skips the steps that film or record cameras (P0), saying so in the record. A learner's Mac renders.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

Phase = Literal["setup", "quickstart", "projects"]
Status = Literal["passed", "failed", "timed out", "skipped"]

SCHEMA_VERSION: Final = 1
BUDGET_S: Final = 600.0
"""PLAN §17: under 10 minutes from a fresh machine to the first graded result, downloads excluded."""

INSTALL: Final = ("uv", "sync", "--all-packages", "--all-groups", "--extra", "cpu")
"""docs/start/install.md's install command, word for word (tests/test_fresh_machine.py checks)."""
DOCTOR: Final = ("uv", "run", "benchtop", "doctor", "--json")
QUICKSTART_OUT: Final = "outputs/quickstart"
QUICKSTART: Final = (
    "uv",
    "run",
    "benchtop",
    "grade",
    "projects/p1_kinematics/practice.yaml",
    "-p",
    "expert",
    "--suites",
    "nominal",
    "--no-videos",
    "--out",
    QUICKSTART_OUT,
)
"""The first graded result: install.md's quickstart command, word for word."""
RENDER_CHECK: Final = "mujoco-render"
PYTEST: Final = ("uv", "run", "pytest", "-q", "--no-header", "-p", "no:cacheprovider", "-m", "slow")


@dataclass(frozen=True)
class ProjectRun:
    """One project's end-to-end test: the lesson's commands, graded."""

    project: str
    title: str
    tests: tuple[str, ...]
    needs_render: bool
    timeout_s: float


PROJECTS: Final = (
    ProjectRun(
        "p0",
        "P0 keyboard teleop, tour, replay and quiz, graded Distinction",
        ("projects/p0_setup/tests/test_p0_end_to_end.py",),
        needs_render=True,  # records both cameras, and P0's checker counts doctor failures
        timeout_s=1800,
    ),
    ProjectRun(
        "p1",
        "P1 the solution's checks and recorded Distinction, re-measured",
        (
            "projects/p1_kinematics/tests/test_p1_starter.py::test_the_solutions_checks_json_is_what_the_checker_measures",
            "projects/p1_kinematics/tests/test_p1_starter.py::test_the_recorded_distinction_reproduces",
        ),
        needs_render=False,
        timeout_s=1800,
    ),
    ProjectRun(
        "p2",
        "P2 expert and keyboard demonstrations, trimmed, graded Distinction",
        ("projects/p2_demonstrations/tests/test_p2_end_to_end.py",),
        needs_render=False,
        timeout_s=1800,
    ),
    ProjectRun(
        "p3",
        "P3 scaling experiment: record, train, grade, graded Distinction",
        ("projects/p3_first_policy/tests/test_p3_end_to_end.py",),
        needs_render=False,
        timeout_s=2700,
    ),
)


@dataclass(frozen=True)
class Step:
    """One command of the run."""

    id: str
    title: str
    phase: Phase
    argv: tuple[str, ...]
    timeout_s: float
    needs_render: bool = False
    synced: bool = True
    """Runs after `uv sync`, so with `UV_NO_SYNC=1` (install.md's `export`)."""


@dataclass
class StepResult:
    """What happened to one step."""

    id: str
    title: str
    phase: Phase
    command: str
    status: Status
    seconds: float
    returncode: int | None = None
    note: str = ""


@dataclass
class Record:
    """The whole run, written to `fresh-machine.json`."""

    started_at_utc: str
    machine: dict[str, str | int]
    render: bool = True
    steps: list[StepResult] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    budget_seconds: float = BUDGET_S

    @property
    def quickstart_seconds(self) -> float:
        return sum(s.seconds for s in self.steps if s.phase == "quickstart")

    @property
    def quickstart_done(self) -> bool:
        quick = [s for s in self.steps if s.phase == "quickstart"]
        return bool(quick) and all(s.status == "passed" for s in quick)

    @property
    def ok(self) -> bool:
        return self.within_budget and all(s.status in ("passed", "skipped") for s in self.steps)

    @property
    def within_budget(self) -> bool:
        return self.quickstart_done and self.quickstart_seconds <= self.budget_seconds

    def to_json(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "started_at_utc": self.started_at_utc,
            "machine": self.machine,
            "render": self.render,
            "budget_seconds": self.budget_seconds,
            "quickstart_seconds": round(self.quickstart_seconds, 1),
            "within_budget": self.within_budget,
            "ok": self.ok,
            "steps": [asdict(s) for s in self.steps],
        }


def plan(*, clone: bool) -> list[Step]:
    """Every step of the run, in order. `clone` adds the `git clone` that starts a run from `--source`."""
    steps: list[Step] = []
    if clone:
        steps.append(Step("clone", "Clone the repository", "setup", (), 900, synced=False))
    steps += [
        Step("install", "Install the locked environment (CPU PyTorch)", "setup", INSTALL, 2700, synced=False),
        Step("version", "benchtop --version", "quickstart", ("uv", "run", "benchtop", "--version"), 300),
        Step("doctor", "benchtop doctor", "quickstart", DOCTOR, 300),
        Step(
            "first-grade", "First graded result: P1 practice exam, report card", "quickstart", QUICKSTART, 600
        ),
    ]
    steps += [
        Step(p.project, p.title, "projects", (*PYTEST, *p.tests), p.timeout_s, needs_render=p.needs_render)
        for p in PROJECTS
    ]
    return steps


def doctor_verdict(report: Mapping[str, object], *, allow_no_render: bool) -> tuple[bool, bool, str]:
    """Read `benchtop doctor --json`: (passed, renders, note).

    Every required check must pass; with `allow_no_render` the offscreen-rendering check alone may fail, and
    the run continues without rendering.
    """
    results = report.get("results")
    if not isinstance(results, list):
        return False, False, "doctor --json has no results list"
    failing = [
        str(r.get("id"))
        for r in results
        if isinstance(r, dict) and r.get("required") and r.get("status") not in ("pass", "warn")
    ]
    if not failing:
        return True, True, ""
    if allow_no_render and failing == [RENDER_CHECK]:
        return True, False, "offscreen rendering unavailable on this machine: continuing state-only"
    return False, RENDER_CHECK not in failing, "required checks failed: " + ", ".join(failing)


def grade_level(results_json: Path) -> str | None:
    """The grade level in a grader `results.json` (`pass`, `merit`, ...), or None if there is none."""
    try:
        data = json.loads(results_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    grade = data.get("grade") if isinstance(data, dict) else None
    level = grade.get("level") if isinstance(grade, dict) else None
    return level if isinstance(level, str) else None


def run_command(
    argv: Sequence[str], cwd: Path, env: Mapping[str, str], timeout_s: float, log: Path
) -> tuple[int | None, float]:
    """Run one command with its output in `log`: (exit status or None on timeout, wall-clock seconds).

    The command runs in its own process group, so a timeout stops everything it started (`uv run` cannot
    pass a kill on to pytest, its workers or a teleop on a pseudo-terminal), not just the first process.
    """
    start = time.monotonic()
    with log.open("w", encoding="utf-8") as out:
        try:
            proc = subprocess.Popen(
                list(argv),
                cwd=cwd,
                env=dict(env),
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:  # the program is missing: say so in the log
            out.write(f"{argv[0]}: {error}\n")
            return 127, time.monotonic() - start
        try:
            code = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return None, time.monotonic() - start
    return code, time.monotonic() - start


def machine() -> dict[str, str | int]:
    """Where the run happened (no user names, host names or paths)."""
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpus": os.cpu_count() or 0,
        "driver_python": platform.python_version(),
        "mujoco_gl": os.environ.get("MUJOCO_GL", ""),
    }


def execute(
    *,
    workdir: Path,
    record_dir: Path,
    source: str | None = None,
    allow_no_render: bool = False,
    runner: Callable[[Sequence[str], Path, Mapping[str, str], float, Path], tuple[int | None, float]]
    | None = None,
    say: Callable[[str], None] = print,
) -> Record:
    """Run the plan in `workdir` and return the record (also written to `record_dir`).

    `runner` runs one command (default `run_command`); `say` reports each finished step.
    """
    runner = runner or run_command
    logs = record_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    record = Record(started_at_utc=datetime.now(UTC).isoformat(timespec="seconds"), machine=machine())
    # The steps before `uv sync` see the machine as it is; the ones after it add install.md's export.
    base_env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_NO_SYNC")}
    stop = ""
    for step in plan(clone=source is not None):
        argv = (
            ("git", "clone", "--depth", "1", source, str(workdir))
            if step.id == "clone" and source
            else step.argv
        )
        cwd = workdir.parent if step.id == "clone" else workdir
        result = StepResult(step.id, step.title, step.phase, " ".join(argv), "skipped", 0.0)
        record.steps.append(result)
        if stop:
            result.note = stop
        elif step.needs_render and not record.render:
            result.note = "needs offscreen rendering, which this machine lacks"
        else:
            env = {**base_env, "UV_NO_SYNC": "1"} if step.synced else base_env
            cwd.mkdir(parents=True, exist_ok=True)
            code, seconds = runner(argv, cwd, env, step.timeout_s, logs / f"{step.id}.log")
            result.returncode, result.seconds = code, round(seconds, 1)
            result.status = "timed out" if code is None else "passed" if code == 0 else "failed"
            if step.id == "doctor":
                _judge_doctor(result, record, logs / "doctor.log", allow_no_render=allow_no_render)
            elif step.id == "first-grade" and result.status == "passed":
                level = grade_level(workdir / QUICKSTART_OUT / "results.json")
                if level != "pass":
                    result.status, result.note = "failed", f"expected grade pass, got {level}"
            if result.status != "passed" and step.phase != "projects":
                stop = f"not run: step {step.id} {result.status}"
        say(_line(result))
        write(
            record, record_dir
        )  # after every step: a run killed by the CI time limit still leaves its record
    write(record, record_dir)
    return record


def _judge_doctor(result: StepResult, record: Record, log: Path, *, allow_no_render: bool) -> None:
    # The doctor exits 1 when a required check fails, so its verdict comes from the JSON, not the status.
    timed_out = result.status == "timed out"
    report = doctor_report(log.read_text(encoding="utf-8") if log.is_file() else "")
    if report is None:
        result.note = "no JSON report from benchtop doctor --json"
        result.status = "timed out" if timed_out else "failed"
        return
    passed, renders, note = doctor_verdict(report, allow_no_render=allow_no_render)
    record.render = renders
    result.note = note
    if timed_out:
        return
    if passed and renders and result.returncode != 0:  # a clean report, yet the doctor crashed
        result.status, result.note = "failed", f"benchtop doctor exited {result.returncode}"
    else:
        result.status = "passed" if passed else "failed"


def doctor_report(text: str) -> dict[str, object] | None:
    """The `benchtop doctor --json` report inside a log that may also hold other output before or after it."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            report, _ = decoder.raw_decode(text, start)
        except ValueError:
            report = None
        if isinstance(report, dict) and "results" in report:
            return report
        start = text.find("{", start + 1)
    return None


def _line(result: StepResult) -> str:
    note = f"  ({result.note})" if result.note else ""
    return f"{result.status:<9} {result.seconds:>7.1f} s  {result.phase:<10} {result.title}{note}"


def summary(record: Record) -> str:
    """A Markdown summary of the run (GitHub's job summary shows it)."""
    m = record.machine
    verdict = "passed" if record.ok else "FAILED"
    lines = [
        f"## Fresh-machine run: {verdict}",
        "",
        f"{m['system']} {m['machine']}, {m['cpus']} CPUs; started {record.started_at_utc}; "
        f"rendering {'available' if record.render else 'unavailable (state-only run)'}.",
        "",
        f"**Quickstart to first graded result: {record.quickstart_seconds:.0f} s** "
        f"(budget {record.budget_seconds:.0f} s, downloads excluded): "
        f"{_budget_verdict(record)}.",
        "",
        "| Phase | Step | Status | Seconds | Note |",
        "| --- | --- | --- | ---: | --- |",
    ]
    lines += [
        f"| {s.phase} | {s.title} | {s.status} | {s.seconds:.1f} | {s.note.replace('|', '/')} |"
        for s in record.steps
    ]
    return "\n".join(lines) + "\n"


def _budget_verdict(record: Record) -> str:
    if not record.quickstart_done:
        return "not reached (a step before it did not pass)"
    return "within budget" if record.within_budget else "NOT within budget"


def write(record: Record, record_dir: Path) -> None:
    """Write `fresh-machine.json` and `fresh-machine.md` to `record_dir`."""
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / "fresh-machine.json").write_text(json.dumps(record.to_json(), indent=2) + "\n", "utf-8")
    (record_dir / "fresh-machine.md").write_text(summary(record), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--record", type=Path, required=True, help="folder for the record and the logs")
    parser.add_argument("--source", help="repository to clone first (a path or URL); default: use --workdir")
    parser.add_argument("--workdir", type=Path, default=Path.cwd(), help="the clone (default: here)")
    parser.add_argument(
        "--allow-no-render",
        action="store_true",
        help="go on state-only if offscreen rendering is all that fails",
    )
    args = parser.parse_args(argv)
    workdir = args.workdir.resolve()
    if args.source is None and not (workdir / "uv.lock").is_file():
        parser.error(f"{workdir} is not a Benchtop Lab clone (no uv.lock); pass --workdir or --source")
    if args.source is not None and workdir.exists() and any(workdir.iterdir()):
        parser.error(
            f"{workdir} is not empty; a fresh-machine run clones into a new folder: pass --workdir NEW_FOLDER"
        )
    record = execute(
        workdir=workdir,
        record_dir=args.record.resolve(),
        source=args.source,
        allow_no_render=args.allow_no_render,
    )
    print(summary(record))
    return 0 if record.ok else 1


if __name__ == "__main__":
    sys.exit(main())
