# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Build Benchtop Lab's reference datasets: scripted-expert demonstrations of each task, doctor-checked.

    uv run python tools/reference_datasets.py build              # every task, in parallel
    uv run python tools/reference_datasets.py build pick_place   # one task
    uv run python tools/reference_datasets.py verify             # do the local datasets match the manifest?

For each task `build` records 30 successful episodes with `benchtop demo`'s recorder (state, object poses and
the `front` and `wrist` cameras at 128 × 128, as MP4) into `outputs/benchtop/reference/<task>`, labels each
episode's success from the recording log (`meta/benchtop/annotations.json`), runs the dataset doctor with
every check (`benchtop data check --video`, at least 95 to pass), and writes the dataset card, the doctor's
report and the manifest to `baselines/datasets/` (committed) and the card into the dataset (`README.md`).
Recording resumes where it stopped, so an interrupted build continues when run again.

The datasets themselves are not committed and not uploaded: publishing them on the Hugging Face Hub waits for
the owner's organisation (decision D3). Rendering dominates: on an 8-core machine without a GPU (software
OpenGL) all seven take about 1.5 hours.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from reference_card import (
    MIN_SCORE,
    DatasetFacts,
    Feature,
    ManifestEntry,
    ReferenceManifest,
    docs_table,
    manifest_entry,
    render_card,
    render_reference_report,
)

if TYPE_CHECKING:
    from benchtop_data.models import DoctorReport

__all__ = [
    "Layout",
    "Recipe",
    "annotations_for",
    "build",
    "data_digest",
    "dataset_facts",
    "main",
    "replace_table",
    "verify",
]

REPO: Final = Path(__file__).resolve().parents[1]
TASKS: Final = ("reach", "push", "pick_lift", "pick_place", "sort", "stack", "obstacle_place")
DIGEST_FEATURES: Final = ("observation.state", "observation.environment_state", "action")
MARKERS: Final = ("<!-- reference-datasets:start -->", "<!-- reference-datasets:end -->")
COMMAND: Final = "uv run python tools/reference_datasets.py build"


class BuildError(RuntimeError):
    """A reference dataset could not be built or does not meet the bar; the message says what to do next."""


@dataclass(frozen=True, slots=True)
class Recipe:
    """How every reference dataset is recorded (the published ones use the defaults).

    Attributes:
        episodes: Successful episodes per task.
        cameras: Cameras to record; empty for a state-only dataset.
        image_size: `(height, width)` of every camera, pixels.
        min_score: The doctor score each dataset must reach.
    """

    episodes: int = 30
    cameras: tuple[str, ...] = ("front", "wrist")
    image_size: tuple[int, int] = (128, 128)
    min_score: int = MIN_SCORE

    def repo_id(self, task: str) -> str:
        """The LeRobot `repo_id` stored in a task's dataset."""
        return f"local/{task}-reference"


@dataclass(frozen=True, slots=True)
class Layout:
    """Where datasets, cards and the docs page live.

    Attributes:
        datasets: Folder holding one dataset folder per task (not committed).
        cards: Folder holding one card folder per task and `manifest.json` (committed).
        tables: Pages whose reference-datasets table is rewritten from the manifest.
        root: Paths in commands, cards and the manifest are written relative to this folder.
    """

    datasets: Path
    cards: Path
    tables: tuple[Path, ...] = ()
    root: Path = REPO

    @classmethod
    def default(cls) -> Layout:
        """The repository's own layout."""
        return cls(
            datasets=REPO / "outputs/benchtop/reference",
            cards=REPO / "baselines/datasets",
            tables=(REPO / "docs/reference/reference-datasets.md", REPO / "baselines/datasets/README.md"),
        )

    def show(self, path: Path) -> str:
        """`path` as commands and cards name it: relative to `root` when inside it."""
        resolved = path.resolve()
        return (
            resolved.relative_to(self.root).as_posix()
            if resolved.is_relative_to(self.root)
            else str(resolved)
        )


def _record(task: str, root: str, recipe: Recipe) -> tuple[str, int, int, bool]:
    """Record (or resume) one task's dataset in a worker process; returns task, saved, tried, complete."""
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_lab.demo.record import DemoSettings, record_demos  # noqa: PLC0415

    settings = DemoSettings(
        task=task,
        episodes=recipe.episodes,
        cameras=recipe.cameras,
        image_size=recipe.image_size,
        repo_id=recipe.repo_id(task),
    )
    try:
        result = record_demos(settings, Path(root))
    except BenchtopError as error:  # its keyword-only fields do not cross a process boundary; ours does
        raise BuildError(f"{task}: {error}") from None
    return task, result.saved, result.tried, result.complete


def annotations_for(recording: dict[str, Any]) -> dict[str, Any]:
    """The doctor's annotations for a recording log: each saved episode's success, as the simulator judged it.

    Raises:
        BuildError: If an episode's success is missing from the log.
    """
    from benchtop_data.annotations import DatasetAnnotations, EpisodeAnnotation  # noqa: PLC0415

    episodes = []
    for index, episode in enumerate(recording["episodes"]):
        if not isinstance(episode.get("success"), bool):
            msg = f"episode {index} of {recording.get('repo_id')} has no success flag in its recording log"
            raise BuildError(msg)
        episodes.append(
            EpisodeAnnotation(
                episode_index=index, success=episode["success"], note="judged by the simulator (is_success)"
            )
        )
    labels = DatasetAnnotations(dataset=recording.get("repo_id"), episodes=tuple(episodes))
    return labels.model_dump(mode="json", exclude={"workspace"})


def data_digest(root: Path) -> str:
    """SHA-256 of the state, environment-state and action columns, as float32, episode by episode."""
    import numpy as np  # noqa: PLC0415

    from benchtop_data.dataset import load_dataset  # noqa: PLC0415

    digest = hashlib.sha256()
    for episode in sorted(load_dataset(root).episodes, key=lambda episode: episode.index):
        for name in DIGEST_FEATURES:
            if name in episode.values:
                values = np.ascontiguousarray(episode.values[name], dtype=np.float32)
                digest.update(f"{episode.index}:{name}:{values.shape}".encode())
                digest.update(values.tobytes())
    return digest.hexdigest()


def dataset_facts(task: str, root: Path, layout: Layout) -> DatasetFacts:
    """Read what a built dataset's own files say about it."""
    from benchtop_sim import TASKS as SIM_TASKS  # noqa: PLC0415
    from benchtop_sim.describe import task_summary  # noqa: PLC0415

    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    recording = json.loads((root / "meta/benchtop/recording.json").read_text(encoding="utf-8"))
    config, episodes = recording["config"], recording["episodes"]
    sim_task = SIM_TASKS[task]()
    features = tuple(
        Feature(
            name=name,
            dtype=spec["dtype"],
            shape=tuple(spec["shape"]),
            names=tuple(spec["names"]) if isinstance(spec.get("names"), list) else (),
            codec=str((spec.get("info") or {}).get("video.codec", "")),
        )
        for name, spec in info["features"].items()
    )
    routes = Counter(str(episode["route"]) for episode in episodes if episode.get("route"))
    return DatasetFacts(
        task=task,
        repo_id=recording["repo_id"],
        path=layout.show(root),
        summary=task_summary(sim_task)[0],
        stages=tuple(sim_task.stages),
        episode_limit=sim_task.episode_length,
        instructions=tuple(
            text for text, _ in Counter(episode["task"] for episode in episodes).most_common()
        ),
        seeds=tuple(int(episode["seed"]) for episode in episodes),
        tried=len(episodes) + len(recording["discarded"]),
        left_out=tuple((int(item["seed"]), str(item["outcome"])) for item in recording["discarded"]),
        frames=int(info["total_frames"]),
        fps=int(info["fps"]),
        cameras=tuple(config["cameras"]),
        image_size=(int(config["image_size"][0]), int(config["image_size"][1])),
        region=str(config["region"]),
        routes=tuple(sorted(routes.items())),
        features=features,
        data_sha256=data_digest(root),
        benchtop_sim=str(config["benchtop_sim"]),
    )


def _check_command(path: str, out: str, recipe: Recipe) -> list[str]:
    args = ["data", "check", path, "--annotations", f"{path}/meta/benchtop/annotations.json"]
    if recipe.cameras:
        args.append("--video")
    return [*args, "--min-score", str(recipe.min_score), "--out", out]


REPORT_FILES: Final = ("doctor-report.json", "doctor-report.md", "doctor-points.svg")


def _doctor(task: str, root: Path, cards: Path, layout: Layout, recipe: Recipe) -> tuple[DoctorReport, str]:
    """Run `benchtop data check` on a dataset; returns its report and the command a person would type."""
    from benchtop_data.models import DoctorReport  # noqa: PLC0415

    for name in REPORT_FILES:  # a stale report must never pass for a new one
        (cards / name).unlink(missing_ok=True)
    args = _check_command(layout.show(root), layout.show(cards), recipe)
    env = {**os.environ, "NO_COLOR": "1", "COLUMNS": "100"}
    done = subprocess.run(
        [sys.executable, "-m", "benchtop_lab", *args],
        cwd=layout.root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    report_path = cards / "doctor-report.json"
    if done.returncode == 2 or not report_path.exists():  # noqa: PLR2004  (the CLI's "could not check" code)
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-12:])
        msg = f"the doctor could not check {task} (exit {done.returncode}):\n{tail}"
        raise BuildError(msg)
    report = DoctorReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    if done.returncode != 0 or report.score is None or report.score < recipe.min_score:
        msg = (
            f"{task} scored {report.score}/100, below the reference bar of {recipe.min_score}. "
            f"Read {layout.show(cards / 'doctor-report.md')} for the findings, fix the cause and build again."
        )
        raise BuildError(msg)
    shown = [*args[: args.index("--out")]]  # the builder's --out would overwrite the committed reports
    return report, "uv run benchtop " + " ".join(shown)


def _finish(task: str, layout: Layout, recipe: Recipe) -> ManifestEntry:
    """Label, check and describe one recorded dataset; returns its manifest entry."""
    root, cards = layout.datasets / task, layout.cards / task
    recording = json.loads((root / "meta/benchtop/recording.json").read_text(encoding="utf-8"))
    labels = root / "meta/benchtop/annotations.json"
    labels.write_text(json.dumps(annotations_for(recording), indent=2) + "\n", encoding="utf-8")
    cards.mkdir(parents=True, exist_ok=True)
    for old in (cards / "README.md", root / "README.md"):  # a failed check must not leave the old card
        old.unlink(missing_ok=True)
    report, check = _doctor(task, root, cards, layout, recipe)
    (cards / "doctor-report.md").write_text(render_reference_report(report), encoding="utf-8")
    facts = dataset_facts(task, root, layout)
    build_command = f"{COMMAND} {task}"
    card = render_card(facts, report, build=build_command, check=check)
    (cards / "README.md").write_text(card, encoding="utf-8")
    shutil.copyfile(cards / "README.md", root / "README.md")
    return manifest_entry(
        facts,
        report,
        card=layout.show(cards / "README.md"),
        report_path=layout.show(cards / "doctor-report.json"),
    )


def replace_table(text: str, table: str) -> str:
    """`text` with the part between the reference-datasets markers replaced by `table`.

    Raises:
        BuildError: If the markers are missing or out of order.
    """
    start, end = MARKERS
    head, found, rest = text.partition(start)
    _, found_end, tail = rest.partition(end)
    if not found or not found_end:
        msg = f"the page has no {start} … {end} block for the table"
        raise BuildError(msg)
    return f"{head}{start}\n{table}{end}{tail}"


def _manifest_path(layout: Layout) -> Path:
    return layout.cards / "manifest.json"


def _write_manifest(entries: list[ManifestEntry], layout: Layout) -> ReferenceManifest:
    path = _manifest_path(layout)
    kept: dict[str, ManifestEntry] = {}
    if path.exists():
        kept = {
            entry.task: entry for entry in ReferenceManifest.model_validate_json(path.read_text()).datasets
        }
    kept.update({entry.task: entry for entry in entries})
    order = {task: index for index, task in enumerate(TASKS)}
    datasets = tuple(sorted(kept.values(), key=lambda entry: (order.get(entry.task, len(order)), entry.task)))
    manifest = ReferenceManifest(command=COMMAND, datasets=datasets)
    path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    table = docs_table(manifest)
    for page in layout.tables:
        page.write_text(replace_table(page.read_text(encoding="utf-8"), table), encoding="utf-8")
    return manifest


def build(
    tasks: tuple[str, ...], layout: Layout, recipe: Recipe = Recipe(), *, jobs: int = 1
) -> ReferenceManifest:
    """Record, label, check and describe each task's reference dataset, then update the manifest and tables.

    Raises:
        BuildError: If a recording runs out of seeds or a dataset scores below the bar.
    """
    layout.datasets.mkdir(parents=True, exist_ok=True)
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks)), mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(_record, task, str(layout.datasets / task), recipe) for task in tasks]
            outcomes = [future.result() for future in futures]
    else:
        outcomes = [_record(task, str(layout.datasets / task), recipe) for task in tasks]
    incomplete = []
    for task, saved, tried, complete in outcomes:
        print(f"{task}: recorded {saved} episodes from {tried} seeds", flush=True)
        if not complete:
            incomplete.append(
                f"{task}: only {saved} of {recipe.episodes} episodes succeeded in {tried} seeds"
            )
    entries = []
    for task, *_, complete in outcomes:
        if complete:
            entry = _finish(task, layout, recipe)
            print(f"{task}: doctor score {entry.score}/100 → {entry.card}", flush=True)
            entries.append(entry)
    manifest = _write_manifest(entries, layout)
    if incomplete:  # the complete ones are described first, so a long build is not lost to one task
        raise BuildError("; ".join(incomplete))
    return manifest


def verify(tasks: tuple[str, ...], layout: Layout) -> list[str]:
    """Compare each local dataset's data digest with the manifest; returns one problem per mismatch.

    Raises:
        BuildError: If there is no manifest.
    """
    path = _manifest_path(layout)
    if not path.exists():
        msg = f"there is no manifest at {layout.show(path)}; run: {COMMAND}"
        raise BuildError(msg)
    manifest = ReferenceManifest.model_validate_json(path.read_text(encoding="utf-8"))
    entries = {entry.task: entry for entry in manifest.datasets}
    problems = []
    for task in tasks:
        root = layout.datasets / task
        if task not in entries:
            problems.append(f"{task}: not in the manifest")
        elif not (root / "meta/info.json").exists():
            problems.append(f"{task}: no dataset at {layout.show(root)}; run: {COMMAND} {task}")
        elif (digest := data_digest(root)) != entries[task].data_sha256:
            problems.append(f"{task}: data digest {digest[:12]}… differs from the manifest's")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the exit code (0 done, 1 a dataset failed, 2 bad arguments)."""
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument(
        "tasks", nargs="*", metavar="TASK", help=f"tasks (default: all of {', '.join(TASKS)})"
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="tasks recorded at once")
    args = parser.parse_args(argv)
    unknown = sorted(set(args.tasks) - set(TASKS))
    if unknown:
        parser.error(f"unknown task {', '.join(unknown)}; choose from {', '.join(TASKS)}")
    tasks = tuple(args.tasks) or TASKS
    layout = Layout.default()
    try:
        if args.action == "verify":
            problems = verify(tasks, layout)
            print("\n".join(problems) if problems else f"✓ {len(tasks)} datasets match the manifest")
            return 1 if problems else 0
        manifest = build(tasks, layout, jobs=max(1, args.jobs))
    except (BuildError, BenchtopError) as error:
        print(f"✕ {error}", file=sys.stderr)
        return 1
    scores = ", ".join(f"{entry.task} {entry.score}" for entry in manifest.datasets)
    print(f"✓ Manifest {layout.show(_manifest_path(layout))}: {scores}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
