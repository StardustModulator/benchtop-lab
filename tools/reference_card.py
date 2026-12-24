# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What a reference dataset is, written down: its card (the dataset's `README.md`) and its manifest entry.

Everything here is a pure function of `DatasetFacts` (gathered by `reference_datasets.py` from the dataset's
own files) and the dataset doctor's report, so the cards in `baselines/datasets/` can be checked against the
manifest without the datasets themselves. The card carries Hugging Face front matter (licence, task category,
tags, the parquet files), ready for the day a Hub organisation exists (decision D3); until then the datasets
are built locally and nothing is uploaded.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from benchtop_data.models import DoctorReport

__all__ = [
    "MIN_SCORE",
    "NBSP",
    "DatasetFacts",
    "Feature",
    "ManifestEntry",
    "ReferenceManifest",
    "docs_table",
    "manifest_entry",
    "render_card",
    "render_reference_report",
    "size_category",
]

MIN_SCORE: Final = 95
"""Every reference dataset must score at least this in the dataset doctor (MILESTONES S36)."""

NBSP: Final = "\N{NO-BREAK SPACE}"
"""Non-breaking space, between a number and its unit."""

REPOSITORY: Final = "https://github.com/StardustModulator/benchtop-lab"
DOCTOR_PAGE: Final = f"{REPOSITORY}/blob/main/docs/reference/dataset-doctor.md"
FOUND_PAGE: Final = f"{REPOSITORY}/blob/main/docs/reference/reference-datasets.md#what-the-doctor-found"

_TAGS: Final = ("LeRobot", "so101", "so_follower", "benchtop-lab", "simulation", "mujoco", "scripted-expert")


@dataclass(frozen=True, slots=True)
class Feature:
    """One column of the dataset, as `meta/info.json` declares it.

    Attributes:
        name: The feature key, e.g. `observation.state`.
        dtype: `float32`, `int64`, `video`, `image`, ….
        shape: Its shape per frame.
        names: Component names (joint and object-pose names), or empty.
        codec: Video codec for camera features stored as video, else empty.
    """

    name: str
    dtype: str
    shape: tuple[int, ...]
    names: tuple[str, ...] = ()
    codec: str = ""


@dataclass(frozen=True, slots=True)
class DatasetFacts:
    """What the dataset's own files say about it.

    Attributes:
        task: Task name, e.g. `pick_place`.
        repo_id: LeRobot `repo_id` stored in the dataset.
        path: The dataset folder, as the build command names it.
        summary: One-sentence description of the task.
        stages: The task's stages, in order.
        episode_limit: Steps before an episode times out.
        instructions: The distinct task instructions, most used first.
        seeds: The `train` seed of every saved episode, in episode order.
        tried: Seeds tried in total (saved plus left out).
        left_out: `(seed, outcome)` of every seed that was tried but not saved.
        frames: Frames in the dataset.
        fps: Frames per second.
        cameras: Camera names, in order.
        image_size: `(height, width)` of every camera, pixels.
        region: Workspace region the episodes start in.
        routes: For tasks with two routes, how many episodes took each; else empty.
        features: Every feature, in `meta/info.json` order.
        data_sha256: Digest of the state, environment state and action columns (float32, episode order).
        benchtop_sim: The simulator version that recorded it.
    """

    task: str
    repo_id: str
    path: str
    summary: str
    stages: tuple[str, ...]
    episode_limit: int
    instructions: tuple[str, ...]
    seeds: tuple[int, ...]
    tried: int
    left_out: tuple[tuple[int, str], ...]
    frames: int
    fps: int
    cameras: tuple[str, ...]
    image_size: tuple[int, int]
    region: str
    routes: tuple[tuple[str, int], ...]
    features: tuple[Feature, ...]
    data_sha256: str
    benchtop_sim: str

    @property
    def episodes(self) -> int:
        """Number of saved episodes."""
        return len(self.seeds)

    @property
    def minutes(self) -> float:
        """Recorded time, minutes."""
        return self.frames / self.fps / 60


class ManifestEntry(BaseModel):
    """One reference dataset in `baselines/datasets/manifest.json`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task: str
    repo_id: str
    path: str = Field(description="Dataset folder, relative to the repository root")
    card: str = Field(description="The dataset card, relative to the repository root")
    report: str = Field(description="The doctor's JSON report, relative to the repository root")
    episodes: int = Field(ge=1)
    frames: int = Field(ge=1)
    fps: int = Field(ge=1)
    seeds: tuple[int, int] = Field(description="First and last train seed tried")
    left_out: int = Field(ge=0, description="Seeds tried but not saved (the expert did not succeed)")
    cameras: tuple[str, ...]
    image_size: tuple[int, int]
    score: int = Field(ge=0, le=100)
    errors: int = Field(ge=0)
    warnings: int = Field(ge=0)
    infos: int = Field(ge=0)
    data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    benchtop_sim: str


class ReferenceManifest(BaseModel):
    """Every reference dataset, as built by `tools/reference_datasets.py`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    license: str = "CC-BY-4.0"
    min_score: int = MIN_SCORE
    command: str
    datasets: tuple[ManifestEntry, ...]


def size_category(frames: int) -> str:
    """The Hugging Face `size_categories` bucket for a number of frames (rows)."""
    for limit, label in ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K")):
        if frames < limit:
            return label
    return "100K<n<1M"


def manifest_entry(
    facts: DatasetFacts, report: DoctorReport, *, card: str, report_path: str
) -> ManifestEntry:
    """The manifest's line for one dataset.

    Raises:
        ValueError: If the doctor gave no score (no check ran).
    """
    if report.score is None:
        msg = f"the doctor gave {facts.task} no score: no check ran"
        raise ValueError(msg)
    counts = Counter(finding.severity.value for finding in report.findings)
    first = min(facts.seeds + tuple(seed for seed, _ in facts.left_out))
    return ManifestEntry(
        task=facts.task,
        repo_id=facts.repo_id,
        path=facts.path,
        card=card,
        report=report_path,
        episodes=facts.episodes,
        frames=facts.frames,
        fps=facts.fps,
        seeds=(first, first + facts.tried - 1),
        left_out=len(facts.left_out),
        cameras=facts.cameras,
        image_size=facts.image_size,
        score=report.score,
        errors=counts["error"],
        warnings=counts["warning"],
        infos=counts["info"],
        data_sha256=facts.data_sha256,
        benchtop_sim=facts.benchtop_sim,
    )


def _front_matter(facts: DatasetFacts) -> str:
    tags = "".join(f"  - {tag}\n" for tag in (*_TAGS, facts.task))
    return (
        "---\n"
        "license: cc-by-4.0\n"
        f"pretty_name: Benchtop Lab reference demonstrations, {facts.task} (SO-101, MuJoCo)\n"
        "task_categories:\n  - robotics\n"
        f"tags:\n{tags}"
        f"size_categories:\n  - {size_category(facts.frames)}\n"
        "configs:\n  - config_name: default\n    data_files: data/*/*.parquet\n"
        "---"
    )


def _views(count: int) -> str:
    words = {0: "", 1: "one camera view and ", 2: "two camera views and "}
    return words.get(count, f"{count} camera views and ")


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 or word == "info" else f"{count} {word}s"


def _seed_range(seeds: tuple[int, ...]) -> str:
    return f"{min(seeds)}–{max(seeds)}" if len(seeds) > 1 else str(seeds[0])


_MEANINGS: Final = {
    "observation.state": "Joint positions in degrees, zero at mid-range; gripper 0 = closed, 100 = open",
    "observation.environment_state": "Object poses: position in metres and orientation as a unit quaternion "
    "(w, x, y, z), in the world frame",
    "action": "Joint position targets the expert sent, in the units and order of `observation.state`",
    "timestamp": "Seconds since the episode started",
    "frame_index": "Frame number within the episode",
    "episode_index": "Episode number",
    "index": "Frame number within the dataset",
    "task_index": "Row of `meta/tasks.parquet` holding the instruction",
}


def _meaning(feature: Feature) -> str:
    if feature.name.startswith("observation.images."):
        camera = feature.name.rsplit(".", 1)[-1]
        storage = f"MP4 video ({feature.codec.upper()})" if feature.dtype == "video" else "PNG images"
        height, width = feature.shape[:2]
        return f"The `{camera}` camera, {height}{NBSP}×{NBSP}{width} RGB, stored as {storage}"
    meaning = _MEANINGS.get(feature.name, "")
    if feature.names and feature.name not in {"observation.state", "action"}:
        meaning += f": {', '.join(f'`{name}`' for name in feature.names)}"
    return meaning


def _shape(shape: tuple[int, ...]) -> str:
    return f"{NBSP}×{NBSP}".join(str(size) for size in shape)


def _features(facts: DatasetFacts) -> str:
    rows = "".join(
        f"| `{feature.name}` | {feature.dtype} | {_shape(feature.shape)} | {_meaning(feature)} |\n"
        for feature in facts.features
    )
    joints = next((f.names for f in facts.features if f.name == "observation.state"), ())
    order = f"\n\nJoint order: {', '.join(f'`{name}`' for name in joints)}." if joints else ""
    return (
        "## What is in it\n\n"
        "| Feature | Type | Shape | Meaning |\n| --- | --- | --- | --- |\n" + rows.rstrip("\n") + order
    )


def _how_made(facts: DatasetFacts, build: str) -> str:
    stages = ", ".join(f"`{stage}`" for stage in facts.stages)
    limit = facts.episode_limit / facts.fps
    left = (
        "Every seed tried was saved."
        if not facts.left_out
        else "Left out (the expert did not succeed): "
        + ", ".join(f"seed {seed} ({outcome.replace('_', ' ')})" for seed, outcome in facts.left_out)
        + "."
    )
    routes = ""
    if facts.routes:
        taken = ", ".join(f"{route} {count}" for route, count in facts.routes)
        routes = f" Routes around the wall: {taken} episodes."
    return (
        "## How it was made\n\n"
        f"Benchtop Lab's scripted expert for `{facts.task}` ran in the MuJoCo simulator (`benchtop_sim` "
        f"{facts.benchtop_sim}) on the task's `train` seeds {_seed_range(facts.seeds)}, starting in the "
        f"`{facts.region}` region. Each episode goes through the stages {stages} and ends on the first step "
        f"where the task's full success condition holds (or times out after {facts.episode_limit} steps, "
        f"{limit:g}{NBSP}s). Only successful episodes are saved; their seeds, "
        "starting joints and object poses, "
        f"metrics and outcome are in `meta/benchtop/recording.json`, and `meta/benchtop/annotations.json` "
        f"labels each one's success for the dataset doctor. {left}{routes}\n\n"
        "The same command, on the same software, rebuilds the same data (the digest in the manifest checks "
        "it; MuJoCo results can differ in the last bits across platforms):\n\n"
        f"```bash\n{build}\n```"
    )


def _doctor(facts: DatasetFacts, report: DoctorReport, check: str) -> str:
    counts = Counter(finding.severity.value for finding in report.findings)
    skipped = [outcome for outcome in report.checks if outcome.status.value == "skipped"]
    lines = [
        f"- **{finding.severity.value}** · {finding.check_id} · {finding.title}"
        for finding in report.findings
    ]
    findings = "\n".join(lines) if lines else "No findings."
    skips = (
        "\n\nSkipped: "
        + "; ".join(f"{outcome.check_id} ({outcome.skipped_reason})" for outcome in skipped)
        + "."
        if skipped
        else ""
    )
    ran = len(report.checks) - len(skipped)
    meaning = f"\n\n[What these findings mean]({FOUND_PAGE}) for a reference dataset." if lines else ""
    return (
        "## Dataset doctor\n\n"
        f"**Score {report.score}/100**, {_plural(counts['error'], 'error')}, "
        f"{_plural(counts['warning'], 'warning')}, {_plural(counts['info'], 'info')} "
        f"({report.generator}; {ran} of {len(report.checks)} checks ran). "
        f"Every reference dataset must score at least {MIN_SCORE}. The full report, with each check's "
        f"evidence, is [`doctor-report.md`](doctor-report.md) ([checks explained]({DOCTOR_PAGE})).\n\n"
        f"{findings}{skips}{meaning}\n\nCheck it yourself:\n\n```bash\n{check}\n```"
    )


def render_reference_report(report: DoctorReport) -> str:
    """Link the published Markdown to GitHub sections, preserving the original doctor JSON."""
    from benchtop_data.markdown import render_markdown  # noqa: PLC0415

    text = render_markdown(report)
    titles = {check.check_id: check.title for check in report.checks}
    for finding in report.findings:
        # GitHub includes MkDocs' { #d6 } suffix in the heading slug and drops punctuation.
        key = finding.check_id.lower()
        heading = f"{key} · {titles[finding.check_id]} {{ #{key} }}".lower()
        anchor = "".join(c for c in heading if c.isalnum() or c in " -").replace(" ", "-")
        text = text.replace(f"({finding.docs_url})", f"({DOCTOR_PAGE}#{anchor})")
    return text


def _use(facts: DatasetFacts) -> str:
    return (
        "## Use it\n\n"
        "Load it with LeRobot (0.7) from its folder:\n\n"
        "```python\nfrom lerobot.datasets.lerobot_dataset import LeRobotDataset\n\n"
        f'dataset = LeRobotDataset("{facts.repo_id}", root="{facts.path}")\n```\n\n'
        "or train on it:\n\n"
        f"```bash\nlerobot-train --policy.type=act --policy.device=cpu --policy.push_to_hub=false \\\n"
        f"  --dataset.repo_id={facts.repo_id} --dataset.root={facts.path} \\\n"
        f"  --output_dir=outputs/train/{facts.task}-reference-act\n```"
    )


def _limitations(facts: DatasetFacts) -> str:
    instructions = (
        f"one instruction, “{facts.instructions[0]}”"
        if len(facts.instructions) == 1
        else f"{len(facts.instructions)} instructions, e.g. “{facts.instructions[0]}”"
    )
    return (
        "## Limitations\n\n"
        + (
            "- **Simulated.** The images are MuJoCo renders of the SO-101 model, with no sensor noise, "
            "motion blur or lighting changes; a policy trained only on them is not ready for a real arm.\n"
            if facts.cameras
            else "- **Simulated.** The joint readings and object poses are exact, with no sensor noise; "
            "a policy trained only on them is not ready for a real arm.\n"
        )
        + "- **One expert.** A scripted expert solves each starting state the "
        "same way every time, smoothly and "
        "without hesitation, so the data show no recoveries from mistakes.\n"
        f"- **Successes only, {facts.episodes} episodes, {instructions}.** It "
        "is a reference to compare your own "
        "recordings and policies with, not a benchmark training set."
    )


def render_card(facts: DatasetFacts, report: DoctorReport, *, build: str, check: str) -> str:
    """The dataset card: Hugging Face front matter, then what the dataset is, how it was made and checked.

    Args:
        facts: What the dataset's files say.
        report: The dataset doctor's report on it.
        build: The command that rebuilds it.
        check: The command that re-runs the doctor on it.

    Returns:
        Markdown, ending in a newline.
    """
    height, width = facts.image_size
    cameras = ", ".join(f"`{camera}`" for camera in facts.cameras) or "none"
    at_a_glance = (
        "| | |\n| --- | --- |\n"
        f"| Task | `{facts.task}`: {facts.summary} |\n"
        f"| Robot | SO-101 follower (`so_follower`), simulated in MuJoCo |\n"
        f"| Episodes | {facts.episodes} successful demonstrations, `train` "
        f"seeds {_seed_range(facts.seeds)} |\n"
        f"| Frames | {facts.frames:,} at {facts.fps}{NBSP}fps ({facts.minutes:.1f}{NBSP}min) |\n"
        f"| Cameras | {cameras}{f', {height}{NBSP}×{NBSP}{width}' if facts.cameras else ''} |\n"
        f"| Doctor score | {report.score}/100 |\n"
        "| Licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |\n"
        f"| LeRobot `repo_id` | `{facts.repo_id}` (local; not on the Hugging Face Hub) |"
    )
    lead = (
        f"# Benchtop Lab reference demonstrations · `{facts.task}`\n\n"
        f"{facts.episodes} scripted-expert demonstrations of the `{facts.task}` "
        "task on a simulated SO-101 arm, "
        f"as a LeRobotDataset v3: joint positions, object poses, {_views(len(facts.cameras))}the expert's "
        "actions at every step. It is one of Benchtop Lab's [reference "
        f"datasets]({REPOSITORY}/tree/main/baselines/datasets), "
        "the yardstick for your own recordings."
    )
    licence = (
        "## Licence and credits\n\n"
        "The data are licensed [CC BY "
        "4.0](https://creativecommons.org/licenses/by/4.0/): share and adapt them, "
        f"crediting “Benchtop Lab contributors” and linking [the project]({REPOSITORY}). The code that made "
        "them is Apache-2.0. The arm in the images is the SO-101 model from MuJoCo Menagerie (Apache-2.0), "
        "derived from TheRobotStudio's SO-ARM100 (Apache-2.0)."
    )
    sections = [
        _front_matter(facts),
        lead,
        at_a_glance,
        _features(facts),
        _how_made(facts, build),
        _doctor(facts, report, check),
        _use(facts),
        _limitations(facts),
        licence,
    ]
    return "\n\n".join(sections) + "\n"


def docs_table(manifest: ReferenceManifest) -> str:
    """The Markdown table of every reference dataset for the docs page (between its marker comments)."""
    header = (
        "| Task | Episodes | Frames | Time | Seeds left out | Doctor score | Card |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |\n"
    )
    rows = "".join(
        f"| `{entry.task}` | {entry.episodes} | {entry.frames:,} | "
        f"{entry.frames / entry.fps / 60:.1f}{NBSP}min | {entry.left_out} | {entry.score}/100 | "
        f"[card]({REPOSITORY}/blob/main/{entry.card}) · [report]({REPOSITORY}/blob/main/"
        f"{entry.report.removesuffix('.json')}.md) |\n"
        for entry in manifest.datasets
    )
    frames = sum(entry.frames for entry in manifest.datasets)
    episodes = sum(entry.episodes for entry in manifest.datasets)
    minutes = sum(entry.frames / entry.fps for entry in manifest.datasets) / 60
    total = f"| **All** | **{episodes}** | **{frames:,}** | **{minutes:.1f}{NBSP}min** | | | |\n"
    return header + rows + total
