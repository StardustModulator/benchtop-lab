# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Write a built case to its folder: `case.json`, `BRIEF.md` and the LeRobot dataset (ADR-043).

```
<out>/case-3/
  BRIEF.md       what the learner is handed (no fault named)
  case.json      CaseFile: the seed, the deployment and the dataset's digest
  dataset/       LeRobotDataset v3; meta/benchtop/calibration-reference.json is the deployment arm's
```
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from benchtop_core.errors import BenchtopError
from benchtop_lab import __version__
from benchtop_lab.clinic.build import VISION_IMAGE_SIZE, BuiltCase, dataset_digest
from benchtop_lab.clinic.models import CASE_FILE, CaseFile
from benchtop_lab.clinic.record import TASK, instruction

__all__ = ["BRIEF_FILE", "DATASET_DIR", "WrittenCase", "render_brief", "write_case"]

BRIEF_FILE: Final = "BRIEF.md"
DATASET_DIR: Final = "dataset"


@dataclass(frozen=True, slots=True)
class WrittenCase:
    """A case on disk.

    Attributes:
        folder: The case folder.
        case_file: What `case.json` holds.
    """

    folder: Path
    case_file: CaseFile


def write_case(
    built: BuiltCase, out: Path, *, episodes: int, on_episode: Callable[[int], None] | None = None
) -> WrittenCase:
    """Write a case into `out/<label>`.

    Args:
        built: The case, from `build_case`.
        out: The folder the case folders go in.
        episodes: Episodes to film for the vision case (the state cases already hold theirs).
        on_episode: Called with the number of episodes saved so far while the vision case is filmed.

    Returns:
        Where the case was written and its `case.json`.

    Raises:
        BenchtopError: If the case folder exists and is not empty, or the dataset cannot be written.
    """
    folder = out / built.case.label
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise BenchtopError(
            f"{folder} already exists and is not empty.",
            cause="a case was generated there before (cases never overwrite files).",
            fix=f"choose another --out folder, or delete {folder} first.",
        )
    data = folder / DATASET_DIR
    if built.dataset is not None:
        from benchtop_data.writer import write_dataset  # noqa: PLC0415  (imports LeRobot)

        write_dataset(built.dataset, data, repo_id=_repo_id(built), task=_instruction(built))
        digest = dataset_digest(built.dataset)
        count = len(built.dataset.episodes)
    else:
        digest, count = _film(built, data, episodes, on_episode)
    case_file = built.case_file(
        digest=digest,
        instruction=_instruction(built),
        episodes=count,
        generator=f"benchtop-lab {__version__}",
    )
    (folder / CASE_FILE).write_text(case_file.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (folder / BRIEF_FILE).write_text(render_brief(case_file), encoding="utf-8")
    return WrittenCase(folder, case_file)


def _repo_id(built: BuiltCase) -> str:
    return f"local/clinic-{built.case.seed}-{built.case.label}" + ("-clean" if built.clean else "")


def _instruction(built: BuiltCase) -> str:
    return built.recording.instruction if built.recording is not None else instruction()


def _film(
    built: BuiltCase, data: Path, episodes: int, on_episode: Callable[[int], None] | None
) -> tuple[str, int]:
    """Film the vision case with `benchtop demo`'s recorder; returns the dataset's digest and episodes."""
    from benchtop_data import load_dataset  # noqa: PLC0415
    from benchtop_lab.demo.record import DemoSettings, record_demos  # noqa: PLC0415

    settings = DemoSettings(
        task=TASK,
        episodes=episodes,
        cameras=("front",),
        image_size=VISION_IMAGE_SIZE,
        first_seed=built.case.first_seed,
        repo_id=_repo_id(built),
    )
    result = record_demos(
        settings, data, on_episode=(lambda _, totals: on_episode(totals.saved)) if on_episode else None
    )
    if not result.complete:
        raise BenchtopError(
            f"The scripted expert saved only {result.saved} of {episodes} episodes for {built.case.label}.",
            cause="the expert failed on too many seeds, so the case cannot be generated as designed.",
            fix="run `benchtop envs expert pick_place --episodes 20` to see why the expert fails.",
        )
    return dataset_digest(load_dataset(data)), result.saved


def render_brief(case_file: CaseFile) -> str:
    """The case's `BRIEF.md`: what the learner is handed. It never names the fault.

    Args:
        case_file: The case.

    Returns:
        Markdown text.
    """
    deployment = case_file.deployment
    filmed = bool(deployment.cameras)
    reference = f"{DATASET_DIR}/meta/benchtop/calibration-reference.json"
    lines = [
        f"# Case {case_file.label.removeprefix('case-')}"
        + (" (clean variant)" if case_file.variant == "clean" else ""),
        "",
        f"Debugging clinic · seed {case_file.seed} · generated by {case_file.generator}",
        "",
    ]
    if case_file.variant == "clean":
        lines += [
            "The clean variant of the case: the same demonstrations and deployment, without the fault. "
            "Train on it exactly as on the case to measure the clean baseline a fix is compared with.",
        ]
    else:
        lines += [
            f"A colleague recorded {case_file.episodes} demonstrations of `{deployment.task}` "
            f"(“{case_file.instruction}”) and wants a policy that works when it is deployed. Something in "
            "the recording or in the deployment is wrong. Find what, without being told, and fix it.",
        ]
    lines += [
        "",
        "## What you have",
        "",
        "| Item | Details |",
        "| --- | --- |",
        f"| Dataset | `{DATASET_DIR}/`: LeRobotDataset v3, {case_file.episodes} episodes |",
    ]
    if deployment.environment_state:
        names = deployment.environment_state
        lines.append(f"| Environment state | {len(names)} numbers: {_names(names)} |")
    lines.append(
        f"| Deployment | `{deployment.task}`, objects in `{deployment.region}`, "
        f"{deployment.fps} frames a second |"
    )
    if filmed and deployment.image_size is not None:
        height, width = deployment.image_size
        lines.append(
            f"| Cameras | {', '.join(f'`{c}`' for c in deployment.cameras)}, {height} × {width} pixels |"
        )
    else:
        lines.append("| Cameras | none: the policy sees joint and object state only |")
        lines.append(f"| Calibration reference | `{reference}`, measured on the deployment arm |")
    if case_file.variant == "case":
        check = f"{DATASET_DIR} --video" if filmed else f"{DATASET_DIR} --calibration-reference {reference}"
        lines += [
            "",
            "## What to hand in",
            "",
            "1. A diagnosis: one of the options in `benchtop clinic list`, and the evidence for it.",
            "2. A fix, and the success rate a policy trained after the fix reaches when it is deployed.",
            "",
            f"Start by looking at the data, from this folder: `benchtop data check {check}`.",
        ]
    return "\n".join(lines) + "\n"


def _names(names: tuple[str, ...]) -> str:
    """`cube.x` … `box.qz` → '`cube.*` (7), `box.*` (7)' grouped by prefix, in order."""
    groups: dict[str, int] = {}
    for name in names:
        prefix = name.split(".", 1)[0]
        groups[prefix] = groups.get(prefix, 0) + 1
    return ", ".join(f"`{prefix}.*` ({count})" for prefix, count in groups.items())
