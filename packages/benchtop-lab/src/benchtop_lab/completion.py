# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Tab completion of argument values: task names, projects, regions, cameras and the like.

`benchtop --install-completion` installs completion for bash, zsh, fish or PowerShell; from then on the shell
asks `benchtop` for candidates, and these functions answer. Each takes what the learner has typed so far
(`incomplete`) and returns the matching values, sorted, with a short description where one helps. They never
raise: completion that fails would print a traceback into the learner's prompt, so a value source that cannot
load completes nothing.

Lists that belong to another package (tasks from `benchtop_sim`, problems and checks from `benchtop_data`) are
imported only when completing, so `benchtop --help` stays fast.
"""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Final

__all__ = [
    "CAMERAS",
    "DEVICES",
    "FAIL_ON_LEVELS",
    "REGIONS",
    "VIEW_MODES",
    "complete_camera",
    "complete_camera_list",
    "complete_check",
    "complete_device",
    "complete_fail_on",
    "complete_input",
    "complete_paper",
    "complete_problem",
    "complete_project",
    "complete_region",
    "complete_task",
    "complete_view_mode",
    "path_candidates",
    "project_names",
]

Candidates = list[tuple[str, str]]

CAMERAS: Final = ("front", "wrist")
"""The SO-101 cameras every task renders."""

REGIONS: Final = ("in_distribution", "extrapolation")
"""Workspace regions a task can start in (`benchtop_sim.regions`)."""

VIEW_MODES: Final = ("auto", "window", "video")
FAIL_ON_LEVELS: Final = ("error", "warning", "never")
INPUTS: Final = ("auto", "keyboard", "gamepad")
DEVICES: Final = ("auto", "cpu", "cuda", "mps")

_RUBRIC = "rubric.yaml"


def _match(incomplete: str, values: Iterable[tuple[str, str]]) -> Candidates:
    return sorted((value, help_) for value, help_ in values if value.startswith(incomplete))


def _quiet(source: Callable[[], Iterable[tuple[str, str]]]) -> list[tuple[str, str]]:
    try:
        return list(source())
    except Exception:  # noqa: BLE001 (completion must never print a traceback into the prompt)
        return []


def _tasks() -> Iterable[tuple[str, str]]:
    from benchtop_sim import TASKS  # noqa: PLC0415 (lazy: imports MuJoCo)

    return ((name, "") for name in TASKS)


def complete_task(incomplete: str) -> Candidates:
    """Task names, e.g. `pick_lift`."""
    return _match(incomplete, _quiet(_tasks))


def project_names(root: Path) -> list[tuple[str, str]]:
    """Names `benchtop grade` accepts for the projects under `root/projects`: `p3` and `p3_first_policy`.

    Args:
        root: The folder that holds `projects/` (the working directory when completing).

    Returns:
        `(name, description)` pairs: each project's short name, then its full folder name.
    """
    folders = sorted(folder.name for folder in (root / "projects").glob("*") if (folder / _RUBRIC).is_file())
    short = [name.split("_", 1)[0] for name in folders]
    names = [(s, f) for s, f in zip(short, folders, strict=True) if short.count(s) == 1 and s != f]
    return names + [(folder, "") for folder in folders]


def path_candidates(incomplete: str) -> list[tuple[str, str]]:
    """Files and folders that start with `incomplete`, folders with a trailing slash.

    A custom completer replaces the shell's own file completion, so arguments that take a name *or* a path
    offer both. Hidden entries appear only once a dot is typed.

    Args:
        incomplete: What has been typed, e.g. `projects/p3` or `~/work/`.

    Returns:
        `(path, "")` pairs, as typed (a leading `~` is kept).
    """
    folder, _, prefix = incomplete.rpartition("/")
    folder = f"{folder}/" if folder or incomplete.startswith("/") else ""
    base = Path(folder or ".").expanduser()
    found = []
    for child in sorted(base.iterdir()):
        if child.name.startswith(prefix) and (prefix.startswith(".") or not child.name.startswith(".")):
            found.append((f"{folder}{child.name}{'/' if child.is_dir() else ''}", ""))
    return found


def complete_project(incomplete: str) -> Candidates:
    """Project names under `./projects` (`p3`, `p3_first_policy`), then matching files and folders."""
    names = [] if "/" in incomplete else _match(incomplete, _quiet(lambda: project_names(Path.cwd())))
    return names + _quiet(lambda: path_candidates(incomplete))


def complete_region(incomplete: str) -> Candidates:
    """`in_distribution` or `extrapolation`."""
    return _match(
        incomplete,
        (
            ("in_distribution", "where demonstrations come from"),
            ("extrapolation", "outside it: a generalisation test"),
        ),
    )


def complete_camera(incomplete: str) -> Candidates:
    """One camera: `front` or `wrist`."""
    return _match(incomplete, ((camera, "") for camera in CAMERAS))


def complete_camera_list(incomplete: str) -> Candidates:
    """A comma-separated camera list (`front,wrist`), or `none` for a state-only dataset."""
    head, comma, last = incomplete.rpartition(",")
    if not comma:
        return _match(incomplete, [*((camera, "") for camera in CAMERAS), ("none", "a state-only dataset")])
    chosen = set(head.split(","))
    return [
        (f"{head},{camera}", "") for camera in CAMERAS if camera not in chosen and camera.startswith(last)
    ]


def complete_view_mode(incomplete: str) -> Candidates:
    """`auto`, `window` or `video`."""
    return _match(incomplete, ((mode, "") for mode in VIEW_MODES))


def complete_fail_on(incomplete: str) -> Candidates:
    """`error`, `warning` or `never`."""
    return _match(incomplete, ((level, "") for level in FAIL_ON_LEVELS))


def complete_input(incomplete: str) -> Candidates:
    """`auto`, `keyboard` or `gamepad`."""
    return _match(incomplete, ((kind, "") for kind in INPUTS))


def complete_device(incomplete: str) -> Candidates:
    """`auto`, `cpu`, `cuda` (or `cuda:N`) or `mps`."""
    return _match(incomplete, ((device, "") for device in DEVICES))


def _problems() -> Iterable[tuple[str, str]]:
    from benchtop_data.broken import PROBLEMS  # noqa: PLC0415 (lazy)

    return ((name, "") for name in PROBLEMS)


def complete_problem(incomplete: str) -> Candidates:
    """Problems `benchtop data broken` can plant, e.g. `idle-start`."""
    return _match(incomplete, _quiet(_problems))


def _checks() -> Iterable[tuple[str, str]]:
    from benchtop_data import REGISTRY  # noqa: PLC0415 (lazy)

    return ((check.id, check.title) for check in REGISTRY)


def complete_check(incomplete: str) -> Candidates:
    """Dataset-doctor check ids, e.g. `D1`."""
    return _match(incomplete.upper(), _quiet(_checks))


def _papers() -> Iterable[tuple[str, str]]:
    from benchtop_real.mat import PAPERS  # noqa: PLC0415 (lazy)

    return [(paper.key, "") for paper in PAPERS] + [("all", "every size")]


def complete_paper(incomplete: str) -> Candidates:
    """Paper sizes for the grid mat (`a3`, `a4`, `letter`, `tabloid`, `all`)."""
    return _match(incomplete.lower(), _quiet(_papers))
