# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Export a Benchtop task as a self-contained LeRobot EnvHub folder (ARCHITECTURE §3, ADR-020).

`export("reach", "envhub/reach")` writes:

| Path | What |
| --- | --- |
| `env.py` | LeRobot's entry point: `make_env(n_envs, use_async_envs, **options)` and `LEROBOT_SIM` |
| `_vendor/benchtop_sim/` | The simulator runtime and assets (no exporter, tools, `mink` wrapper or tests) |
| `benchtop_export.json` | The manifest: task, versions, pinned requirements and the SHA-256 of every file |
| `requirements.txt` | The only dependencies, pinned to the versions the export was made with |
| `README.md` | The task card: what the task is, its observations and actions, commands, licences |
| `LICENSE`, `NOTICE` | Apache-2.0 for the code; the SO-101 model keeps its licence in the vendored assets |

LeRobot then runs it without Benchtop Lab installed:
`lerobot-eval --env.type=envhub --env.hub_path=envhub/reach --env.trust_remote_code=true ...`. The export is
byte-for-byte reproducible: the same source and dependency versions give the same files.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import benchtop_sim
from benchtop_sim.envhub.card import task_card
from benchtop_sim.tasks import TASKS

__all__ = [
    "EXPORT_FORMAT",
    "MANIFEST_NAME",
    "REQUIREMENTS",
    "VENDOR_DIR",
    "ExportResult",
    "export",
    "hub_env_source",
    "requirement_pins",
    "verify",
]

EXPORT_FORMAT: Final = "benchtop-envhub-v1"
MANIFEST_NAME: Final = "benchtop_export.json"
VENDOR_DIR: Final = "_vendor"
REQUIREMENTS: Final[tuple[str, ...]] = ("mujoco", "gymnasium", "numpy")
"""Distributions the vendored runtime imports; `requirements.txt` pins each to its installed version."""

# Parts of the package that are tools rather than the runtime an EnvHub env needs. `ik_mink.py` wraps an
# optional dependency that exports never pin (ADR-016); `reachability_cli.py` is a developer command.
_EXCLUDED: Final = frozenset(
    {"benchmark", "envhub", "testing.py", "ik_mink.py", "reachability_cli.py", "__pycache__"}
)
# Only these kinds of file are vendored, so editor backups, OS metadata or logs in a working tree never
# reach an export (or change its hashes).
_VENDORED_SUFFIXES: Final = frozenset({".py", ".typed", ".xml", ".stl", ".obj", ".png", ".md"})
_VENDORED_NAMES: Final = frozenset({"LICENSE", "SHA256SUMS"})
_HUB_ENV: Final = Path(__file__).with_name("hub_env.py")
_UNLISTED: Final = "not in the manifest: "
_SHOWN: Final = 5  # unlisted files named in an error

_NOTICE: Final = """\
Benchtop Lab EnvHub export
Copyright 2026 The Benchtop Lab Authors

The code in this folder (env.py and _vendor/benchtop_sim) is licensed under the Apache License,
Version 2.0 (see LICENSE).

Third-party component included in this folder, unmodified:

- SO-101 MJCF model and meshes ("robotstudio_so101") from MuJoCo Menagerie,
  https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101
  Location: _vendor/benchtop_sim/assets/robotstudio_so101/ (its LICENSE, and UPSTREAM.md with the
  pinned commit, are in that directory). Licensed under the Apache License, Version 2.0.
  Derived from TheRobotStudio/SO-ARM100 (https://github.com/TheRobotStudio/SO-ARM100),
  licensed under the Apache License, Version 2.0.
"""


@dataclass(frozen=True, slots=True)
class ExportResult:
    """What `export` wrote.

    Attributes:
        path: The export folder.
        task: The exported task's name.
        files: Every file in the folder, as POSIX paths relative to it, sorted.
        total_bytes: Their total size.
    """

    path: Path
    task: str
    files: tuple[str, ...]
    total_bytes: int


def export(task: str, out_dir: str | os.PathLike[str], *, overwrite: bool = False) -> ExportResult:
    """Write the EnvHub folder of a registered task.

    The folder is built next to `out_dir` and moved into place only when complete, so an interrupted export
    never leaves a half-written folder behind.

    Args:
        task: A task name from `benchtop_sim.TASKS`, e.g. `"reach"`.
        out_dir: The folder to create. It must not exist, be empty, or (with `overwrite`) hold an earlier
            export, which is replaced.
        overwrite: Replace an earlier export in `out_dir`.

    Returns:
        A summary of the files written.

    Raises:
        ValueError: If `task` is not a registered task.
        FileExistsError: If `out_dir` holds anything but an earlier export, or an earlier export without
            `overwrite`.
        NotADirectoryError: If `out_dir` is a file.

    Examples:
        >>> import tempfile, pathlib
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     result = export("reach", pathlib.Path(tmp) / "reach")
        ...     "env.py" in result.files and "requirements.txt" in result.files
        True
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; available tasks: {sorted(TASKS)}.")
    out = Path(out_dir).absolute()
    _check_target(out, overwrite=overwrite)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.export-", dir=out.parent))
    # mkdtemp makes an owner-only folder; give the export the permissions any new folder would get.
    staging.chmod(0o777 & ~_umask())
    try:
        files = _write_export(task, staging)
        _replace(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    total = sum((out / name).stat().st_size for name in files)
    return ExportResult(path=out, task=task, files=files, total_bytes=total)


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _check_target(out: Path, *, overwrite: bool) -> None:
    if not out.exists():
        return
    if not out.is_dir():
        raise NotADirectoryError(f"{out} is a file; choose a folder path for the EnvHub export.")
    if not any(out.iterdir()):
        return
    if not (out / MANIFEST_NAME).is_file():
        raise FileExistsError(
            f"{out} is not empty and holds no {MANIFEST_NAME}, so it is not an earlier export; refusing to "
            "replace it. Choose a new or empty folder."
        )
    if not overwrite:
        raise FileExistsError(f"{out} already holds an EnvHub export; pass overwrite=True to replace it.")
    unlisted = [problem.removeprefix(_UNLISTED) for problem in verify(out) if problem.startswith(_UNLISTED)]
    if unlisted:
        more = len(unlisted) - _SHOWN
        shown = ", ".join(unlisted[:_SHOWN]) + (f" and {more} more" if more > 0 else "")
        raise FileExistsError(
            f"{out} holds an earlier export plus files it did not write ({shown}); refusing to delete them. "
            "Move them out, or export to a new folder."
        )


def _replace(staging: Path, out: Path) -> None:
    """Move the finished export into place, replacing an earlier one only after the new one is complete."""
    if out.exists():
        retired = Path(tempfile.mkdtemp(prefix=f".{out.name}.old-", dir=out.parent))
        out.rename(retired / out.name)
        try:
            staging.rename(out)
        except BaseException:
            # Put the earlier export back, so a failed replacement leaves the folder as it was.
            (retired / out.name).rename(out)
            retired.rmdir()
            raise
        shutil.rmtree(retired, ignore_errors=True)
    else:
        staging.rename(out)


def _write_export(task: str, root: Path) -> tuple[str, ...]:
    package = Path(benchtop_sim.__file__).parent
    _copy_runtime(package, root / VENDOR_DIR / "benchtop_sim")
    shutil.copyfile(hub_env_source(), root / "env.py")
    pins = requirement_pins()
    _write(root / "requirements.txt", "".join(f"{name}=={pins[name]}\n" for name in REQUIREMENTS))
    _write(root / "LICENSE", _license_text())
    _write(root / "NOTICE", _NOTICE)
    _write(root / "README.md", task_card(TASKS[task](), version=benchtop_sim.__version__, pins=pins))

    files = sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())
    manifest: dict[str, Any] = {
        "format": EXPORT_FORMAT,
        "task": task,
        "benchtop_sim_version": benchtop_sim.__version__,
        "requirements": {name: pins[name] for name in REQUIREMENTS},
        "files": {name: _sha256(root / name) for name in files},
    }
    _write(root / MANIFEST_NAME, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return tuple(sorted([*files, MANIFEST_NAME]))


def _write(path: Path, text: str) -> None:
    # UTF-8 with LF line ends on every platform, so an export is byte-for-byte reproducible.
    path.write_text(text, encoding="utf-8", newline="\n")


def _license_text() -> str:
    text = metadata.distribution("benchtop-sim").read_text("licenses/LICENSE")
    if not text:
        raise FileNotFoundError(
            "The installed benchtop-sim distribution has no licenses/LICENSE, which every export must carry. "
            "Reinstall it with `uv sync --all-packages`."
        )
    return text


def _copy_runtime(source: Path, target: Path) -> None:
    """Copy the runtime part of the `benchtop_sim` package, in a stable order, without caches or tools."""
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if not path.is_file() or _is_excluded(relative) or not _is_vendored_kind(relative):
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)


def _is_excluded(relative: Path) -> bool:
    return (
        relative.parts[0] in _EXCLUDED
        or "__pycache__" in relative.parts
        or any(part.startswith(".") for part in relative.parts)
    )


def _is_vendored_kind(relative: Path) -> bool:
    return relative.suffix in _VENDORED_SUFFIXES or relative.name in _VENDORED_NAMES


def hub_env_source() -> Path:
    """Return the module an export copies, unchanged, to `env.py` (`benchtop_sim/envhub/hub_env.py`)."""
    return _HUB_ENV


def requirement_pins() -> dict[str, str]:
    """Return the installed version of each of `REQUIREMENTS`, which an export pins."""
    return {name: metadata.version(name) for name in REQUIREMENTS}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder: str | os.PathLike[str]) -> list[str]:
    """Check an export against its manifest.

    Args:
        folder: An export folder.

    Returns:
        One line per problem (a missing, changed or unlisted file); empty when the folder is intact.

    Raises:
        FileNotFoundError: If the folder has no manifest.
        ValueError: If the manifest is not a readable Benchtop EnvHub manifest of this format.
    """
    root = Path(folder)
    path = root / MANIFEST_NAME
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} is not valid JSON ({error}); export the folder again.") from None
    if not isinstance(manifest, dict) or manifest.get("format") != EXPORT_FORMAT:
        found = manifest.get("format") if isinstance(manifest, dict) else None
        raise ValueError(
            f"{path} has format {found!r}, not {EXPORT_FORMAT!r}; export the folder again with this version "
            "of benchtop_sim."
        )
    listed: dict[str, str] = manifest["files"]
    # Python writes bytecode caches next to the modules it imports; they are not part of an export.
    present = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.relative_to(root).parts
    }
    present.discard(MANIFEST_NAME)
    problems = [f"missing: {name}" for name in sorted(set(listed) - present)]
    problems += [
        f"changed: {name}" for name in sorted(set(listed) & present) if _sha256(root / name) != listed[name]
    ]
    problems += [f"{_UNLISTED}{name}" for name in sorted(present - set(listed))]
    return problems
