# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The files of a `DatasetRecorder` recording: manifest, snapshots, roll back, lock and reopen (ADR-030)."""

from __future__ import annotations

import contextlib
import os
import shutil
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Final

from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

LOG_DIR: Final = Path("meta") / "benchtop"
"""Where the recorder keeps its files, inside the dataset; LeRobot ignores this folder."""
LOG_FILE: Final = LOG_DIR / "recording.json"
MUTABLE: Final = (Path("meta") / "info.json", Path("meta") / "stats.json", Path("meta") / "tasks.parquet")
"""The files LeRobot rewrites in place after a reopen; everything else is only ever added."""
CHECKPOINT_DIR: Final = "checkpoint-"
SVT_ERRORS: Final = "1"
"""SVT-AV1's `SVT_LOG` level for errors only. Its default (3) prints the encoder settings, and its one warning
is about the preset LeRobot asks for ("Preset M12 is mapped to M10"), which a learner cannot act on."""


def snapshot(root: Path, number: int) -> dict[str, int]:
    """Back up the files LeRobot rewrites in place as checkpoint `number`; returns the manifest to log.

    The backup lives in its own folder (`meta/benchtop/checkpoint-<number>`), so the previous checkpoint stays
    intact until the log that names the new one is on disk.
    """
    backup = root / LOG_DIR / f"{CHECKPOINT_DIR}{number}"
    if backup.exists():
        shutil.rmtree(backup)
    for rel in MUTABLE:
        source = root / rel
        if source.is_file():
            (backup / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, backup / rel)
    return manifest(root)


def drop_stale_snapshots(root: Path, keep: int) -> None:
    """Delete every checkpoint backup but `keep` (call after the log names `keep`)."""
    for stale in (root / LOG_DIR).glob(f"{CHECKPOINT_DIR}*"):
        if stale.name != f"{CHECKPOINT_DIR}{keep}":
            shutil.rmtree(stale, ignore_errors=True)


def lock(root: Path) -> IO[str] | None:
    """Hold an exclusive lock on the recording in `root` until the returned file is closed.

    The operating system releases it when the process ends, so a crash never leaves a stale lock. Returns
    `None` where advisory locks are not available (Windows).

    Raises:
        BenchtopError: If another process is recording into `root`.
    """
    try:
        import fcntl  # noqa: PLC0415  (POSIX only)
    except ImportError:  # pragma: no cover  (Windows)
        return None
    path = root / LOG_DIR / ".lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise BenchtopError(
            f"Another recording is writing into {root} right now.",
            cause="two commands were given the same dataset folder, and a second one would delete the first "
            "one's unsaved files.",
            fix="wait for the other command to finish, or record into a different --out folder.",
        ) from None
    return handle


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Hide the per-episode chatter of saving: `datasets` progress bars, FFmpeg and SVT-AV1 info lines.

    FFmpeg warnings and all errors still show. `SVT_LOG` is read by the AV1 encoder (also in LeRobot's
    encoder worker processes, which inherit the environment); a value the user set is kept.
    """
    import av.logging  # noqa: PLC0415  (lazy: LeRobot's video dependency)
    from datasets.utils import logging as hf_logging  # type: ignore[import-untyped]  # noqa: PLC0415

    was_enabled = hf_logging.is_progress_bar_enabled()
    av_level = av.logging.get_level()
    svt = os.environ.get("SVT_LOG")
    hf_logging.disable_progress_bar()
    av.logging.set_level(av.logging.WARNING)
    os.environ.setdefault("SVT_LOG", SVT_ERRORS)
    try:
        yield
    finally:
        if was_enabled:
            hf_logging.enable_progress_bar()
        av.logging.set_level(av_level)
        if svt is None:
            os.environ.pop("SVT_LOG", None)


def reopen(root: Path, repo_id: str) -> Any:  # noqa: ANN401  (LeRobotDataset)
    """LeRobot's writer for an existing local dataset; new episodes go to new files.

    Raises:
        BenchtopError: If the dataset's `meta/info.json` is missing (LeRobot would then look for the dataset
            on the Hugging Face Hub, which a local recording must never do) or LeRobot cannot open it.
    """
    if not (root / "meta" / "info.json").is_file():
        raise BenchtopError(
            f"The dataset in {root} has no meta/info.json, so it cannot be reopened.",
            cause="its files were deleted or it was not written by LeRobot.",
            fix=f"delete {root} and record again.",
        )
    from lerobot.datasets import LeRobotDataset  # noqa: PLC0415  (lazy: imports torch)

    try:
        return LeRobotDataset.resume(repo_id, root=root)
    except Exception as exc:
        raise BenchtopError(
            f"LeRobot could not reopen the dataset in {root}.",
            cause=f"its metadata is damaged or incomplete ({type(exc).__name__}: {exc}).",
            fix=f"delete {root} and record again.",
        ) from exc


def manifest(root: Path) -> dict[str, int]:
    """Every file under `root` outside the recorder's own folder, as a POSIX path → size in bytes."""
    files: dict[str, int] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_file() and rel.parts[:2] != LOG_DIR.parts:
            files[rel.as_posix()] = path.stat().st_size
    return files


def roll_back(root: Path, checkpoint: int, files: Mapping[str, int]) -> None:
    """Return the files in `root` to the state of checkpoint `checkpoint`, whose manifest is `files`."""
    backup = root / LOG_DIR / f"{CHECKPOINT_DIR}{checkpoint}"
    mutable = {rel.as_posix() for rel in MUTABLE}
    current = manifest(root)
    missing = sorted(set(files) - set(current) - mutable)
    changed = sorted(
        rel for rel, size in files.items() if rel in current and rel not in mutable and current[rel] != size
    )
    if missing or changed:
        listed = ", ".join((missing + changed)[:3])
        raise BenchtopError(
            f"The dataset in {root} changed since its last checkpoint, beyond a roll back ({listed}).",
            cause="files of saved episodes were deleted or edited outside Benchtop Lab.",
            fix=f"delete {root} and record again.",
        )
    for name in sorted(set(current) - set(files)):
        (root / name).unlink()
    for rel in MUTABLE:
        saved = backup / rel
        if saved.is_file():
            shutil.copy2(saved, root / rel)
        elif rel.as_posix() not in files:
            (root / rel).unlink(missing_ok=True)
    for folder in sorted(
        (p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True
    ):
        with contextlib.suppress(OSError):
            folder.rmdir()  # only empty folders, e.g. a crashed episode's temporary images
