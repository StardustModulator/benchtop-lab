# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Read what a learner hands in besides the policies: artifacts, reflection answers and check values.

A *submission folder* is the project folder (or, for an instructor's `--batch`, one student's copy of it):

```
<submission>/
  reflections.md      # one "## <reflection id>" section per answer
  checks.json         # {"<check id>": <number>, ...}, written by the project's own checks
  outputs/...         # artifact files at the paths the rubric gives
  policy/             # (--batch) the graded checkpoint; policies/<name>/ when the rubric names several
```

The folder is only read, never written, so it can be mounted read-only. Files are judged by their content,
not just their name: an empty file or a `.png` that is not a PNG does not count. `find_pickles` lists files
that only `pickle` can load, which `--batch` refuses (PLAN §7.6).
"""

from __future__ import annotations

import json
import math
import re
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import write_text_atomic
from benchtop_grade.models import ComparisonArtifact, DatasetArtifact, ImageArtifact, VideoArtifact
from benchtop_grade.scoring import Submission

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from pathlib import Path

    from benchtop_grade.models import ArtifactSpec, Rubric

__all__ = [
    "CHECKS_FILE",
    "PICKLE_SUFFIXES",
    "REFLECTIONS_FILE",
    "artifact_problem",
    "find_pickles",
    "parse_reflections",
    "read_checks",
    "read_submission",
    "write_checks",
]

REFLECTIONS_FILE: Final = "reflections.md"
CHECKS_FILE: Final = "checks.json"
_COMMENT: Final = re.compile(r"<!--.*?-->", re.S)
PICKLE_SUFFIXES: Final = frozenset({".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".joblib", ".dill"})
"""Suffixes of files that need `pickle` to load (PyTorch `.pt`/`.pth`/`.bin`, joblib, dill). Loading one runs
whatever code it carries, so `--batch` refuses a submission that contains any."""

_HEADING: Final = re.compile(r"^##[ \t]+(?P<title>[^\n]*?)[ \t#]*$")
_FENCE: Final = re.compile(r"^[ \t]{0,3}(```|~~~)")
_ID_LIKE: Final = re.compile(r"[a-z0-9_]+")
_MAX_TEXT_BYTES: Final = 1 << 20
_SIGNATURES: Final[Mapping[str, tuple[tuple[int, bytes], ...]]] = {
    ".png": ((0, b"\x89PNG\r\n\x1a\n"),),
    ".jpg": ((0, b"\xff\xd8\xff"),),
    ".jpeg": ((0, b"\xff\xd8\xff"),),
    ".webp": ((0, b"RIFF"), (8, b"WEBP")),
    ".gif": ((0, b"GIF8"),),
    ".mp4": ((4, b"ftyp"),),
    ".webm": ((0, b"\x1a\x45\xdf\xa3"),),
}


def _read_small_text(path: Path, what: str) -> str | None:
    """A UTF-8 text file of at most 1 MiB, or `None` when it does not exist."""
    if not path.exists():
        return None
    try:
        if path.stat().st_size > _MAX_TEXT_BYTES:
            raise BenchtopError(
                f"{what} {path} is larger than 1 MiB.",
                cause="It should hold short answers or a few numbers, not data.",
                fix=f"Keep only the answers in {path.name}.",
            )
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise BenchtopError(
            f"Could not read {what} {path}: {error}.",
            cause="The file is unreadable, a folder, or not UTF-8 text.",
            fix=f"Save {path.name} as UTF-8 text.",
        ) from error


def parse_reflections(
    text: str, *, source: str = REFLECTIONS_FILE, ids: Collection[str] | None = None
) -> dict[str, str]:
    r"""Split `reflections.md` into answers: each `## <id>` heading starts the answer to that reflection.

    The first word of the heading is the id; anything after it (a title) is ignored. Text before the first
    heading and headings inside fenced code blocks are not answers, and HTML comments (`<!-- ... -->`,
    which Markdown does not show, such as a starter file's instructions) are not part of any answer.

    Args:
        text: The Markdown file's text.
        source: The file name, for error messages.
        ids: The rubric's reflection ids. When given, a `##` heading whose first word is neither one of
            them nor id-like (lower case letters, digits and `_`), such as a learner's own `## The data`,
            stays part of the answer it is in, so it neither cuts that answer short nor counts as a second
            answer. An id-like heading still starts its own (unknown) answer, so a misspelt id such as
            `## why_scalling` is not silently merged into the answer before it.

    Returns:
        Reflection id → answer text, trimmed.

    Raises:
        BenchtopError: If two sections answer the same id.

    Examples:
        >>> parse_reflections("# Notes\n## why_scaling Why?\nMore demos help.\n")
        {'why_scaling': 'More demos help.'}
        >>> parse_reflections("## why\n<!-- At least 60 words. -->\n")
        {'why': ''}
        >>> parse_reflections("## why\nIt drifts.\n## The data\nToo few demos.\n", ids={"why"})
        {'why': 'It drifts.\n## The data\nToo few demos.'}
    """
    text = _COMMENT.sub("", text)
    answers: dict[str, list[str]] = {}
    current: list[str] | None = None
    fence: str | None = None
    for line in text.splitlines():
        if marker := _FENCE.match(line):
            if fence is None:
                fence = marker[1]
            elif marker[1] == fence:
                fence = None
        heading = None if fence is not None or marker else _HEADING.match(line)
        if heading is None:
            if current is not None:
                current.append(line)
            continue
        words = heading["title"].split()
        key = words[0].rstrip(":") if words else ""
        if ids is not None and key not in ids and not _ID_LIKE.fullmatch(key):
            if current is not None:
                current.append(line)
            continue
        if key in answers:
            raise BenchtopError(
                f"{source} answers `{key}` twice.",
                cause="Each reflection has one `## <id>` section; a second one would be ignored.",
                fix=f"Merge the two `## {key}` sections in {source}.",
            )
        current = answers.setdefault(key, []) if key else None
    return {key: "\n".join(lines).strip() for key, lines in answers.items()}


def read_checks(path: Path) -> dict[str, float]:
    """Read `checks.json`: a JSON object of check id → a finite number.

    Returns:
        The values; empty when the file does not exist.

    Raises:
        BenchtopError: If the file is not such an object.
    """
    text = _read_small_text(path, "The checks file")
    if text is None:
        return {}
    fix = 'Write it as one JSON object of numbers, for example {"fk_error_mm": 0.42}.'
    try:
        data = json.loads(text, parse_constant=_refuse_constant)
    except (ValueError, TypeError) as error:
        raise BenchtopError(
            f"{path} is not valid JSON: {error}.", cause="The file was edited by hand or cut off.", fix=fix
        ) from error
    if not isinstance(data, dict):
        raise BenchtopError(
            f"{path} holds a {type(data).__name__}, not an object.",
            cause="checks.json maps each check id to its measured number.",
            fix=fix,
        )
    values: dict[str, float] = {}
    for key, value in data.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or not _finite(value):
            raise BenchtopError(
                f"Check `{key}` in {path} is {value!r}, not a finite number.",
                cause="Every check is compared with a threshold.",
                fix=fix,
            )
        values[key] = float(value)
    return values


def _finite(value: float) -> bool:
    try:  # An integer too large for a float (`1e400` written out) overflows instead of being infinite.
        return math.isfinite(value)
    except OverflowError:
        return False


def write_checks(checks: Mapping[str, float], path: Path) -> Path:
    """Write check values as `checks.json` (the format `read_checks` reads), keys sorted.

    Args:
        checks: Check id → its measured number.
        path: The file to write; its folder is created if needed.

    Returns:
        The path written.

    Raises:
        ValueError: If a value is not a finite number.
    """
    if bad := sorted(key for key, value in checks.items() if not math.isfinite(value)):
        msg = f"checks {', '.join(bad)} are not finite numbers"
        raise ValueError(msg)
    data = {key: int(value) if float(value).is_integer() else value for key, value in sorted(checks.items())}
    write_text_atomic(json.dumps(data, indent=2) + "\n", path)
    return path


def _refuse_constant(name: str) -> float:
    msg = f"{name} is not a number a check can have"
    raise ValueError(msg)


def _inside(folder: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
    except (OSError, ValueError):
        return False
    return True


def _signature_problem(path: Path) -> str | None:
    signatures = _SIGNATURES.get(path.suffix.lower())
    try:
        with path.open("rb") as handle:
            head = handle.read(512)
    except OSError as error:
        return f"`{path.name}` cannot be read ({error.strerror or error})"
    if path.suffix.lower() == ".svg":
        return None if b"<svg" in head.lower() or b"<?xml" in head.lower() else f"`{path.name}` is not an SVG"
    if signatures is None:
        return None
    if all(head[offset : offset + len(magic)] == magic for offset, magic in signatures):
        return None
    return f"`{path.name}` is not a {path.suffix.lstrip('.').upper()} file (its first bytes do not match)"


def artifact_problem(folder: Path, artifact: ArtifactSpec) -> str | None:  # noqa: PLR0911  (one per problem)
    """Say what is wrong with an artifact file, or return `None` when it is there and usable.

    Args:
        folder: The submission folder the rubric's paths are relative to.
        artifact: The rubric's artifact. Comparison artifacts come from the run, not a file: always `None`.

    Returns:
        One sentence for the report, or `None`.
    """
    if isinstance(artifact, ComparisonArtifact):
        return None
    path = folder / artifact.path
    if not _inside(folder, path):
        return f"`{artifact.path}` points outside the submission folder"
    if isinstance(artifact, DatasetArtifact):
        if not path.is_dir():
            return f"`{artifact.path}` is not a folder"
        if not (path / "meta" / "info.json").is_file():
            return f"`{artifact.path}` is not a LeRobot dataset (no meta/info.json)"
        return None
    if not path.exists():
        return f"`{artifact.path}` does not exist"
    if not path.is_file():
        return f"`{artifact.path}` is not a file"
    if path.stat().st_size == 0:
        return f"`{artifact.path}` is empty"
    if isinstance(artifact, ImageArtifact | VideoArtifact):
        return _signature_problem(path)
    return None


def read_submission(folder: Path, rubric: Rubric, *, read_checks_file: bool = True) -> Submission:
    """Read a submission folder: every artifact's status, the reflection answers and the check values.

    Args:
        folder: The submission folder (the project folder when a learner grades their own work).
        rubric: The rubric, for the artifact paths.
        read_checks_file: Read `checks.json`. A project with a checker measures its checks instead, so
            its submission's own `checks.json` is not read at all (a leftover or broken one cannot fail the
            grade).

    Returns:
        The submission.

    Raises:
        BenchtopError: If `reflections.md` or `checks.json` exists but cannot be used.
    """
    reflections_text = _read_small_text(folder / REFLECTIONS_FILE, "The reflections file")
    reflections = (
        {}
        if reflections_text is None
        else parse_reflections(reflections_text, ids={reflection.id for reflection in rubric.reflections})
    )
    return Submission(
        artifacts={artifact.id: artifact_problem(folder, artifact) for artifact in rubric.artifacts},
        reflections=reflections,
        checks=read_checks(folder / CHECKS_FILE) if read_checks_file else {},
    )


def find_pickles(folder: Path) -> list[Path]:
    """Files under `folder` that only `pickle` can load, and symbolic links that leave the folder.

    Args:
        folder: A submission or checkpoint folder.

    Returns:
        Offending paths relative to `folder`, sorted.
    """
    found: list[Path] = []
    for path in sorted(folder.rglob("*")):
        escapes = path.is_symlink() and not _inside(folder, path)
        if escapes or (path.suffix.lower() in PICKLE_SUFFIXES and path.is_file()):
            found.append(path.relative_to(folder))
    return found
