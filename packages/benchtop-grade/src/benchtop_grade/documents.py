# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Read and write the grader's files: `rubric.yaml` and `results.json`.

Loading is strict about things YAML and JSON let slide silently: a key given twice is an error (PyYAML and
`json` would keep the last one), `NaN`/`Infinity` are refused, and every problem is reported with its
location and the next step. Writing is atomic, so an interrupted run never leaves half a `results.json`.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Final

import yaml
from pydantic import BaseModel

from benchtop_core.errors import BenchtopError
from benchtop_core.schema import VersionedModel, parse_document
from benchtop_grade.models import Results, Rubric

__all__ = [
    "dump_results",
    "file_sha256",
    "load_results",
    "load_rubric",
    "load_yaml_document",
    "write_results",
    "write_text_atomic",
]

_RUBRIC_FIX: Final = (
    "correct the listed fields (schema: docs/reference/schemas/rubric.schema.json), then rerun the command."
)
_RESULTS_FIX: Final = (
    "regenerate it with `benchtop grade`; results files are written by the grader and should not be edited."
)


_MERGE_TAG: Final = "tag:yaml.org,2002:merge"


class _UniqueKeyLoader(yaml.SafeLoader):
    """`yaml.SafeLoader` that refuses a mapping key given twice instead of keeping the last value."""


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> object:
    seen: set[object] = set()
    for key_node, _ in node.value:
        if key_node.tag == _MERGE_TAG:  # `<<: *base` keys may be overridden; PyYAML merges them below
            continue
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in seen
            seen.add(key)
        except TypeError:  # an unhashable key: PyYAML reports it below
            continue
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while reading a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


def _read_text(path: Path, what: str, fix: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise BenchtopError(
            f"{what} {path} does not exist.", cause="the path is misspelled or the file was moved.", fix=fix
        ) from error
    except (OSError, UnicodeDecodeError) as error:
        raise BenchtopError(
            f"Could not read {what} {path}: {error}.",
            cause="the file is unreadable, a folder, or not UTF-8 text.",
            fix=fix,
        ) from error


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes as 64 lower-case hex characters (e.g. `Results.rubric_sha256`).

    Args:
        path: The file.

    Returns:
        The hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rubric(path: Path) -> Rubric:
    """Load and validate a `rubric.yaml`.

    Args:
        path: The rubric file.

    Returns:
        The validated rubric.

    Raises:
        BenchtopError: The file is missing, is not valid YAML, repeats a key, or does not validate (each
            problem is listed with its location).
    """
    return load_yaml_document(Rubric, path, what="Rubric", fix=_RUBRIC_FIX)


def load_yaml_document[M: VersionedModel](model: type[M], path: Path, *, what: str, fix: str) -> M:
    """Load and validate a versioned YAML document, refusing keys given twice.

    Args:
        model: The versioned model to validate against.
        path: The YAML file.
        what: What the file is, for messages, e.g. `Rubric` or `Quiz`.
        fix: The next step to suggest when the file cannot be used.

    Returns:
        The validated document.

    Raises:
        BenchtopError: The file is missing, is not valid YAML, repeats a key, or does not validate (each
            problem is listed with its location).
    """
    text = _read_text(path, what, fix)
    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506  (a SafeLoader subclass)
    except yaml.YAMLError as error:
        raise BenchtopError(
            f"{path} is not valid YAML: {error}",
            cause='a syntax error, a key given twice, or an unquoted `>` value (write `op: ">="`).',
            fix=fix,
        ) from error
    return parse_document(model, data, source=str(path), fix=fix)


def _refuse_constant(name: str) -> float:
    msg = f"{name} is not a number JSON allows"
    raise ValueError(msg)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            msg = f"key {key!r} appears twice in one object"
            raise ValueError(msg)
        result[key] = value
    return result


def load_results(path: Path) -> Results:
    """Load and validate a `results.json`, migrating files written by older versions.

    Args:
        path: The results file.

    Returns:
        The validated results.

    Raises:
        BenchtopError: The file is missing, is not valid JSON, or does not validate.
    """
    text = _read_text(path, "Results file", _RESULTS_FIX)
    try:
        data = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_refuse_constant)
    except ValueError as error:  # json.JSONDecodeError is a ValueError
        raise BenchtopError(
            f"{path} is not valid JSON: {error}.",
            cause="the file was truncated, hand-edited or is not a results file.",
            fix=_RESULTS_FIX,
        ) from error
    return parse_document(Results, data, source=str(path), fix=_RESULTS_FIX)


def dump_results(results: BaseModel) -> str:
    """Serialise a document as stable, human-diffable JSON: two-space indent, UTF-8, a final newline.

    Args:
        results: The model to serialise (usually `Results`).

    Returns:
        The JSON text.
    """
    return results.model_dump_json(indent=2) + "\n"


def _current_umask() -> int:
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


def write_results(results: Results, path: Path) -> None:
    """Write a `results.json` atomically: a synced temporary file in the same folder, then a rename.

    Args:
        results: The results to write.
        path: Destination; its folder is created if needed.

    Raises:
        BenchtopError: The folder cannot be created or written.
    """
    write_text_atomic(dump_results(results), path)


def write_text_atomic(text: str, path: Path) -> None:
    """Write a UTF-8 text file atomically: a synced temporary file in the same folder, then a rename.

    A reader never sees a half-written file, and an interrupted write leaves the old file in place.

    Args:
        text: The file's content.
        path: Destination; its folder is created if needed.

    Raises:
        BenchtopError: The folder cannot be created or written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            # mkstemp creates the file readable by its owner only; give it the mode a normal write would.
            Path(temporary).chmod(0o666 & ~_current_umask())
            Path(temporary).replace(path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
    except OSError as error:
        raise BenchtopError(
            f"Could not write {path}: {error}.",
            cause="the folder is read-only, the disk is full, or the path names a folder.",
            fix="write to a folder you can write to, or free disk space, then rerun the command.",
        ) from error
