# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Versioned documents: a shared Pydantic base, `schema_version` migrations and readable validation errors.

Every file format Benchtop Lab reads or writes (`rubric.yaml`, `results.json`, dataset-doctor reports, real
evaluation logs) is a [VersionedModel][benchtop_core.schema.VersionedModel] (ARCHITECTURE §5). Each carries an
integer `schema_version`. When a format changes, its version goes up by one and a *migration* (a pure function
from the old document to the next version's document) is registered, so files written by an older Benchtop Lab
keep loading:

```python
def _v1_to_v2(doc: dict[str, Any]) -> dict[str, Any]:
    doc["episodes"] = doc.pop("n")
    return doc


class Suite(VersionedModel):
    schema_migrations: ClassVar[Mapping[int, Migration]] = {1: _v1_to_v2}

    schema_version: Literal[2] = 2
    episodes: int
```

Migrations run before field validation, step by step (1 → 2 → 3 ...), on a deep copy of the input, and also
for nested versioned models. A document from a *newer* Benchtop Lab is refused with an error that says to
upgrade.
"""

import copy
import inspect
import re
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Final, Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from benchtop_core.errors import BenchtopError

__all__ = [
    "Location",
    "Migration",
    "StrictModel",
    "VersionedModel",
    "count_problems",
    "docstring_attributes",
    "format_validation_error",
    "parse_document",
    "raise_problems",
    "schema_version_of",
]

Migration = Callable[[dict[str, Any]], dict[str, Any]]
"""Turns a document of version `N` into one of version `N + 1` (the caller sets the new `schema_version`)."""

_MAX_LISTED_ERRORS: Final = 20


_SECTION: Final = re.compile(
    r"^(Args|Arguments|Attributes|Examples?|Notes?|Raises|Returns|Yields|See Also):\s*$"
)
_ATTRIBUTE: Final = re.compile(r"^    (\w+)(?: \([^)]*\))?: (.*)$")


def docstring_attributes(docstring: str | None) -> tuple[str, dict[str, str]]:
    """Split a Google-style class docstring into its description and its `Attributes:` entries.

    Args:
        docstring: The raw `__doc__`.

    Returns:
        The text before the first section, and attribute name → description (continuation lines joined).
    """
    lines = inspect.cleandoc(docstring or "").splitlines()
    summary: list[str] = []
    attributes: dict[str, str] = {}
    section: str | None = None
    current: str | None = None
    for line in lines:
        if header := _SECTION.match(line):
            section, current = header.group(1), None
        elif section is None:
            summary.append(line)
        elif section == "Attributes" and (entry := _ATTRIBUTE.match(line)):
            current = entry.group(1)
            attributes[current] = entry.group(2).strip()
        elif section == "Attributes" and current is not None and line.startswith("        "):
            attributes[current] += " " + line.strip()
        elif line and not line.startswith(" "):
            section = current = None
            summary.append(line)
    return "\n".join(summary).strip(), attributes


def _describe_from_docstring(schema: dict[str, Any], model: type[Any]) -> None:
    """Describe a schema with the class summary, and each field with its `Attributes:` docstring entry.

    Editors show these descriptions while a rubric is written against the published JSON Schema. A
    description that comes with the field's type (e.g. an identifier's format) is kept after the entry.
    """
    summary, _ = docstring_attributes(model.__doc__)
    attributes: dict[str, str] = {}
    for cls in reversed(model.__mro__):  # entries documented on a base class apply to its subclasses
        attributes |= docstring_attributes(cls.__dict__.get("__doc__"))[1]
    if summary:
        schema["description"] = summary
    properties = schema.get("properties", {})
    for name, field in getattr(model, "model_fields", {}).items():
        key = field.serialization_alias or field.alias or name
        if name in attributes and key in properties:
            extra = f" {field.description}" if field.description else ""
            properties[key]["description"] = attributes[name] + extra


def _versioned_schema(schema: dict[str, Any], model: type[Any]) -> None:
    """Describe the document and mark `schema_version` as required: files must say which version they are."""
    _describe_from_docstring(schema, model)
    required = schema.setdefault("required", [])
    if "schema_version" not in required:
        required.insert(0, "schema_version")


class StrictModel(BaseModel):
    """Base for the records inside documents: immutable, no unknown fields, no `NaN` or infinite floats.

    A typo in a hand-written file (`episods: 100`) is an error rather than silently ignored, and every float
    can be written as valid JSON. In exported JSON Schema the class summary describes the record and each
    `Attributes:` docstring entry describes its field.
    """

    model_config = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False, json_schema_extra=_describe_from_docstring
    )


class VersionedModel(StrictModel):
    """Base for every versioned document.

    Subclasses declare `schema_version: Literal[N] = N` and, once `N > 1`, a `schema_migrations` mapping with
    one migration per older version still supported (`{1: v1_to_v2, 2: v2_to_v3}`). Both are checked when the
    class is created, so a gap in the chain fails at import time rather than on a learner's machine.

    Like [StrictModel][benchtop_core.schema.StrictModel], models are immutable and reject unknown fields and
    non-finite floats. Exported JSON Schema lists `schema_version` as required.

    Attributes:
        schema_migrations: Older `schema_version` → migration to the next version. Empty while `N == 1`.
    """

    model_config = ConfigDict(json_schema_extra=_versioned_schema)

    schema_migrations: ClassVar[Mapping[int, Migration]] = {}

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        current = schema_version_of(cls)
        steps = sorted(cls.schema_migrations)
        expected = list(range(steps[0], current)) if steps else []
        if steps != expected or (steps and steps[0] < 1):
            msg = (
                f"{cls.__name__}.schema_migrations must map each supported older version to the next one "
                f"(versions {expected[0] if expected else current}..{current - 1}); got {steps}."
            )
            raise TypeError(msg)

    @model_validator(mode="before")
    @classmethod
    def _upgrade_schema(cls, data: object) -> object:
        if not isinstance(data, Mapping) or "schema_version" not in data:
            return data
        version = data["schema_version"]
        if not isinstance(version, int) or isinstance(version, bool):
            # Checked here rather than by the Literal field, which would accept `true` and `1.0` as 1.
            raise PydanticCustomError(
                "schema_version_type",
                "schema_version must be a whole number such as 1, found {value}",
                {"value": repr(version)},
            )
        current = schema_version_of(cls)
        if version == current:
            return data
        if version > current:
            raise PydanticCustomError(
                "schema_version_too_new",
                "schema_version {version} was written by a newer Benchtop Lab; this one reads version "
                "{current}. Upgrade with `pip install -U benchtop-lab` (or `uv sync` in a checkout)",
                {"version": version, "current": current},
            )
        oldest = min(cls.schema_migrations, default=current)
        if version < oldest:
            raise PydanticCustomError(
                "schema_version_unsupported",
                "schema_version {version} is not supported; versions {oldest} to {current} are",
                {"version": version, "oldest": oldest, "current": current},
            )
        document = copy.deepcopy(dict(data))
        while version < current:
            try:
                document = cls.schema_migrations[version](document)
            except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
                raise PydanticCustomError(
                    "schema_migration_failed",
                    "could not upgrade this document from schema_version {version} to {next}: {error}",
                    {"version": version, "next": version + 1, "error": f"{type(error).__name__}: {error}"},
                ) from error
            version += 1
            document["schema_version"] = version
        return document


def schema_version_of(model: type[BaseModel]) -> int:
    """Return the current `schema_version` of a versioned model class.

    Args:
        model: A model with a `schema_version: Literal[N] = N` field.

    Returns:
        `N`.

    Raises:
        TypeError: The model has no such field, or its default disagrees with its `Literal`.
    """
    field = model.model_fields.get("schema_version")
    if field is None:
        msg = f"{model.__name__} needs a `schema_version: Literal[N] = N` field."
        raise TypeError(msg)
    annotation = field.annotation
    args = get_args(annotation) if get_origin(annotation) is Literal else ()
    if len(args) != 1 or not isinstance(args[0], int) or args[0] != field.default or args[0] < 1:
        msg = f"{model.__name__}.schema_version must be declared as `Literal[N] = N` with one integer N >= 1."
        raise TypeError(msg)
    return args[0]


def _location(loc: tuple[int | str, ...]) -> str:
    text = ""
    for part in loc:
        if isinstance(part, int):
            text += f"[{part}]"
        elif part.startswith("<"):
            continue  # a union tag such as `<metric criterion>`: not a key the author wrote
        else:
            text += f".{part}" if text else part
    return text or "(top level)"


Location = tuple[int | str, ...]
"""Where a problem is: keys and list indices from the validated model, as in `("grades", "pass", 0)`."""


def raise_problems(problems: list[tuple[Location, str]]) -> None:
    """Raise every cross-field problem a model validator found at once, each at its own location.

    Call it at the end of a `model_validator(mode="after")`; it does nothing when `problems` is empty.
    [format_validation_error][benchtop_core.schema.format_validation_error] lists each problem on its own
    line, located relative to the model (`grades.pass[0].suite: unknown suite ...`).

    Args:
        problems: `(location, message)` pairs, locations relative to the model being validated.

    Raises:
        PydanticCustomError: Of type `document_problems`, carrying the problems in its context.
    """
    if problems:
        summary = "; ".join(f"{_location(loc)}: {message}" for loc, message in problems)
        raise PydanticCustomError(
            "document_problems", "{summary}", {"summary": summary, "problems": [list(p) for p in problems]}
        )


def _problems(error: ValidationError) -> list[tuple[Location, str]]:
    expanded: list[tuple[Location, str]] = []
    for problem in error.errors(include_url=False):
        loc, message, kind = tuple(problem["loc"]), problem["msg"], problem["type"]
        if kind == "document_problems":
            expanded += [
                (loc + tuple(inner), text) for inner, text in problem.get("ctx", {}).get("problems", [])
            ]
            continue
        if kind == "extra_forbidden":
            message = "unknown field (check the spelling against the schema)"
        elif kind == "missing":
            message = "required field is missing"
        elif kind == "value_error":
            message = message.removeprefix("Value error, ")
        expanded.append((loc, message))
    return expanded


def count_problems(error: ValidationError) -> int:
    """Return how many separate problems a validation error holds, counting cross-field ones one by one."""
    return len(_problems(error))


def format_validation_error(error: ValidationError, *, limit: int = _MAX_LISTED_ERRORS) -> list[str]:
    """Turn a Pydantic validation error into one readable line per problem.

    Args:
        error: The error raised by `model_validate` or `model_validate_json`.
        limit: Most problems to list; the rest are summarised in a last line.

    Returns:
        Lines such as `grades.pass[0].suite: unknown suite 'nomnal' (known: nominal, mass)`.
    """
    problems = _problems(error)
    lines = [f"{_location(loc)}: {message}" for loc, message in problems[:limit]]
    if len(problems) > limit:
        lines.append(f"... and {len(problems) - limit} more")
    return lines


def parse_document[M: VersionedModel](model: type[M], data: object, *, source: str, fix: str) -> M:
    """Validate a document read from a file, migrating older versions and explaining every problem.

    Unlike `model.model_validate`, the document must state its `schema_version` (Python callers may omit it
    and get the current version), and failures raise one [BenchtopError][benchtop_core.errors.BenchtopError]
    that lists each problem with its location. Only the top-level document must state its version: a nested
    versioned record without `schema_version` (such as the fingerprint inside a results file) is read as the
    current version, although the published JSON Schema asks writers to include it.

    Args:
        model: The versioned model to validate against.
        data: The parsed file contents (a mapping, from YAML or JSON).
        source: What the document is, for messages, e.g. `projects/p3_first_policy/rubric.yaml`.
        fix: The next step to suggest when validation fails.

    Returns:
        The validated (and, if needed, migrated) model.

    Raises:
        BenchtopError: The document is not a mapping, has no `schema_version`, or does not validate.
    """
    current = schema_version_of(model)
    if not isinstance(data, Mapping):
        raise BenchtopError(
            f"{source} is not a {model.__name__} document: expected a mapping of fields at the top level, "
            f"found {type(data).__name__}.",
            cause="the file is empty, truncated or not this kind of file.",
            fix=fix,
        )
    if "schema_version" not in data:
        raise BenchtopError(
            f"{source} does not say which schema_version it uses.",
            cause="the `schema_version` field is missing.",
            fix=f"add `schema_version: {current}` at the top of the file, then {fix}",
        )
    try:
        return model.model_validate(data)
    except ValidationError as error:
        problems = format_validation_error(error)
        count = count_problems(error)
        listed = "\n".join(f"  - {line}" for line in problems)
        noun = "problem" if count == 1 else "problems"
        raise BenchtopError(
            f"{source} is not a valid {model.__name__} ({count} {noun}):\n{listed}\n",
            cause="a field is missing, misspelled, out of range or refers to something that does not exist.",
            fix=fix,
        ) from error
