# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""JSON Schemas of the grader's files, generated from the models and published in `docs/reference/schemas/`.

Regenerate after changing a model (a test fails while the committed files are stale):

```bash
uv run python -m benchtop_grade.schemas            # write docs/reference/schemas/*.schema.json
uv run python -m benchtop_grade.schemas --check    # exit 1 if they are out of date
```

Editors can check a rubric as it is typed: point the YAML language server at the published schema with a
first line `# yaml-language-server: $schema=<SCHEMA_BASE_URL>rubric.schema.json`.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from benchtop_core.schema import VersionedModel, schema_version_of
from benchtop_grade.models import Results, Rubric

__all__ = [
    "DOCUMENTS",
    "SCHEMA_BASE_URL",
    "json_schema",
    "main",
    "render_schema",
    "stale_schemas",
    "write_schemas",
]

SCHEMA_BASE_URL: Final = "https://stardustmodulator.github.io/benchtop-lab/reference/schemas/"
"""Where the docs site publishes the schemas; used as each schema's `$id`."""

DOCUMENTS: Final[Mapping[str, type[VersionedModel]]] = {"rubric": Rubric, "results": Results}
"""File stem → model. `rubric` → `rubric.schema.json`."""

_DEFAULT_DIR: Final = Path("docs/reference/schemas")


def json_schema(name: str, model: type[VersionedModel]) -> dict[str, Any]:
    """Return the JSON Schema (draft 2020-12) of a versioned document.

    Args:
        name: File stem, e.g. `rubric`.
        model: The model, e.g. `Rubric`.

    Returns:
        The schema, with `$schema`, `$id` and a `$comment` saying how it was generated.
    """
    body = model.model_json_schema()
    header = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"{SCHEMA_BASE_URL}{name}.schema.json",
        "$comment": (
            f"Generated from {model.__module__.rsplit('.', 1)[0]}.{model.__name__} "
            f"(schema_version {schema_version_of(model)}). "
            "Do not edit: run `uv run python -m benchtop_grade.schemas`."
        ),
    }
    return header | body


def render_schema(name: str, model: type[VersionedModel]) -> str:
    """Return the schema as the exact text committed to the repository (two-space JSON, final newline)."""
    return json.dumps(json_schema(name, model), indent=2, ensure_ascii=False) + "\n"


def write_schemas(out_dir: Path) -> list[Path]:
    """Write every schema into a folder, creating it if needed.

    Args:
        out_dir: Destination folder.

    Returns:
        The files written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, model in DOCUMENTS.items():
        path = out_dir / f"{name}.schema.json"
        path.write_text(render_schema(name, model), encoding="utf-8", newline="\n")
        written.append(path)
    return written


def stale_schemas(out_dir: Path) -> list[Path]:
    """Return the schema files in a folder that are missing or differ from the models.

    Args:
        out_dir: Folder holding the committed schemas.

    Returns:
        The stale or missing files; empty when everything is up to date.
    """
    stale = []
    for name, model in DOCUMENTS.items():
        path = out_dir / f"{name}.schema.json"
        if not path.is_file() or path.read_text(encoding="utf-8") != render_schema(name, model):
            stale.append(path)
    return stale


def main(argv: Sequence[str] | None = None) -> int:
    """Write or check the schemas; the entry point of `python -m benchtop_grade.schemas`.

    Args:
        argv: Command-line arguments (defaults to `sys.argv[1:]`).

    Returns:
        The exit code: 0 on success, 1 when `--check` finds stale files, 2 when run outside the repository
        root without an output folder.
    """
    parser = argparse.ArgumentParser(
        prog="python -m benchtop_grade.schemas", description="Write or check the grader's JSON Schemas."
    )
    parser.add_argument("out_dir", nargs="?", type=Path, default=_DEFAULT_DIR, help="default: %(default)s")
    parser.add_argument("--check", action="store_true", help="only check that the files are up to date")
    args = parser.parse_args(argv)
    if args.out_dir == _DEFAULT_DIR and not Path("docs").is_dir():
        print(
            f"No docs/ folder here, so {_DEFAULT_DIR} would be created in the wrong place. "
            "Run this from the repository root, or pass the output folder.",
            file=sys.stderr,
        )
        return 2
    if args.check:
        stale = stale_schemas(args.out_dir)
        for path in stale:
            print(f"out of date: {path}", file=sys.stderr)
        if stale:
            print("Regenerate with: uv run python -m benchtop_grade.schemas", file=sys.stderr)
            return 1
        print(f"Schemas in {args.out_dir} are up to date.")
        return 0
    for path in write_schemas(args.out_dir):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
