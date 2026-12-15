# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The JSON Schemas of the clinic's files: `case.json`, a learner's diagnosis sheet and `deployment.json`.

They are published as `docs/reference/schemas/clinic-case.schema.json`, `clinic-diagnoses.schema.json` and
`clinic-deployment.schema.json`. Regenerate after changing `CaseFile`, `DiagnosisSheet` or `DeploymentRecord`
(a test fails while a committed file is stale):

```bash
uv run python -m benchtop_lab.clinic.schema            # write them into docs/reference/schemas/
uv run python -m benchtop_lab.clinic.schema --check    # exit 1 if one is out of date
```
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from benchtop_core.schema import VersionedModel, schema_version_of
from benchtop_data.schemas import SCHEMA_BASE_URL
from benchtop_lab.clinic.diagnosis import SCHEMA_NAME, DiagnosisSheet
from benchtop_lab.clinic.models import CaseFile, DeploymentRecord

__all__ = ["NAME", "SCHEMAS", "json_schema", "main", "render_schema"]

NAME: Final = "clinic-case"
"""The name of `case.json`'s schema."""

SCHEMAS: Final[dict[str, type[VersionedModel]]] = {
    NAME: CaseFile,
    SCHEMA_NAME: DiagnosisSheet,
    "clinic-deployment": DeploymentRecord,
}
"""Every published clinic schema: name → the model it is generated from."""
_DEFAULT_DIR: Final = Path("docs/reference/schemas")


def json_schema(name: str = NAME) -> dict[str, Any]:
    """The JSON Schema (draft 2020-12) named `name`, with `$schema`, `$id` and how it was generated.

    Args:
        name: A key of `SCHEMAS`; by default `case.json`'s.
    """
    model = SCHEMAS[name]
    header = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"{SCHEMA_BASE_URL}{name}.schema.json",
        "$comment": (
            f"Generated from {model.__module__}.{model.__name__} "
            f"(schema_version {schema_version_of(model)}). "
            "Do not edit: run `uv run python -m benchtop_lab.clinic.schema`."
        ),
    }
    return header | model.model_json_schema()


def render_schema(name: str = NAME) -> str:
    """A schema as the exact text committed to the repository (two-space JSON, final newline)."""
    return json.dumps(json_schema(name), indent=2, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write the schemas, or with `--check` report whether a committed one is stale (exit status 1)."""
    parser = argparse.ArgumentParser(prog="python -m benchtop_lab.clinic.schema", description=__doc__)
    parser.add_argument("--out", type=Path, default=_DEFAULT_DIR, help="folder of the published schemas")
    parser.add_argument("--check", action="store_true", help="exit 1 if the committed schema is stale")
    args = parser.parse_args(argv)
    if args.check:
        stale = 0
        for name in SCHEMAS:
            path = args.out / f"{name}.schema.json"
            current = path.read_text(encoding="utf-8") if path.is_file() else ""
            if current != render_schema(name):
                print(f"stale: {path}; run `uv run python -m benchtop_lab.clinic.schema`", file=sys.stderr)
                stale = 1
        return stale
    args.out.mkdir(parents=True, exist_ok=True)
    for name in SCHEMAS:
        path = args.out / f"{name}.schema.json"
        path.write_text(render_schema(name), encoding="utf-8")
        print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
