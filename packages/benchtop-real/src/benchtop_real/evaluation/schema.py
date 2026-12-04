# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The JSON Schema of the real evaluation log (`docs/reference/schemas/real-eval.schema.json`).

Regenerate after changing `RealEvalLog` (a test fails while the committed file is stale):

```bash
uv run python -m benchtop_real.evaluation.schema          # write docs/reference/schemas/real-eval.schema.json
uv run python -m benchtop_real.evaluation.schema --check  # exit 1 if it is out of date
```
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from benchtop_core.schema import schema_version_of
from benchtop_real.calib.schema import SCHEMA_BASE_URL
from benchtop_real.evaluation.models import RealEvalLog

__all__ = ["NAME", "SCHEMA_BASE_URL", "json_schema", "main", "render_schema"]

NAME: Final = "real-eval"
_DEFAULT_DIR: Final = Path("docs/reference/schemas")


def json_schema() -> dict[str, Any]:
    """The JSON Schema (draft 2020-12) of `real-eval.json`, with `$schema`, `$id` and its provenance."""
    header = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"{SCHEMA_BASE_URL}{NAME}.schema.json",
        "$comment": (
            f"Generated from {RealEvalLog.__module__}.{RealEvalLog.__name__} "
            f"(schema_version {schema_version_of(RealEvalLog)}). "
            "Do not edit: run `uv run python -m benchtop_real.evaluation.schema`."
        ),
    }
    return header | RealEvalLog.model_json_schema()


def render_schema() -> str:
    """The schema as the exact text committed to the repository (two-space JSON, final newline)."""
    return json.dumps(json_schema(), indent=2, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write the schema, or with `--check` report whether the committed one is stale (exit status 1)."""
    parser = argparse.ArgumentParser(prog="python -m benchtop_real.evaluation.schema", description=__doc__)
    parser.add_argument("--out", type=Path, default=_DEFAULT_DIR, help="folder of the published schemas")
    parser.add_argument("--check", action="store_true", help="exit 1 if the committed schema is stale")
    args = parser.parse_args(argv)
    path = args.out / f"{NAME}.schema.json"
    if args.check:
        current = path.read_text(encoding="utf-8") if path.is_file() else ""
        if current != render_schema():
            print(f"stale: {path}; run `uv run python -m benchtop_real.evaluation.schema`", file=sys.stderr)
            return 1
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    path.write_text(render_schema(), encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
