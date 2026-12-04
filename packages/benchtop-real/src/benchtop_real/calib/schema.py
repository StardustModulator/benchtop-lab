# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The JSON Schema of the calibration check report (`docs/reference/schemas/calib-check.schema.json`).

Regenerate after changing `CalibCheckReport` (a test fails while the committed file is stale):

```bash
uv run python -m benchtop_real.calib.schema            # write docs/reference/schemas/calib-check.schema.json
uv run python -m benchtop_real.calib.schema --check    # exit 1 if it is out of date
```
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from benchtop_core.schema import schema_version_of
from benchtop_real.calib.models import CalibCheckReport

__all__ = ["NAME", "SCHEMA_BASE_URL", "json_schema", "main", "render_schema"]

NAME: Final = "calib-check"
SCHEMA_BASE_URL: Final = "https://stardustmodulator.github.io/benchtop-lab/reference/schemas/"
"""Where the schemas are published (the same as `benchtop_data.schemas.SCHEMA_BASE_URL`, tested)."""
_DEFAULT_DIR: Final = Path("docs/reference/schemas")


def json_schema() -> dict[str, Any]:
    """The JSON Schema (draft 2020-12) of `calib-check.json`, with `$schema`, `$id` and its provenance."""
    header = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"{SCHEMA_BASE_URL}{NAME}.schema.json",
        "$comment": (
            f"Generated from {CalibCheckReport.__module__}.{CalibCheckReport.__name__} "
            f"(schema_version {schema_version_of(CalibCheckReport)}). "
            "Do not edit: run `uv run python -m benchtop_real.calib.schema`."
        ),
    }
    return header | CalibCheckReport.model_json_schema()


def render_schema() -> str:
    """The schema as the exact text committed to the repository (two-space JSON, final newline)."""
    return json.dumps(json_schema(), indent=2, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write the schema, or with `--check` report whether the committed one is stale (exit status 1)."""
    parser = argparse.ArgumentParser(prog="python -m benchtop_real.calib.schema", description=__doc__)
    parser.add_argument("--out", type=Path, default=_DEFAULT_DIR, help="folder of the published schemas")
    parser.add_argument("--check", action="store_true", help="exit 1 if the committed schema is stale")
    args = parser.parse_args(argv)
    path = args.out / f"{NAME}.schema.json"
    if args.check:
        current = path.read_text(encoding="utf-8") if path.is_file() else ""
        if current != render_schema():
            print(f"stale: {path}; run `uv run python -m benchtop_real.calib.schema`", file=sys.stderr)
            return 1
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    path.write_text(render_schema(), encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
