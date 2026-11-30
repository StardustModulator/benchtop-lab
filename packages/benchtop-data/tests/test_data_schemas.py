# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The published doctor JSON Schemas match their models, is valid 2020-12 and describes every field."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from benchtop_data import run_checks
from benchtop_data.schemas import DOCUMENTS, SCHEMA_BASE_URL, json_schema, main, render_schema, stale_schemas
from benchtop_data.synthetic import replace_episode, synthetic_dataset

REPO = Path(__file__).resolve().parents[3]
PUBLISHED = REPO / "docs" / "reference" / "schemas"
NAME = "doctor-report"


def _report() -> dict[str, Any]:
    dataset = synthetic_dataset(8, seed=2)
    action = dataset.episodes[3].values["action"].copy()
    action[4, 0] = 200.0
    report = run_checks(replace_episode(dataset, 3, action=action))
    assert report.findings
    doc: dict[str, Any] = json.loads(report.model_dump_json())
    return doc


def test_committed_schema_matches_the_model() -> None:
    """Snapshot test: after changing a model, run `uv run python -m benchtop_data.schemas` and commit."""
    assert stale_schemas(PUBLISHED) == [], "Regenerate with: uv run python -m benchtop_data.schemas"


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_schema_is_valid_draft_2020_12(name: str) -> None:
    schema = json_schema(name, DOCUMENTS[name])
    Draft202012Validator.check_schema(schema)
    assert schema["$id"] == f"{SCHEMA_BASE_URL}{name}.schema.json"
    assert schema["required"][0] == "schema_version"
    assert "Do not edit" in schema["$comment"]


def _properties(schema: dict[str, Any]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    for owner in [schema, *schema.get("$defs", {}).values()]:
        for field, spec in owner.get("properties", {}).items():
            yield owner.get("title", "(document)"), field, spec


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_every_field_is_described(name: str) -> None:
    schema = json_schema(name, DOCUMENTS[name])
    undocumented = [
        f"{owner}.{field}" for owner, field, spec in _properties(schema) if not spec.get("description")
    ]
    assert undocumented == []


def test_a_real_report_validates_and_typos_do_not() -> None:
    validator = Draft202012Validator(json_schema(NAME, DOCUMENTS[NAME]))
    doc = _report()
    validator.validate(doc)
    assert not validator.is_valid(doc | {"scor": 3})
    assert not validator.is_valid(doc | {"score": 101})
    bad = json.loads(json.dumps(doc))
    bad["findings"][0]["severity"] = "fatal"
    assert not validator.is_valid(bad)


def test_command_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["--check", str(tmp_path)]) == 1
    assert "uv run python -m benchtop_data.schemas" in capsys.readouterr().err
    assert main([str(tmp_path)]) == 0
    assert main(["--check", str(tmp_path)]) == 0
    assert (tmp_path / f"{NAME}.schema.json").read_text(encoding="utf-8") == render_schema(
        NAME, DOCUMENTS[NAME]
    )
    monkeypatch.chdir(tmp_path)
    assert main([]) == 2
