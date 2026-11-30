# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Published JSON Schemas: the files match the models, are valid 2020-12 schemas and fully described."""

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from jsonschema import Draft202012Validator

from benchtop_grade.documents import load_rubric
from benchtop_grade.examples import example_results, example_rubric
from benchtop_grade.schemas import DOCUMENTS, SCHEMA_BASE_URL, json_schema, main, render_schema, stale_schemas

REPO = Path(__file__).resolve().parents[3]
PUBLISHED = REPO / "docs" / "reference" / "schemas"


def _validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(json_schema(name, DOCUMENTS[name]))


def test_committed_schemas_match_the_models() -> None:
    """Snapshot test: after changing a model, run `uv run python -m benchtop_grade.schemas` and commit."""
    assert stale_schemas(PUBLISHED) == [], "Regenerate with: uv run python -m benchtop_grade.schemas"
    published = {p.name for p in PUBLISHED.glob("*.schema.json")}
    assert {
        "results.schema.json",
        "rubric.schema.json",
    } <= published  # other packages publish theirs here too


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_schema_is_valid_draft_2020_12(name: str) -> None:
    schema = json_schema(name, DOCUMENTS[name])
    Draft202012Validator.check_schema(schema)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["$id"] == f"{SCHEMA_BASE_URL}{name}.schema.json"
    assert schema["required"][0] == "schema_version"
    assert schema["properties"]["schema_version"]["const"] == 1
    assert "Do not edit" in schema["$comment"]


def _properties(schema: dict[str, Any]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    yield "(document)", "", schema
    for owner in [schema, *schema.get("$defs", {}).values()]:
        for field, spec in owner.get("properties", {}).items():
            yield owner.get("title", "(document)"), field, spec


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_every_field_is_described(name: str) -> None:
    """Editors show these descriptions while a file is written, so none may be missing."""
    schema = json_schema(name, DOCUMENTS[name])
    undocumented = [
        f"{owner}.{field}" for owner, field, spec in _properties(schema) if not spec.get("description")
    ]
    assert undocumented == []
    for definition in schema["$defs"].values():
        assert "Attributes:" not in definition.get("description", "")


def test_rendered_text_is_stable_json() -> None:
    text = render_schema("rubric", DOCUMENTS["rubric"])
    assert text.endswith("}\n")
    assert json.loads(text) == json_schema("rubric", DOCUMENTS["rubric"])


class TestSchemaAgreesWithModels:
    def test_example_rubric_validates(self) -> None:
        _validator("rubric").validate(example_rubric().model_dump(mode="json"))

    def test_example_rubric_without_optional_nulls_validates(self) -> None:
        dumped = example_rubric().model_dump(mode="json", exclude_none=True)
        _validator("rubric").validate(dumped)

    def test_example_results_validate(self) -> None:
        _validator("results").validate(example_results().model_dump(mode="json"))

    @pytest.mark.parametrize(
        ("path", "value"),
        [
            (("titel",), "typo"),
            (("schema_version",), 2),
            (("suites", 0, "episodes"), 0),
            (("suites", 1, "perturbation", "severity"), 4),
            (("grades", "pass", 0, "op"), "=>"),
            (("grades", "pass", 0, "value"), 60),
            (("artifacts", 0, "kind"), "picture"),
            (("policy_inputs",), []),
        ],
    )
    def test_schema_rejects_what_the_model_rejects(self, path: tuple[str | int, ...], value: object) -> None:
        document = copy.deepcopy(example_rubric().model_dump(mode="json"))
        target: Any = document
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        assert not _validator("rubric").is_valid(document)

    def test_schema_requires_schema_version_in_files(self) -> None:
        document = example_rubric().model_dump(mode="json")
        del document["schema_version"]
        assert not _validator("rubric").is_valid(document)


class TestCommandLine:
    def test_check_fails_on_a_missing_folder(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["--check", str(tmp_path / "schemas")]) == 1
        err = capsys.readouterr().err
        assert "out of date:" in err
        assert "uv run python -m benchtop_grade.schemas" in err

    def test_write_then_check(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        out = tmp_path / "schemas"
        assert main([str(out)]) == 0
        assert "wrote" in capsys.readouterr().out
        assert main(["--check", str(out)]) == 0
        assert "up to date" in capsys.readouterr().out
        assert (out / "rubric.schema.json").read_text(encoding="utf-8") == render_schema(
            "rubric", DOCUMENTS["rubric"]
        )

    def test_check_detects_an_edited_file(self, tmp_path: Path) -> None:
        main([str(tmp_path)])
        (tmp_path / "results.schema.json").write_text("{}\n", encoding="utf-8")
        assert stale_schemas(tmp_path) == [tmp_path / "results.schema.json"]


def test_default_folder_is_refused_outside_the_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main([]) == 2
    assert "Run this from the repository root" in capsys.readouterr().err
    assert not (tmp_path / "docs").exists()


def test_rubric_example_on_the_docs_page_is_valid(tmp_path: Path) -> None:
    """The abridged rubric on docs/reference/schemas/index.md must load as shown."""
    page = (PUBLISHED / "index.md").read_text(encoding="utf-8")
    start = page.index('```yaml title="projects/p3_first_policy/rubric.yaml (abridged)"')
    block = page[page.index("\n", start) + 1 : page.index("```", start + 3)]
    path = tmp_path / "rubric.yaml"
    path.write_text(block, encoding="utf-8")
    rubric = load_rubric(path)
    assert rubric.project == "p3_first_policy"
    _validator("rubric").validate(yaml.safe_load(block))
