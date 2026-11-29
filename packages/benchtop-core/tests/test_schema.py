# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Versioned models: migration hooks, version checks and readable validation errors."""

import json
import math
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import pytest
from pydantic import ValidationError, model_validator

from benchtop_core.errors import BenchtopError
from benchtop_core.fingerprint import EnvironmentFingerprint
from benchtop_core.schema import (
    Location,
    Migration,
    StrictModel,
    VersionedModel,
    count_problems,
    docstring_attributes,
    format_validation_error,
    parse_document,
    raise_problems,
    schema_version_of,
)


def _v1_to_v2(doc: dict[str, Any]) -> dict[str, Any]:
    doc["episodes"] = doc.pop("n")
    return doc


def _v2_to_v3(doc: dict[str, Any]) -> dict[str, Any]:
    doc["tags"] = [doc.pop("tag")] if "tag" in doc else []
    return doc


def _rename_name_to_label(doc: dict[str, Any]) -> dict[str, Any]:
    doc["label"] = doc.pop("name")
    return doc


class _Inner(VersionedModel):
    schema_migrations: ClassVar[Mapping[int, Migration]] = {1: _rename_name_to_label}

    schema_version: Literal[2] = 2
    label: str


class _Doc(VersionedModel):
    schema_migrations: ClassVar[Mapping[int, Migration]] = {1: _v1_to_v2, 2: _v2_to_v3}

    schema_version: Literal[3] = 3
    episodes: int
    tags: list[str]
    inner: _Inner | None = None


class _Plain(VersionedModel):
    schema_version: Literal[1] = 1
    rate: float


class TestMigrations:
    def test_current_version_validates_unchanged(self) -> None:
        doc = _Doc.model_validate({"schema_version": 3, "episodes": 5, "tags": ["a"]})
        assert (doc.schema_version, doc.episodes, doc.tags) == (3, 5, ["a"])

    def test_old_document_is_migrated_step_by_step(self) -> None:
        doc = _Doc.model_validate({"schema_version": 1, "n": 7, "tag": "nominal"})
        assert (doc.schema_version, doc.episodes, doc.tags) == (3, 7, ["nominal"])

    def test_migration_starts_from_the_stated_version(self) -> None:
        doc = _Doc.model_validate({"schema_version": 2, "episodes": 4})
        assert (doc.episodes, doc.tags) == (4, [])

    def test_nested_versioned_models_migrate_independently(self) -> None:
        doc = _Doc.model_validate(
            {"schema_version": 3, "episodes": 1, "tags": [], "inner": {"schema_version": 1, "name": "x"}}
        )
        assert doc.inner == _Inner(label="x")

    def test_json_input_is_migrated_too(self) -> None:
        doc = _Doc.model_validate_json(json.dumps({"schema_version": 1, "n": 2}))
        assert doc.episodes == 2

    def test_input_mapping_is_not_mutated(self) -> None:
        inner = {"schema_version": 1, "name": "y"}
        raw: dict[str, Any] = {"schema_version": 1, "n": 3, "tag": "t", "inner": inner}
        snapshot = json.dumps(raw, sort_keys=True)
        _Doc.model_validate(raw)
        assert json.dumps(raw, sort_keys=True) == snapshot

    def test_round_trip_keeps_the_current_version(self) -> None:
        doc = _Doc.model_validate({"schema_version": 1, "n": 9})
        assert _Doc.model_validate_json(doc.model_dump_json()) == doc
        assert json.loads(doc.model_dump_json())["schema_version"] == 3

    def test_python_callers_may_omit_the_version(self) -> None:
        assert _Doc(episodes=1, tags=[]).schema_version == 3


class TestVersionErrors:
    def test_newer_document_is_refused_with_an_upgrade_hint(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            _Doc.model_validate({"schema_version": 4, "episodes": 1, "tags": []})
        (problem,) = excinfo.value.errors()
        assert problem["type"] == "schema_version_too_new"
        assert "pip install -U benchtop-lab" in problem["msg"]

    @pytest.mark.parametrize("version", [0, -1])
    def test_versions_older_than_the_chain_are_refused(self, version: int) -> None:
        with pytest.raises(ValidationError) as excinfo:
            _Doc.model_validate({"schema_version": version, "n": 1})
        assert excinfo.value.errors()[0]["type"] == "schema_version_unsupported"

    def test_unversioned_model_refuses_older_versions(self) -> None:
        with pytest.raises(ValidationError, match="not supported"):
            _Plain.model_validate({"schema_version": 0, "rate": 0.5})

    @pytest.mark.parametrize("version", ["1", 1.0, True, None])
    def test_non_integer_versions_are_refused(self, version: object) -> None:
        with pytest.raises(ValidationError) as excinfo:
            _Plain.model_validate({"schema_version": version, "rate": 0.5})
        (problem,) = excinfo.value.errors()
        assert problem["type"] == "schema_version_type"
        assert repr(version) in problem["msg"]


class TestClassChecks:
    def test_gap_in_the_migration_chain_fails_at_class_creation(self) -> None:
        with pytest.raises(TypeError, match="schema_migrations"):

            class _Gap(VersionedModel):
                schema_migrations: ClassVar[Mapping[int, Migration]] = {1: _v1_to_v2}

                schema_version: Literal[3] = 3

    def test_migration_from_the_current_version_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="schema_migrations"):

            class _Ahead(VersionedModel):
                schema_migrations: ClassVar[Mapping[int, Migration]] = {1: _v1_to_v2}

                schema_version: Literal[1] = 1

    def test_missing_version_field_fails_at_class_creation(self) -> None:
        with pytest.raises(TypeError, match="needs a `schema_version"):

            class _NoVersion(VersionedModel):
                name: str

    def test_default_must_match_the_literal(self) -> None:
        with pytest.raises(TypeError, match="Literal\\[N\\] = N"):

            class _Mismatch(VersionedModel):
                schema_version: Literal[2] = 1  # type: ignore[assignment]

    def test_schema_version_of_reads_the_literal(self) -> None:
        assert schema_version_of(_Doc) == 3
        assert schema_version_of(EnvironmentFingerprint) == 1


class TestStrictness:
    def test_unknown_fields_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            _Plain.model_validate({"schema_version": 1, "rate": 0.5, "rte": 0.4})

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    def test_non_finite_floats_are_rejected(self, value: float) -> None:
        with pytest.raises(ValidationError):
            _Plain(rate=value)

    def test_models_are_immutable(self) -> None:
        plain = _Plain(rate=0.5)
        with pytest.raises(ValidationError):
            plain.rate = 0.6

    def test_strict_records_share_the_rules(self) -> None:
        class _Record(StrictModel):
            value: float

        with pytest.raises(ValidationError):
            _Record.model_validate({"value": 1.0, "extra": 1})
        with pytest.raises(ValidationError):
            _Record(value=math.nan)

    def test_json_schema_requires_schema_version(self) -> None:
        schema = _Plain.model_json_schema()
        assert schema["required"][0] == "schema_version"
        assert schema["properties"]["schema_version"]["const"] == 1
        assert "schema_version" not in StrictModel.model_json_schema().get("required", [])


class TestParseDocument:
    def test_valid_document(self) -> None:
        doc = parse_document(_Doc, {"schema_version": 1, "n": 2}, source="doc.yaml", fix="edit it.")
        assert doc.episodes == 2

    def test_missing_schema_version_names_the_line_to_add(self) -> None:
        with pytest.raises(BenchtopError) as excinfo:
            parse_document(_Doc, {"episodes": 1, "tags": []}, source="doc.yaml", fix="edit it.")
        assert "doc.yaml" in excinfo.value.what
        assert "schema_version: 3" in excinfo.value.fix

    @pytest.mark.parametrize("data", [None, [], "text", 3])
    def test_non_mapping_is_refused(self, data: object) -> None:
        with pytest.raises(BenchtopError, match="expected a mapping"):
            parse_document(_Doc, data, source="doc.yaml", fix="edit it.")

    def test_every_problem_is_listed_with_its_location(self) -> None:
        with pytest.raises(BenchtopError) as excinfo:
            parse_document(
                _Doc,
                {"schema_version": 3, "episodes": "many", "tags": [1, 2], "colour": "red"},
                source="doc.yaml",
                fix="edit it.",
            )
        what = excinfo.value.what
        assert "(4 problems)" in what
        assert "episodes: Input should be a valid integer" in what
        assert "tags[0]:" in what
        assert "tags[1]:" in what
        assert "colour: unknown field" in what
        assert excinfo.value.fix == "edit it."

    def test_too_new_document_explains_the_upgrade(self) -> None:
        with pytest.raises(BenchtopError, match="newer Benchtop Lab"):
            parse_document(_Plain, {"schema_version": 2, "rate": 1.0}, source="doc.json", fix="upgrade.")


class TestFormatValidationError:
    def test_long_error_lists_are_truncated(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            _Doc.model_validate({"schema_version": 3, "episodes": 1, "tags": list(range(30))})
        lines = format_validation_error(excinfo.value, limit=5)
        assert len(lines) == 6
        assert lines[-1] == "... and 25 more"

    def test_missing_field_wording(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            _Plain.model_validate({"schema_version": 1})
        assert format_validation_error(excinfo.value) == ["rate: required field is missing"]

    def test_model_level_errors_have_a_readable_location(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            _Plain.model_validate({"schema_version": 9, "rate": 1.0})
        (line,) = format_validation_error(excinfo.value)
        assert line.startswith("(top level): schema_version 9")


class TestDocstringAttributes:
    def test_summary_and_attributes(self) -> None:
        doc = """One line.

        More detail.

        Attributes:
            name: The name,
                continued here.
            count (int): How many.

        Example:
            ignored: not an attribute
        """
        summary, attributes = docstring_attributes(doc)
        assert summary == "One line.\n\nMore detail."
        assert attributes == {"name": "The name, continued here.", "count": "How many."}

    def test_text_after_a_section_returns_to_the_summary(self) -> None:
        summary, attributes = docstring_attributes("Head.\n\nRaises:\n    KeyError: missing.\nTail.")
        assert (summary, attributes) == ("Head.\n\nTail.", {})

    def test_no_docstring(self) -> None:
        assert docstring_attributes(None) == ("", {})

    def test_schema_descriptions_come_from_the_docstring(self) -> None:
        class _Described(StrictModel):
            """A described record.

            Attributes:
                rate: Fraction of successes.
            """

            rate: float

        schema = _Described.model_json_schema()
        assert schema["description"] == "A described record."
        assert schema["properties"]["rate"]["description"] == "Fraction of successes."


def _broken_v1_to_v2(doc: dict[str, Any]) -> dict[str, Any]:
    doc["label"] = doc.pop("name")  # KeyError when an old file lacks `name`
    return doc


class _Fragile(VersionedModel):
    schema_migrations: ClassVar[Mapping[int, Migration]] = {1: _broken_v1_to_v2}

    schema_version: Literal[2] = 2
    label: str


class _Linked(StrictModel):
    first: str
    second: str

    @model_validator(mode="after")
    def _check(self) -> "_Linked":
        problems: list[tuple[Location, str]] = []
        if self.first == "bad":
            problems.append((("first",), "first is bad"))
        if self.second == "bad":
            problems.append((("second",), "second is bad"))
        raise_problems(problems)
        return self


class _Holder(VersionedModel):
    schema_version: Literal[1] = 1
    items: list[_Linked]


class TestProblemsAndMigrationFailures:
    def test_failing_migration_is_a_validation_error_not_a_crash(self) -> None:
        with pytest.raises(BenchtopError) as excinfo:
            parse_document(_Fragile, {"schema_version": 1}, source="old.json", fix="regenerate it.")
        assert "could not upgrade this document from schema_version 1 to 2: KeyError" in excinfo.value.what

    def test_cross_field_problems_are_listed_at_their_own_locations(self) -> None:
        data = {
            "schema_version": 1,
            "items": [{"first": "ok", "second": "ok"}, {"first": "bad", "second": "bad"}],
        }
        with pytest.raises(BenchtopError) as excinfo:
            parse_document(_Holder, data, source="doc.yaml", fix="edit it.")
        what = excinfo.value.what
        assert "(2 problems)" in what
        assert "items[1].first: first is bad" in what
        assert "items[1].second: second is bad" in what

    def test_no_problems_raises_nothing(self) -> None:
        assert _Linked(first="ok", second="ok").first == "ok"

    def test_plain_pydantic_message_still_names_every_problem(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            _Linked(first="bad", second="bad")
        assert count_problems(excinfo.value) == 2
        assert "first: first is bad; second: second is bad" in str(excinfo.value)
