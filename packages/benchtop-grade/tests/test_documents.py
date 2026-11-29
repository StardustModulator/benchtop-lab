# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Reading `rubric.yaml` and reading/writing `results.json`, including the ways files go wrong."""

import hashlib
import json
import stat
from pathlib import Path

import pytest
import yaml

from benchtop_core.errors import BenchtopError
from benchtop_grade.documents import dump_results, file_sha256, load_results, load_rubric, write_results
from benchtop_grade.examples import example_results, example_rubric

RUBRIC_YAML = """\
# yaml-language-server: $schema=https://stardustmodulator.github.io/benchtop-lab/reference/schemas/rubric.schema.json
schema_version: 1
project: p3_first_policy
title: "Your first policy"
task: pick_place
policy_inputs: [state, environment_state]
suites:
  - id: nominal
    episodes: 100
grades:
  pass:
    - {suite: nominal, metric: success_lb95, op: ">=", value: 0.60}
"""


def _write(tmp_path: Path, text: str, name: str = "rubric.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


class TestLoadRubric:
    def test_loads_a_valid_rubric(self, tmp_path: Path) -> None:
        rubric = load_rubric(_write(tmp_path, RUBRIC_YAML))
        assert rubric.suites[0].episodes == 100
        assert rubric.grades.pass_[0].op == ">="  # type: ignore[union-attr]

    def test_loads_the_architecture_example(self, tmp_path: Path) -> None:
        rubric = example_rubric()
        path = _write(tmp_path, yaml.safe_dump(rubric.model_dump(mode="json"), sort_keys=False))
        assert load_rubric(path) == rubric

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(BenchtopError, match="does not exist") as excinfo:
            load_rubric(tmp_path / "nope.yaml")
        assert "rerun the command" in excinfo.value.fix

    def test_folder_instead_of_file(self, tmp_path: Path) -> None:
        with pytest.raises(BenchtopError, match="Could not read"):
            load_rubric(tmp_path)

    def test_not_utf8(self, tmp_path: Path) -> None:
        path = tmp_path / "rubric.yaml"
        path.write_bytes(b"title: \xff\xfe\n")
        with pytest.raises(BenchtopError, match="not UTF-8"):
            load_rubric(path)

    def test_duplicate_key_is_an_error_not_last_wins(self, tmp_path: Path) -> None:
        text = RUBRIC_YAML.replace("    episodes: 100\n", "    episodes: 100\n    episodes: 5\n")
        with pytest.raises(BenchtopError, match="found duplicate key 'episodes'") as excinfo:
            load_rubric(_write(tmp_path, text))
        assert "line 10" in excinfo.value.what

    def test_duplicate_key_in_a_flow_mapping(self, tmp_path: Path) -> None:
        text = RUBRIC_YAML.replace("value: 0.60}", "value: 0.60, value: 0.1}")
        with pytest.raises(BenchtopError, match="duplicate key 'value'"):
            load_rubric(_write(tmp_path, text))

    def test_unquoted_comparison_explains_the_quoting(self, tmp_path: Path) -> None:
        text = RUBRIC_YAML.replace('op: ">="', "op: >=")
        with pytest.raises(BenchtopError) as excinfo:
            load_rubric(_write(tmp_path, text))
        assert 'write `op: ">="`' in excinfo.value.cause

    def test_syntax_error(self, tmp_path: Path) -> None:
        with pytest.raises(BenchtopError, match="is not valid YAML"):
            load_rubric(_write(tmp_path, "suites: [nominal\n"))

    @pytest.mark.parametrize("text", ["", "# only a comment\n", "- a\n- b\n", "just text\n"])
    def test_empty_or_non_mapping_file(self, tmp_path: Path, text: str) -> None:
        with pytest.raises(BenchtopError, match="expected a mapping"):
            load_rubric(_write(tmp_path, text))

    def test_missing_schema_version_says_what_to_add(self, tmp_path: Path) -> None:
        with pytest.raises(BenchtopError) as excinfo:
            load_rubric(_write(tmp_path, RUBRIC_YAML.replace("schema_version: 1\n", "")))
        assert "add `schema_version: 1`" in excinfo.value.fix

    def test_invalid_rubric_lists_problems_with_locations(self, tmp_path: Path) -> None:
        text = RUBRIC_YAML.replace("suite: nominal,", "suite: nomnal,")
        with pytest.raises(BenchtopError) as excinfo:
            load_rubric(_write(tmp_path, text))
        assert "unknown suite `nomnal` (known: nominal)" in excinfo.value.what
        assert str(tmp_path / "rubric.yaml") in excinfo.value.what
        assert "rubric.schema.json" in excinfo.value.fix

    def test_unhashable_key_is_a_yaml_error(self, tmp_path: Path) -> None:
        with pytest.raises(BenchtopError, match="unhashable key"):
            load_rubric(_write(tmp_path, "? [a, b]\n: 1\n"))

    def test_unsafe_tags_are_refused(self, tmp_path: Path) -> None:
        text = RUBRIC_YAML + "extra: !!python/object/apply:os.system ['echo hacked']\n"
        with pytest.raises(BenchtopError, match="is not valid YAML"):
            load_rubric(_write(tmp_path, text))

    def test_merge_keys_still_work(self, tmp_path: Path) -> None:
        text = RUBRIC_YAML.replace(
            "suites:\n  - id: nominal\n    episodes: 100\n",
            "suites:\n  - &base {id: nominal, episodes: 100}\n  - {<<: *base, id: mass}\n",
        )
        assert [suite.id for suite in load_rubric(_write(tmp_path, text)).suites] == ["nominal", "mass"]


class TestResultsFiles:
    def test_write_then_load_round_trips(self, tmp_path: Path) -> None:
        original = example_results()
        path = tmp_path / "run" / "results.json"
        write_results(original, path)
        assert load_results(path) == original
        assert [p.name for p in path.parent.iterdir()] == ["results.json"]

    def test_output_is_stable_and_readable(self, tmp_path: Path) -> None:
        text = dump_results(example_results())
        assert text.endswith("}\n")
        assert text.startswith('{\n  "schema_version": 1,\n  "project": "p3_first_policy",')
        assert dump_results(example_results()) == text

    def test_written_file_is_readable_like_a_normal_file(self, tmp_path: Path) -> None:
        """Regression: mkstemp's owner-only mode would hide results from CI artifacts and instructors."""
        reference = tmp_path / "plain.txt"
        reference.write_text("x", encoding="utf-8")
        path = tmp_path / "results.json"
        write_results(example_results(), path)
        assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)

    def test_overwrites_an_existing_file(self, tmp_path: Path) -> None:
        path = tmp_path / "results.json"
        path.write_text("old", encoding="utf-8")
        write_results(example_results(), path)
        assert json.loads(path.read_text(encoding="utf-8"))["project"] == "p3_first_policy"

    def test_write_failure_leaves_no_temporary_file(self, tmp_path: Path) -> None:
        target = tmp_path / "results.json"
        target.mkdir()
        with pytest.raises(BenchtopError, match="Could not write"):
            write_results(example_results(), target)
        assert [p.name for p in tmp_path.iterdir()] == ["results.json"]

    def test_unwritable_parent(self, tmp_path: Path) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("", encoding="utf-8")
        with pytest.raises(BenchtopError, match="Could not write"):
            write_results(example_results(), blocker / "results.json")

    def test_missing_results_file(self, tmp_path: Path) -> None:
        with pytest.raises(BenchtopError, match="does not exist") as excinfo:
            load_results(tmp_path / "results.json")
        assert "benchtop grade" in excinfo.value.fix

    def test_truncated_json(self, tmp_path: Path) -> None:
        text = dump_results(example_results())
        with pytest.raises(BenchtopError, match="is not valid JSON"):
            load_results(_write(tmp_path, text[: len(text) // 2], "results.json"))

    def test_duplicate_json_key(self, tmp_path: Path) -> None:
        text = dump_results(example_results()).replace(
            '"official": true', '"official": true, "official": false'
        )
        with pytest.raises(BenchtopError, match="key 'official' appears twice"):
            load_results(_write(tmp_path, text, "results.json"))

    @pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
    def test_non_finite_numbers_are_refused(self, tmp_path: Path, constant: str) -> None:
        data = json.loads(dump_results(example_results()))
        data["policies"][0]["suites"][0]["rate"] = "PLACEHOLDER"
        text = json.dumps(data).replace('"PLACEHOLDER"', constant)
        with pytest.raises(BenchtopError, match="is not valid JSON"):
            load_results(_write(tmp_path, text, "results.json"))

    def test_edited_summary_is_caught(self, tmp_path: Path) -> None:
        data = json.loads(dump_results(example_results()))
        data["policies"][0]["suites"][0]["successes"] = 10
        with pytest.raises(BenchtopError, match="successes is 10 but 18 episodes succeeded"):
            load_results(_write(tmp_path, json.dumps(data), "results.json"))

    def test_results_from_a_newer_version(self, tmp_path: Path) -> None:
        data = json.loads(dump_results(example_results()))
        data["schema_version"] = 7
        with pytest.raises(BenchtopError, match="newer Benchtop Lab"):
            load_results(_write(tmp_path, json.dumps(data), "results.json"))


def test_file_sha256_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "rubric.yaml"
    payload = RUBRIC_YAML.encode() * 50_000  # larger than one read block
    path.write_bytes(payload)
    assert file_sha256(path) == hashlib.sha256(payload).hexdigest()
