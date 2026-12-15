# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Reading hand-ins (`benchtop_grade.submission`) and `--policy` options (`benchtop_grade.policy_spec`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchtop_core.errors import BenchtopError
from benchtop_grade.adapters import CallableAdapter, ExpertAdapter, ReplayAdapter
from benchtop_grade.models import Rubric
from benchtop_grade.policy_spec import PolicySpec, assign_policies, load_policy, parse_policy_spec
from benchtop_grade.submission import (
    artifact_problem,
    find_pickles,
    parse_reflections,
    read_checks,
    read_submission,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16


def _rubric(**overrides: Any) -> Rubric:
    data: dict[str, Any] = {
        "project": "p0_test",
        "title": "Test",
        "task": "reach",
        "policy_inputs": ["state"],
        "suites": [{"id": "nominal", "episodes": 2}],
        "grades": {"pass": [{"suite": "nominal", "metric": "success_rate", "op": ">=", "value": 0.5}]},
        "artifacts": [
            {"id": "plot", "kind": "image", "path": "outputs/plot.png"},
            {"id": "clip", "kind": "video", "path": "outputs/clip.mp4"},
            {"id": "notes", "kind": "file", "path": "notes.ipynb"},
            {"id": "demos", "kind": "dataset", "path": "data/demos"},
            {"id": "vector", "kind": "image", "path": "outputs/plot.svg"},
        ],
    }
    data.update(overrides)
    return Rubric.model_validate(data)


def test_reflections_split_on_level_two_headings_outside_code_fences() -> None:
    text = (
        "# My answers\nintro is not an answer\n"
        "## scaling: Why did success change?\nMore demos.\n\n```md\n## not_a_heading\n```\nStill scaling.\n"
        "## jitter ##\nChunks.\n### detail\nPart of jitter.\n"
    )
    answers = parse_reflections(text)
    assert set(answers) == {"scaling", "jitter"}
    assert answers["scaling"].startswith("More demos.")
    assert "## not_a_heading" in answers["scaling"]
    assert answers["scaling"].endswith("Still scaling.")
    assert answers["jitter"] == "Chunks.\n### detail\nPart of jitter."


def test_reflections_answered_twice_are_refused() -> None:
    with pytest.raises(BenchtopError, match="answers `why` twice"):
        parse_reflections("## why\na\n## why\nb\n")


def test_checks_must_be_an_object_of_finite_numbers(tmp_path: Path) -> None:
    path = tmp_path / "checks.json"
    assert read_checks(path) == {}
    path.write_text('{"fk_error_mm": 0.4, "quiz": 9}')
    assert read_checks(path) == {"fk_error_mm": 0.4, "quiz": 9.0}
    for bad, match in (
        ('{"a": true}', "not a finite number"),
        ('{"a": "1"}', "not a finite number"),
        ('{"a": 1' + "0" * 400 + "}", "not a finite number"),  # Regression: raised a bare OverflowError.
        ('{"a": NaN}', "not valid JSON"),
        ("[1, 2]", "not an object"),
        ("{", "not valid JSON"),
    ):
        path.write_text(bad)
        with pytest.raises(BenchtopError, match=match):
            read_checks(path)
    path.write_text("x" * ((1 << 20) + 1))
    with pytest.raises(BenchtopError, match="larger than 1 MiB"):
        read_checks(path)


def test_artifacts_are_judged_by_content(tmp_path: Path) -> None:
    rubric = _rubric()
    (tmp_path / "outputs").mkdir()
    problems = read_submission(tmp_path, rubric).artifacts
    assert problems["plot"] == "`outputs/plot.png` does not exist"
    assert problems["demos"] == "`data/demos` is not a folder"

    (tmp_path / "outputs" / "plot.png").write_bytes(b"")
    (tmp_path / "outputs" / "clip.mp4").write_bytes(b"not a video at all")
    (tmp_path / "notes.ipynb").mkdir()
    (tmp_path / "data" / "demos").mkdir(parents=True)
    (tmp_path / "outputs" / "plot.svg").write_text("hello")
    problems = read_submission(tmp_path, rubric).artifacts
    assert problems["plot"] == "`outputs/plot.png` is empty"
    assert problems["clip"] is not None
    assert "is not a MP4 file" in problems["clip"]
    assert problems["notes"] == "`notes.ipynb` is not a file"
    assert problems["demos"] == "`data/demos` is not a LeRobot dataset (no meta/info.json)"
    assert problems["vector"] == "`plot.svg` is not an SVG"

    (tmp_path / "outputs" / "plot.png").write_bytes(PNG)
    (tmp_path / "outputs" / "clip.mp4").write_bytes(b"\0\0\0\x18ftypisom" + b"\0" * 8)
    (tmp_path / "notes.ipynb").rmdir()
    (tmp_path / "notes.ipynb").write_text("{}")
    (tmp_path / "data" / "demos" / "meta").mkdir()
    (tmp_path / "data" / "demos" / "meta" / "info.json").write_text("{}")
    (tmp_path / "outputs" / "plot.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    assert set(read_submission(tmp_path, rubric).artifacts.values()) == {None}


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_an_artifact_link_out_of_the_submission_does_not_count(tmp_path: Path) -> None:
    outside = tmp_path / "secret.png"
    outside.write_bytes(PNG)
    folder = tmp_path / "submission"
    (folder / "outputs").mkdir(parents=True)
    (folder / "outputs" / "plot.png").symlink_to(outside)
    spec = _rubric().artifacts[0]
    assert artifact_problem(folder, spec) == "`outputs/plot.png` points outside the submission folder"
    assert find_pickles(folder) == [Path("outputs/plot.png")]


def test_find_pickles_lists_pickle_formats_only(tmp_path: Path) -> None:
    (tmp_path / "policy").mkdir()
    for name in ("model.safetensors", "config.json", "policy/optimizer.PT", "weights.bin", "x.pkl"):
        (tmp_path / name).write_bytes(b"x")
    assert find_pickles(tmp_path) == [Path("policy/optimizer.PT"), Path("weights.bin"), Path("x.pkl")]


@pytest.mark.parametrize(
    ("text", "spec"),
    [
        ("act=outputs/act", PolicySpec("act", "outputs/act")),
        ("outputs/act", PolicySpec(None, "outputs/act")),
        ("runs/lr=1e-4/model", PolicySpec(None, "runs/lr=1e-4/model")),
        (" mlp_bc = expert ", PolicySpec("mlp_bc", "expert")),
        ("pkg.mod:act", PolicySpec(None, "pkg.mod:act")),
    ],
)
def test_parse_policy_spec(text: str, spec: PolicySpec) -> None:
    assert parse_policy_spec(text) == spec


def test_parse_policy_spec_refuses_an_empty_target() -> None:
    with pytest.raises(BenchtopError, match="names no policy"):
        parse_policy_spec("act=")


def test_assign_policies_to_an_unnamed_rubric() -> None:
    rubric = _rubric()
    assert assign_policies([PolicySpec(None, "expert")], rubric) == {"policy": "expert"}
    assert assign_policies([PolicySpec("policy", "expert")], rubric) == {"policy": "expert"}
    with pytest.raises(BenchtopError, match="No policy to grade"):
        assign_policies([], rubric)
    with pytest.raises(BenchtopError, match="no policy called 'act'"):
        assign_policies([PolicySpec("act", "x")], rubric)


def test_assign_policies_to_named_policies_keeps_the_rubric_order() -> None:
    rubric = _rubric(policies=["mlp", "act"])
    specs = [PolicySpec("act", "b"), PolicySpec("mlp", "a")]
    assert list(assign_policies(specs, rubric).items()) == [("mlp", "a"), ("act", "b")]
    assert assign_policies([PolicySpec(None, "a")], rubric) == {"mlp": "a"}
    with pytest.raises(BenchtopError, match="has no name"):
        assign_policies([PolicySpec(None, "a"), PolicySpec("act", "b")], rubric)
    with pytest.raises(BenchtopError, match="given twice"):
        assign_policies([PolicySpec("act", "a"), PolicySpec("act", "b")], rubric)


def test_load_policy_kinds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    rubric = _rubric()
    expert = load_policy("policy", "expert:reach", rubric, base=tmp_path)
    assert isinstance(expert.adapter, ExpertAdapter)
    assert expert.adapter.task == "reach"
    (tmp_path / "episodes").mkdir()
    np.save(tmp_path / "episodes" / "0.npy", np.zeros((3, 6), dtype=np.float32))
    replay = load_policy("policy", "episodes", rubric, base=tmp_path)
    assert isinstance(replay.adapter, ReplayAdapter)
    assert replay.adapter.ref == "episodes"
    code = load_policy("policy", "benchtop_grade.adapters:hold_position", rubric, base=tmp_path)
    assert isinstance(code.adapter, CallableAdapter)
    assert len(code.identity) == 64
    with pytest.raises(BenchtopError, match="run only when you name it yourself"):
        load_policy(
            "policy", "benchtop_grade.adapters:hold_position", rubric, base=tmp_path, allow_code=False
        )
    with pytest.raises(BenchtopError, match="nothing to load"):
        load_policy("policy", "missing/folder/here", rubric, base=tmp_path)
    with pytest.raises(BenchtopError, match="nothing to load"):
        load_policy("policy", "owner/name", rubric, base=tmp_path, allow_hub=False)


def test_policy_identity_follows_the_recording_bytes(tmp_path: Path) -> None:
    rubric = _rubric()
    path = tmp_path / "episodes"
    path.mkdir()
    np.save(path / "0.npy", np.zeros((3, 6), dtype=np.float32))
    first = load_policy("policy", str(path), rubric, base=tmp_path).identity
    assert load_policy("policy", str(path), rubric, base=tmp_path).identity == first
    np.save(path / "0.npy", np.ones((3, 6), dtype=np.float32))
    assert load_policy("policy", str(path), rubric, base=tmp_path).identity != first


def test_a_checkpoint_with_pickled_files_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "pretrained_model"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    (folder / "pytorch_model.bin").write_bytes(b"x")
    with pytest.raises(BenchtopError, match=r"only pickle can load: pytorch_model\.bin"):
        load_policy("policy", str(tmp_path), _rubric(), base=tmp_path)


def test_untrusted_checkpoints_may_not_name_processor_steps_by_class(tmp_path: Path) -> None:
    from benchtop_grade.policy_spec import processor_code

    folder = tmp_path / "pretrained_model"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    registered = {
        "name": "policy_preprocessor",
        "steps": [{"registry_name": "normalizer_processor", "config": {}}],
    }
    (folder / "policy_preprocessor.json").write_text(json.dumps(registered))
    (folder / "notes.json").write_text("[1, 2]")
    (folder / "broken.json").write_text("{")
    assert processor_code(folder) == []
    smuggled = {"steps": [{"class": "subprocess.Popen", "config": {"args": ["true"]}}, "odd"]}
    (folder / "policy_postprocessor.json").write_text(json.dumps(smuggled))
    assert processor_code(folder) == [
        "policy_postprocessor.json: subprocess.Popen",
        "policy_postprocessor.json: step 1",
    ]
    with pytest.raises(BenchtopError, match=r"processor steps by Python class: policy_postprocessor\.json"):
        load_policy("policy", str(folder), _rubric(), base=tmp_path, allow_code=False)


def test_html_comments_such_as_starter_instructions_are_not_part_of_an_answer() -> None:
    from benchtop_grade.submission import parse_reflections

    text = (
        "<!-- intro -->\n## replay\n<!--\nAt least 60 words.\n-->\nIt missed.<!-- note --> Twice.\n"
        "## contract\n"
    )
    assert parse_reflections(text) == {"replay": "It missed. Twice.", "contract": ""}


def test_reflections_with_rubric_ids_keep_learner_sub_headings_in_the_answer() -> None:
    # Regression: `## The data` and `## The model` both started an answer `The`, so the grade aborted with
    # "answers `The` twice", and a `## Results` sub-heading moved the rest of an answer under an unread key.
    text = "## why_scaling\nMore demos help.\n## The data\nx y\n## The model\nz\n## Results\nw\n## other\nq\n"
    answers = parse_reflections(text, ids={"why_scaling", "other"})
    assert answers == {
        "why_scaling": "More demos help.\n## The data\nx y\n## The model\nz\n## Results\nw",
        "other": "q",
    }
    with pytest.raises(BenchtopError, match="answers `other` twice"):
        parse_reflections("## other\na\n## other\nb\n", ids={"other"})


def test_read_submission_parses_reflections_against_the_rubric_ids(tmp_path: Path) -> None:
    rubric = _rubric(reflections=[{"id": "why", "prompt": "Why?"}])
    (tmp_path / "reflections.md").write_text("## why\nBecause.\n## The data\na\n## The model\nb\n")
    assert read_submission(tmp_path, rubric).reflections == {
        "why": "Because.\n## The data\na\n## The model\nb"
    }


def test_a_misspelt_reflection_id_is_not_merged_into_the_answer_before_it() -> None:
    text = "## why\nBecause.\n## why_scalling\nMore demos.\n## The data\nx\n"
    assert parse_reflections(text, ids={"why", "why_scaling"}) == {
        "why": "Because.",
        "why_scalling": "More demos.\n## The data\nx",
    }
