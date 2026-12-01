# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The perturbation registry and `family:severity` specs: every family is named, and specs round-trip."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from benchtop_sim.env import BenchtopEnv, EnvConfig
from benchtop_sim.perturbations import (
    FAMILIES,
    PHYSICAL_FAMILIES,
    SEVERITIES,
    VISUAL_FAMILIES,
    Lighting,
    ObjectMass,
    Perturbation,
    PerturbationSpec,
    all_specs,
    make_perturbation,
)
from benchtop_sim.tasks import make_task

PLAN_FAMILIES = (
    "lighting",
    "camera_pose",
    "distractors",
    "textures",
    "object_mass",
    "friction",
    "action_noise",
    "latency",
)


def test_the_registry_holds_the_eight_plan_families_in_plan_order() -> None:
    assert tuple(FAMILIES) == PLAN_FAMILIES
    for name, family in FAMILIES.items():
        assert family.family == name
        assert issubclass(family, Perturbation)
    assert set(FAMILIES.values()) == set(VISUAL_FAMILIES) | set(PHYSICAL_FAMILIES)
    assert not set(VISUAL_FAMILIES) & set(PHYSICAL_FAMILIES)
    with pytest.raises(TypeError):
        FAMILIES["mine"] = Lighting  # type: ignore[index]  # read-only


def test_every_spec_round_trips_through_text_mapping_and_object() -> None:
    specs = list(all_specs())
    assert len(specs) == len(FAMILIES) * len(SEVERITIES) == 24
    assert len(set(specs)) == len(specs)  # hashable and distinct
    for spec in specs:
        text = str(spec)
        assert text == f"{spec.family}:{spec.severity}"
        assert PerturbationSpec.parse(text) == spec
        assert PerturbationSpec.from_mapping(dataclasses.asdict(spec)) == spec
        built = make_perturbation(text)
        assert type(built) is FAMILIES[spec.family]
        assert built.spec == text
        assert PerturbationSpec.of(built) == spec
        assert make_perturbation(spec).spec == text
        assert make_perturbation({"family": spec.family, "severity": spec.severity}).spec == text


def test_build_returns_a_new_object_each_time() -> None:
    spec = PerturbationSpec("object_mass", 2)
    first, second = spec.build(), spec.build()
    assert first is not second
    assert isinstance(first, ObjectMass)
    assert spec.family_class is ObjectMass


@pytest.mark.parametrize("text", [" lighting:2", "lighting:2 ", "\tlighting:2\n"])
def test_surrounding_whitespace_is_ignored(text: str) -> None:
    assert PerturbationSpec.parse(text) == PerturbationSpec("lighting", 2)


def test_numpy_severities_are_accepted_and_stored_as_int() -> None:
    spec = PerturbationSpec("friction", np.int64(3))  # type: ignore[arg-type]
    assert type(spec.severity) is int
    assert str(spec) == "friction:3"
    assert spec == PerturbationSpec("friction", 3)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("lighting", r"no ':severity' part\. Write it as family:severity .* e\.g\. 'lighting:2'"),
        ("object_mass", r"e\.g\. 'object_mass:2'"),
        ("", r"Cannot read perturbation spec '': it is empty"),
        ("lighting:", "the severity is missing"),
        ("lighting:two", "must be a whole number"),
        ("lighting:2:3", "must be a whole number"),
        ("lighting 2", "no ':severity' part"),
        ("lighting: 2", "a space around the colon"),
        ("Lighting:2", r"family names are lower case.*e\.g\. 'lighting:2'"),
        ("lighting:-1", "the severity is negative"),
        ("camera-pose:2", r"letters, digits and underscores.*e\.g\. 'camera_pose:2'"),
        ("1lighting:2", r"letters, digits and underscores.*e\.g\. 'lighting:2'"),
        ("lighting:0", "severity must be 1, 2 or 3"),
        ("lighting:4", "severity must be 1, 2 or 3"),
        ("lighting:02", "leading zero"),
        ("lightning:2", "Did you mean 'lighting'"),
        ("mass:2", "Did you mean 'object_mass'"),
        ("noise:1", "Did you mean 'action_noise'"),
        ("gravity:1", r"Unknown perturbation family 'gravity'.*Families: lighting, camera_pose"),
    ],
)
def test_malformed_specs_explain_what_is_wrong(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PerturbationSpec.parse(text)


def test_a_zero_padded_severity_is_rejected_so_text_round_trips() -> None:
    """`lighting:02` would print back as `lighting:2`; refusing it keeps every accepted string canonical."""
    with pytest.raises(ValueError, match="severity"):
        PerturbationSpec.parse("lighting:02")


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        ({"family": "lighting"}, r"missing \['severity'\]"),
        ({"severity": 2}, r"missing \['family'\]"),
        ({"family": "lighting", "severity": 2, "seed": 1}, r"unexpected \['seed'\]"),
        ({"family": 3, "severity": 2}, "must be a string"),
        ({"family": "lighting", "severity": "2"}, "severity must be 1, 2 or 3"),
        ({"family": "lighting", "severity": True}, "severity must be 1, 2 or 3"),
        ({"family": "lighting", "severity": 2.0}, "severity must be 1, 2 or 3"),
        ({"family": "ligting", "severity": 2}, "Did you mean 'lighting'"),
    ],
)
def test_malformed_mappings_explain_what_is_wrong(mapping: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PerturbationSpec.from_mapping(mapping)
    with pytest.raises(ValueError, match=message):
        make_perturbation(mapping)


@pytest.mark.parametrize("value", [2, "2"])
def test_a_yaml_space_after_the_colon_is_explained(value: object) -> None:
    """In a suite file, `- lighting: 2` is the mapping {lighting: 2}, not the spec 'lighting:2'."""
    with pytest.raises(ValueError, match=r"a space after the colon.*Write 'lighting:"):
        make_perturbation({"lighting": value})


def test_wrong_types_are_type_errors() -> None:
    with pytest.raises(TypeError, match="a spec string such as 'lighting:2'"):
        make_perturbation(2)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="is a string"):
        PerturbationSpec.parse(None)  # type: ignore[arg-type]


def test_the_spec_of_an_unregistered_family_is_refused() -> None:
    class Wind(Perturbation):
        family = "wind"

    with pytest.raises(ValueError, match="Unknown perturbation family 'wind'"):
        PerturbationSpec.of(Wind(1))


def test_a_spec_built_perturbation_runs_in_an_environment() -> None:
    env = BenchtopEnv(
        make_task("pick_lift"), EnvConfig(cameras=()), perturbation=make_perturbation("object_mass:2")
    )
    env.reset(seed=0)
    assert env.perturbation is not None
    assert env.perturbation.spec == "object_mass:2"
    assert set(env.perturbation.params) == {"mass_gain", "objects"}
    env.close()
