# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The grader's perturbation names agree with the simulator's (the grader may not import `benchtop_sim`)."""

import pytest

from benchtop_grade.models import PERTURBATION_FAMILIES
from benchtop_grade.models import PerturbationSpec as GradeSpec
from benchtop_sim.perturbations import FAMILIES, PerturbationSpec, all_specs


def test_family_lists_match_in_order() -> None:
    assert tuple(FAMILIES) == PERTURBATION_FAMILIES


@pytest.mark.parametrize("spec", list(all_specs()), ids=str)
def test_every_sim_spec_round_trips_through_the_grader_label(spec: PerturbationSpec) -> None:
    grade = GradeSpec(family=spec.family, severity=spec.severity)  # type: ignore[arg-type]
    assert grade.label() == str(spec)
    assert PerturbationSpec.parse(grade.label()) == spec
