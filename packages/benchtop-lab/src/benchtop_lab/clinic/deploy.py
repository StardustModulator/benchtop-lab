# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Deploy a policy the way a clinic case says: the environment, and what `case.json` does not say.

Two things happen at deployment that `case.json` does not say: in the vision case the front camera is knocked
(`camera-moved`), and in every state case the tracker reads the leader arm parked at its home pose (which
matters only where it followed the leader while recording, `leader-in-view`). Writing them down would hand
the learner the answer, so `conditions` derives them from the case's seed and label, as an evaluation harness
does. A harness takes the seed from its own roster rather than from `case.json`, which a learner can edit.
Everything here is a pure function of the case except the environment itself.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np

from benchtop_lab.clinic.assign import AssignedCase, assign
from benchtop_lab.clinic.models import CaseFile
from benchtop_lab.clinic.record import rest_tracker

__all__ = ["VISION_PERTURBATION", "Conditions", "assigned_case", "conditions", "deployment_env", "observe"]

VISION_PERTURBATION: Final = "camera_pose:3"
"""The knocked front camera of `camera-moved`: shifted 4–5 cm and turned 6–8° in every episode."""


@dataclass(frozen=True, slots=True)
class Conditions:
    """What the deployment does that `case.json` does not say.

    Attributes:
        perturbation: The perturbation the policy is evaluated under (`family:severity`), or `None`.
        appended: Readings appended to the simulator's `environment_state` in every step (the tracker of
            `leader-in-view`), in `case.json`'s order; empty when the simulator gives every number.
    """

    perturbation: str | None = None
    appended: tuple[float, ...] = ()


def assigned_case(case_file: CaseFile) -> AssignedCase:
    """The assignment entry a case file was generated from (the answer key for its label)."""
    for case in assign(case_file.seed, vision=case_file.vision):
        if case.label == case_file.label:
            return case
    msg = f"Seed {case_file.seed} has no {case_file.label}."  # unreachable: the label pattern allows 1-6
    raise ValueError(msg)


def conditions(case: AssignedCase, *, clean: bool = False) -> Conditions:
    """The hidden deployment conditions of a case (or of its clean variant).

    Every state case, and its clean variant, ends its environment state with the tracker reading the parked
    leader, so the clean baseline is measured with the same observation and no case stands out by its columns.
    """
    if case.fault.id == "camera-moved":
        return Conditions(perturbation=None if clean else VISION_PERTURBATION)
    return Conditions(appended=rest_tracker())


def observe(obs: Mapping[str, Any], hidden: Conditions) -> dict[str, Any]:
    """The observation a deployed policy receives: the simulator's, with the appended readings.

    Args:
        obs: An observation from the deployment environment.
        hidden: The case's conditions.

    Returns:
        A new observation dict; `environment_state` gains the appended readings (as `float32`).
    """
    seen = dict(obs)
    if hidden.appended:
        state = np.asarray(obs["environment_state"], np.float32)
        seen["environment_state"] = np.concatenate([state, np.asarray(hidden.appended, np.float32)])
    return seen


def deployment_env(case_file: CaseFile, *, render_mode: Literal["rgb_array"] | None = None) -> Any:  # noqa: ANN401  (BenchtopEnv)
    """Build the environment a case's policy is deployed in, with its hidden perturbation.

    Pass every observation through `observe(obs, conditions(assigned_case(case_file), clean=...))` before
    the policy sees it.

    Args:
        case_file: The case.
        render_mode: Passed to `BenchtopEnv` (e.g. `rgb_array` to film the deployment).

    Returns:
        A `benchtop_sim.BenchtopEnv`; with object poses in `environment_state` for the state cases, without
        them for the vision case (its policy sees pictures and joints only).
    """
    from benchtop_sim import BenchtopEnv, EnvConfig  # noqa: PLC0415
    from benchtop_sim.perturbations import make_perturbation  # noqa: PLC0415
    from benchtop_sim.tasks import make_task  # noqa: PLC0415

    deployment = case_file.deployment
    hidden = conditions(assigned_case(case_file), clean=case_file.variant == "clean")
    config = EnvConfig(
        cameras=deployment.cameras,
        image_size=deployment.image_size or (128, 128),
        fps=deployment.fps,
        environment_state=bool(deployment.environment_state),
        region=deployment.region,
    )
    perturbation = make_perturbation(hidden.perturbation) if hidden.perturbation else None
    return BenchtopEnv(make_task(deployment.task), config, render_mode=render_mode, perturbation=perturbation)
