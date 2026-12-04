# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`case.json`: what a generated clinic case holds and how its policy is deployed (ADR-043).

It never names the fault: the learner diagnoses it. The fault follows from `seed`, `vision` and `label`
through `benchtop_lab.clinic.assign`, which is how a checker finds the answer key.
"""

from typing import Literal

from pydantic import Field

from benchtop_core.schema import StrictModel, VersionedModel

__all__ = ["CASE_FILE", "CaseFile", "Deployment"]

CASE_FILE = "case.json"


class Deployment(StrictModel):
    """Where and how a policy trained on the case's dataset is run.

    What a person setting up the deployment would not know (a knocked camera, what a sensor reads) is not
    written here: `benchtop_lab.clinic.deploy.conditions` derives it from the case's seed and label.

    Attributes:
        task: The simulated task.
        region: Where objects start (`in_distribution`, as in the demonstrations).
        fps: Control rate, frames a second.
        cameras: Cameras the policy sees (none for the state-based cases).
        image_size: Camera height and width in pixels, or `None` without cameras.
        environment_state: The names of `observation.environment_state` at deployment, in order; the same as
            in the dataset.
    """

    task: str
    region: Literal["in_distribution", "extrapolation"] = "in_distribution"
    fps: int = 30
    cameras: tuple[str, ...] = ()
    image_size: tuple[int, int] | None = None
    environment_state: tuple[str, ...]


class CaseFile(VersionedModel):
    """One generated case of the debugging clinic.

    Attributes:
        schema_version: Version of this document's format.
        kind: Always `benchtop-clinic-case`.
        label: The case's label, `case-1` … `case-6`.
        seed: The learner's seed the case was assigned from.
        vision: Whether the assignment includes the optional vision case.
        variant: `case` (as assigned, with its fault) or `clean` (the same demonstrations without the fault,
            to measure the clean baseline a fix is compared with).
        instruction: The task's language instruction.
        episodes: Episodes in the dataset.
        dataset: The dataset folder, relative to the case folder.
        digest: SHA-256 of the dataset's frames (`benchtop_lab.clinic.dataset_digest`), so a checker can tell
            the generated dataset from an edited one.
        deployment: How the policy is deployed.
        generator: The `benchtop-lab` version that generated it.
    """

    schema_version: Literal[1] = 1
    kind: Literal["benchtop-clinic-case"] = "benchtop-clinic-case"
    label: str = Field(pattern=r"^case-[1-6]$")
    seed: int = Field(ge=0)
    vision: bool = False
    variant: Literal["case", "clean"] = "case"
    instruction: str
    episodes: int = Field(ge=1)
    dataset: str = "dataset"
    digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    deployment: Deployment
    generator: str
