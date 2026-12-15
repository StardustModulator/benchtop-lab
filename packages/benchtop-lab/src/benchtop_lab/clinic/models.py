# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The clinic's files: `case.json` (a generated case, ADR-043) and `deployment.json` (a deployment, ADR-069).

`case.json` says what a case holds and how its policy is deployed; `deployment.json` how a policy did when it
was deployed that way. Neither names the fault: the learner diagnoses it. The fault follows from `seed`,
`vision` and `label` through `benchtop_lab.clinic.assign`, which is how a checker finds the answer key.
"""

from typing import Final, Literal, Self

from pydantic import Field, model_validator

from benchtop_core.schema import StrictModel, VersionedModel

__all__ = [
    "CASE_FILE",
    "DEPLOYMENT_FILE",
    "EVALUATION_EPISODES",
    "MAX_EPISODES",
    "CaseFile",
    "DeployedPolicy",
    "Deployment",
    "DeploymentRecord",
]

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


EVALUATION_EPISODES: Final = 50
"""Episodes a deployment runs by default, and the fewest the P7 checker accepts (provisional, ADR-069)."""
MAX_EPISODES: Final = 1_000
"""The most episodes one deployment runs."""

DEPLOYMENT_FILE = "deployment.json"
"""What `benchtop clinic deploy` writes into the case folder it deployed."""


class DeployedPolicy(StrictModel):
    """The policy a deployment ran.

    Attributes:
        kind: `checkpoint` (a LeRobot `pretrained_model` folder) or `expert` (the scripted expert, which only
            shows that the case's deployment can be solved; the P7 checker never counts it).
        ref: The checkpoint folder as given, relative to the folder it was deployed from; `expert` for the
            expert.
        sha256: SHA-256 over what decides the policy's actions (every file of the checkpoint folder), so two
            records of the same weights can be told apart from two trained policies.
    """

    kind: Literal["checkpoint", "expert"]
    ref: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class DeploymentRecord(VersionedModel):
    """A policy deployed the way a clinic case says, and how often it succeeded (ADR-069).

    The hidden conditions (`benchtop_lab.clinic.deploy.conditions`) are applied but not written down, so a
    record never names a fault.

    Attributes:
        schema_version: Version of this document's format.
        kind: Always `benchtop-clinic-deployment`.
        label: The case's label.
        seed: The learner's seed the case was assigned from.
        vision: Whether the assignment includes the optional vision case.
        variant: `case` (the assigned case, or a fixed copy of it) or `clean` (its clean variant, for the
            baseline).
        deployment: The case's deployment, as it was run.
        policy: The policy that was deployed.
        seeds: The evaluation seeds, in order (the `val` split's first seeds, the same for every case).
        successes: Whether each episode succeeded, one per seed.
        generator: The `benchtop-lab` version that ran it.
    """

    schema_version: Literal[1] = 1
    kind: Literal["benchtop-clinic-deployment"] = "benchtop-clinic-deployment"
    label: str = Field(pattern=r"^case-[1-6]$")
    seed: int = Field(ge=0)
    vision: bool = False
    variant: Literal["case", "clean"]
    deployment: Deployment
    policy: DeployedPolicy
    seeds: tuple[int, ...] = Field(min_length=1)
    successes: tuple[bool, ...] = Field(min_length=1)
    generator: str

    @model_validator(mode="after")
    def _one_outcome_per_seed(self) -> Self:
        if len(self.successes) != len(self.seeds):
            msg = f"{len(self.seeds)} seeds but {len(self.successes)} outcomes; there must be one per seed"
            raise ValueError(msg)
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("an evaluation seed is listed twice")
        return self

    @property
    def success_rate(self) -> float:
        """The fraction of episodes that succeeded."""
        return sum(self.successes) / len(self.successes)
