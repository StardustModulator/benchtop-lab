# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a clinic case (its dataset and its deployment) and write it to a folder (ADR-043).

A case is recorded from its own block of `train` seeds with the scripted `pick_place` expert, then its fault
is planted. The clean variant records the same seeds without the fault, so the two differ only by it. Every
random draw comes from a generator seeded by the case's digest (`assign.case_digest`), so the same seed always
gives byte-identical data on one platform.
"""

import hashlib
import math
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

import numpy as np

from benchtop_data import DoctorDataset
from benchtop_data.broken import PROBLEMS
from benchtop_data.broken.draft import Draft, FloatArray
from benchtop_data.checks.calibration import fingerprint
from benchtop_data.dataset import ACTION, ENVIRONMENT_STATE, STATE
from benchtop_data.stats import dataset_stats
from benchtop_lab.clinic.assign import AssignedCase, case_digest
from benchtop_lab.clinic.deploy import Conditions, conditions
from benchtop_lab.clinic.models import CaseFile, Deployment
from benchtop_lab.clinic.record import FPS, TASK, Recording, Tracker, record, to_dataset

__all__ = [
    "CALIBRATION_JOINTS",
    "DEFAULT_EPISODES",
    "MIN_EPISODES",
    "OFFSET_DEG",
    "VISION_IMAGE_SIZE",
    "BuiltCase",
    "build_case",
    "dataset_digest",
]

DEFAULT_EPISODES: Final = 50
MIN_EPISODES: Final = 2
OFFSET_DEG: Final = 15.0
CALIBRATION_JOINTS: Final = ("shoulder_lift", "elbow_flex", "wrist_flex")
IDLE_SECONDS: Final = (1.5, 3.0)
VISION_IMAGE_SIZE: Final = (96, 96)
_JOINT_COLUMN: Final = {"shoulder_lift": 1, "elbow_flex": 2, "wrist_flex": 3}
_DIGESTED: Final = (STATE, ENVIRONMENT_STATE, ACTION)


@dataclass(frozen=True, slots=True)
class BuiltCase:
    """A case built in memory, ready to write.

    Attributes:
        case: Which case of which assignment.
        clean: Whether it is the clean variant (no fault).
        dataset: Its dataset (state, environment state, action, success labels), with the statistics and
            calibration reference to write beside it; `None` for the vision case, which is filmed straight to
            disk (`benchtop demo`'s recorder).
        recording: The clean demonstrations it was made from, or `None` for the vision case.
        deployment: How a policy trained on it is deployed, as `case.json` says.
        hidden: What the deployment does that `case.json` does not say.
        planted: What exactly was planted (e.g. the joint and the offset), for the answer key; empty when
            clean.
    """

    case: AssignedCase
    clean: bool
    dataset: DoctorDataset | None
    recording: Recording | None
    deployment: Deployment
    hidden: Conditions
    planted: MappingProxyType[str, str | float]

    def case_file(self, *, digest: str, instruction: str, episodes: int, generator: str) -> CaseFile:
        """The case's `case.json`."""
        return CaseFile(
            label=self.case.label,
            seed=self.case.seed,
            vision=self.case.vision,
            variant="clean" if self.clean else "case",
            instruction=instruction,
            episodes=episodes,
            digest=digest,
            deployment=self.deployment,
            generator=generator,
        )


def dataset_digest(dataset: DoctorDataset) -> str:
    """SHA-256 of a dataset's frame rate, state, environment state and actions, as `float32`.

    The doctor loads values as `float64` widened from the stored `float32`, so the digest of a dataset loaded
    back from disk equals the digest of the dataset that was written.
    """
    sha = hashlib.sha256(f"fps={dataset.fps:g}".encode())
    for name in _DIGESTED:
        spec = dataset.features.get(name)
        if spec is None:
            continue
        sha.update(f"|{name}:{','.join(spec.names or ())}".encode())
        for episode in dataset.episodes:
            values = episode.values.get(name)
            if values is not None:
                sha.update(np.ascontiguousarray(values, dtype=np.float32).tobytes())
    return sha.hexdigest()


def build_case(case: AssignedCase, episodes: int = DEFAULT_EPISODES, *, clean: bool = False) -> BuiltCase:
    """Record a case's demonstrations and plant its fault (unless `clean`).

    Args:
        case: The case, from `assign`.
        episodes: Successful episodes to record.
        clean: Build the clean variant: the same seeds, without the fault.

    Returns:
        The case in memory. The vision case has no dataset here: `write_case` films it.

    Raises:
        BenchtopError: If the scripted expert fails too often to record `episodes` episodes.
        ValueError: If `episodes` is below 2.
    """
    if episodes < MIN_EPISODES:
        raise ValueError(f"A clinic case needs at least {MIN_EPISODES} episodes, got {episodes}.")
    fault = case.fault.id
    rng = np.random.default_rng(case_digest(case.seed, case.label))
    hidden = conditions(case, clean=clean)
    planted: dict[str, str | float] = {}
    if case.fault.vision:
        # pictures only: with the object poses a policy would not need the camera at all
        deployment = Deployment(
            task=TASK, cameras=("front",), image_size=VISION_IMAGE_SIZE, environment_state=()
        )
        if hidden.perturbation is not None:
            planted["perturbation"] = hidden.perturbation
        return BuiltCase(case, clean, None, None, deployment, hidden, MappingProxyType(planted))
    other_faces = fault == "mixed-strategies" and not clean
    recording = record(episodes, case.first_seed, other_faces=_odd if other_faces else _never)
    # every state case carries the tracker reading the parked leader; one recorded it following the leader
    tracker: Tracker = "leader" if fault == "leader-in-view" and not clean else "rest"
    label = f"benchtop-clinic://{case.seed}/{case.label}" + ("?clean" if clean else "")
    dataset = to_dataset(recording, label, tracker=tracker)
    # the deployment arm's rest poses: the clean demonstrations were recorded with it
    reference = fingerprint(dataset).model_copy(update={"source": "the deployment arm"})
    if not clean:
        dataset, planted = _plant(fault, dataset, rng)
    dataset = replace(
        dataset,
        calibration_reference=reference,
        declared_frames=sum(e.length for e in dataset.episodes),
    )
    deployment = Deployment(task=TASK, environment_state=dataset.features[ENVIRONMENT_STATE].names or ())
    return BuiltCase(case, clean, dataset, recording, deployment, hidden, MappingProxyType(planted))


def _never(_: int) -> bool:
    return False


def _odd(seed: int) -> bool:
    return seed % 2 == 1


def _plant(
    fault: str, dataset: DoctorDataset, rng: np.random.Generator
) -> tuple[DoctorDataset, dict[str, str | float]]:
    """Plant a dataset fault; returns the broken dataset and what was planted."""
    draft = Draft(dataset, rng)
    planted: dict[str, str | float] = {}
    every = tuple(range(len(dataset.episodes)))
    if fault == "calibration-offset":
        joint = CALIBRATION_JOINTS[int(rng.integers(len(CALIBRATION_JOINTS)))]
        offset = OFFSET_DEG * (1.0 if rng.integers(2) else -1.0)
        shift = np.zeros(6)
        shift[_JOINT_COLUMN[joint]] = offset
        for position in every:
            values = draft.episode(position).values
            draft.columns(position, **{STATE: values[STATE] + shift, ACTION: values[ACTION] + shift})
        planted = {"joint": joint, "offset_deg": offset}
    elif fault == "wrong-fps":
        for position in every:
            draft.resize(position, np.arange(0, draft.episode(position).length, 2, dtype=np.intp))
        planted = {"recorded_fps": FPS / 2, "declared_fps": float(FPS)}
    elif fault == "stale-stats":
        draft.dataset = replace(draft.dataset, stats=_stale_stats(draft.dataset))
        planted = {"stats": "radians and a 0–1 gripper"}
    elif fault == "action-lag":
        PROBLEMS["lagging-actions"].plant(draft, every)
        planted = {"late_frames": 6.0}
    elif fault == "idle-start":
        waits = []
        for position in every:
            wait = round(float(rng.uniform(*IDLE_SECONDS)) * FPS)
            length = draft.episode(position).length
            draft.resize(
                position, np.concatenate([np.zeros(wait, np.intp), np.arange(length, dtype=np.intp)])
            )
            waits.append(wait)
        planted = {"idle_frames_min": float(min(waits)), "idle_frames_max": float(max(waits))}
    elif fault == "flipped-gripper":
        PROBLEMS["flipped-gripper"].plant(draft, every)
        planted = {"gripper": "100 - value"}
    elif fault == "mixed-strategies":  # planted while recording
        planted = {"other_faces": "odd episodes"}
    elif fault == "leader-in-view":  # planted while recording
        planted = {"tracker": "follows the leader while recording, reads it parked at deployment"}
    else:
        msg = f"No dataset fault named {fault!r}."
        raise ValueError(msg)
    return draft.dataset, planted


def _stale_stats(dataset: DoctorDataset) -> MappingProxyType[str, MappingProxyType[str, FloatArray]]:
    """Statistics of the data as it was before it was converted: arm joints in radians, gripper 0 to 1."""
    scale = np.array([math.pi / 180.0] * 5 + [0.01])
    before = replace(
        dataset,
        episodes=tuple(
            replace(
                episode,
                values=MappingProxyType(
                    {**episode.values, **{name: episode.values[name] * scale for name in (STATE, ACTION)}}
                ),
            )
            for episode in dataset.episodes
        ),
    )
    stale = dataset_stats(before, (STATE, ACTION))
    fresh = dataset_stats(dataset, (ENVIRONMENT_STATE,))
    return MappingProxyType({k: MappingProxyType(v) for k, v in (stale | fresh).items()})
