# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D12 · Start-pose diversity: episodes that all begin from exactly the same arm pose.

A policy trained only on episodes that start from one pose has never seen any other, and may fail when a
deployment, an evaluation reset or a nudge starts it a few degrees away. The doctor takes each episode's first
measured arm pose (the commanded one when the state is missing) and reports when every arm joint varies across
episodes by less than a tolerance. The gripper is left out: starting open every time is normal.
"""

from typing import override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._components import component_span, layout
from benchtop_data.checks._text import number, plural
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import ACTION, STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["StartPoseCheck"]

type FloatArray = npt.NDArray[np.float64]


class StartPoseCheck(Check):
    """D12: episodes start from a variety of arm poses, not all from one."""

    id = "D12"
    title = "Start-pose diversity"
    catches = "Every episode starts from the identical arm pose"
    weight = 5

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        minimum = config.start_pose.min_episodes
        if len(dataset.episodes) < minimum:
            return f"diversity needs at least {plural(minimum, 'episode')}"
        feature = self._feature(dataset)
        if feature is None:
            return f"the dataset has neither a usable {STATE} nor {ACTION} (see D1)"
        components = layout(dataset, feature)
        if components is not None and not components.arm:
            return f"{feature} has no arm joints"
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        settings = config.start_pose
        feature = self._feature(dataset)
        components = None if feature is None else layout(dataset, feature)
        if feature is None or components is None:  # pragma: no cover - skip_reason rules this out
            return []
        columns = list(components.arm)
        starts: FloatArray = np.asarray(
            [
                values[0, columns]
                for episode in dataset.episodes
                if (values := episode.get(feature)) is not None and len(values)
            ],
            np.float64,
        ).reshape(-1, len(columns))
        starts = starts[np.isfinite(starts).all(axis=1)]
        if len(starts) < settings.min_episodes:
            return []
        spread = starts.std(axis=0)
        if components.so101:
            limit: FloatArray = np.full(len(columns), settings.identical_deg)
        else:
            spans = component_span(dataset, feature, tuple(columns))
            if not np.any(spans > 0):
                return []  # nothing moves at all (D4)
            limit = np.maximum(spans * settings.relative_identical, 1e-12)
        if np.any(spread >= limit):
            return []
        widest = int(np.argmax(spread / limit))
        if components.so101:
            evidence = (
                f"every arm joint's first value varies by less than {number(settings.identical_deg)}° "
                f"(standard deviation across episodes; the widest is {components.names[columns[widest]]} at "
                f"{number(float(spread[widest]))}°)"
            )
        else:
            evidence = (
                f"every arm joint's first value varies by less than "
                f"{number(settings.relative_identical * 100, 1)}% of its range (standard deviation across "
                "episodes)"
            )
        return [
            self.finding(
                Severity.WARNING,
                "Every episode starts from the same pose",
                detail=f"{self._which(len(starts), len(dataset.episodes))} {evidence}, judged from "
                f"{feature}. A policy trained on them has only seen this start, and may fail when it starts "
                "a few degrees away.",
                fix="vary the start pose between episodes: in Benchtop's simulator keep "
                "EnvConfig.joint_noise above 0 (±3° by default); on a real arm, move the leader to a "
                "slightly different pose before each recording.",
            )
        ]

    def _which(self, measured: int, total: int) -> str:
        if measured == total:
            return f"In all {measured} episodes"
        return f"In the {measured} episodes with a finite first frame (of {total})"

    def _feature(self, dataset: DoctorDataset) -> str | None:
        """The state if it is usable, otherwise the action."""
        for name in (STATE, ACTION):
            if dataset.has(name) and layout(dataset, name) is not None:
                return name
        return None
