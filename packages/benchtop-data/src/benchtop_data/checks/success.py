# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D9 · Success labels: failed episodes in a dataset meant for imitation.

Imitation learning copies whatever the demonstrations do, failures included. Labels come from two places:

- **Simulation**: the per-frame `next.success` column (`success.feature`), which LeRobot's simulation datasets
  and the debugging clinic's cases fill (the clinic labels the last frame of each successful episode). An
  episode succeeded when it is true on at least one frame.
- **Real robots**: an annotations file a person writes after recording (`benchtop_data.annotations`). Where
  both exist, the annotations win, and disagreements are reported.
"""

from typing import override

import numpy as np

from benchtop_data.checks._text import delete_command, episode_list, plural, verb
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity

__all__ = ["SuccessCheck", "column_labels"]


def column_labels(dataset: DoctorDataset, feature: str) -> tuple[dict[int, bool], list[int]]:
    """Read per-episode success from a per-frame column.

    Args:
        dataset: The dataset.
        feature: The column, e.g. `next.success`.

    Returns:
        Episode index → success for episodes whose column holds only 0 and 1 (true on any frame: success),
        and the episodes whose column holds other values (or none at all).
    """
    labels: dict[int, bool] = {}
    unreadable: list[int] = []
    for episode in dataset.episodes:
        values = episode.get(feature)
        if values is None or values.size == 0:
            continue
        flat = values.ravel()
        if not bool(np.all((flat == 0) | (flat == 1))):
            unreadable.append(episode.index)
            continue
        labels[episode.index] = bool(flat.any())
    return labels, unreadable


class SuccessCheck(Check):
    """D9: every episode of a demonstration dataset achieved the task."""

    id = "D9"
    title = "Success labels"
    catches = "Failed episodes included (simulation: next.success; real robots: annotations)"
    weight = 15

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        if not dataset.episodes:
            return "the dataset has no episodes (see D1)"
        feature = config.success.feature
        if dataset.annotations is None and feature not in dataset.features:
            return (
                f"the dataset has no success labels: no {feature} column and no annotations file (see D9 for "
                "the annotations format)"
            )
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        feature = config.success.feature
        present = {episode.index for episode in dataset.episodes}
        from_column, unreadable = column_labels(dataset, feature) if feature in dataset.features else ({}, [])
        annotated = dict(dataset.annotations.success_labels()) if dataset.annotations else {}
        unreadable = [index for index in unreadable if index not in annotated]  # the annotations decide those
        named = (
            {entry.episode_index for entry in dataset.annotations.episodes} if dataset.annotations else set()
        )
        labels = {**from_column, **{index: ok for index, ok in annotated.items() if index in present}}
        findings: list[Finding] = []
        failed = sorted(index for index, ok in labels.items() if not ok)
        if failed:
            findings.append(self._failed(dataset, failed, len(labels), self._source(from_column, annotated)))
        if unreadable:
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"{feature} is not true or false",
                    detail=f"In {episode_list(unreadable)} {feature} holds values other than 0 and 1, so "
                    "it cannot say whether the episode succeeded (it looks like a reward or a progress "
                    "measure).",
                    fix=f"record success as a boolean per frame in {feature}, or point the doctor at the "
                    "column that holds it: "
                    'DoctorConfig.model_validate({"success": {"feature": "<column>"}}).',
                    episodes=unreadable,
                )
            )
        conflicts = sorted(i for i, ok in annotated.items() if i in from_column and from_column[i] != ok)
        if conflicts:
            findings.append(
                self.finding(
                    Severity.WARNING,
                    f"Annotations and {feature} disagree",
                    detail=f"For {episode_list(conflicts)} the annotations and the {feature} column give "
                    "opposite outcomes; the doctor uses the annotations.",
                    fix="watch these episodes and correct whichever label is wrong.",
                    episodes=conflicts,
                )
            )
        stale = sorted(named - present)
        if stale:
            findings.append(
                self.finding(
                    Severity.WARNING,
                    "Annotations name episodes the dataset does not have",
                    detail=f"The annotations label {episode_list(stale)}, which are not in the dataset. The "
                    "file may belong to another dataset, or episodes were deleted and the rest renumbered, "
                    "so the other labels may point at the wrong episodes too.",
                    fix="rewrite the annotations for the dataset as it is now (episode indices change when "
                    "episodes are deleted).",
                )
            )
        unlabelled = sorted(present - labels.keys() - set(unreadable))
        if unlabelled:
            findings.append(
                self.finding(
                    Severity.INFO,
                    "Episodes without a success label",
                    detail=f"{episode_list(unlabelled)} {verb(len(unlabelled), 'has', 'have')} no success "
                    "label, so D9 cannot tell whether they succeeded.",
                    fix="judge them and add them to the annotations file.",
                    episodes=unlabelled,
                )
            )
        return findings

    def _source(self, from_column: dict[int, bool], annotated: dict[int, bool]) -> str:
        if from_column and annotated:
            return "the annotations, then the success column"
        return "the annotations" if annotated else "the success column"

    def _failed(self, dataset: DoctorDataset, failed: list[int], labelled: int, source: str) -> Finding:
        everything = " Every labelled episode failed." if len(failed) == labelled else ""
        return self.finding(
            Severity.WARNING,
            "Failed episodes included",
            detail=f"{plural(len(failed), 'episode')} of {labelled} labelled did not succeed (according to "
            f"{source}): {episode_list(failed)}. A policy imitates failures as faithfully as successes."
            f"{everything}",
            fix="delete them before training (keep a copy if you want them for evaluation or a success "
            f"detector): {delete_command(dataset.repo_id, dataset.path, failed)}",
            episodes=failed,
        )
