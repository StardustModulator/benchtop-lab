# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D16 · Statistics sanity: `meta/stats.json` agrees with the data, and has what policies need.

Policies normalise observations and actions with the dataset's stored statistics, not with the data. Stats
that are stale (episodes deleted or edited after they were computed), the wrong shape, or not numbers make a
policy see values outside the range it was trained on, or fail to load. The doctor recomputes min, max, mean,
standard deviation and count from the data and compares; checks that the quantiles some policies need are
present and ordered; and that camera statistics are on LeRobot's 0 to 1 pixel scale.
"""

from dataclasses import dataclass
from typing import Final, override

import numpy as np
import numpy.typing as npt

from benchtop_data.checks._text import number, plural, recompute_stats_command
from benchtop_data.config import DoctorConfig, StatsConfig
from benchtop_data.dataset import ACTION, ENVIRONMENT_STATE, INDEX_COLUMNS, STATE, DoctorDataset
from benchtop_data.models import Finding
from benchtop_data.registry import Check
from benchtop_data.scoring import Severity
from benchtop_data.stats import BASIC_STATS, QUANTILES, data_stats

__all__ = ["StatsCheck"]

type FloatArray = npt.NDArray[np.float64]

NORMALISED: Final[tuple[str, ...]] = (STATE, ACTION, ENVIRONMENT_STATE)
"""Features policies normalise with the stored statistics."""

_SHOWN: Final = 3
_HUB_COPY: Final = (
    " (for a Hub dataset this rewrites only your local copy, in LeRobot's cache; add --push_to_hub true to "
    "upload it when you are sure)"
)
_PIXEL_SLACK: Final = 1e-3


@dataclass(frozen=True, slots=True)
class _Mismatch:
    feature: str
    component: str
    statistic: str
    stored: float
    computed: float


def _local(dataset: DoctorDataset) -> str:
    """The note that a Hub dataset's recompute stays local, or nothing for a folder."""
    return _HUB_COPY if dataset.repo_id else ""


class StatsCheck(Check):
    """D16: the stored statistics match the data and are usable for normalisation."""

    id = "D16"
    title = "Statistics sanity"
    catches = "meta/stats.json stale, malformed or missing; quantiles missing for policies that need them"
    weight = 10

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        if dataset.stats is None:
            return "the dataset's statistics were not loaded (an in-memory dataset without meta/stats.json)"
        if not dataset.episodes:
            return "the dataset has no episodes (see D1)"
        return None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        stats = dataset.stats
        if stats is None:  # pragma: no cover - skip_reason rules this out
            return []
        recompute = recompute_stats_command(dataset.repo_id, dataset.path)
        if not stats:
            return [
                self.finding(
                    Severity.WARNING,
                    "The dataset has no statistics",
                    detail="meta/stats.json is missing or empty, so a policy has nothing to normalise its "
                    "inputs and outputs with; LeRobot's training refuses to start or normalises nothing.",
                    fix=f"recompute them{_local(dataset)}: {recompute}",
                )
            ]
        findings: list[Finding] = []
        broken = self._malformed(dataset)
        if broken:
            messages = [message for _, message in broken]
            findings.append(
                self.finding(
                    Severity.ERROR,
                    "The statistics are malformed",
                    detail=f"{'; '.join(messages[:_SHOWN])}"
                    f"{f' (and {len(messages) - _SHOWN} more)' if len(messages) > _SHOWN else ''}. A policy "
                    "normalising with them fails to load or scales the wrong joints.",
                    fix=f"recompute them{_local(dataset)}: {recompute}",
                )
            )
        missing = [
            name
            for name in NORMALISED
            if name in dataset.features and any(key not in stats.get(name, {}) for key in BASIC_STATS)
        ]
        if missing:
            findings.append(
                self.finding(
                    Severity.WARNING,
                    "Statistics are missing for some features",
                    detail="meta/stats.json has no complete min, max, mean and std for "
                    f"{', '.join(missing)}, "
                    "which policies normalise.",
                    fix=f"recompute them{_local(dataset)}: {recompute}",
                )
            )
        malformed = {name for name, _ in broken}
        stale = self._stale(dataset, config.stats, malformed)
        if stale and self._incomplete(dataset):
            findings.append(self._incomplete_finding(dataset, stale))
        elif stale:
            findings.append(self._stale_finding(dataset, stale, recompute))
        findings.extend(self._quantiles(dataset, recompute, malformed))
        findings.extend(self._cameras(dataset))
        return findings

    def _components(self, dataset: DoctorDataset, feature: str) -> tuple[str, ...]:
        spec = dataset.features[feature]
        width = int(np.prod(spec.shape)) if spec.shape else 1
        if spec.names is not None and len(spec.names) == width:
            return tuple(spec.names)
        return tuple(f"component {k}" for k in range(width))

    def _checked(self, dataset: DoctorDataset) -> list[str]:
        """Numeric non-camera features with stored statistics and data in every episode."""
        stats = dataset.stats or {}
        return [
            name
            for name, spec in dataset.features.items()
            if name in stats
            and name not in INDEX_COLUMNS
            and not spec.is_camera
            and spec.dtype != "bool"
            and dataset.has(name)
        ]

    def _malformed(self, dataset: DoctorDataset) -> list[tuple[str, str]]:
        """`(feature, problem)` for every stored statistic of the wrong size or not finite."""
        stats = dataset.stats or {}
        problems: list[tuple[str, str]] = []
        for name in [*self._checked(dataset), *(c for c in dataset.camera_names if c in stats)]:
            spec = dataset.features[name]
            width = spec.shape[-1] if spec.is_camera and spec.shape else int(np.prod(spec.shape or (1,)))
            for key in (*BASIC_STATS, *QUANTILES):
                if key not in stats[name]:
                    continue
                values = np.asarray(stats[name][key], np.float64)
                if values.size != width:
                    message = f"{name} {key} has {plural(values.size, 'value')}, the feature has {width}"
                    problems.append((name, message))
                elif not np.isfinite(values).all():
                    problems.append((name, f"{name} {key} contains NaN or infinity"))
            if "count" in stats[name]:
                count = np.asarray(stats[name]["count"], np.float64).ravel()
                if count.size != 1:
                    problems.append((name, f"{name} count has {plural(count.size, 'value')}, not 1"))
                elif not np.isfinite(count[0]) or count[0] < 0 or count[0] != np.round(count[0]):
                    problems.append((name, f"{name} count is {count[0]:g}, not a whole number of frames"))
        return problems

    def _stale(self, dataset: DoctorDataset, settings: StatsConfig, skip: set[str]) -> list[_Mismatch]:
        stats = dataset.stats or {}
        mismatches: list[_Mismatch] = []
        for name in self._checked(dataset):
            computed = data_stats(dataset, name)
            if name in skip or computed is None:
                continue
            stored = stats[name]
            names = self._components(dataset, name)
            span = computed["max"] - computed["min"]
            scale = np.maximum(span, 1e-3 * np.maximum(1.0, np.abs(computed["max"])))
            for key in BASIC_STATS:
                if key not in stored:
                    continue
                value = np.asarray(stored[key], np.float64).ravel()
                if value.size != len(names):
                    continue
                if key == "std":
                    limit = settings.std_tolerance * computed["std"] + settings.tolerance * scale
                else:
                    limit = settings.tolerance * scale
                for k in np.flatnonzero(np.abs(value - computed[key]) > limit):
                    mismatches.append(
                        _Mismatch(name, names[k], key, float(value[k]), float(computed[key][k]))
                    )
            if "count" in stored:
                count = float(np.asarray(stored["count"], np.float64).ravel()[0])
                if count != computed["count"][0]:
                    mismatches.append(_Mismatch(name, "rows", "count", count, float(computed["count"][0])))
        return mismatches

    @staticmethod
    def _incomplete(dataset: DoctorDataset) -> bool:
        """Whether the data files hold other episode or frame counts than `meta/info.json` declares (D1)."""
        found = (len(dataset.episodes), dataset.n_frames)
        return found != (dataset.declared_episodes, dataset.declared_frames)

    def _incomplete_finding(self, dataset: DoctorDataset, stale: list[_Mismatch]) -> Finding:
        features = sorted({m.feature for m in stale})
        fewer = (len(dataset.episodes), dataset.n_frames) < (
            dataset.declared_episodes,
            dataset.declared_frames,
        )
        if fewer:
            meaning = (
                "The statistics may be right for the complete dataset; recomputing them now would describe "
                "only what could be read."
            )
            fix = (
                "restore the missing data files first (see D1), then run the doctor again; recompute the "
                "statistics only if the episodes were removed on purpose."
            )
        else:
            meaning = "Data files were added or left behind without updating the metadata."
            fix = (
                "find out which data files belong to the dataset (see D1) and remove or register the others "
                "before recomputing the statistics."
            )
        return self.finding(
            Severity.INFO,
            "The statistics describe other data than the files hold",
            detail=f"meta/stats.json disagrees with statistics recomputed from the data for "
            f"{', '.join(features)}, but the data files hold {plural(len(dataset.episodes), 'episode')} and "
            f"{plural(dataset.n_frames, 'frame')} where meta/info.json declares "
            f"{dataset.declared_episodes} and {dataset.declared_frames} (see D1). {meaning}",
            fix=fix,
        )

    def _stale_finding(self, dataset: DoctorDataset, stale: list[_Mismatch], recompute: str) -> Finding:
        features = sorted({m.feature for m in stale})
        examples = "; ".join(
            f"{m.feature} {m.component} {m.statistic}: {number(m.stored, 3)} stored, "
            f"{number(m.computed, 3)} in the data"
            for m in stale[:_SHOWN]
        )
        more = f" (and {len(stale) - _SHOWN} more)" if len(stale) > _SHOWN else ""
        relative = (
            " If you computed the action statistics for relative actions on purpose "
            "(--operation.relative_action true), the action differences are expected."
            if ACTION in features
            else ""
        )
        return self.finding(
            Severity.WARNING,
            "The statistics do not match the data",
            detail=f"meta/stats.json disagrees with statistics recomputed from the data for "
            f"{', '.join(features)}: {examples}{more}. They are stale (episodes were deleted, added or "
            "edited "
            "after they were computed), so a policy normalises with the wrong ranges." + relative,
            fix=f"recompute them{_local(dataset)}: {recompute}",
        )

    def _quantiles(self, dataset: DoctorDataset, recompute: str, malformed: set[str]) -> list[Finding]:
        """Quantiles missing (info) or out of order (warning); malformed entries are reported already."""
        stats = dataset.stats or {}
        present = [name for name in (STATE, ACTION) if name in stats and dataset.has(name)]
        lacking = [name for name in present if any(key not in stats[name] for key in QUANTILES)]
        findings = []
        if lacking:
            findings.append(
                self.finding(
                    Severity.INFO,
                    "The statistics have no quantiles",
                    detail=f"meta/stats.json has no complete q01, q10, q50, q90 and q99 for "
                    f"{', '.join(lacking)}. Policies that normalise with quantiles (π0.5 and other recent "
                    "VLAs) cannot train on this dataset; ACT and Diffusion do not need them.",
                    fix="if you train such a policy, recompute the statistics (LeRobot 0.7 adds the "
                    f"quantiles){_local(dataset)}: {recompute}",
                )
            )
        disordered = []
        for name in present:
            if name in lacking or name in malformed:
                continue
            ladder = np.stack([np.asarray(stats[name][key], np.float64).ravel() for key in QUANTILES])
            low = np.asarray(stats[name].get("min", ladder[0]), np.float64).ravel()
            high = np.asarray(stats[name].get("max", ladder[-1]), np.float64).ravel()
            slack = 1e-6 * np.maximum(1.0, np.abs(high))
            if (
                (np.diff(ladder, axis=0) < -slack).any()
                or (ladder < low - slack).any()
                or (ladder > high + slack).any()
            ):
                disordered.append(name)
        if disordered:
            findings.append(
                self.finding(
                    Severity.WARNING,
                    "The quantiles are out of order",
                    detail=f"For {', '.join(disordered)} the stored quantiles do not rise from q01 to q99 "
                    "within min and max, so a policy normalising with them maps values the wrong way.",
                    fix=f"recompute them{_local(dataset)}: {recompute}",
                )
            )
        return findings

    def _cameras(self, dataset: DoctorDataset) -> list[Finding]:
        stats = dataset.stats or {}
        off_scale = []
        for camera in dataset.camera_names:
            entry = stats.get(camera, {})
            for key in ("min", "max", "mean"):
                values = np.asarray(entry.get(key, np.zeros(0)), np.float64)
                finite = values[np.isfinite(values)]
                if finite.size and ((finite < -_PIXEL_SLACK).any() or (finite > 1 + _PIXEL_SLACK).any()):
                    off_scale.append(camera)
                    break
        if not off_scale:
            return []
        return [
            self.finding(
                Severity.INFO,
                "Camera statistics are not on the 0 to 1 scale",
                detail=f"The stored statistics of {', '.join(off_scale)} lie outside 0 to 1, the scale "
                "LeRobot uses for pixels (0 to 255 values written by another tool, for example). LeRobot's "
                "training replaces camera statistics with ImageNet's by default, so they matter only when it "
                "is run with --dataset.use_imagenet_stats false; then images are normalised wrongly.",
                fix="keep the default --dataset.use_imagenet_stats true, or divide the min, max, mean and "
                "std of these cameras in meta/stats.json by 255 (LeRobot 0.7's recompute_stats keeps camera "
                "statistics as they are).",
            )
        ]
