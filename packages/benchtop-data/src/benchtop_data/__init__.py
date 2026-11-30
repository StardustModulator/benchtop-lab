# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Dataset doctor: read-only quality checks for LeRobot datasets.

```python
from benchtop_data import diagnose

report = diagnose("path/to/dataset")  # or a Hub id such as "user/so101_pick"
print(report.score, [f.title for f in report.findings])
```
"""

__version__ = "0.1.0.dev0"

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from benchtop_data import checks  # noqa: F401  (registers D1 onwards)
from benchtop_data.annotations import DatasetAnnotations, EpisodeAnnotation, load_annotations
from benchtop_data.config import DoctorConfig
from benchtop_data.dataset import DoctorDataset, EpisodeData, from_view, load_dataset
from benchtop_data.models import CheckOutcome, DatasetSummary, DoctorReport, Finding
from benchtop_data.registry import REGISTRY, Check, CheckRegistry, run_checks
from benchtop_data.scoring import CheckStatus, Severity

__all__ = [
    "REGISTRY",
    "Check",
    "CheckOutcome",
    "CheckRegistry",
    "CheckStatus",
    "DatasetAnnotations",
    "DatasetSummary",
    "DoctorConfig",
    "DoctorDataset",
    "DoctorReport",
    "EpisodeAnnotation",
    "EpisodeData",
    "Finding",
    "Severity",
    "__version__",
    "diagnose",
    "from_view",
    "load_annotations",
    "load_dataset",
    "run_checks",
]


def diagnose(
    dataset: str | Path | DoctorDataset,
    *,
    config: DoctorConfig | None = None,
    only: Sequence[str] | None = None,
    skip: Sequence[str] = (),
    revision: str | None = None,
    annotations: str | Path | DatasetAnnotations | None = None,
) -> DoctorReport:
    """Run the dataset doctor.

    Args:
        dataset: A dataset folder, a Hub dataset id, or an already loaded `DoctorDataset`.
        config: Thresholds (defaults: `DoctorConfig()`).
        only: Run only these checks, e.g. `["D1", "D2"]`.
        skip: Leave these checks out.
        revision: Hub branch, tag or commit when `dataset` is a Hub id.
        annotations: Labels a person added (an annotations file or loaded annotations), e.g. which real
            episodes succeeded (D9). They replace any annotations an in-memory dataset already carries.

    Returns:
        The report: score, per-check outcomes and findings.

    Raises:
        BenchtopError: If the dataset or the annotations cannot be read, or a check id is unknown.
    """
    if isinstance(dataset, DoctorDataset):
        loaded = dataset
        if annotations is not None:
            labels = load_annotations(annotations) if isinstance(annotations, str | Path) else annotations
            loaded = replace(dataset, annotations=labels)
    else:
        loaded = load_dataset(dataset, revision=revision, annotations=annotations)
    return run_checks(loaded, config=config, only=only, skip=skip)
