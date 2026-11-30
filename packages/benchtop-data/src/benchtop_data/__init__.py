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
from pathlib import Path

from benchtop_data import checks  # noqa: F401  (registers D1 onwards)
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
    "DatasetSummary",
    "DoctorConfig",
    "DoctorDataset",
    "DoctorReport",
    "EpisodeData",
    "Finding",
    "Severity",
    "__version__",
    "diagnose",
    "from_view",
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
) -> DoctorReport:
    """Run the dataset doctor.

    Args:
        dataset: A dataset folder, a Hub dataset id, or an already loaded `DoctorDataset`.
        config: Thresholds (defaults: `DoctorConfig()`).
        only: Run only these checks, e.g. `["D1", "D2"]`.
        skip: Leave these checks out.
        revision: Hub branch, tag or commit when `dataset` is a Hub id.

    Returns:
        The report: score, per-check outcomes and findings.

    Raises:
        BenchtopError: If the dataset cannot be read or a check id is unknown.
    """
    loaded = dataset if isinstance(dataset, DoctorDataset) else load_dataset(dataset, revision=revision)
    return run_checks(loaded, config=config, only=only, skip=skip)
