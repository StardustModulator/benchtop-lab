# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""An arm's joint-offset signature, saved as a small JSON file to compare later recordings against (D17).

When an arm (leader or follower) is recalibrated, the same physical pose reads as different joint values, so
data recorded before and after no longer agree. The doctor's signature of a calibration is, per arm joint, the
median of `observation.state − action` over the frames where both are still: how far the measured position
settles from the commanded one. It does not depend on the task or the poses visited, only on the calibrations
(and a little on gravity), so it changes when either arm is recalibrated.

Save the signature of a dataset you trust (`fingerprint(dataset).model_dump_json()`), then diagnose new
recordings with it (`diagnose(..., calibration_reference="arm.json")`):

```json
{
  "schema_version": 1,
  "source": "mei/so101_pick_cube",
  "robot_type": "so_follower",
  "joints": [
    {"name": "shoulder_pan.pos", "offset": 0.4, "spread": 0.3, "episodes": 50},
    {"name": "shoulder_lift.pos", "offset": -2.1, "spread": 0.6, "episodes": 50}
  ]
}
```
"""

import json
from collections import Counter
from pathlib import Path
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from benchtop_core.errors import BenchtopError
from benchtop_core.schema import StrictModel, VersionedModel, parse_document

__all__ = ["CalibrationFingerprint", "JointOffset", "load_fingerprint"]

_FIX: Final = (
    "compare the file with docs/reference/schemas/calibration-fingerprint.schema.json, or save it again "
    "with benchtop_data.fingerprint(dataset).model_dump_json()."
)


class JointOffset(StrictModel):
    """The signature of one arm joint.

    Attributes:
        name: Component name, e.g. `shoulder_lift.pos`.
        offset: Median of `state − action` over still frames, in the joint's units (degrees on an SO-101).
        spread: Robust standard deviation of the per-episode offsets (1.4826 × their median absolute
            deviation), in the same units.
        episodes: Number of episodes the offset was measured in.
    """

    name: str = Field(min_length=1)
    offset: float = Field(allow_inf_nan=False)
    spread: float = Field(ge=0, allow_inf_nan=False)
    episodes: int = Field(ge=1)


class CalibrationFingerprint(VersionedModel):
    """The joint-offset signature of one arm's calibration, measured on a dataset.

    Attributes:
        schema_version: Format version of this file.
        source: The dataset it was measured on (for people; the doctor does not check it).
        robot_type: The dataset's `robot_type`, or `null`.
        joints: One entry per arm joint that had enough still frames, each name at most once.
    """

    schema_version: Literal[1] = 1
    source: str | None = None
    robot_type: str | None = None
    joints: tuple[JointOffset, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        counts = Counter(joint.name for joint in self.joints)
        repeated = sorted(name for name, count in counts.items() if count > 1)
        if repeated:
            msg = f"joints {repeated} appear more than once; keep one entry per joint"
            raise ValueError(msg)
        return self

    def offset(self, name: str) -> JointOffset | None:
        """The entry for a joint, or `None` when the reference did not measure it."""
        return next((joint for joint in self.joints if joint.name == name), None)


def load_fingerprint(path: str | Path) -> CalibrationFingerprint:
    """Read a calibration fingerprint file.

    Args:
        path: The JSON file.

    Returns:
        The fingerprint.

    Raises:
        BenchtopError: If the file cannot be read or is not a valid fingerprint.
    """
    location = Path(path)
    try:
        text = location.read_text(encoding="utf-8")
    except OSError as error:
        raise BenchtopError(
            f"Cannot read the calibration fingerprint {location}.",
            cause=f"{error.strerror or error} (a wrong path, or the file is elsewhere).",
            fix="check the path, or leave the reference out to compare the dataset only with itself.",
        ) from error
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise BenchtopError(
            f"{location} is not valid JSON (line {error.lineno}, column {error.colno}: {error.msg}).",
            cause="the file was edited by hand or cut short.",
            fix=_FIX,
        ) from error
    return parse_document(CalibrationFingerprint, data, source=str(location), fix=_FIX)
