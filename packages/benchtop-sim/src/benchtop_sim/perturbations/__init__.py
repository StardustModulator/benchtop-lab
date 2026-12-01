# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Perturbations: controlled changes to a task that a robust policy should shrug off.

Pass one to the environment; every reset then draws a fresh perturbation of that family and severity
from the episode seed, without changing anything else about the episode:

```python
from benchtop_sim.env import BenchtopEnv
from benchtop_sim.perturbations import Lighting
from benchtop_sim.tasks import make_task

env = BenchtopEnv(make_task("pick_lift"), perturbation=Lighting(severity=2))
obs, info = env.reset(seed=0)  # same cube pose as without the perturbation; dimmer or brighter light
env.perturbation.params  # what this episode drew, e.g. {"intensity_gain": 0.71, ...}
```

The visual families change only what the cameras see; the physics of an episode (and so its success)
is identical with and without them for the same seed and actions:

| Family | Changes |
| --- | --- |
| `lighting` | intensity, direction and colour of the lights |
| `camera_pose` | position and orientation of the fixed scene cameras |
| `textures` | procedural textures on the table and (severity 2 and 3) the movable objects |
| `distractors` | one to three visual-only objects on the table |
"""

from __future__ import annotations

from typing import Final

from benchtop_sim.perturbations.base import (
    NAME_PREFIX,
    SEVERITIES,
    Band,
    ParamValue,
    Perturbation,
    clear_variant_cache,
    compile_scene,
    model_field,
)
from benchtop_sim.perturbations.camera_pose import CameraPose
from benchtop_sim.perturbations.distractors import Distractors
from benchtop_sim.perturbations.lighting import Lighting
from benchtop_sim.perturbations.textures import Textures

__all__ = [
    "NAME_PREFIX",
    "SEVERITIES",
    "VISUAL_FAMILIES",
    "Band",
    "CameraPose",
    "Distractors",
    "Lighting",
    "ParamValue",
    "Perturbation",
    "Textures",
    "clear_variant_cache",
    "compile_scene",
    "model_field",
]

VISUAL_FAMILIES: Final[tuple[type[Perturbation], ...]] = (Lighting, CameraPose, Textures, Distractors)
"""The perturbation families that change only what the cameras see."""
