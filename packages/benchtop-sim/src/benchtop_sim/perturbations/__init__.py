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

Suites and reports name a perturbation by a `family:severity` spec; `make_perturbation("object_mass:2")`
builds one, and `FAMILIES` lists every family by name (see `benchtop_sim.perturbations.registry`).

The **visual** families change only what the cameras see; the physics of an episode (and so its success)
is identical with and without them for the same seed and actions:

| Family | Changes |
| --- | --- |
| `lighting` | intensity, direction and colour of the lights |
| `camera_pose` | position and orientation of the fixed scene cameras |
| `distractors` | one to three visual-only objects on the table |
| `textures` | procedural textures on the table and (severity 2 and 3) the movable objects |

The **physical** families change the dynamics; images, object placement and the instruction at reset are
unchanged:

| Family | Changes |
| --- | --- |
| `object_mass` | mass and inertia of every movable object (heavier or lighter) |
| `friction` | the friction of every contact (grippier or more slippery) |
| `action_noise` | Gaussian noise on every joint target the policy sends |
| `latency` | every action reaches the arm 1 to 3 control steps late |
"""

from __future__ import annotations

from benchtop_sim.perturbations.action_noise import ActionNoise
from benchtop_sim.perturbations.base import (
    NAME_PREFIX,
    SEVERITIES,
    Band,
    ParamValue,
    Perturbation,
    clear_variant_cache,
    compile_scene,
    model_field,
    signed_gain,
)
from benchtop_sim.perturbations.camera_pose import CameraPose
from benchtop_sim.perturbations.distractors import Distractors
from benchtop_sim.perturbations.friction import Friction
from benchtop_sim.perturbations.latency import Latency
from benchtop_sim.perturbations.lighting import Lighting
from benchtop_sim.perturbations.object_mass import ObjectMass
from benchtop_sim.perturbations.registry import (
    FAMILIES,
    PHYSICAL_FAMILIES,
    VISUAL_FAMILIES,
    PerturbationSpec,
    all_specs,
    make_perturbation,
)
from benchtop_sim.perturbations.textures import Textures

__all__ = [
    "FAMILIES",
    "NAME_PREFIX",
    "PHYSICAL_FAMILIES",
    "SEVERITIES",
    "VISUAL_FAMILIES",
    "ActionNoise",
    "Band",
    "CameraPose",
    "Distractors",
    "Friction",
    "Latency",
    "Lighting",
    "ObjectMass",
    "ParamValue",
    "Perturbation",
    "PerturbationSpec",
    "Textures",
    "all_specs",
    "clear_variant_cache",
    "compile_scene",
    "make_perturbation",
    "model_field",
    "signed_gain",
]
