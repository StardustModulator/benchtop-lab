# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
r"""Three scripted stand-ins for a trained policy on `obstacle_place`, for P5's chapters 2 and 3.

Each runs Benchtop Lab's scripted expert twice, once committed to the left end of the wall and once to the
right, on the same observation, and mixes their two commands:

- `AverageOfTwo`: the plain average, step by step. With demonstrations that go each way half the time,
  this is the action a policy trained with a squared-error loss is pushed towards wherever the two routes
  disagree.
- `LeftOnly`: always the left route. A policy that has collapsed onto one of the two modes.
- `Blend(weight)`: `weight` times the left command plus `1 - weight` times the right one.

Grade them with the practice rubric, from the project folder:

    PYTHONPATH=lesson/code uv run benchtop grade practice.yaml \
        -p diffusion=blends:LeftOnly -p act=blends:AverageOfTwo

They read the object and wall poses (`environment_state`), like the expert; a trained policy reads the
cameras.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from benchtop_sim.experts import make_expert
from benchtop_sim.experts.obstacle import ObstaclePlaceExpert

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_sim import BenchtopEnv


class Blend:
    """`weight` × the left route's command + (1 − `weight`) × the right route's, every step.

    Args:
        weight: How much of the left route's command to use, in [0, 1]. 1 is the left expert, 0 the right one.
    """

    weight = 0.5

    def __init__(self, weight: float | None = None) -> None:
        if weight is not None:
            self.weight = weight
        if not 0.0 <= self.weight <= 1.0:  # also refuses NaN
            raise ValueError(
                f"Blend: weight must be in [0, 1], got {self.weight}. Next: Blend(0.5) for the average, "
                "or any weight from 0 (the right expert) to 1 (the left expert)."
            )
        self._experts: tuple[ObstaclePlaceExpert, ObstaclePlaceExpert] | None = None

    def bind(self, env: BenchtopEnv) -> None:
        """Build the two experts for `env` (the grader calls this once per worker)."""
        base = make_expert(env)
        if not isinstance(base, ObstaclePlaceExpert):
            raise TypeError(
                f"Blend needs an obstacle_place environment, got task {env.task!r}. Next: "
                "BenchtopEnv(ObstaclePlaceTask(), EnvConfig(cameras=(), environment_state=True))."
            )
        self._experts = tuple(  # type: ignore[assignment]
            ObstaclePlaceExpert(base.chain, fps=base.fps, object_names=base.object_names, route=side)
            for side in ("left", "right")
        )

    def reset(self, obs: Mapping[str, Any], info: Mapping[str, Any]) -> None:
        """Plan both routes from the episode's first observation."""
        for expert in self._bound():
            expert.reset(obs, info)

    def act(self, obs: Mapping[str, Any], info: Mapping[str, Any]) -> npt.NDArray[np.float32]:
        """The weighted mix of the two experts' joint targets for this step."""
        left, right = (np.asarray(expert.act(obs, info), dtype=np.float64) for expert in self._bound())
        return (self.weight * left + (1.0 - self.weight) * right).astype(np.float32)

    def _bound(self) -> tuple[ObstaclePlaceExpert, ObstaclePlaceExpert]:
        if self._experts is None:
            raise RuntimeError("Blend: no experts yet. Next: call bind(env) before reset or act.")
        return self._experts


class AverageOfTwo(Blend):
    """The average of the two routes' commands: what squared-error regression drifts towards."""

    weight = 0.5


class LeftOnly(Blend):
    """Always the left route: a policy that has collapsed onto one mode."""

    weight = 1.0
