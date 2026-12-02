# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What a LeRobot checkpoint may observe under a rubric (ARCHITECTURE §8, ADR-034).

A rubric's `policy_inputs` lists what the graded policy may see: `state`, `environment_state`, the `front`
and `wrist` cameras and, on `sort`, the `language` instruction. A checkpoint declares the inputs it reads in
LeRobot's terms (`observation.state`, `observation.images.front`, ...). `plan_policy_inputs` matches the two,
through LeRobot's `--rename_map` when the checkpoint names a camera differently, and refuses every mismatch:
the grader never feeds a policy something the rubric forbids, and never changes a rubric to fit a policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, get_args

from benchtop_core.compat import ENV_STATE_KEY, IMAGE_PREFIX, STATE_KEY, PolicyCard, PolicyInputFeature
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import PolicyInput
from benchtop_sim.so101 import NUM_JOINTS

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from gymnasium import spaces

__all__ = ["InputPlan", "plan_policy_inputs"]

CAMERAS: tuple[str, ...] = tuple(name for name in get_args(PolicyInput) if name in {"front", "wrist"})
"""The cameras a rubric can grant, in observation order."""

_ENV_KEYS: frozenset[str] = frozenset({STATE_KEY, ENV_STATE_KEY, *(f"{IMAGE_PREFIX}{c}" for c in CAMERAS)})
_RENAME_FIX = (
    "Map the environment's key to the checkpoint's with rename_map (LeRobot's --rename_map), for example "
    "{'observation.images.front': 'observation.images.top'}."
)


@dataclass(frozen=True)
class InputPlan:
    """The observation a checkpoint is given, after checking it against the rubric.

    Attributes:
        state: Pass `agent_pos` (`observation.state`).
        environment_state: Width of `environment_state` the policy reads, or `None` when it reads none.
        cameras: Cameras to pass, in the environment's order.
        image_size: `(height, width)` every camera must have, or `None` without cameras.
        language: Pass the task instruction (only when the rubric grants `language`).
    """

    state: bool
    environment_state: int | None
    cameras: tuple[str, ...]
    image_size: tuple[int, int] | None
    language: bool

    def select(self, obs: Mapping[str, object]) -> dict[str, object]:
        """The part of `obs` the policy may see; everything else is dropped."""
        chosen: dict[str, object] = {}
        if self.state:
            chosen["agent_pos"] = obs["agent_pos"]
        if self.environment_state is not None:
            chosen["environment_state"] = obs["environment_state"]
        if self.cameras:
            pixels = obs["pixels"]
            if not isinstance(pixels, dict):
                raise TypeError(f"`pixels` must be a dict of camera images, got {type(pixels).__name__}.")
            chosen["pixels"] = {camera: pixels[camera] for camera in self.cameras}
        return chosen

    def check_space(self, space: spaces.Dict) -> list[str]:
        """Problems that stop an environment with this observation space from feeding the policy."""
        entries = space.spaces
        problems: list[str] = []
        if self.state and "agent_pos" not in entries:
            problems.append("the environment gives no `agent_pos`")
        if self.environment_state is not None:
            width = _width(entries.get("environment_state"))
            if width is None:
                problems.append("the environment gives no `environment_state` (turn it on in EnvConfig)")
            elif width != self.environment_state:
                problems.append(
                    f"the environment's `environment_state` has {width} values; the checkpoint reads "
                    f"{self.environment_state} (it was trained on another task or scene)"
                )
        pixels = entries.get("pixels")
        rendered = getattr(pixels, "spaces", {})
        for camera in self.cameras:
            shape = getattr(rendered.get(camera), "shape", None)
            if shape is None:
                problems.append(f"the environment does not render the `{camera}` camera (EnvConfig.cameras)")
            elif self.image_size is not None and tuple(shape[:2]) != self.image_size:
                problems.append(
                    f"the `{camera}` camera renders {shape[0]}x{shape[1]}; the checkpoint reads "
                    f"{self.image_size[0]}x{self.image_size[1]} (EnvConfig.image_size)"
                )
        return problems


def plan_policy_inputs(
    card: PolicyCard,
    policy_inputs: Iterable[str],
    *,
    image_size: tuple[int, int] | None = None,
    rename_map: Mapping[str, str] | None = None,
) -> InputPlan:
    """Match a checkpoint's inputs to what the rubric lets a policy observe.

    Args:
        card: The checkpoint's inputs and outputs (`benchtop_core.compat.read_policy_card`).
        policy_inputs: The rubric's `policy_inputs`.
        image_size: The rubric's `image_size` as `(height, width)`; camera inputs must have this size.
            `None` checks only that every camera has the same size.
        rename_map: LeRobot's `--rename_map`: environment key to checkpoint key.

    Returns:
        What to pass the policy.

    Raises:
        SuiteRunnerError: Listing every mismatch: an input the rubric does not grant, one the environment
            cannot provide, a wrong shape or image size, an action that is not six joint targets, or a bad
            rename map.

    Examples:
        >>> from benchtop_core.compat import PolicyCard, PolicyInputFeature
        >>> card = PolicyCard("act", (PolicyInputFeature("observation.state", "state", (6,)),), (6,), 100)
        >>> plan_policy_inputs(card, ["state", "front"]).state
        True
    """
    allowed = list(policy_inputs)
    problems = _rename_problems(rename_map or {})
    unknown = sorted(set(allowed) - set(get_args(PolicyInput)))
    if unknown:
        problems.append(f"the rubric lists unknown inputs {unknown}")
    if card.action_shape != (NUM_JOINTS,):
        problems.append(
            f"the checkpoint outputs actions of shape {card.action_shape}; the SO-101 takes "
            f"{NUM_JOINTS} joint targets"
        )
    inverse = {target: source for source, target in (rename_map or {}).items()}
    found = _Found()
    for feature in card.inputs:
        problems += found.match(feature, inverse.get(feature.name, feature.name), allowed)
    sizes = found.sizes
    problems += _size_problems(sizes, image_size)
    problems += _rename_conflicts(card, rename_map or {})
    if problems:
        raise SuiteRunnerError(
            f"The checkpoint does not fit this rubric: {'; '.join(problems)}.",
            cause="The rubric fixes what a graded policy may observe, and the grader never changes it to fit "
            "a policy (ARCHITECTURE §8).",
            fix=_fix(problems),
        )
    cameras = tuple(camera for camera in CAMERAS if camera in sizes)
    size = sizes[cameras[0]] if cameras else None
    return InputPlan(found.state, found.environment_state, cameras, size, "language" in allowed)


@dataclass
class _Found:
    """The checkpoint inputs matched so far."""

    state: bool = False
    environment_state: int | None = None
    sizes: dict[str, tuple[int, int]] = field(default_factory=dict)

    def match(self, feature: PolicyInputFeature, key: str, allowed: list[str]) -> list[str]:
        """Record one checkpoint input read from environment key `key`; return its problems."""
        label = feature.name if key == feature.name else f"{feature.name} (renamed from {key})"
        if key == STATE_KEY:
            self.state = True
            problems = _granted("state", allowed, label)
            if feature.kind != "state" or feature.shape != (NUM_JOINTS,):
                problems.append(f"{label} is {feature.kind} {feature.shape}; the joint state is state (6,)")
            return problems
        if key == ENV_STATE_KEY:
            problems = _granted("environment_state", allowed, label)
            if feature.kind != "environment_state" or len(feature.shape) != 1:
                problems.append(f"{label} is {feature.kind} {feature.shape}; expected a flat vector")
            else:
                self.environment_state = feature.shape[0]
            return problems
        camera = key.removeprefix(IMAGE_PREFIX)
        if key.startswith(IMAGE_PREFIX) and camera in CAMERAS:
            problems = _granted(camera, allowed, label)
            if feature.kind != "image" or len(feature.shape) != 3 or feature.shape[0] != 3:  # noqa: PLR2004
                problems.append(f"{label} is {feature.kind} {feature.shape}; expected an image (3, H, W)")
            else:
                self.sizes[camera] = (feature.shape[1], feature.shape[2])
            return problems
        return [
            f"the checkpoint reads {feature.name}, which no Benchtop environment provides "
            f"(it gives {', '.join(sorted(_ENV_KEYS))})"
        ]


def _granted(name: str, allowed: list[str], label: str) -> list[str]:
    if name in allowed:
        return []
    return [f"the checkpoint reads {label}, but the rubric's policy_inputs do not grant `{name}`"]


def _size_problems(sizes: dict[str, tuple[int, int]], image_size: tuple[int, int] | None) -> list[str]:
    if image_size is not None:
        wanted = tuple(image_size)
        return [
            f"the {camera} camera input is {h}x{w}; the rubric renders {wanted[0]}x{wanted[1]}"
            for camera, (h, w) in sizes.items()
            if (h, w) != wanted
        ]
    if len(set(sizes.values())) > 1:
        return [f"the camera inputs have different sizes {sizes}; the environment renders one size"]
    return []


def _rename_problems(rename_map: Mapping[Any, object]) -> list[str]:
    problems: list[str] = []
    for source, target in rename_map.items():
        if (
            not isinstance(source, str)
            or not isinstance(target, str)
            or not target.startswith("observation.")
        ):
            problems.append(f"rename_map entry {source!r} -> {target!r} must map observation keys")
        elif source not in _ENV_KEYS:
            problems.append(f"rename_map renames {source!r}, which the environment does not provide")
    targets = [str(target) for target in rename_map.values()]
    duplicates = sorted({t for t in targets if targets.count(t) > 1})
    if duplicates:
        problems.append(f"rename_map maps two keys onto {duplicates}")
    return problems


def _rename_conflicts(card: PolicyCard, rename_map: Mapping[Any, object]) -> list[str]:
    """Renames that would take away, or cross-wire, an input the checkpoint reads."""
    read = {feature.name for feature in card.inputs}
    targets = set(rename_map.values())
    problems: list[str] = []
    for source, target in rename_map.items():
        if not isinstance(source, str) or not isinstance(target, str):
            continue  # reported by _rename_problems
        if source in read and source not in targets:
            problems.append(
                f"the checkpoint reads {source}, but rename_map renames {source} to {target}, "
                "so the policy would never receive it"
            )
        if target not in read:
            problems.append(f"rename_map renames {source} to {target}, which the checkpoint does not read")
    return problems


def _fix(problems: list[str]) -> str:
    advice = "Train on the inputs the rubric's policy_inputs grant, or grade with a rubric that grants them."
    if any("rename_map" in p or "no Benchtop environment provides" in p for p in problems):
        return f"{advice} {_RENAME_FIX}"
    return advice


def _width(space: object) -> int | None:
    shape = getattr(space, "shape", None)
    return int(shape[0]) if shape is not None and len(shape) == 1 else None
