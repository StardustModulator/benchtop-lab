# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`sort`: of four coloured cubes, put the one the instruction names in the box, and only it (PLAN §6.2).

**Scene.** Four 3 cm, 20 g cubes, red, green, blue and yellow (Okabe–Ito vermillion, bluish green, blue and
yellow, which stay distinct for colour-blind viewers), and the open-top box of `pick_place`: an 8 cm square
tray, 3 cm tall. Each episode puts the box and the four cubes at random spots of the workspace region, the
cubes at any yaw, at least 1.5 cm clear of the box and 2 cm clear of each other, and names one cube, drawn
uniformly. The instruction is the only thing that says which cube is wanted. In the `extrapolation` region
the box and the named cube are in the ring around the training band and the other cubes anywhere in the
outer sector, the training band included.

**Instructions.** Four `train` templates ("Put the red cube in the box.") and four `held_out` paraphrases
that use other words and sentence shapes ("Drop the red block into the container."). `SortTask()` uses the
`train` templates; `SortTask(instructions="held_out")` evaluates on the paraphrases (P6 Distinction). The
scene and the named cube depend only on the seed, not on the template set.

**Success.** The named cube is placed exactly as in `pick_place`: wholly inside the box (within its inner
walls, from the floor up to `max_height_m`, 4 cm above it), still for 10 consecutive control steps, and not
touched by the arm; *and every other cube is outside the box*. A cube is in the box when its centre is over
the inside of the box and either its lowest point is below the rim or it touches another cube in the box.
A second cube in the box, one leaning in over a wall or one stacked on the named cube therefore fails the
episode until it is taken out again; a cube merely carried over the box, touching nothing there, does not.

**Stages.** `reach` once the gripper tip comes within `reach_radius_m` (3 cm) of the named cube's centre or a
jaw touches it; `grasp` once the *named* cube is grasped (grasping another cube does not count); `transport`
once it is grasped with its centre over the inside of the box; `place` on success. Each stage counts only
after the ones before it.

**Wrong object.** `wrong_object` becomes 1 the first time any other cube enters the box and stays 1 for the
rest of the episode, even if that cube is taken out again; each step with another cube in the box reports
the failure flag `wrong_object`. A drop (the jaws letting go of the grasped named cube in the air, away from
the box) adds one to `drops` and reports the flag `dropped`.

**Metrics** (after every step; the final step's values describe the episode): `wrong_object`,
`red_in_box`, `green_in_box`, `blue_in_box` and `yellow_in_box` (1 while that cube is in the box, for the
per-instruction confusion matrix), `final_object_error_m` (the named cube's centre to the box's centre in the
table plane now, metres), `min_object_error_m` (the closest it has been), `drops`, `max_contact_force` (the
largest total contact force between the arm and the table, the cubes or the box so far, newtons),
`path_length_m` and `joint_jerk`. Any cube falling off the table reports the failure flag `off_table`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, Literal

import mujoco

from benchtop_sim.builder import mocap_id
from benchtop_sim.contacts import ROBOT, touching
from benchtop_sim.grasp import grasp_check
from benchtop_sim.kinematics import TCP_SITE
from benchtop_sim.metrics import MotionTracker
from benchtop_sim.placement import RestingTracker, in_region
from benchtop_sim.regions import Sector, Workspace
from benchtop_sim.scene import SceneSpec
from benchtop_sim.stages import StageMachine
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.tasks._box import (
    BOX,
    DropCounter,
    box_contents,
    box_region,
    over_box,
    sample_layout,
    supported,
)
from benchtop_sim.tasks._shared import (
    CUBE_HALF_EDGE,
    OFF_TABLE_Z,
    arm_contact_force,
    arm_degrees,
    cube_spec,
    flat_point,
    horizontal_distance,
    yaw_quat,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from benchtop_sim.regions import Region
    from benchtop_sim.scene import ObjectSpec

__all__ = [
    "SORT_COLOURS",
    "SORT_CUBES",
    "SORT_HELD_OUT_INSTRUCTIONS",
    "SORT_INSTRUCTIONS",
    "SORT_WORKSPACE",
    "Colour",
    "InstructionSet",
    "SortCheck",
    "SortTask",
    "sort_check",
]

type InstructionSet = Literal["train", "held_out"]
"""Which instruction templates `SortTask` words its episodes with."""
type Colour = Literal["red", "green", "blue", "yellow"]
"""A `sort` cube's colour word."""

SORT_COLOURS: Final[tuple[Colour, ...]] = ("red", "green", "blue", "yellow")
"""The cubes' colour words, in scene (and `environment_state`) order."""

SORT_CUBES: Final[Mapping[str, ObjectSpec]] = MappingProxyType(
    {
        "red": cube_spec("cube_red", (0.835, 0.369, 0.0, 1.0)),  # Okabe-Ito vermillion
        "green": cube_spec("cube_green", (0.0, 0.620, 0.451, 1.0)),  # Okabe-Ito bluish green
        "blue": cube_spec("cube_blue", (0.0, 0.447, 0.698, 1.0)),  # Okabe-Ito blue
        "yellow": cube_spec("cube_yellow", (0.941, 0.894, 0.259, 1.0)),  # Okabe-Ito yellow
    }
)
"""The four cubes by colour word; bodies are named `cube_<colour>`."""

SORT_INSTRUCTIONS: Final[tuple[str, ...]] = (
    "Put the {colour} cube in the box.",
    "Place the {colour} cube in the box.",
    "Pick up the {colour} cube and put it in the box.",
    "Move the {colour} cube into the box.",
)
"""The `train` templates: demonstrations and training episodes use these."""

SORT_HELD_OUT_INSTRUCTIONS: Final[tuple[str, ...]] = (
    "Drop the {colour} block into the container.",
    "The {colour} cube belongs in the box, so put it there.",
    "Find the {colour} one and set it inside the tray.",
    "Could you sort the {colour} cube into the box?",
)
"""The `held_out` paraphrases: never in demonstrations, for testing language generalisation (P6)."""

_CUBE_NAMES: Final[tuple[str, ...]] = tuple(spec.name for spec in SORT_CUBES.values())
_TEMPLATES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {"train": SORT_INSTRUCTIONS, "held_out": SORT_HELD_OUT_INSTRUCTIONS}
)

SORT_WORKSPACE: Final[Workspace] = Workspace(
    in_distribution=Sector(
        radius=(0.17, 0.28), yaw_deg=(-55.0, 55.0), height=(CUBE_HALF_EDGE, CUBE_HALF_EDGE)
    ),
    outer=Sector(radius=(0.155, 0.295), yaw_deg=(-70.0, 70.0), height=(CUBE_HALF_EDGE, CUBE_HALF_EDGE)),
)
"""Where the cubes and the box centre go: a wide band in front of the arm (room for five objects), a ring."""


@dataclass(frozen=True, slots=True)
class SortCheck:
    """The outcome of the `sort` success check for one state.

    Attributes:
        in_box: Whether the whole named cube is inside the box's placement region.
        resting: Whether the named cube has been still for the whole resting window.
        released: Whether no part of the arm touches the named cube.
        wrong_in_box: Colours of the other cubes that are in the box now.
        success: The named cube in the box, at rest and let go, and no other cube in the box.
    """

    in_box: bool
    resting: bool
    released: bool
    wrong_in_box: tuple[str, ...]
    success: bool


def sort_check(*, in_box: bool, resting: bool, released: bool, wrong_in_box: tuple[str, ...]) -> SortCheck:
    """The `sort` success condition: the named cube placed and let go, and no other cube in the box.

    Examples:
        >>> sort_check(in_box=True, resting=True, released=True, wrong_in_box=()).success
        True
        >>> sort_check(in_box=True, resting=True, released=True, wrong_in_box=("blue",)).success
        False
    """
    success = in_box and resting and released and not wrong_in_box
    return SortCheck(in_box, resting, released, wrong_in_box, success)


class SortTask(Task):
    """Put the named cube, and only it, in the box (see the module docstring).

    Args:
        instructions: `"train"` for the training templates, `"held_out"` for the paraphrases.
        target: Always name this cube (`"red"`, `"green"`, `"blue"` or `"yellow"`); `None` draws one per
            episode. The draw happens either way, so a fixed target keeps the random streams in step and the
            `in_distribution` layout of every seed unchanged (in `extrapolation` the named cube is the one
            put in the ring).
        max_height_m: Top of the placement region above the box's floor, metres.
        box_gap_m: Smallest gap between any cube and the box at the start, metres (holds at any yaw).
        cube_gap_m: Smallest gap between two cubes at the start, metres (room for the open jaws).
        reach_radius_m: The tip within this distance of the named cube's centre reaches the `reach` stage.
        workspace: Where the cubes and the box centre may go. Both sectors must be flat at the cube's
            centre height.

    Attributes:
        target: Colour word of the named cube this episode (before the first episode: `target`, or red).
        place_region: The placement region, in the box's frame so it follows the box each episode.

    Examples:
        >>> SortTask().stages
        ('reach', 'grasp', 'transport', 'place')
        >>> SortTask(target="blue").target_body
        'cube_blue'
    """

    name: ClassVar[str] = "sort"
    stages: ClassVar[tuple[str, ...]] = ("reach", "grasp", "transport", "place")
    episode_length: ClassVar[int] = 450
    metric_help: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "wrong_object": "1 once any cube other than the named one has been in the box, else 0.",
            **{
                f"{colour}_in_box": f"1 while the {colour} cube is in the box, else 0."
                for colour in SORT_COLOURS
            },
            "final_object_error_m": "Named cube's centre to the box's centre in the table plane now, metres.",
            "min_object_error_m": "Closest the named cube's centre has come to the box's centre, metres.",
            "drops": "Times the jaws let go of the grasped named cube in the air, away from the box.",
            "max_contact_force": "Largest total arm force on the cubes, box and table so far, newtons.",
            "path_length_m": "Distance the gripper tip has travelled so far, metres.",
            "joint_jerk": "RMS jerk of the arm joints so far, degrees per second cubed (lower is smoother).",
        }
    )

    def __init__(
        self,
        *,
        instructions: InstructionSet = "train",
        target: Colour | None = None,
        max_height_m: float = 0.04,
        box_gap_m: float = 0.015,
        cube_gap_m: float = 0.02,
        reach_radius_m: float = 0.03,
        workspace: Workspace = SORT_WORKSPACE,
    ) -> None:
        if instructions not in _TEMPLATES:
            raise ValueError(
                f"SortTask: `instructions` must be one of {sorted(_TEMPLATES)}, got {instructions!r}."
            )
        if target is not None and target not in SORT_CUBES:
            raise ValueError(
                f"SortTask: `target` must be one of {list(SORT_COLOURS)} or None, got {target!r}."
            )
        for name, value in (
            ("box_gap_m", box_gap_m),
            ("cube_gap_m", cube_gap_m),
            ("reach_radius_m", reach_radius_m),
        ):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"SortTask: `{name}` must be a positive number, got {value!r}.")
        try:
            self.place_region = box_region(max_height_m)
        except ValueError as error:
            raise ValueError(f"SortTask: {error}") from None
        flat_point(workspace.in_distribution, CUBE_HALF_EDGE)
        flat_point(workspace.outer, CUBE_HALF_EDGE)
        self.instructions: InstructionSet = instructions
        self.fixed_target = target
        self.target = target or SORT_COLOURS[0]
        self.max_height_m = float(max_height_m)
        self.box_gap_m = float(box_gap_m)
        self.cube_gap_m = float(cube_gap_m)
        self.reach_radius_m = float(reach_radius_m)
        self.workspace = workspace
        self.box_pos: tuple[float, float, float] | None = None
        self._started = False
        self._tip_site = -1
        self._bodies: dict[str, int] = {}
        self._box_mocap = -1
        self._resting = RestingTracker(self.target_body)
        self._drops = DropCounter()
        self._stages = StageMachine(self.stages)
        self._motion = MotionTracker()
        self._in_box: dict[str, bool] = dict.fromkeys(SORT_COLOURS, False)
        self._wrong_object = False
        self._error = math.inf
        self._min_error = math.inf
        self._max_force = 0.0

    @property
    def target_body(self) -> str:
        """Body name of the named cube this episode (`cube_<colour>`)."""
        return SORT_CUBES[self.target].name

    def scene_spec(self) -> SceneSpec:
        """The default table with the four cubes and the box."""
        return SceneSpec(objects=(*SORT_CUBES.values(), BOX))

    def instruction(self, rng: np.random.Generator) -> str:
        """A template of the chosen set, drawn by the `language` stream, naming this episode's cube."""
        templates = _TEMPLATES[self.instructions]
        return templates[int(rng.integers(len(templates)))].format(colour=self.target)

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        """Name a cube, then place the box and the four cubes with the gaps (see `sample_layout`).

        In `extrapolation` the box and the named cube are in the ring and the other cubes anywhere in the
        workspace's outer sector.

        Raises:
            RuntimeError: If no layout fits (a region too small for five objects and the gaps).
        """
        drawn = SORT_COLOURS[int(rng.integers(len(SORT_COLOURS)))]
        self.target = self.fixed_target or drawn
        layout = sample_layout(
            self.workspace,
            region,
            rng,
            cubes=len(SORT_COLOURS),
            box_gap_m=self.box_gap_m,
            cube_gap_m=self.cube_gap_m,
            key_cube=SORT_COLOURS.index(self.target),
        )
        self.box_pos = (*layout.box, BOX.pos[2])
        objects = {
            SORT_CUBES[colour].name: ObjectPose((x, y, CUBE_HALF_EDGE), yaw_quat(yaw))
            for colour, (x, y, yaw) in zip(SORT_COLOURS, layout.cubes, strict=True)
        }
        objects[BOX.name] = ObjectPose(self.box_pos, yaw_quat(layout.box_yaw))
        return InitState(objects=objects)

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Record the box and the named cube; clear the windows, counts, stages and metrics."""
        self._tip_site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE))
        self._bodies = {
            colour: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.name))
            for colour, spec in SORT_CUBES.items()
        }
        self._box_mocap = mocap_id(model, BOX.name)
        box = data.mocap_pos[self._box_mocap]
        self.box_pos = (float(box[0]), float(box[1]), float(box[2]))
        self._resting = RestingTracker(self.target_body)
        self._resting.reset(model, data)
        self._drops.reset()
        self._stages.reset()
        self._motion.reset(data.site_xpos[self._tip_site], arm_degrees(data), float(data.time))
        self._in_box = dict.fromkeys(SORT_COLOURS, False)
        self._wrong_object = False
        self._error = horizontal_distance(data.xpos[self._bodies[self.target]], box)
        self._min_error = self._error
        self._max_force = 0.0
        self._started = True

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        """Check the named cube's placement and the other cubes; count drops; update the metrics."""
        if not self._started:
            raise RuntimeError("SortTask.evaluate(): call begin_episode() first (reset the environment).")
        target = self.target_body
        cube = data.xpos[self._bodies[self.target]]
        tip = data.site_xpos[self._tip_site]
        contents = box_contents(model, data, _CUBE_NAMES)
        self._in_box = {colour: SORT_CUBES[colour].name in contents for colour in SORT_COLOURS}
        wrong = tuple(colour for colour in SORT_COLOURS if colour != self.target and self._in_box[colour])
        grasp = grasp_check(model, data, target)
        above = over_box(model, data, target)
        check = sort_check(
            in_box=in_region(model, data, target, self.place_region, whole=True),
            resting=self._resting.update(model, data),
            released=not touching(model, data, target, ROBOT),
            wrong_in_box=wrong,
        )
        flags: set[str] = set()
        if wrong:
            self._wrong_object = True
            flags.add("wrong_object")
        if self._drops.update(grasp, over_inside=above, supported=partial(supported, model, data, target)):
            flags.add("dropped")
        if any(float(data.xpos[body][2]) < OFF_TABLE_Z for body in self._bodies.values()):
            flags.add("off_table")
        self._error = horizontal_distance(cube, data.mocap_pos[self._box_mocap])
        self._min_error = min(self._min_error, self._error)
        self._max_force = max(self._max_force, arm_contact_force(model, data, (*_CUBE_NAMES, BOX.name)))
        self._motion.update(tip, arm_degrees(data), float(data.time))
        reached = math.dist(tip, cube) <= self.reach_radius_m or grasp.fixed_jaw or grasp.moving_jaw
        stage = self._stages.update(
            {
                "reach": reached,
                "grasp": grasp.grasped,
                "transport": grasp.grasped and above,
                "place": check.success,
            }
        )
        return TaskStatus(success=check.success, stage=stage, failure_flags=frozenset(flags))

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        """The metrics of the module docstring."""
        return {
            "wrong_object": float(self._wrong_object),
            **{f"{colour}_in_box": float(self._in_box[colour]) for colour in SORT_COLOURS},
            "final_object_error_m": self._error,
            "min_object_error_m": self._min_error,
            "drops": float(self._drops.drops),
            "max_contact_force": self._max_force,
            "path_length_m": self._motion.path_length_m,
            "joint_jerk": self._motion.joint_jerk,
        }
