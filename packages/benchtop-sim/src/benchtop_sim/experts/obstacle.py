# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Scripted expert for `obstacle_place`: carry the cube around one end of the wall to the goal circle.

The task has two equally valid routes, around the wall's `left` end or its `right` end (`benchtop_sim.route`).
P5 trains policies on these demonstrations to see whether they keep both modes, so the expert must not let the
scene decide the route: it draws the route from a seeded coin that never looks at the observation.

**Route draw** (`draw_route`). Episodes are paired by seed, `2k` with `2k + 1`. A coin seeded by
`(seed, k)` picks the route of the even episode and the odd one takes the other. Each episode's route is a
fair 50/50 draw, the same seed always gives the same route in any order or worker, and any run of
consecutive seeds splits within one episode of half and half. `make_expert` reads the episode seed
from the environment (`env.episode_seed`); an expert built without that source counts its resets instead.

**Script.** The `CarryExpert` motion with two waypoints around the wall, at the waypoints `ObstacleOracle`
validated (ADR-027), read from `environment_state` instead of the simulator:

1. `approach`, `descend`, `close`: grasp the cube from above with the jaw axis along the wall, toward its
   `-v` end whichever way the route goes (`along_wall`), opened to 35 so the moving jaw stays short.
2. `lift`: rise until the tool is 3.5 cm up. The held cube's bottom is then 2.7 cm above the table, well
   below the wall's 5 cm top, so only going around the wall reaches the far side.
3. `around`: slide along the wall to 5.5 cm past the chosen end (`aside`), then across to the goal's side
   (`past`), with the jaw axis along the wall so the gripper never reaches toward it.
4. `carry`: over the goal circle, then settle.
5. `lower`, `release`, `retreat`, `hold`: lower to 1.4 cm, open, rise 3 cm and hold.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, Literal

import numpy as np

from benchtop_sim.experts.carry import CarryExpert, CarryPlan, CarryTiming, _length, expect_objects
from benchtop_sim.experts.errors import ExpertError
from benchtop_sim.experts.frames import jaw_heading, tool_down_rotation
from benchtop_sim.experts.gripper import CLOSED, check_opening
from benchtop_sim.experts.observe import read_agent, read_objects
from benchtop_sim.experts.planner import Trajectory
from benchtop_sim.kinematics import arm_lerobot
from benchtop_sim.rng import check_seed
from benchtop_sim.route import WallFrame
from benchtop_sim.tasks._wall import WALL, WALL_HALF_EXTENTS
from benchtop_sim.tasks.obstacle_place import OBSTACLE_CUBE
from benchtop_sim.tasks.push import GOAL

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import numpy.typing as npt

    from benchtop_sim.kinematics import KinematicChain

    FloatArray = npt.NDArray[np.float64]

__all__ = ["OBSTACLE_TIMING", "SIDES", "DetourTiming", "ObstaclePlaceExpert", "along_wall", "draw_route"]

type Side = Literal["left", "right"]

SIDES: Final[tuple[Side, Side]] = ("left", "right")
"""The two routes around the wall, in `draw_route`'s coin order."""

_OBJECTS: Final[tuple[str, ...]] = (OBSTACLE_CUBE.name, WALL.name, GOAL.name)
_UP: Final = np.array([0.0, 0.0, 1.0])

OBSTACLE_TIMING: Final[CarryTiming] = CarryTiming(
    lift=20 / 30, carry=35 / 30, settle_over=8 / 30, lower=0.5, release=0.5, retreat=20 / 30
)
"""`ObstacleOracle`'s step counts at 30 fps for the parts the carrying script shares with it."""


@dataclass(frozen=True, slots=True)
class DetourTiming:
    """How long the two moves around the wall take, in seconds (`ObstacleOracle`'s 30 fps steps).

    Attributes:
        aside: Slide along the wall from above the cube to beyond the chosen end.
        past: Move across, beyond the end, to the goal's side of the wall.
    """

    aside: float = 35 / 30
    past: float = 40 / 30

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value: object = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value < math.inf:
                raise ValueError(
                    f"DetourTiming: `{field.name}` must be a positive finite duration in seconds, got "
                    f"{value!r}. Next: DetourTiming({field.name}={field.default:.3g})."
                )


def along_wall(wall_yaw: float) -> float:
    """The jaw heading while the cube is near the wall: along it, toward its `-v` end (the arm's right).

    Either direction along the wall keeps the gripper from reaching toward it, but they are not equal for
    the arm: with the jaw axis toward `+v` the folded wrist turns its camera mount into the shoulder for
    cubes close to the base and the descent stalls (measured, seeds 0-39: 11 of 20 `left` and 4 of 20
    `right` episodes never reached the cube). Toward `-v`, every seed of either route succeeds (ADR-034).
    `ObstacleOracle` decides the same thing by testing self-contact in the simulator; an expert does not
    read the simulator, so the direction is fixed.

    Args:
        wall_yaw: Yaw of the wall's `u` axis (across it, toward the far side), radians.

    Returns:
        The heading to pass to `jaw_heading` and `tool_down_rotation`.
    """
    return wall_yaw - math.pi / 2.0


def draw_route(seed: int, episode: int) -> Side:
    """The route of one episode: a fair coin per pair of episodes, the pair's two episodes opposite.

    Args:
        seed: The expert's own seed; another seed gives another, equally balanced, assignment.
        episode: The episode seed (or the episode's index when there is no seed), a non-negative integer.

    Returns:
        `"left"` or `"right"`.

    Raises:
        ValueError: If `seed` or `episode` is not an integer in `[0, 2**63 - 1]`.

    Examples:
        >>> sorted({draw_route(0, 6), draw_route(0, 7)})
        ['left', 'right']
        >>> draw_route(0, 6) == draw_route(0, 6)
        True
    """
    seed, episode = check_seed(seed), check_seed(episode)
    coin = np.random.Generator(np.random.PCG64(np.random.SeedSequence((seed, episode // 2))))
    return SIDES[int(coin.integers(2)) ^ (episode % 2)]


class ObstaclePlaceExpert(CarryExpert):
    """Carry the observed cube around one end of the observed wall to the goal (see the module docstring).

    Args:
        chain: The arm, from `so101_chain(env.model)`.
        fps: Control rate.
        object_names: Must be `("cube", "wall", "goal")`, the `obstacle_place` scene's objects.
        route: `"random"` (the default) draws each episode's route with `draw_route`; `"left"` or `"right"`
            always takes that end.
        seed: The expert's seed for the route draw, a non-negative integer.
        episode_seed: Returns the current episode's seed (or `None`); it is read once at every `reset`.
            `make_expert` passes `lambda: env.episode_seed`. Without it, or when it returns `None`, the
            expert numbers its resets 0, 1, 2, ... and draws from those.
        grasp_height_m: Tool-centre height above the table at the pinch, metres.
        carry_height_m: Tool-centre height while carrying, metres. Keep the held cube's bottom (about
            8 mm below this) under the wall's 5 cm top: a cube carried over the wall has route `none`.
        release_height_m: Tool-centre height when the jaws open over the goal, metres.
        retreat_m: How far above the carry height the open jaws rise at the end, metres.
        clearance_m: How far beyond the end of the wall the cube's centre passes, metres.
        opening: Gripper opening on the approach and at the release (LeRobot 0-100); the open moving jaw
            reaches further along the jaw axis the wider it opens.
        timing: Durations of the parts the script shares with `CarryExpert` (`carry` is from beyond the
            wall to over the goal).
        detour: Durations of the two moves around the wall.

    Attributes:
        route: The route this episode takes (`""` before the first `reset`).

    Raises:
        ValueError: If `object_names`, `route`, `seed`, `opening`, a height or a duration is invalid.
    """

    phases: ClassVar[tuple[str, ...]] = (
        "approach",
        "descend",
        "close",
        "lift",
        "around",
        "carry",
        "lower",
        "release",
        "retreat",
        "hold",
    )

    def __init__(
        self,
        chain: KinematicChain,
        *,
        fps: float,
        object_names: Sequence[str],
        route: Literal["random", "left", "right"] = "random",
        seed: int = 0,
        episode_seed: Callable[[], int | None] | None = None,
        grasp_height_m: float = 0.008,
        carry_height_m: float = 0.035,
        release_height_m: float = 0.014,
        retreat_m: float = 0.03,
        clearance_m: float = 0.055,
        opening: float = 35.0,
        timing: CarryTiming | None = None,
        detour: DetourTiming | None = None,
    ) -> None:
        super().__init__(
            chain,
            fps=fps,
            object_names=object_names,
            grasp_height_m=grasp_height_m,
            carry_height_m=carry_height_m,
            release_height_m=release_height_m,
            retreat_m=retreat_m,
            timing=timing or OBSTACLE_TIMING,
        )
        expect_objects(self, _OBJECTS, "obstacle_place")
        if route not in {"random", *SIDES}:
            raise ValueError(
                f"ObstaclePlaceExpert: `route` must be 'random', 'left' or 'right', got {route!r}. "
                "Next: ObstaclePlaceExpert(..., route='random')."
            )
        if episode_seed is not None and not callable(episode_seed):
            raise ValueError(
                f"ObstaclePlaceExpert: `episode_seed` must be a callable returning the episode seed, got "
                f"{episode_seed!r}. Next: ObstaclePlaceExpert(..., episode_seed=lambda: env.episode_seed)."
            )
        try:
            self.seed = check_seed(seed)
        except ValueError as error:
            raise ValueError(f"ObstaclePlaceExpert: `seed` is invalid. {error}") from error
        self.clearance_m = _length("ObstaclePlaceExpert", "clearance_m", clearance_m)
        self.route_mode = route
        self.opening = check_opening(opening, what="ObstaclePlaceExpert: `opening`")
        self.detour = detour or DetourTiming()
        self._detour_steps = {
            field.name: self._duration_steps("detour", field.name, getattr(self.detour, field.name))
            for field in dataclasses.fields(DetourTiming)
        }
        self._episode_seed = episode_seed
        self._resets = 0
        self.route: Side | Literal[""] = ""

    def _duration_steps(self, owner: str, name: str, seconds: float) -> int:
        try:
            return self.steps_for(seconds)
        except ValueError as error:
            raise ValueError(
                f"ObstaclePlaceExpert: `{owner}.{name}` is {seconds} s, shorter than one control step at "
                f"{self.fps:g} fps. Next: DetourTiming({name}={1 / self.fps:.3g}) or longer."
            ) from error

    def choose_route(self) -> Side:
        """This episode's route: the fixed one, or `draw_route` of the episode seed (or reset count)."""
        index = self._resets
        self._resets += 1
        if self.route_mode != "random":
            return self.route_mode
        episode = self._episode_seed() if self._episode_seed is not None else None
        if episode is None:
            episode = index
        try:
            return draw_route(self.seed, episode)
        except ValueError as error:
            raise ExpertError(
                f"ObstaclePlaceExpert could not draw the route: the episode seed source returned "
                f"{episode!r}. {error} Next: make_expert(env), which reads env.episode_seed."
            ) from error

    def plan_carry(self, obs: Mapping[str, object], info: Mapping[str, object]) -> CarryPlan:
        """Grasp the cube with the jaws along the wall; release over the goal with them still along it."""
        del info
        poses = read_objects(obs, self.object_names)
        cube, wall, goal = poses[OBSTACLE_CUBE.name], poses[WALL.name], poses[GOAL.name]
        along = along_wall(wall.yaw)
        return CarryPlan(
            pick_xy=(float(cube.position[0]), float(cube.position[1])),
            grasp_heading=jaw_heading(cube.yaw, along),
            place_xy=(float(goal.position[0]), float(goal.position[1])),
            place_heading=along,
        )

    def script(self, obs: Mapping[str, object], info: Mapping[str, object]) -> list[tuple[str, Trajectory]]:
        """Grasp, lift below the wall's top, go around the chosen end, then lower onto the goal."""
        self.route = ""  # set only once every pose solves, so a failed reset shows no route
        route = self.choose_route()
        plan = self.plan_carry(obs, info)
        poses = read_objects(obs, self.object_names)
        wall = poses[WALL.name]
        frame = WallFrame(
            centre=(float(wall.position[0]), float(wall.position[1])),
            yaw=wall.yaw,
            half_length=WALL_HALF_EXTENTS[1],
        )
        agent = read_agent(obs)
        at_cube = tool_down_rotation(plan.grasp_heading)
        along = tool_down_rotation(plan.place_heading)
        sign = 1.0 if route == "left" else -1.0
        aside_v = sign * (WALL_HALF_EXTENTS[1] + self.clearance_m)
        start_u = float(frame.to_local(plan.pick_xy)[0, 0])
        goal_u = float(frame.to_local(plan.place_xy)[0, 0])
        grasp = np.array([*plan.pick_xy, self.grasp_height_m])
        above = grasp + self.pregrasp_m * _UP
        lifted = np.array([*plan.pick_xy, self.carry_height_m])
        aside = frame.to_world(start_u, aside_v, self.carry_height_m)
        past = frame.to_world(goal_u, aside_v, self.carry_height_m)
        over = np.array([*plan.place_xy, self.carry_height_m])
        low = np.array([*plan.place_xy, self.release_height_m])
        away = over + self.retreat_m * _UP
        solve = self.planner.solve
        q_grasp = solve(grasp, rotation=at_cube).q
        q_pre = solve(above, rotation=at_cube, start_q=q_grasp).q
        q_lift = solve(lifted, rotation=at_cube, start_q=q_grasp).q
        q_aside = solve(aside, rotation=along, start_q=q_lift).q
        q_past = solve(past, rotation=along, start_q=q_aside).q
        q_over = solve(over, rotation=along, start_q=q_past).q
        q_low = solve(low, rotation=along, start_q=q_over).q
        q_away = solve(away, rotation=along, start_q=q_low).q
        segments = self._segments(
            agent,
            {
                "pre": q_pre,
                "grasp": q_grasp,
                "lift": q_lift,
                "aside": q_aside,
                "past": q_past,
                "over": q_over,
                "low": q_low,
                "away": q_away,
            },
            {"above": above, "grasp": grasp, "over": over, "low": low},
        )
        self.route = route
        return segments

    def _segments(
        self, agent: FloatArray, q: Mapping[str, FloatArray], at: Mapping[str, FloatArray]
    ) -> list[tuple[str, Trajectory]]:
        steps = {**self._steps, **self._detour_steps}
        wide = self.opening
        move = self.planner.interpolate_joints

        def go(
            phase: str, start: tuple[str, float], end: tuple[str, float], duration: str
        ) -> tuple[str, Trajectory]:
            """A joint-space move from configuration `start` to `end`, each `(name, gripper opening)`."""
            return phase, move(
                arm_lerobot(q[start[0]], start[1]), q[end[0]], gripper=end[1], steps=steps[duration]
            )

        def hold(phase: str, pose: tuple[str, float], point: str, duration: str) -> tuple[str, Trajectory]:
            """Hold configuration `pose` (`(name, gripper opening)`), whose tool is at `point`."""
            return phase, Trajectory.hold(
                arm_lerobot(q[pose[0]], pose[1]), steps[duration], position=at[point]
            )

        return [
            ("approach", move(agent, q["pre"], gripper=wide, steps=steps["approach"])),
            hold("approach", ("pre", wide), "above", "settle_above"),
            go("descend", ("pre", wide), ("grasp", wide), "descend"),
            hold("descend", ("grasp", wide), "grasp", "settle_at_cube"),
            go("close", ("grasp", wide), ("grasp", CLOSED), "close"),
            hold("close", ("grasp", CLOSED), "grasp", "squeeze"),
            go("lift", ("grasp", CLOSED), ("lift", CLOSED), "lift"),
            go("around", ("lift", CLOSED), ("aside", CLOSED), "aside"),
            go("around", ("aside", CLOSED), ("past", CLOSED), "past"),
            go("carry", ("past", CLOSED), ("over", CLOSED), "carry"),
            hold("carry", ("over", CLOSED), "over", "settle_over"),
            go("lower", ("over", CLOSED), ("low", CLOSED), "lower"),
            hold("lower", ("low", CLOSED), "low", "settle_low"),
            go("release", ("low", CLOSED), ("low", wide), "release"),
            go("retreat", ("low", wide), ("away", wide), "retreat"),
        ]
