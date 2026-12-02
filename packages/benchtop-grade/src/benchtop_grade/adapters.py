# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Policy adapters: anything that can act in a suite becomes `reset` + `act` (ARCHITECTURE §4).

An adapter is built in the parent process and sent to each worker, which calls `bind` once its own
environment exists. `reset(obs, info)` starts an episode; `act(obs, info)` returns the next joint target.
The runner adds `info["seed"]` (the episode seed) before either call.

`ExpertAdapter` (here) drives the scripted expert (`benchtop_sim.experts.make_expert`).
`CallableAdapter` (`benchtop_grade.callable_adapter`) loads `module:object`. `ReplayAdapter`
(`benchtop_grade.replay`) plays back recorded actions for each seed. `LeRobotCheckpointAdapter`
(`benchtop_grade.checkpoint_adapter`) runs a LeRobot checkpoint with its processors. This module
re-exports them, the `PolicyAdapter` protocol and `hold_position`, so `from benchtop_grade.adapters
import ...` is the one import a caller needs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from benchtop_grade.callable_adapter import CallableAdapter
from benchtop_grade.checkpoint_adapter import LeRobotCheckpointAdapter
from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_grade.policy_adapter import PolicyAdapter, act_failed, as_action, hold_position
from benchtop_grade.replay import ReplayAdapter
from benchtop_sim.experts import ExpertError, make_expert

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    import numpy.typing as npt

    from benchtop_grade.models import PolicyKind
    from benchtop_sim.env import BenchtopEnv
    from benchtop_sim.experts.base import FSMExpert

__all__ = [
    "CallableAdapter",
    "ExpertAdapter",
    "LeRobotCheckpointAdapter",
    "PolicyAdapter",
    "ReplayAdapter",
    "as_action",
    "hold_position",
]


class ExpertAdapter(PolicyAdapter):
    """The scripted expert for a task (`benchtop_sim.experts.make_expert`, ADR-029).

    The worker builds the expert after it has built the environment, because the expert needs the arm's
    kinematic chain. The runner turns `environment_state` on for this adapter.

    Args:
        task: Task the expert must match, e.g. `"reach"`. `None` accepts whatever task the suite runs.
            Experts exist for `reach`, `push` and `pick_lift`; the others arrive with their sessions.

    Attributes:
        task: The task given at construction, or `None`.
        kind: Always `"expert"`.
        ref: The task name once `describe` has seen the suite, otherwise `task` or `"expert"`.

    Raises:
        SuiteRunnerError: If `task` is not a non-empty string.
    """

    kind: PolicyKind = "expert"

    def __init__(self, task: str | None = None) -> None:
        if task is not None and not (task.strip() and task == task.strip()):
            raise SuiteRunnerError(
                f"ExpertAdapter task must be a task name such as 'reach', got {task!r}.",
                cause="The task name is empty or has surrounding spaces.",
                fix="Call ExpertAdapter('reach'), ExpertAdapter('push') or ExpertAdapter('pick_lift').",
            )
        self.task = task
        self.ref = task if task is not None else "expert"
        self._expert: FSMExpert | None = None

    @property
    def needs_environment_state(self) -> bool:
        """Experts read object poses from the observation, so the environment must publish them."""
        return True

    def describe(self, task: str) -> tuple[PolicyKind, str]:
        """Record `("expert", task)`.

        Raises:
            SuiteRunnerError: If this adapter was built for a different task.
        """
        if self.task is not None and self.task != task:
            raise SuiteRunnerError(
                f"ExpertAdapter was built for task {self.task!r} but the suite runs {task!r}.",
                cause="A scripted expert drives one task.",
                fix=f"Use ExpertAdapter({task!r}), or ExpertAdapter() to follow the suite's task.",
            )
        self.ref = task
        return "expert", task

    def bind(self, env: BenchtopEnv) -> None:
        """Build the expert from `env`'s kinematic chain.

        Raises:
            SuiteRunnerError: If the task has no expert, or the environment has no `environment_state`.
        """
        if self.task is not None and env.task != self.task:
            raise SuiteRunnerError(
                f"ExpertAdapter({self.task!r}) was given a {env.task!r} environment.",
                cause="The worker built a different task from the one this expert was created for.",
                fix=f"Run a {self.task} suite, or build the adapter with ExpertAdapter({env.task!r}).",
            )
        try:
            self._expert = make_expert(env)
        except ExpertError as exc:
            raise SuiteRunnerError(
                str(exc),
                cause="This task has no scripted expert yet, or the environment has no object poses.",
                fix=(
                    "Use ExpertAdapter on reach, push or pick_lift. The runner turns environment_state on; "
                    "a hand-built environment needs EnvConfig(cameras=(), environment_state=True)."
                ),
            ) from exc
        self.ref = env.task

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Plan the episode from its first observation."""
        expert = self._require()
        try:
            expert.reset(obs, info)
        except (PolicyActError, SuiteRunnerError):
            raise
        except Exception as exc:
            raise act_failed(exc) from exc

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """One joint target from the expert.

        Raises:
            PolicyActError: If the expert cannot reach a waypoint (`PlanError`) or otherwise cannot act.
        """
        expert = self._require()
        try:
            return as_action(expert.act(obs, info))
        except (PolicyActError, SuiteRunnerError):
            raise
        except Exception as exc:
            raise act_failed(exc) from exc

    def close(self) -> None:
        """Drop the expert. The next `bind` builds a new one."""
        self._expert = None

    def __getstate__(self) -> dict[str, object]:
        # The expert holds a chain built in one process. Workers build their own in `bind`.
        return {"task": self.task, "ref": self.ref}

    def __setstate__(self, state: dict[str, object]) -> None:
        task = state["task"]
        ref = state["ref"]
        self.task = task if isinstance(task, str) else None
        self.ref = ref if isinstance(ref, str) else "expert"
        self._expert = None

    def _require(self) -> FSMExpert:
        expert = self._expert
        if expert is None:
            raise SuiteRunnerError(
                "ExpertAdapter.act() was called before bind().",
                cause="The expert is built from the environment, and no environment has been bound yet.",
                fix="Run the adapter through SuiteRunner, which calls bind() after building the environment.",
            )
        return expert
