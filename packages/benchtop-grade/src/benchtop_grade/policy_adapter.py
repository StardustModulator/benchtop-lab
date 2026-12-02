# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The policy-adapter protocol every suite policy implements (ARCHITECTURE §4, ADR-032).

An adapter is built in the parent process and sent to each worker, which calls `bind` once its own
environment exists. `reset(obs, info)` starts an episode; `act(obs, info)` returns the next joint target.
The runner adds `info["seed"]` (the episode seed) before either call. The concrete adapters live in
`benchtop_grade.adapters` (`ExpertAdapter`), `benchtop_grade.callable_adapter` (`CallableAdapter`) and
`benchtop_grade.replay` (`ReplayAdapter`) and `benchtop_grade.checkpoint_adapter`
(`LeRobotCheckpointAdapter`); `benchtop_grade.adapters` re-exports all of them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_sim.so101 import NUM_JOINTS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from benchtop_grade.models import PolicyKind
    from benchtop_sim.env import BenchtopEnv

__all__ = ["PolicyAdapter", "act_failed", "as_action", "check_ref", "hold_position"]

_REF_MAX: int = 500
"""Longest policy ref `results.json` will store (ARCHITECTURE §5.2)."""


def hold_position(obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
    """Hold the arm where it is. The action is the measured joint position.

    A stand-in for tests and for checking that a suite runs before a real policy exists. Point the runner
    at it with ``CallableAdapter("benchtop_grade.adapters:hold_position")``.

    Args:
        obs: An observation that contains `agent_pos`, shape `(6,)`, in LeRobot units.
        info: Ignored. Present so the callable matches the adapter signature, including `info["seed"]`.

    Returns:
        A copy of `agent_pos` as `float32`.

    Raises:
        PolicyActError: If `agent_pos` is missing or is not six finite numbers.

    Examples:
        >>> action = hold_position({"agent_pos": [0.0, -60.0, 60.0, 35.0, 0.0, 30.0]}, {"seed": 0})
        >>> action.shape == (6,) and action.dtype == np.float32
        True
    """
    del info
    if "agent_pos" not in obs:
        raise PolicyActError(
            "hold_position could not read `agent_pos` from the observation.",
            cause="The observation has no measured joint position.",
            fix="Use an observation from BenchtopEnv.reset or BenchtopEnv.step.",
        )
    return as_action(obs["agent_pos"])


class PolicyAdapter(ABC):
    """A policy the suite runner can reset and step.

    Subclasses set `kind` and `ref`. `ref` is what `results.json` records: a short name, an import path or a
    path relative to the project. Absolute paths are refused (they would leak a home directory).

    Attributes:
        kind: How the policy was loaded.
        ref: What was loaded, in a form that can be stored and shared.
    """

    kind: PolicyKind
    ref: str

    @property
    def needs_environment_state(self) -> bool:
        """Whether the environment must include object poses in the observation.

        Scripted experts read `environment_state` (ADR-029). Other adapters do not ask for it.
        """
        return False

    def describe(self, task: str) -> tuple[PolicyKind, str]:
        """Return the kind and ref to record for a run of `task`.

        Args:
            task: The task the suite will run.

        Returns:
            `(kind, ref)`. `ExpertAdapter` uses the task name when it was not given one.

        Raises:
            SuiteRunnerError: If this adapter cannot run `task`.
        """
        del task
        return self.kind, self.ref

    @property
    def default_workers_limit(self) -> int | None:
        """The most workers to use when the caller did not choose a count; `None` means no limit.

        A checkpoint on a GPU returns 1, so the default run stays in one process; an explicit worker
        count is still checked by `ensure_workers`.
        """
        return None

    def missing_seeds(self, seeds: Sequence[int]) -> list[int]:
        """Seeds in `seeds` this adapter cannot run, in the same order.

        The default is none: the adapter can act on any seed. `ReplayAdapter` reports seeds it has no
        recording for, and the runner refuses to start until those recordings exist.
        """
        del seeds
        return []

    def ensure_workers(self, workers: int) -> None:
        """Raise if this adapter cannot be sent to `workers` processes.

        Args:
            workers: How many worker processes the runner will use. `1` stays in the calling process.

        Raises:
            SuiteRunnerError: If the adapter only exists in this process and `workers` is greater than 1.
        """
        del workers

    @abstractmethod
    def bind(self, env: BenchtopEnv) -> None:
        """Prepare the policy once the worker's environment exists.

        Args:
            env: The environment this worker will step. The adapter must not keep a copy of `env` beyond
                what it needs to build the policy (an expert reads the kinematic chain and then forgets
                the simulator).
        """

    @abstractmethod
    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Start one episode from the observation `env.reset` returned.

        Clear every piece of per-episode state here. One adapter serves every episode a worker runs, so
        state left over from the previous episode would make results depend on the worker count.

        Args:
            obs: The first observation.
            info: The reset info dict, plus `seed` (the episode seed the runner asked for).

        Raises:
            PolicyActError: If the policy cannot start this episode. The runner records it as a failure.
        """

    @abstractmethod
    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """Return the next joint target, shape `(6,)` `float32`, in LeRobot units.

        Args:
            obs: The latest observation.
            info: The latest info dict (`is_success`, `stage`, `metrics`) plus `seed`.

        Returns:
            Six absolute joint targets.

        Raises:
            PolicyActError: If the policy cannot act. The runner records the episode as a failure and the
                other seeds still run. Any other exception stops the whole suite (ADR-032), so an
                implementation wraps its own policy's errors, for example with `act_failed(exc)`.
        """

    def close(self) -> None:
        """Release anything `bind` acquired. Safe to call more than once. The default does nothing."""
        return


def as_action(value: object) -> npt.NDArray[np.float32]:
    """Six finite joint targets as `float32`.

    Raises:
        PolicyActError: If `value` cannot be read as that array.
    """
    try:
        array = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise PolicyActError(
            f"The policy returned a {type(value).__name__}, which is not a joint target.",
            cause="act() must return six finite numbers: the joint targets in LeRobot units.",
            fix="Return a shape (6,) float32 array in shoulder_pan, shoulder_lift, elbow_flex, "
            "wrist_flex, wrist_roll, gripper order.",
        ) from exc
    if array.shape != (NUM_JOINTS,) or not bool(np.all(np.isfinite(array))):
        raise PolicyActError(
            f"The policy returned shape {array.shape} dtype {array.dtype}, not six finite joint targets.",
            cause="An action is five arm joints in degrees and a gripper opening from 0 (closed) to 100.",
            fix="Return a shape (6,) array of finite float32 values.",
        )
    return array.copy()


def act_failed(exc: BaseException) -> PolicyActError:
    """Wrap an exception from a policy so the runner records a failed episode and continues."""
    return PolicyActError(
        f"The policy raised {type(exc).__name__}: {exc}",
        cause="The policy could not choose an action for this observation.",
        fix="Fix the policy and rerun. This episode is recorded as a failure; the other seeds still run.",
    )


def check_ref(ref: object) -> str:
    """A ref that `results.json` can store: relative, no control characters, at most 500 characters."""
    if not isinstance(ref, str) or not ref.strip() or ref != ref.strip():
        raise SuiteRunnerError(
            f"Policy ref must be a non-empty string without surrounding spaces, got {ref!r}.",
            cause="The results file records this string as the policy that was graded.",
            fix="Use a short name such as 'reach' or 'replay', or a path relative to the project.",
        )
    if any(ord(char) < 32 or ord(char) == 127 for char in ref):  # noqa: PLR2004  (ASCII controls)
        raise SuiteRunnerError(
            "Policy ref contains a control character.",
            cause="A results file is JSON text and is meant to be read and shared.",
            fix="Use a plain name or a relative path, with no newlines.",
        )
    if ref.startswith(("/", "~", "\\", "file:")) or (len(ref) > 1 and ref[1] == ":" and ref[0].isalpha()):
        raise SuiteRunnerError(
            f"Policy ref {ref!r} is an absolute path.",
            cause="An absolute path would put a home directory into results.json.",
            fix=(
                "Pass a short name such as 'replay', or a path relative to the project such as "
                "'episodes.npz'."
            ),
        )
    if len(ref) > _REF_MAX:
        raise SuiteRunnerError(
            f"Policy ref is {len(ref)} characters; the maximum is {_REF_MAX}.",
            cause="The results schema limits the ref length.",
            fix="Use a shorter name.",
        )
    return ref
