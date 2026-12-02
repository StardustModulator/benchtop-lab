# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Policy adapters: anything that can act in a suite becomes `reset` + `act` (ARCHITECTURE §4).

An adapter is built in the parent process and sent to each worker, which calls `bind` once its own
environment exists. `reset(obs, info)` starts an episode; `act(obs, info)` returns the next joint target.
The runner adds `info["seed"]` (the episode seed) before either call. `LeRobotCheckpointAdapter` is S26.

`ExpertAdapter` drives the scripted expert (`benchtop_sim.experts.make_expert`). `CallableAdapter` loads
`module:object`. `ReplayAdapter` plays back recorded actions for each seed.
"""

from __future__ import annotations

import importlib
import inspect
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_sim.experts import ExpertError, make_expert
from benchtop_sim.so101 import NUM_JOINTS

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import numpy.typing as npt

    from benchtop_grade.models import PolicyKind
    from benchtop_sim.env import BenchtopEnv
    from benchtop_sim.experts.base import FSMExpert

__all__ = [
    "CallableAdapter",
    "ExpertAdapter",
    "PolicyAdapter",
    "ReplayAdapter",
    "hold_position",
]

_REF_MAX: int = 500
"""Longest policy ref `results.json` will store (ARCHITECTURE §5.2)."""

_TARGET = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")

Pad = Literal["hold", "error"]
"""What a replay does when the episode outlasts the recording: repeat the last action, or fail the episode."""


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
    return _as_action(obs["agent_pos"])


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

        Args:
            obs: The first observation.
            info: The reset info dict, plus `seed` (the episode seed the runner asked for).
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
            PolicyActError: If the policy cannot act. The runner records the episode as a failure.
        """

    def close(self) -> None:
        """Release anything `bind` acquired. Safe to call more than once. The default does nothing."""
        return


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
            raise _act_failed(exc) from exc

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """One joint target from the expert.

        Raises:
            PolicyActError: If the expert cannot reach a waypoint (`PlanError`) or otherwise cannot act.
        """
        expert = self._require()
        try:
            return _as_action(expert.act(obs, info))
        except (PolicyActError, SuiteRunnerError):
            raise
        except Exception as exc:
            raise _act_failed(exc) from exc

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


class CallableAdapter(PolicyAdapter):
    """A policy imported as `module:object` (PLAN §7.1).

    `object` may be a function `act(obs)` or `act(obs, info)`, or a class with those methods (constructed
    with no arguments). `reset`, when present, is called the same way. A class may also define `bind(env)`
    and `close()`.

    For a function that already lives in this process, use `from_callable`. That form cannot be sent to
    worker processes; pass the import path when `workers` is greater than 1.

    Args:
        target: Import path, e.g. `"benchtop_grade.adapters:hold_position"`.

    Raises:
        SuiteRunnerError: If `target` is not `module:object`.
    """

    kind: PolicyKind = "callable"

    def __init__(self, target: str) -> None:
        self.ref = _check_target(target)
        self._target: str | None = target
        self._policy: object | None = None

    @classmethod
    def from_callable(cls, fn: object, *, ref: str) -> CallableAdapter:
        """Wrap a function or policy object that already exists in this process.

        Args:
            fn: A function, or an object with `act`. See the class docstring for the signatures.
            ref: Name recorded in the results, e.g. `"hold"`. Not an absolute path.

        Returns:
            An adapter that runs in the calling process. `workers` greater than 1 is refused.

        Raises:
            SuiteRunnerError: If `fn` has no `act` and is not itself callable, or `ref` cannot be stored.
        """
        if not callable(fn) and not callable(getattr(fn, "act", None)):
            raise SuiteRunnerError(
                f"CallableAdapter.from_callable expected a function or policy object, "
                f"got {type(fn).__name__}.",
                cause="There is nothing to call.",
                fix='Pass a function, or CallableAdapter("package.module:function") to import one.',
            )
        adapter = cls.__new__(cls)
        adapter.kind = "callable"
        adapter.ref = _check_ref(ref)
        adapter._target = None
        adapter._policy = fn
        return adapter

    def ensure_workers(self, workers: int) -> None:
        """Refuse a live callable when the run will use more than one process."""
        if workers > 1 and self._target is None:
            raise SuiteRunnerError(
                f"Callable {self.ref!r} cannot be sent to {workers} worker processes.",
                cause="It was built with from_callable(), so only this process holds the function.",
                fix=(
                    'Define the policy at module level and use CallableAdapter("package.module:function") '
                    "so each worker can import it. One worker (the default when you pass workers=1) can "
                    "call from_callable()."
                ),
            )

    def bind(self, env: BenchtopEnv) -> None:
        """Import the target, construct it if it is a class, and call `bind(env)` if it has one."""
        if self._policy is None:
            target = self._target
            if target is None:  # pragma: no cover  (from_callable sets _policy)
                raise SuiteRunnerError(
                    "CallableAdapter has nothing to import.",
                    cause="The adapter was created without an import path or a function.",
                    fix='Use CallableAdapter("package.module:function").',
                )
            self._policy = _import_target(target)
        user_bind = getattr(self._policy, "bind", None)
        if callable(user_bind):
            user_bind(env)

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Call the policy's `reset` if it has one."""
        policy = self._require()
        reset = getattr(policy, "reset", None)
        if not callable(reset):
            return
        try:
            _call(reset, obs, info)
        except PolicyActError:
            raise
        except Exception as exc:
            raise _act_failed(exc) from exc

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """Call `act` if the object has it, otherwise call the object itself.

        Raises:
            PolicyActError: If the call raises or returns something other than six finite joint targets.
        """
        policy = self._require()
        act = getattr(policy, "act", None)
        if callable(act):
            fn: Callable[..., object] = act
        elif callable(policy):
            fn = policy
        else:
            raise PolicyActError(
                f"The policy is a {type(policy).__name__} with no act() method.",
                cause="The runner has nothing to call.",
                fix="Implement act(obs) or act(obs, info), or pass a function.",
            )
        try:
            return _as_action(_call(fn, obs, info))
        except PolicyActError:
            raise
        except Exception as exc:
            raise _act_failed(exc) from exc

    def close(self) -> None:
        """Call the policy's `close` if it has one, then drop it so the next `bind` imports a fresh one."""
        policy = self._policy
        if policy is not None:
            close = getattr(policy, "close", None)
            if callable(close) and close is not CallableAdapter.close:
                close()
        if self._target is not None:
            self._policy = None

    def __getstate__(self) -> dict[str, object]:
        return {"ref": self.ref, "target": self._target}

    def __setstate__(self, state: dict[str, object]) -> None:
        ref = state["ref"]
        target = state["target"]
        self.kind = "callable"
        self.ref = ref if isinstance(ref, str) else "callable"
        self._target = target if isinstance(target, str) else None
        self._policy = None

    def _require(self) -> object:
        if self._policy is None:
            raise SuiteRunnerError(
                "CallableAdapter.act() was called before bind().",
                cause="The import happens in bind(), after the worker has an environment.",
                fix="Run the adapter through SuiteRunner.",
            )
        return self._policy


class ReplayAdapter(PolicyAdapter):
    """Play a recorded action sequence for each seed.

    Each recording is a `(T, 6)` array of joint targets in LeRobot units, one row per control step. When
    the episode runs longer than the recording, `pad="hold"` repeats the last action and `pad="error"`
    fails that episode. Seeds with no recording are refused before the first episode, not mid-suite.

    Args:
        episodes: Seed → actions. A seed of `0` and an array of shape `(T, 6)`.
        ref: Name recorded in the results. A relative path or a short name, never an absolute path.
        pad: `"hold"` (default) or `"error"`.

    Raises:
        SuiteRunnerError: If a recording is empty, the wrong shape, non-finite, or `ref` cannot be stored.
    """

    kind: PolicyKind = "replay"

    def __init__(
        self, episodes: Mapping[int, npt.ArrayLike], *, ref: str = "replay", pad: Pad = "hold"
    ) -> None:
        if pad not in ("hold", "error"):
            raise SuiteRunnerError(
                f"ReplayAdapter pad must be 'hold' or 'error', got {pad!r}.",
                cause="Those are the only ways to finish an episode that outlasts its recording.",
                fix="Use pad='hold' to repeat the last action, or pad='error' to fail the episode.",
            )
        self.ref = _check_ref(ref)
        self.pad: Pad = pad
        self._episodes = _recordings(episodes)
        self._actions: npt.NDArray[np.float32] | None = None
        self._index = 0

    @classmethod
    def from_path(cls, path: str | Path, *, ref: str | None = None, pad: Pad = "hold") -> ReplayAdapter:
        """Load recordings from a `.npz` archive or a directory of `{seed}.npy` files.

        Args:
            path: `episodes.npz` whose keys are seed numbers, or a directory of `0.npy`, `1.npy`, ...
                each of shape `(T, 6)`. Archives are loaded with `allow_pickle=False`.
            ref: Name to record. Defaults to a relative form of `path` (the file name, when `path` is
                absolute, so the results file does not contain a home directory).
            pad: `"hold"` or `"error"`, as in the constructor.

        Returns:
            An adapter holding every recording in memory. Each worker receives its own copy.

        Raises:
            SuiteRunnerError: If the path is missing, empty, or not the shape the constructor requires.
        """
        file = Path(path)
        recordings = _read_replay(file)
        recorded = ref if ref is not None else _ref_from_path(file)
        return cls(recordings, ref=recorded, pad=pad)

    def missing_seeds(self, seeds: Sequence[int]) -> list[int]:
        """Seeds that have no recording, in the order given."""
        return [seed for seed in seeds if seed not in self._episodes]

    def bind(self, env: BenchtopEnv) -> None:
        """Nothing to build: the recordings are already in memory. `env` is unused."""
        del env

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Select the recording for `info["seed"]`.

        Raises:
            PolicyActError: If `seed` is missing from `info` or from the recordings.
        """
        del obs
        seed = info.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise PolicyActError(
                f"ReplayAdapter.reset() needs info['seed'] to be an integer, got {seed!r}.",
                cause="The suite runner is what puts the episode seed in info.",
                fix="Reset the adapter through SuiteRunner, which sets info['seed'] before reset().",
            )
        try:
            self._actions = self._episodes[seed]
        except KeyError:
            raise PolicyActError(
                f"No recording for seed {seed}.",
                cause="The replay was built without that seed.",
                fix="Add the seed to the recordings, or run a suite whose seeds are all recorded.",
            ) from None
        self._index = 0

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """The next recorded target, or the last one again when `pad` is `"hold"`.

        Raises:
            PolicyActError: If `reset` was not called, or the recording has ended and `pad` is `"error"`.
        """
        del obs, info
        actions = self._actions
        if actions is None:
            raise PolicyActError(
                "ReplayAdapter.act() was called before reset().",
                cause="The recording is chosen from the episode seed in reset().",
                fix="Call reset(obs, info) with the info dict from the runner (it carries 'seed').",
            )
        if self._index >= len(actions):
            if self.pad == "hold":
                held: npt.NDArray[np.float32] = np.array(actions[-1], dtype=np.float32, copy=True)
                return held
            raise PolicyActError(
                f"The recording has {len(actions)} actions and the episode asked for another.",
                cause="pad='error' refuses to invent actions after the recording ends.",
                fix="Record a longer episode, shorten the suite's episode length, or use pad='hold'.",
            )
        chosen: npt.NDArray[np.float32] = np.array(actions[self._index], dtype=np.float32, copy=True)
        self._index += 1
        return chosen

    def close(self) -> None:
        """Forget which recording was selected. The stored episodes stay."""
        self._actions = None
        self._index = 0

    def __getstate__(self) -> dict[str, object]:
        return {"ref": self.ref, "pad": self.pad, "episodes": self._episodes}

    def __setstate__(self, state: dict[str, object]) -> None:
        ref = state.get("ref")
        pad = state.get("pad")
        episodes = state.get("episodes")
        if pad == "hold":
            chosen: Pad = "hold"
        elif pad == "error":
            chosen = "error"
        else:
            chosen = "hold"
            pad = None
        if not isinstance(ref, str) or pad is None or not isinstance(episodes, dict):
            raise SuiteRunnerError(
                "Could not restore this ReplayAdapter.",
                cause="The pickled adapter is missing its recordings or its pad mode.",
                fix="Build it again with ReplayAdapter(episodes, ref='episodes.npz', pad='hold').",
            )
        self.kind = "replay"
        self.ref = ref
        self.pad = chosen
        self._episodes = cast("dict[int, npt.NDArray[np.float32]]", episodes)
        self._actions = None
        self._index = 0


def _as_action(value: object) -> npt.NDArray[np.float32]:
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


def _act_failed(exc: BaseException) -> PolicyActError:
    """Wrap an exception from a policy so the runner records a failed episode and continues."""
    return PolicyActError(
        f"The policy raised {type(exc).__name__}: {exc}",
        cause="The policy could not choose an action for this observation.",
        fix="Fix the policy and rerun. This episode is recorded as a failure; the other seeds still run.",
    )


def _check_ref(ref: object) -> str:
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


def _check_target(target: object) -> str:
    """`module:object`, also a legal policy ref."""
    if not isinstance(target, str) or _TARGET.fullmatch(target) is None:
        raise SuiteRunnerError(
            f"CallableAdapter target must be 'module:object', got {target!r}.",
            cause=(
                "The runner imports that path in each worker. A file path or a lambda has nothing to import."
            ),
            fix='Pass "package.module:function", for example "benchtop_grade.adapters:hold_position".',
        )
    return _check_ref(target)


def _import_target(target: str) -> object:
    """Import `module:object` and construct it when it is a class."""
    module_name, _, qualname = target.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise SuiteRunnerError(
            f"Could not import {target!r}: {exc}.",
            cause="The module is not installed, or the name is misspelled.",
            fix=f'Check it with: python -c "import {module_name}".',
        ) from exc
    obj: object = module
    for part in qualname.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError as exc:
            raise SuiteRunnerError(
                f"{module_name} has no attribute {qualname!r}.",
                cause=f"Importing {target!r} failed at {part!r}.",
                fix=f'Check it with: python -c "from {module_name} import {qualname.split(".")[0]}".',
            ) from exc
    if isinstance(obj, type):
        try:
            obj = obj()
        except TypeError as exc:
            raise SuiteRunnerError(
                f"Could not construct {target} with no arguments: {exc}.",
                cause="CallableAdapter constructs a class by calling it with no arguments.",
                fix=(
                    "Give the class an __init__ that takes no arguments, "
                    "or pass a function instead of a class."
                ),
            ) from exc
    if not callable(obj) and not callable(getattr(obj, "act", None)):
        raise SuiteRunnerError(
            f"{target} is a {type(obj).__name__} with no act() method.",
            cause="The runner has nothing to call.",
            fix=(
                "Point the target at a function, or at a class whose instances implement "
                "act(obs) or act(obs, info)."
            ),
        )
    return obj


def _call(fn: Callable[..., object], obs: Mapping[str, object], info: Mapping[str, object]) -> object:
    """Call `fn(obs, info)` when it takes two arguments, otherwise `fn(obs)`, or `fn()` when it takes none."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(obs, info)
    positional = [
        param
        for param in signature.parameters.values()
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if any(param.kind is inspect.Parameter.VAR_POSITIONAL for param in signature.parameters.values()):
        return fn(obs, info)
    if len(positional) >= 2:  # noqa: PLR2004  (call fn(obs, info) rather than fn(obs))
        return fn(obs, info)
    if len(positional) == 1:
        return fn(obs)
    return fn()


def _recordings(episodes: Mapping[int, npt.ArrayLike]) -> dict[int, npt.NDArray[np.float32]]:
    """Copy every recording into a `float32` array of shape `(T, 6)`."""
    if not episodes:
        raise SuiteRunnerError(
            "ReplayAdapter needs at least one recording (seed → actions).",
            cause="There are no actions to play.",
            fix=(
                "Pass {seed: array} with each array shaped (steps, 6), "
                "or ReplayAdapter.from_path('episodes.npz')."
            ),
        )
    stored: dict[int, npt.NDArray[np.float32]] = {}
    for raw_seed, actions in episodes.items():
        seed: object = raw_seed
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise SuiteRunnerError(
                f"Replay seeds must be integers >= 0, got {seed!r}.",
                cause="A seed is the integer passed to env.reset(seed=...).",
                fix="Use the same integers the suite will run, for example {0: actions}.",
            )
        stored[seed] = _trajectory(actions, seed=seed)
    return stored


def _trajectory(actions: npt.ArrayLike, *, seed: int) -> npt.NDArray[np.float32]:
    """One recording as `(T, 6)` `float32`."""
    try:
        array = np.asarray(actions, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise SuiteRunnerError(
            f"Recording for seed {seed} is not a numeric array.",
            cause=str(exc),
            fix="Save a float array of shape (steps, 6), one row per control step.",
        ) from exc
    if array.ndim != 2 or array.shape[1] != NUM_JOINTS or array.shape[0] < 1:  # noqa: PLR2004
        raise SuiteRunnerError(
            f"Recording for seed {seed} has shape {array.shape}; expected (steps, 6) with at least one step.",
            cause="Each row is one action: six joint targets in LeRobot units.",
            fix="Reshape the recording to (steps, 6) and include every step you want played.",
        )
    if not bool(np.all(np.isfinite(array))):
        raise SuiteRunnerError(
            f"Recording for seed {seed} contains NaN or infinity.",
            cause="A joint target has to be a real number of degrees (or a gripper opening).",
            fix="Replace the non-finite values and reload the recording.",
        )
    return array.copy()


def _read_replay(path: Path) -> dict[int, npt.NDArray[np.float32]]:
    """Load an `.npz` archive or a directory of `{seed}.npy` files."""
    if not path.exists():
        raise SuiteRunnerError(
            f"Replay path {path} does not exist.",
            cause="The file or directory has not been created, or the path is misspelled.",
            fix="Pass the .npz file or the directory of seed .npy files that you recorded.",
        )
    if path.is_dir():
        return _read_directory(path)
    if path.suffix != ".npz":
        raise SuiteRunnerError(
            f"Replay path {path} is not a .npz file or a directory of .npy files.",
            cause="Those are the two layouts ReplayAdapter.from_path reads.",
            fix="Pass episodes.npz, or a directory that contains 0.npy, 1.npy and so on.",
        )
    try:
        with np.load(path, allow_pickle=False) as archive:
            keys = list(archive.files)
            loaded = {key: np.asarray(archive[key]) for key in keys}
    except (OSError, ValueError) as exc:
        raise SuiteRunnerError(
            f"Could not read replay archive {path}: {exc}.",
            cause="The file is not a NumPy .npz archive, or it was saved with pickle.",
            fix="Save it with numpy.savez('episodes.npz', **{str(seed): actions}) and do not pickle objects.",
        ) from exc
    return _recordings({_seed_key(key, path): value for key, value in loaded.items()})


def _read_directory(path: Path) -> dict[int, npt.NDArray[np.float32]]:
    """Load `{seed}.npy` files. Dotfiles are ignored; anything else is an error."""
    unexpected = sorted(
        child.name for child in path.iterdir() if not child.name.startswith(".") and child.suffix != ".npy"
    )
    if unexpected:
        listed = ", ".join(unexpected[:5])
        raise SuiteRunnerError(
            f"Replay directory {path} contains {listed}, which is not a seed .npy file.",
            cause=(
                "Every file in the directory is taken to be a recording, "
                "so an extra file would be skipped silently."
            ),
            fix="Leave only files named <seed>.npy, for example 0.npy, in that directory.",
        )
    files = sorted(child for child in path.iterdir() if child.suffix == ".npy")
    if not files:
        raise SuiteRunnerError(
            f"Replay directory {path} has no .npy files.",
            cause="There is one file per seed, named after the seed.",
            fix="Save each recording with numpy.save(directory / f'{seed}.npy', actions).",
        )
    loaded: dict[int, npt.NDArray[np.float32]] = {}
    for child in files:
        seed = _seed_key(child.stem, child)
        try:
            loaded[seed] = np.load(child, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise SuiteRunnerError(
                f"Could not read {child}: {exc}.",
                cause="The file is not a NumPy .npy array, or it was saved with pickle.",
                fix=(
                    f"Rewrite it with numpy.save({str(child)!r}, actions) where actions has shape (steps, 6)."
                ),
            ) from exc
    return _recordings(loaded)


def _seed_key(text: str, where: Path) -> int:
    """A file key or stem that is exactly the decimal spelling of a seed (`"0"`, not `"00"` or `"-1"`)."""
    if not text.isdigit() or text != str(int(text)):
        raise SuiteRunnerError(
            f"Replay name {text!r} in {where} is not a seed.",
            cause="A recording is named with the episode seed: the key '0' in an archive, or the file 0.npy.",
            fix="Rename it to the seed with no leading zeros, for example 0.npy.",
        )
    return int(text)


def _ref_from_path(path: Path) -> str:
    """A storable ref for a replay path: the relative path, or just the name when it is absolute."""
    if path.is_absolute():
        return _check_ref(path.name)
    text = path.as_posix()
    if ".." in Path(text).parts:
        return _check_ref(path.name)
    return _check_ref(text)
