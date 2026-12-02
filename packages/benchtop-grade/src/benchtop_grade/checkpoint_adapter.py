# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Grading a LeRobot checkpoint: `LeRobotCheckpointAdapter` (ARCHITECTURE §4, ADR-033).

The adapter reads the checkpoint's `config.json` when it is built, in the parent process, and checks its
inputs against the rubric (`benchtop_grade.policy_inputs`), so a mismatch stops the run before any worker
starts. Each worker then loads the weights and processors in `bind` through `benchtop_core.compat.load_policy`
and checks that its environment renders what the policy reads. Every episode reseeds torch with the episode
seed, so a sampling policy such as Diffusion gives the same actions for a seed however many workers run.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from benchtop_core.compat import load_policy as _load_policy
from benchtop_core.compat import read_policy_card, resolve_device
from benchtop_core.errors import BenchtopError
from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_grade.policy_adapter import PolicyAdapter, act_failed, as_action, check_ref
from benchtop_grade.policy_inputs import plan_policy_inputs

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    import numpy.typing as npt

    from benchtop_core.compat import LoadedPolicy
    from benchtop_grade.models import PolicyKind, Rubric
    from benchtop_sim.env import BenchtopEnv

__all__ = ["LeRobotCheckpointAdapter"]


class LeRobotCheckpointAdapter(PolicyAdapter):
    """A LeRobot `pretrained_model/` checkpoint, with its saved pre- and post-processors.

    Args:
        path: The `pretrained_model/` folder `lerobot-train` writes, a checkpoint folder that contains one,
            or a Hugging Face repository id.
        policy_inputs: The rubric's `policy_inputs`: what the policy may observe.
        image_size: The rubric's `(height, width)`; camera inputs must have this size. `None` skips the
            check here (`bind` still compares with what the environment renders).
        rename_map: LeRobot's `--rename_map`, environment key to checkpoint key, for a checkpoint trained
            with other camera names, for example `{"observation.images.front": "observation.images.top"}`.
        device: `cpu` (the default), `cuda`, `cuda:N`, `mps` or `auto`. A GPU runs with one worker.
        ref: What `results.json` records. Defaults to `path` relative to the working directory, or the
            repository id.
        threads: Torch CPU threads per worker. One (the default) keeps results identical for any worker
            count; `None` keeps torch's default.

    Raises:
        SuiteRunnerError: If the checkpoint cannot be read, does not fit the rubric, or the device or ref
            is unusable.

    Examples:
        ``LeRobotCheckpointAdapter.for_rubric("outputs/train/act/checkpoints/last/pretrained_model", rubric)``
        builds an adapter with the rubric's inputs and image size; pass it to `SuiteRunner.run`.
    """

    kind: PolicyKind = "lerobot_checkpoint"

    def __init__(
        self,
        path: str | Path,
        *,
        policy_inputs: Iterable[str],
        image_size: tuple[int, int] | None = None,
        rename_map: Mapping[str, str] | None = None,
        device: str = "cpu",
        ref: str | None = None,
        threads: int | None = 1,
    ) -> None:
        local = Path(path).expanduser()
        # A missing Path stays a Path, so compat reports it missing instead of trying it as a Hub id.
        self.source: str | Path = str(local.resolve()) if local.exists() else path
        self.ref = check_ref(ref) if ref is not None else _default_ref(path, local)
        self.rename_map = dict(rename_map or {})
        self.device = _stop_on_error(resolve_device, device)
        if threads is not None and threads < 1:
            raise SuiteRunnerError(
                f"threads must be at least 1, got {threads}.",
                cause="Each worker runs the policy on at least one CPU thread.",
                fix="Pass threads=1 (the default), or None to keep torch's default.",
            )
        self.threads = threads
        self.card = _stop_on_error(read_policy_card, self.source)
        self.inputs = plan_policy_inputs(
            self.card, policy_inputs, image_size=image_size, rename_map=self.rename_map
        )
        self._policy: LoadedPolicy | None = None
        self._env: BenchtopEnv | None = None

    @classmethod
    def for_rubric(cls, path: str | Path, rubric: Rubric, **options: Any) -> LeRobotCheckpointAdapter:  # noqa: ANN401
        """Build the adapter with the rubric's `policy_inputs` and `image_size`.

        Args:
            path: As for the constructor.
            rubric: The rubric being graded.
            **options: `rename_map`, `device`, `ref` or `threads`.
        """
        return cls(path, policy_inputs=rubric.policy_inputs, image_size=rubric.image_size, **options)

    @property
    def needs_environment_state(self) -> bool:
        """Whether the checkpoint reads `environment_state` (the rubric granted it)."""
        return self.inputs.environment_state is not None

    @property
    def default_workers_limit(self) -> int | None:
        """One worker on a GPU (so `--device auto` works with the default worker count), none on the CPU."""
        return None if self.device == "cpu" else 1

    def ensure_workers(self, workers: int) -> None:
        """Refuse several workers on a GPU: each would load its own copy of the model onto one device."""
        if workers > 1 and self.device != "cpu":
            raise SuiteRunnerError(
                f"A policy on {self.device!r} runs with one worker, not {workers}.",
                cause="Every worker process would load its own copy of the model onto the same device.",
                fix="Pass --workers 1 with a GPU, or --device cpu to spread episodes over CPU workers.",
            )

    def bind(self, env: BenchtopEnv) -> None:
        """Check that `env` renders what the policy reads, then load the weights and processors."""
        problems = self.inputs.check_space(env.observation_space)
        if problems:
            raise SuiteRunnerError(
                f"The environment cannot feed this checkpoint: {'; '.join(problems)}.",
                cause="The runner's EnvConfig does not match the rubric the checkpoint was checked against.",
                fix="Build the EnvConfig from the rubric (cameras from policy_inputs, its image_size).",
            )
        self._policy = _stop_on_error(
            _load_policy, self.source, self.device, rename_map=self.rename_map, threads=self.threads
        )
        self._env = env if self.inputs.language else None

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Clear the policy's queues and processor state and seed torch with the episode seed."""
        del obs
        policy = self._bound()
        seed = info.get("seed")
        try:
            policy.reset(seed=int(seed) if isinstance(seed, int | np.integer) else None)
        except Exception as exc:
            raise _policy_error(exc) from exc

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """Run the policy on the inputs the rubric grants and return six joint targets."""
        del info
        policy = self._bound()
        task = self._env.task_description if self._env is not None else ""
        try:
            action = policy.act(self.inputs.select(obs), task)
        except PolicyActError:
            raise
        except Exception as exc:
            raise _policy_error(exc) from exc
        return as_action(action)

    def close(self) -> None:
        """Drop the loaded model so its memory can be freed. Safe to call more than once."""
        self._policy = None
        self._env = None

    def __getstate__(self) -> dict[str, object]:
        """Pickle the recipe, never a loaded model or an environment (workers load their own)."""
        state = dict(self.__dict__)
        state["_policy"] = None
        state["_env"] = None
        return state

    def _bound(self) -> LoadedPolicy:
        if self._policy is None:
            raise SuiteRunnerError(
                "The checkpoint adapter was used before bind().",
                cause="The suite runner binds each worker's environment before the first episode.",
                fix="Run the adapter through SuiteRunner.run, or call bind(env) first.",
            )
        return self._policy


def _stop_on_error[T](function: Callable[..., T], *args: object, **kwargs: object) -> T:
    """Call `function`; a `BenchtopError` becomes a `SuiteRunnerError`, which stops the suite."""
    try:
        return function(*args, **kwargs)
    except SuiteRunnerError:
        raise
    except BenchtopError as exc:
        raise SuiteRunnerError(exc.what, cause=exc.cause, fix=exc.fix) from exc


def _policy_error(exc: Exception) -> BenchtopError:
    """An error from the policy fails the episode, unless the machine ran out of memory.

    Running out of memory (`MemoryError`, torch's `OutOfMemoryError`) is a problem with the machine, not the
    policy: grading every episode as a failure would hide it, so it stops the suite.
    """
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return SuiteRunnerError(
            f"The policy ran out of memory: {exc}",
            cause="The model, its batch or other processes need more memory than this device has.",
            fix="Close other programs, use fewer workers (--workers), or run on the CPU (--device cpu).",
        )
    return act_failed(exc)


def _default_ref(path: str | Path, local: Path) -> str:
    if not local.exists():
        return check_ref(str(path))  # a Hub repository id
    try:
        return check_ref(local.resolve().relative_to(Path.cwd().resolve()).as_posix())
    except ValueError:
        raise SuiteRunnerError(
            f"The checkpoint {local.name!r} is outside the working directory, so it has no relative ref.",
            cause="results.json records a relative path or a short name, never a home directory.",
            fix="Pass ref='<a short name>', or run from a folder that contains the checkpoint.",
        ) from None
