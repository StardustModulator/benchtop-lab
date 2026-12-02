# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`CallableAdapter`: a function or an object with `act`, imported by `module:object` in each worker."""

from __future__ import annotations

import importlib
import inspect
import re
from typing import TYPE_CHECKING

from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_grade.policy_adapter import PolicyAdapter, act_failed, as_action, check_ref

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy as np
    import numpy.typing as npt

    from benchtop_grade.models import PolicyKind
    from benchtop_sim.env import BenchtopEnv

__all__ = ["CallableAdapter"]

_TARGET = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")


class CallableAdapter(PolicyAdapter):
    """A policy imported as `module:object` (PLAN §7.1).

    `object` may be a function `act(obs)` or `act(obs, info)`, or a class with those methods (constructed
    with no arguments). `reset`, when present, is called the same way and must clear all per-episode state:
    one policy object serves every episode in a worker, so leftover state would make results depend on the
    worker count. A class may also define `bind(env)` and `close()`. An exception from `reset` or `act`
    fails that episode only; one from the import, the constructor or `bind` stops the suite.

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
        adapter.ref = check_ref(ref)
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
            try:
                user_bind(env)
            except SuiteRunnerError:
                raise
            except Exception as exc:
                raise SuiteRunnerError(
                    f"The policy's bind(env) raised {type(exc).__name__}: {exc}",
                    cause="The policy could not set itself up for this environment.",
                    fix="Fix the policy's bind() and rerun; it runs once per worker before any episode.",
                ) from exc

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
            raise act_failed(exc) from exc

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
            return as_action(_call(fn, obs, info))
        except (PolicyActError, SuiteRunnerError):
            raise
        except Exception as exc:
            raise act_failed(exc) from exc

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
    return check_ref(target)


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
    except Exception as exc:  # SyntaxError, or anything the module raises while it is imported
        raise SuiteRunnerError(
            f"Importing {module_name} raised {type(exc).__name__}: {exc}",
            cause="The module has an error that runs at import time.",
            fix=f'See the traceback with: python -c "import {module_name}".',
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
        except Exception as exc:
            raise SuiteRunnerError(
                f"Constructing {target} raised {type(exc).__name__}: {exc}",
                cause="The class's __init__ failed.",
                fix=(
                    f'See the traceback with: python -c "from {module_name} import {qualname}; {qualname}()".'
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
