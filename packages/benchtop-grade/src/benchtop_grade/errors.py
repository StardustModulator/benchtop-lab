# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Errors the suite runner shows to a person running a grade.

Every message says what happened, the likely cause and the next step (ARCHITECTURE §8).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["PolicyActError", "SuiteRunnerError"]


def _restore(cls: type[BenchtopError], what: str, cause: str, fix: str) -> BenchtopError:
    """Rebuild an error after it crosses a process boundary.

    `BenchtopError` takes `cause` and `fix` as keyword-only arguments, so the default exception pickle
    (which calls the class with the message string) cannot reconstruct it.
    """
    return cls(what, cause=cause, fix=fix)


def _reduce(
    error: BenchtopError,
) -> tuple[Callable[..., BenchtopError], tuple[type[BenchtopError], str, str, str]]:
    return (_restore, (type(error), error.what, error.cause, error.fix))


class PolicyActError(BenchtopError):
    """The policy could not produce an action for one episode.

    The suite records that episode as a failure and goes on to the next seed. A broken environment or a
    bug in the runner is not a `PolicyActError`; those stop the suite.
    """

    def __reduce__(self) -> tuple[Callable[..., BenchtopError], tuple[type[BenchtopError], str, str, str]]:
        return _reduce(self)


class SuiteRunnerError(BenchtopError):
    """A suite cannot start, continue or resume.

    The episode in progress when this is raised is not recorded. Episodes that finished before it (in
    this call or an earlier one) stay in the checkpoint, and a later call with the same path resumes them.
    """

    def __reduce__(self) -> tuple[Callable[..., BenchtopError], tuple[type[BenchtopError], str, str, str]]:
        return _reduce(self)
