# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep the learner's tests (starter/tests) out of the repository's own test run.

They test the learner's package and fail on the unfinished starter by design. They run when asked for by
path (`uv run pytest starter/tests`, the lesson's command); the repository runs them on the reference
solution in tests/test_p1_starter.py.
"""

from pathlib import Path

import pytest

LEARNER_TESTS = Path(__file__).resolve().parent / "starter" / "tests"


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Skip starter/tests unless a command-line argument points into it."""
    if collection_path.resolve() != LEARNER_TESTS:
        return None
    asked = (Path(str(arg).split("::")[0]).resolve() for arg in config.args)
    return None if any(path == LEARNER_TESTS or LEARNER_TESTS in path.parents for path in asked) else True
