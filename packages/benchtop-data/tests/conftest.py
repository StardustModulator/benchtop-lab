# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures: a clean synthetic dataset filmed by one static camera (built once, it takes seconds)."""

import pytest

from benchtop_data.synthetic import synthetic_dataset
from benchtop_data.synthetic_video import Filmed, film_dataset


@pytest.fixture(scope="session")
def filmed() -> Filmed:
    return film_dataset(synthetic_dataset(6, seed=21, stats=True), seed=5)
