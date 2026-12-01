# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Typography guard: findings use a non-breaking space between a number and its unit."""

import re

from benchtop_data import run_checks
from benchtop_data.synthetic import replace_episode, synthetic_dataset


def test_finding_text_uses_non_breaking_space_before_units() -> None:
    clean = synthetic_dataset(20, seed=7)
    dataset = clean
    for episode in (2, 9):
        timestamp = dataset.episodes[episode].timestamp
        assert timestamp is not None
        stamps = timestamp.copy()
        stamps[40:] += 5 / 30
        dataset = replace_episode(dataset, episode, timestamp=stamps)

    findings = run_checks(dataset).findings
    texts = [f"{finding.title}\n{finding.detail}\n{finding.fix or ''}" for finding in findings]
    forbidden = re.compile(r"(\d|\))[ ](px|s|ms|fps)\b")
    for text in texts:
        assert not forbidden.search(text), text
    assert any("\u00a0" + unit in text for text in texts for unit in ("px", "s", "ms", "fps")), (
        "no non-breaking space before a unit found"
    )
