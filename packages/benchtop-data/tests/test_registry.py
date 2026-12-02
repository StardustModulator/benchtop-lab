# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The check registry, selection, skipping and the runner."""

from typing import ClassVar, override

import pytest

from benchtop_core.errors import BenchtopError
from benchtop_data import (
    REGISTRY,
    Check,
    CheckRegistry,
    CheckStatus,
    DoctorConfig,
    DoctorDataset,
    Finding,
    Severity,
    diagnose,
    run_checks,
)
from benchtop_data.registry import DOCS_URL
from benchtop_data.synthetic import synthetic_dataset


@pytest.fixture(scope="module")
def clean() -> DoctorDataset:
    return synthetic_dataset(20, seed=7)


class _Fixed(Check):
    """A check that returns the findings it was built with."""

    title = "Fixed"
    catches = "nothing"
    weight = 10
    severities: ClassVar[tuple[Severity, ...]] = ()

    def __init__(
        self, check_id: str, *severities: Severity, episodes: tuple[int, ...] = (), skip: str = ""
    ) -> None:
        self.id = check_id  # type: ignore[misc]
        self._severities = severities
        self._episodes = episodes
        self._skip = skip

    @override
    def skip_reason(self, dataset: DoctorDataset, config: DoctorConfig) -> str | None:
        return self._skip or None

    @override
    def run(self, dataset: DoctorDataset, config: DoctorConfig) -> list[Finding]:
        return [
            self.finding(severity, f"{severity} found", detail="d", fix="f", episodes=self._episodes)
            for severity in self._severities
        ]


def test_default_registry_holds_d1_to_d5_in_order() -> None:
    assert REGISTRY.ids[:5] == ("D1", "D2", "D3", "D4", "D5")
    assert "D1" in REGISTRY
    assert REGISTRY["D4"].title == "Idle frames"
    for check in REGISTRY:
        assert check.docs_url == f"{DOCS_URL}#{check.id.lower()}"
        assert check.catches
        assert check.weight > 0


def test_checks_are_kept_in_numeric_order() -> None:
    registry = CheckRegistry([_Fixed("D10"), _Fixed("D2"), _Fixed("D1")])
    assert registry.ids == ("D1", "D2", "D10")
    assert len(registry) == 3


@pytest.mark.parametrize("check_id", ["D0", "D01", "d1", "X1", "D100", ""])
def test_malformed_ids_are_refused(check_id: str) -> None:
    with pytest.raises(ValueError, match="must look like D1 to D99"):
        CheckRegistry([_Fixed(check_id)])


def test_duplicate_ids_are_refused() -> None:
    with pytest.raises(ValueError, match="already registered"):
        CheckRegistry([_Fixed("D1"), _Fixed("D1")])


@pytest.mark.parametrize("weight", [0, -1, 1.5, True])
def test_weights_must_be_positive_integers(weight: object) -> None:
    check = _Fixed("D1")
    check.weight = weight  # type: ignore[assignment,misc]
    with pytest.raises(ValueError, match="positive integer"):
        CheckRegistry([check])


def test_select_only_and_skip(clean: DoctorDataset) -> None:
    assert [c.id for c in REGISTRY.select(["d2", " D1 "])] == ["D1", "D2"]
    assert [c.id for c in REGISTRY.select(skip=["D1", "D5"])] == [
        "D2",
        "D3",
        "D4",
        "D6",
        "D7",
        "D8",
        "D9",
        "D10",
        "D11",
        "D12",
        "D13",
        "D14",
        "D15",
        "D16",
        "D17",
    ]
    report = diagnose(clean, only=["D3"], skip=[])
    assert [c.check_id for c in report.checks] == ["D3"]


def test_unknown_ids_are_explained() -> None:
    with pytest.raises(BenchtopError, match=r"Unknown dataset checks D42, D77\..*use one of D1, D2"):
        REGISTRY.select(["D77", "D42"])


def test_one_unknown_id_is_singular() -> None:
    with pytest.raises(BenchtopError, match=r"Unknown dataset check D99\."):
        REGISTRY.select(skip=["D99"])


def test_nothing_left_to_run() -> None:
    with pytest.raises(BenchtopError, match="No dataset checks are left"):
        REGISTRY.select(["D1"], skip=["D1"])


def test_runner_scores_statuses_and_skips(clean: DoctorDataset) -> None:
    registry = CheckRegistry(
        [
            _Fixed("D1"),
            _Fixed("D2", Severity.INFO),
            _Fixed("D3", Severity.WARNING, episodes=(0, 1)),
            _Fixed("D4", Severity.ERROR, skip="not applicable"),
        ]
    )
    report = run_checks(clean, registry=registry)
    statuses = [(c.check_id, c.status) for c in report.checks]
    assert statuses == [
        ("D1", CheckStatus.PASSED),
        ("D2", CheckStatus.PASSED),
        ("D3", CheckStatus.WARNED),
        ("D4", CheckStatus.SKIPPED),
    ]
    assert report.checks[3].skipped_reason == "not applicable"
    warning = report.findings_for("D3")[0]
    assert warning.episodes == (0, 1)
    assert report.checks[2].penalty == pytest.approx(0.2 + 0.8 * 2 / 20)
    # D4 is skipped, so the score is shared by D1-D3 only: 30 points, 0.28 x 10 lost
    assert report.score == 90


def test_findings_are_sorted_errors_first_within_a_check(clean: DoctorDataset) -> None:
    registry = CheckRegistry([_Fixed("D1", Severity.INFO, Severity.ERROR, Severity.WARNING)])
    report = run_checks(clean, registry=registry)
    assert [f.severity for f in report.findings] == [Severity.ERROR, Severity.WARNING, Severity.INFO]
    assert report.checks[0].penalty == 1.0
    assert report.score == 0


def test_a_report_where_every_check_was_skipped_has_no_score(clean: DoctorDataset) -> None:
    report = run_checks(clean, registry=CheckRegistry([_Fixed("D1", skip="no")]))
    assert report.score is None


def test_config_is_recorded_in_the_report(clean: DoctorDataset) -> None:
    config = DoctorConfig.model_validate({"idle": {"max_idle_s": 2.5}})
    report = run_checks(clean, config=config, only=["D4"])
    assert report.config.idle.max_idle_s == 2.5
    with pytest.raises(ValueError, match="Extra inputs"):
        DoctorConfig.model_validate({"idle": {"max_idle": 2.5}})
