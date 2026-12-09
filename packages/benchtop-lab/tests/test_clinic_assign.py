# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The clinic's faults and who gets which case (`benchtop_lab.clinic.faults`, `.assign`)."""

from collections import Counter

import pytest

from benchtop_lab.clinic import CASES_PER_LEARNER, FAULTS, assign
from benchtop_lab.clinic.assign import SEED_BLOCK, case_digest

PLAN_ORDER = (
    "calibration-offset",
    "camera-moved",
    "leader-in-view",
    "mixed-strategies",
    "wrong-fps",
    "stale-stats",
    "action-lag",
    "idle-start",
    "flipped-gripper",
)


def test_the_nine_faults_follow_plan_in_order_with_one_vision_case() -> None:
    assert tuple(FAULTS) == PLAN_ORDER
    assert [fault.number for fault in FAULTS.values()] == list(range(1, 10))
    assert [fault.id for fault in FAULTS.values() if fault.vision] == ["camera-moved"]
    assert all(fault.option.endswith(".") and fault.explanation.endswith(".") for fault in FAULTS.values())
    assert {fault.where for fault in FAULTS.values()} == {"dataset", "deployment"}


def test_an_option_never_names_its_own_fault_id() -> None:
    # the options are what a learner chooses between: none may simply repeat an id
    for fault in FAULTS.values():
        assert fault.id not in fault.option.lower()


# The answer key must never change for a seed: S56's checker and graded submissions rely on it.
GOLDEN = {
    0: (
        ("leader-in-view", 70_000),
        ("wrong-fps", 2_000),
        ("mixed-strategies", 1_000),
        ("calibration-offset", 15_000),
        ("action-lag", 71_000),
        ("stale-stats", 73_000),
    ),
    7: (
        ("stale-stats", 26_000),
        ("mixed-strategies", 61_000),
        ("flipped-gripper", 69_000),
        ("wrong-fps", 65_000),
        ("action-lag", 34_000),
        ("idle-start", 42_000),
    ),
}


@pytest.mark.parametrize("seed", sorted(GOLDEN))
def test_the_answer_key_of_a_seed_is_pinned(seed: int) -> None:
    cases = assign(seed)
    assert tuple((case.fault.id, case.first_seed) for case in cases) == GOLDEN[seed]
    assert [case.label for case in cases] == [f"case-{k}" for k in range(1, 7)]
    assert [case.number for case in cases] == list(range(1, 7))
    assert {case.seed for case in cases} == {seed}


@pytest.mark.parametrize("seed", [0, 1, 7, 123_456, 2**63 - 1])
def test_six_different_state_faults_in_their_own_seed_blocks(seed: int) -> None:
    cases = assign(seed)
    assert len(cases) == CASES_PER_LEARNER
    assert len({case.fault.id for case in cases}) == CASES_PER_LEARNER
    assert not any(case.fault.vision or case.vision for case in cases)
    blocks = [case.first_seed for case in cases]
    assert len(set(blocks)) == CASES_PER_LEARNER
    assert all(block % SEED_BLOCK == 0 and 0 <= block < 99_000 for block in blocks)
    assert assign(seed) == cases  # a pure function of the seed


def test_vision_swaps_the_sixth_state_case_for_the_camera_case() -> None:
    for seed in range(40):
        state = {case.fault.id for case in assign(seed)}
        filmed = {case.fault.id for case in assign(seed, vision=True)}
        assert "camera-moved" in filmed
        assert all(case.vision for case in assign(seed, vision=True))
        assert len(state & filmed) == CASES_PER_LEARNER - 1  # the five best-ranked state cases stay


def test_seeds_spread_the_faults_evenly() -> None:
    counts = Counter(case.fault.id for seed in range(400) for case in assign(seed))
    assert set(counts) == set(PLAN_ORDER) - {"camera-moved"}
    expected = 400 * CASES_PER_LEARNER / 8  # 300 each
    assert all(abs(count - expected) < 0.2 * expected for count in counts.values()), counts
    assignments = {tuple(case.fault.id for case in assign(seed)) for seed in range(400)}
    assert len(assignments) > 300  # labels are shuffled too, so learners rarely share a key


@pytest.mark.parametrize("seed", [-1, 2**63, True])
def test_a_seed_outside_64_bits_is_refused(seed: int) -> None:
    with pytest.raises(ValueError, match="whole number from 0"):
        assign(seed)


def test_case_digests_are_stable_and_distinct() -> None:
    assert case_digest(7, "case-1") == case_digest(7, "case-1")
    assert case_digest(7, "case-1") != case_digest(7, "case-2")
    assert case_digest(7, "case-1") != case_digest(8, "case-1")
    assert 0 <= case_digest(0, "case-6") < 2**64


def test_a_contributed_fault_left_out_of_the_draw_changes_no_answer_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import MappingProxyType

    from benchtop_lab.clinic.faults import FAULTS, Fault

    assign_module = sys.modules["benchtop_lab.clinic.assign"]  # the package re-exports the function by name

    before = {seed: assign(seed) for seed in (*GOLDEN, 12345)}
    new = Fault("new-fault", 10, "Something new.", "What was done.", "dataset", assigned=False)
    monkeypatch.setattr(assign_module, "FAULTS", MappingProxyType({**FAULTS, new.id: new}))
    assert {seed: assign(seed) for seed in before} == before
    drawn = Fault("new-fault", 10, "Something new.", "What was done.", "dataset")
    monkeypatch.setattr(assign_module, "FAULTS", MappingProxyType({**FAULTS, drawn.id: drawn}))
    assert any(assign(seed) != cases for seed, cases in before.items())  # why it must be opt-in
