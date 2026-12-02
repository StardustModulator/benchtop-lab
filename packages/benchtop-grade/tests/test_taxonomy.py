# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The failure classifier on synthetic traces: every category, its adversarial near-misses, the rule order."""

from __future__ import annotations

import re
from types import MappingProxyType

import numpy as np
import pytest

from benchtop_grade.models import FAILURE_CATEGORIES, TASK_NAMES, EpisodeRecord
from benchtop_grade.taxonomy import (
    CATEGORY_INFO,
    COLLISION_MIN_STEPS,
    EMPTY_GRIPPER_MAX,
    HELD_GRIPPER_MAX,
    IDLE_JOINT_DEG,
    JITTER_JERK,
    TASK_PROFILES,
    classify,
    taxonomy_counts,
)
from benchtop_grade.trace import EpisodeTrace, TraceRecorder
from benchtop_sim.tasks import make_task

STAGES = {
    "reach": ("reach", "hold"),
    "push": ("contact", "push", "settle"),
    "pick_lift": ("reach", "grasp", "lift", "hold"),
    "pick_place": ("reach", "grasp", "transport", "place", "release"),
    "sort": ("reach", "grasp", "transport", "place"),
    "stack": ("reach", "grasp", "transport", "align", "release"),
    "obstacle_place": ("reach", "grasp", "route", "place"),
}
OPEN = 50.0
HOLDING = 17.4


def _trace(
    task: str = "pick_place",
    *,
    steps: int = 300,
    stage_at: dict[str, int] | None = None,
    moving_until: int | None = None,
    gripper: float | list[tuple[int, float]] = OPEN,
    drops_at: tuple[int, ...] = (),
    contacts_from: int | None = None,
    contacts: int = 0,
    metrics: dict[str, float] | None = None,
    success: bool = False,
    truncated: bool | None = None,
    policy_failed: bool = False,
    perturbation: str | None = None,
) -> EpisodeTrace:
    """A hand-built episode. Joints sweep smoothly until `moving_until` (default: the whole episode)."""
    stages = STAGES[task]
    stage = np.full(steps, -1, dtype=np.int16)
    for name, step in (stage_at or {}).items():
        stage[step - 1 :] = np.maximum(stage[step - 1 :], stages.index(name))
    t = np.arange(steps + 1, dtype=np.float64)
    until = steps if moving_until is None else moving_until
    sweep = 20.0 * np.sin(np.minimum(t, until) / 15.0)
    joints = np.repeat(sweep[:, None], 6, axis=1).astype(np.float32)
    if isinstance(gripper, float):
        joints[:, 5] = gripper
    else:
        joints[:, 5] = OPEN
        for start, value in gripper:
            joints[start:, 5] = value
    drops = np.zeros(steps, dtype=np.int32)
    for step in drops_at:
        drops[step - 1 :] += 1
    touching = np.zeros(steps, dtype=np.int32)
    if contacts_from is not None:
        touching[contacts_from - 1 :] = np.minimum(np.arange(steps - contacts_from + 1) + 1, contacts)
    return EpisodeTrace(
        task=task,
        stages=stages,
        fps=30.0,
        stage_index=stage,
        joints=joints,
        drops=drops,
        obstacle_contacts=touching,
        metrics=MappingProxyType({"joint_jerk": 9_000.0, **(metrics or {})}),
        success=success,
        truncated=(not success and not policy_failed) if truncated is None else truncated,
        policy_failed=policy_failed,
        perturbation=perturbation,
    )


def _category(trace: EpisodeTrace) -> str | None:
    found = classify(trace)
    return None if found is None else found.category


# ------------------------------------------------------------------------------------------- the profiles


def test_every_task_has_a_profile_that_names_its_real_stages() -> None:
    assert set(TASK_PROFILES) == set(TASK_NAMES)
    for task, profile in TASK_PROFILES.items():
        stages = make_task(task).stages
        assert stages == STAGES[task]
        named = [profile.approach, profile.grasp, profile.carry, profile.release]
        assert all(stage in stages for stage in named if stage is not None), task
        assert profile.approach == stages[0]
        if profile.release is not None:
            assert profile.release == stages[-1]
        assert (profile.goal_tolerance_m is not None) == profile.carries_object


def test_goal_tolerances_match_the_simulator() -> None:
    from benchtop_sim.tasks._box import BOX_HALF_EXTENTS
    from benchtop_sim.tasks.push import GOAL
    from benchtop_sim.tasks.stack import StackTask

    assert TASK_PROFILES["pick_place"].goal_tolerance_m == BOX_HALF_EXTENTS[0]
    assert TASK_PROFILES["sort"].goal_tolerance_m == BOX_HALF_EXTENTS[0]
    assert TASK_PROFILES["obstacle_place"].goal_tolerance_m == GOAL.size[0]
    assert TASK_PROFILES["stack"].goal_tolerance_m == StackTask().align_tolerance_m


def test_every_category_has_a_title_summary_and_docs_anchor_in_order() -> None:
    assert tuple(CATEGORY_INFO) == FAILURE_CATEGORIES
    anchors = [info.anchor for info in CATEGORY_INFO.values()]
    assert len(set(anchors)) == len(anchors)
    for category, info in CATEGORY_INFO.items():
        assert info.anchor == category.replace("_", "-")
        assert info.docs_path == f"concepts/failure-taxonomy/#{info.anchor}"
        assert info.title[0].isupper()
        assert info.summary.endswith(".")


def test_the_docs_page_has_a_section_for_every_category() -> None:
    from pathlib import Path

    page = Path(__file__).parents[3] / "docs" / "concepts" / "failure-taxonomy.md"
    text = page.read_text(encoding="utf-8")
    for info in CATEGORY_INFO.values():
        assert re.search(rf"^### .+\{{\s*#{re.escape(info.anchor)}\s*\}}$", text, re.MULTILINE), info.anchor


# ------------------------------------------------------------------------------------- no category at all


def test_success_policy_failure_and_empty_episodes_get_no_category() -> None:
    assert classify(_trace(stage_at={"release": 100}, success=True, steps=100)) is None
    assert classify(_trace(policy_failed=True)) is None
    assert classify(_trace(steps=0, truncated=True)) is None


def test_an_unknown_task_is_refused() -> None:
    trace = _trace()
    alien = EpisodeTrace(
        task="juggle",
        stages=trace.stages,
        fps=30.0,
        stage_index=trace.stage_index,
        joints=trace.joints,
        drops=trace.drops,
        obstacle_contacts=trace.obstacle_contacts,
        truncated=True,
    )
    with pytest.raises(ValueError, match="juggle"):
        classify(alien)


# ------------------------------------------------------------------------------- one test per category


def test_never_reached() -> None:
    found = classify(_trace())
    assert found is not None
    assert found.category == "never_reached"
    assert "reach" in found.evidence
    assert _category(_trace("push")) == "never_reached"


def test_missed_grasp_says_whether_the_gripper_closed_on_nothing() -> None:
    closed = classify(_trace(stage_at={"reach": 40}, gripper=[(60, 0.0)]))
    assert closed is not None
    assert closed.category == "missed_grasp"
    assert "nothing" in closed.evidence
    never = classify(_trace(stage_at={"reach": 40}, gripper=OPEN))
    assert never is not None
    assert never.category == "missed_grasp"
    assert "never closed" in never.evidence


def test_missed_grasp_ignores_a_closed_gripper_before_the_reach() -> None:
    # Closed at the start (home pose), open after reaching: not "closed on nothing".
    found = classify(_trace(stage_at={"reach": 40}, gripper=[(0, 2.0), (30, OPEN)]))
    assert found is not None
    assert "never closed" in found.evidence


def test_dropped_in_transport_and_its_time() -> None:
    found = classify(_trace(stage_at={"reach": 30, "grasp": 60, "transport": 90}, drops_at=(120,)))
    assert found is not None
    assert found.category == "dropped_in_transport"
    assert "4.0 s" in found.evidence


def test_two_drops_are_an_unstable_grasp() -> None:
    found = classify(_trace(stage_at={"reach": 30, "grasp": 60}, drops_at=(90, 150)))
    assert found is not None
    assert found.category == "unstable_grasp"
    assert "2 times" in found.evidence


def test_misplaced_after_letting_go_away_from_the_goal() -> None:
    found = classify(
        _trace(
            "sort",
            stage_at={"reach": 30, "grasp": 60, "transport": 90},
            gripper=[(60, HOLDING), (150, OPEN)],
            metrics={"final_object_error_m": 0.084},
        )
    )
    assert found is not None
    assert found.category == "misplaced"
    assert "8.4 cm" in found.evidence


@pytest.mark.parametrize("task", ["reach", "push"])
def test_misplaced_for_tasks_without_a_grasp(task: str) -> None:
    first = STAGES[task][0]
    assert _category(_trace(task, stage_at={first: 40}, moving_until=60)) == "misplaced"


def test_not_released_at_the_stage_before_release() -> None:
    for task, placed in (("pick_place", "place"), ("stack", "align")):
        stage_at = {
            stage: 20 * (i + 1) for i, stage in enumerate(STAGES[task][: STAGES[task].index(placed) + 1])
        }
        found = classify(_trace(task, stage_at=stage_at, gripper=OPEN))
        assert found is not None
        assert found.category == "not_released", task
        assert placed in found.evidence


def test_not_released_when_still_holding_the_carried_object_at_the_goal() -> None:
    stage_at = {"reach": 30, "grasp": 60, "route": 90}
    near = {"final_object_error_m": 0.02}
    held = _trace("obstacle_place", stage_at=stage_at, gripper=[(60, HOLDING)], metrics=near)
    found = classify(held)
    assert found is not None
    assert found.category == "not_released"
    assert "2.0 cm" in found.evidence
    # Adversarial: same stages, the gripper opened at the end -> it let go in the wrong place.
    opened = _trace(
        "obstacle_place",
        stage_at=stage_at,
        gripper=[(60, HOLDING), (200, HELD_GRIPPER_MAX + 1)],
        metrics=near,
    )
    assert _category(opened) == "misplaced"
    # Adversarial: still holding it mid-route, far from the goal, when time runs out: not "not released".
    far = _trace(
        "obstacle_place", stage_at=stage_at, gripper=[(60, HOLDING)], metrics={"final_object_error_m": 0.2}
    )
    assert _category(far) == "misplaced"
    frozen_far = _trace(
        "sort",
        stage_at={"reach": 30, "grasp": 60, "transport": 90},
        gripper=[(60, HOLDING)],
        moving_until=120,
    )
    assert _category(frozen_far) == "misplaced"  # no error reported: never assume it reached the goal
    nan = _trace(
        "sort",
        stage_at={"reach": 30, "grasp": 60, "transport": 90},
        gripper=[(60, HOLDING)],
        metrics={"final_object_error_m": float("nan")},
    )
    found = classify(nan)
    assert found is not None
    assert found.category == "misplaced"
    assert "nan" not in found.evidence


def test_pick_lift_after_the_lift_is_an_unstable_grasp_not_misplaced() -> None:
    found = classify(_trace("pick_lift", stage_at={"reach": 30, "grasp": 60, "lift": 90}, gripper=HOLDING))
    assert found is not None
    assert found.category == "unstable_grasp"
    assert "keep it up" in found.evidence


def test_grasped_but_never_carried_is_an_unstable_grasp() -> None:
    found = classify(_trace(stage_at={"reach": 30, "grasp": 60}, gripper=[(60, HOLDING), (100, OPEN)]))
    assert found is not None
    assert found.category == "unstable_grasp"
    assert "before carrying" in found.evidence


def test_wrong_object() -> None:
    trace = _trace("sort", stage_at={"reach": 30, "grasp": 60}, metrics={"wrong_object": 1.0})
    assert _category(trace) == "wrong_object"
    assert _category(_trace("sort", metrics={"wrong_object": 0.0})) == "never_reached"


def test_collision_needs_sustained_contact() -> None:
    stage_at = {"reach": 30, "grasp": 60}
    found = classify(
        _trace("obstacle_place", stage_at=stage_at, contacts_from=90, contacts=COLLISION_MIN_STEPS)
    )
    assert found is not None
    assert found.category == "collision"
    assert "3.0 s" in found.evidence
    graze = _trace("obstacle_place", stage_at=stage_at, contacts_from=90, contacts=COLLISION_MIN_STEPS - 1)
    assert _category(graze) != "collision"


def test_jitter_threshold_and_the_action_noise_exception() -> None:
    assert _category(_trace(metrics={"joint_jerk": JITTER_JERK})) == "jitter"
    assert _category(_trace(metrics={"joint_jerk": JITTER_JERK - 1})) == "never_reached"
    noisy = _trace(metrics={"joint_jerk": 3 * JITTER_JERK}, perturbation="action_noise")
    assert _category(noisy) == "never_reached"
    assert _category(_trace(metrics={"joint_jerk": float("nan")})) == "never_reached"


def test_hesitation_needs_a_timeout_and_a_still_final_stretch() -> None:
    frozen = classify(_trace(stage_at={"reach": 40}, moving_until=100))
    assert frozen is not None
    assert frozen.category == "timeout_hesitation"
    assert "2.5 s" in frozen.evidence  # a quarter of the 300-step episode
    # Still moving at the end: the stage decides.
    assert _category(_trace(stage_at={"reach": 40})) == "missed_grasp"
    # Stopped only for the last half second: not long enough.
    assert _category(_trace(stage_at={"reach": 40}, moving_until=285)) == "missed_grasp"
    # A grasp tried and missed, then a stall: the grasp is what failed.
    assert _category(_trace(stage_at={"reach": 40}, gripper=[(60, 0.0)], moving_until=100)) == "missed_grasp"
    # A policy failure is not a timeout.
    assert classify(_trace(moving_until=10, truncated=False, policy_failed=True)) is None


def test_hesitation_tolerates_noise_around_a_still_pose() -> None:
    trace = _trace(stage_at={"reach": 40}, moving_until=100)
    rng = np.random.default_rng(7)
    jiggle = rng.uniform(-3.0, 3.0, size=trace.joints.shape).astype(np.float32)
    noisy = EpisodeTrace(
        task=trace.task,
        stages=trace.stages,
        fps=trace.fps,
        stage_index=trace.stage_index,
        joints=trace.joints + jiggle,
        drops=trace.drops,
        obstacle_contacts=trace.obstacle_contacts,
        metrics=trace.metrics,
        truncated=True,
    )
    assert _category(noisy) == "timeout_hesitation"
    # A slow drift of a few degrees over the window is motion, not hesitation.
    drift = trace.joints.copy()
    drift[:, 0] += np.linspace(
        0.0, 16 * IDLE_JOINT_DEG, len(drift), dtype=np.float32
    )  # 4x the limit per window
    moving = EpisodeTrace(
        task=trace.task,
        stages=trace.stages,
        fps=trace.fps,
        stage_index=trace.stage_index,
        joints=drift,
        drops=trace.drops,
        obstacle_contacts=trace.obstacle_contacts,
        metrics=trace.metrics,
        truncated=True,
    )
    assert _category(moving) == "missed_grasp"


# --------------------------------------------------------------------------------------------- rule order


def test_rule_order_puts_the_most_specific_cause_first() -> None:
    everything = {"reach": 30, "grasp": 60, "transport": 90}
    # wrong object beats a collision, jitter and a drop
    assert (
        _category(
            _trace(
                "sort",
                stage_at=everything,
                drops_at=(100,),
                metrics={"wrong_object": 1.0, "joint_jerk": 2 * JITTER_JERK},
            )
        )
        == "wrong_object"
    )
    # collision beats jitter
    route = {"reach": 30, "grasp": 60, "route": 90}
    both = _trace(
        "obstacle_place", stage_at=route, contacts_from=50, contacts=10, metrics={"joint_jerk": 1e6}
    )
    assert _category(both) == "collision"
    # jitter beats a drop
    assert _category(_trace(stage_at=everything, drops_at=(100,), metrics={"joint_jerk": 1e6})) == "jitter"
    # a drop beats hesitation and not released
    held = _trace(stage_at=everything, drops_at=(100,), gripper=HOLDING, moving_until=110)
    assert _category(held) == "dropped_in_transport"
    # a misplacement beats hesitation (it placed the cube wrong, then stood still)
    placed = _trace("sort", stage_at=everything, gripper=[(60, HOLDING), (120, OPEN)], moving_until=130)
    assert _category(placed) == "misplaced"


def test_constants_are_in_sensible_ranges() -> None:
    assert EMPTY_GRIPPER_MAX < HOLDING < HELD_GRIPPER_MAX < OPEN


# ------------------------------------------------------------------------------------------ counting


def test_taxonomy_counts_are_ordered_and_skip_successes_and_zeros() -> None:
    records = [
        EpisodeRecord(seed=0, success=True, stage_reached="hold", steps=40),
        EpisodeRecord(seed=1, success=False, stage_reached="reach", failure_category="jitter", steps=150),
        EpisodeRecord(seed=2, success=False, stage_reached=None, failure_category="never_reached", steps=150),
        EpisodeRecord(seed=3, success=False, stage_reached=None, steps=4),
        EpisodeRecord(seed=4, success=False, stage_reached="reach", failure_category="jitter", steps=150),
    ]
    counts = taxonomy_counts(records)
    assert counts == {"never_reached": 1, "jitter": 2}
    assert list(counts) == ["never_reached", "jitter"]
    assert taxonomy_counts([]) == {}


# ------------------------------------------------------------------------------------------- the trace


def test_trace_rejects_inconsistent_arrays() -> None:
    good = _trace(steps=10)
    with pytest.raises(ValueError, match="joints"):
        EpisodeTrace(
            task="pick_place",
            stages=good.stages,
            fps=30.0,
            stage_index=good.stage_index,
            joints=good.joints[:-1],
            drops=good.drops,
            obstacle_contacts=good.obstacle_contacts,
        )
    with pytest.raises(ValueError, match="decreases"):
        EpisodeTrace(
            task="pick_place",
            stages=good.stages,
            fps=30.0,
            stage_index=np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0], np.int16),
            joints=good.joints,
            drops=good.drops,
            obstacle_contacts=good.obstacle_contacts,
        )
    with pytest.raises(ValueError, match=r"fps.*stage_index must lie.*both succeed"):
        EpisodeTrace(
            task="pick_place",
            stages=good.stages,
            fps=0.0,
            stage_index=np.full(10, 9, np.int16),
            joints=good.joints,
            drops=good.drops,
            obstacle_contacts=good.obstacle_contacts,
            success=True,
            truncated=True,
        )
    with pytest.raises(ValueError, match="drops has shape"):
        EpisodeTrace(
            task="pick_place",
            stages=good.stages,
            fps=30.0,
            stage_index=good.stage_index,
            joints=good.joints,
            drops=good.drops[:3],
            obstacle_contacts=good.obstacle_contacts,
        )


def test_trace_helpers() -> None:
    trace = _trace(stage_at={"reach": 30, "grasp": 60}, steps=100)
    assert trace.steps == 100
    assert trace.furthest == 1
    assert trace.reached("grasp")
    assert not trace.reached("transport")
    assert not trace.reached(None)
    assert not trace.reached("juggle")
    assert trace.first_step_at("grasp") == 60
    assert trace.first_step_at("transport") is None
    assert trace.first_step_at("juggle") is None
    assert trace.seconds(60) == 2.0


def _obs(value: float) -> dict[str, object]:
    return {"agent_pos": np.full(6, value, np.float32)}


def test_recorder_keeps_stages_joints_and_cumulative_counts() -> None:
    recorder = TraceRecorder("sort", STAGES["sort"], fps=30, perturbation="latency")
    recorder.reset(_obs(0.0), {"stage": "", "metrics": {}})
    recorder.step(_obs(1.0), {"stage": "reach", "metrics": {"drops": 0.0}})
    recorder.step(_obs(2.0), {"stage": "grasp", "metrics": {"drops": 1.0, "wrong_object": 0.0}})
    recorder.step(_obs(3.0), {"stage": "grasp", "metrics": {"drops": 1.0, "note": "text", "flag": True}})
    trace = recorder.finish(success=False, truncated=True)
    assert trace.stage_index.tolist() == [0, 1, 1]
    assert trace.joints[:, 0].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert trace.drops.tolist() == [0, 1, 1]
    assert trace.obstacle_contacts.tolist() == [0, 0, 0]
    assert dict(trace.metrics) == {"drops": 1.0}
    assert trace.perturbation == "latency"
    assert trace.fps == 30.0
    # Reusable: a reset starts over.
    recorder.reset(_obs(5.0), {"stage": "", "metrics": {}})
    assert recorder.finish(success=False, truncated=False, policy_failed=True).steps == 0


def test_recorder_refuses_misuse_and_bad_inputs() -> None:
    from benchtop_grade.errors import SuiteRunnerError

    recorder = TraceRecorder("reach", STAGES["reach"], fps=30)
    with pytest.raises(SuiteRunnerError, match="before reset"):
        recorder.step(_obs(0.0), {"stage": ""})
    with pytest.raises(SuiteRunnerError, match="before reset"):
        recorder.finish(success=False, truncated=True)
    with pytest.raises(SuiteRunnerError, match="agent_pos"):
        recorder.reset({"agent_pos": np.zeros(5)}, {})
    recorder.reset(_obs(0.0), {"metrics": "not a dict"})
    with pytest.raises(SuiteRunnerError, match="'grasp'"):
        recorder.step(_obs(0.0), {"stage": "grasp", "metrics": {}})
    recorder.step(_obs(0.0), {"stage": None, "metrics": {"drops": float("nan")}})
    assert recorder.finish(success=False, truncated=True).drops.tolist() == [0]
