# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for `benchtop_sim.describe`: task descriptions read from real environments."""

from types import MappingProxyType
from typing import ClassVar

import pytest

from benchtop_sim import TASKS, BenchtopEnv, EnvConfig, make_task
from benchtop_sim.describe import ENV_METRIC_HELP, describe_task, task_doc, task_summary
from benchtop_sim.env import ENV_METRICS
from benchtop_sim.so101 import JOINT_NAMES
from benchtop_sim.tasks.reach import ReachTask


def test_reach_description_matches_its_environment() -> None:
    info = describe_task("reach")
    env = BenchtopEnv(make_task("reach"), EnvConfig(environment_state=True))
    try:
        observation_keys = [entry.key for entry in info.observation]
        assert observation_keys == ["pixels.front", "pixels.wrist", "agent_pos", "environment_state"]
        state = next(entry for entry in info.observation if entry.key == "environment_state")
        assert state.shape == env.observation_space["environment_state"].shape
        assert state.optional
        assert info.stages == ("reach", "hold")
        assert info.episode_length == 150
        assert info.episode_seconds == pytest.approx(5.0)
        assert info.cameras == ("front", "wrist")
        assert [obj.name for obj in info.objects] == ["target"]
        assert info.objects[0].role == "target marker"
        assert info.instruction == env.task_description
    finally:
        env.close()


def test_lerobot_feature_names() -> None:
    names = {entry.key: entry.lerobot_key for entry in describe_task("reach").observation}
    assert names == {
        "pixels.front": "observation.images.front",
        "pixels.wrist": "observation.images.wrist",
        "agent_pos": "observation.state",
        "environment_state": "observation.environment_state",
    }


def test_action_entries_follow_the_so101_conventions() -> None:
    actions = describe_task("reach").action
    assert [a.name for a in actions] == list(JOINT_NAMES)
    assert [a.unit for a in actions] == ["degrees"] * 5 + ["percent open"]
    assert (actions[-1].low, actions[-1].high) == (0.0, 100.0)
    assert all(a.low < 0 < a.high for a in actions[:5])


def test_metrics_are_the_reported_ones_task_first_then_environment() -> None:
    metrics = describe_task("reach").metrics
    assert [m.name for m in metrics] == [*ReachTask.metric_help, *ENV_METRICS]
    assert [m.source for m in metrics] == ["task"] * len(ReachTask.metric_help) + ["env"] * len(ENV_METRICS)
    assert set(ENV_METRIC_HELP) == set(ENV_METRICS)


def test_regions_cover_both_splits_with_nested_ranges() -> None:
    regions = {r.name: r for r in describe_task("reach").regions}
    assert set(regions) == {"in_distribution", "extrapolation"}
    inner, outer = regions["in_distribution"], regions["extrapolation"]
    assert outer.radius_m[0] <= inner.radius_m[0] < inner.radius_m[1] <= outer.radius_m[1]
    assert outer.yaw_deg[0] <= inner.yaw_deg[0] < inner.yaw_deg[1] <= outer.yaw_deg[1]
    assert all(r.description for r in regions.values())


def test_summary_is_one_capitalised_sentence_without_repo_references() -> None:
    summary, details = task_summary(make_task("reach"))
    assert summary.startswith("Move the gripper tip")
    assert "`reach`" not in summary
    assert "\n" not in summary
    assert "PLAN" not in task_doc(make_task("reach"))
    assert "ARCHITECTURE" not in details
    assert details


def test_task_without_a_module_docstring_falls_back_to_the_class() -> None:
    class Bare(ReachTask):
        """`bare`: a reach variant with only a class docstring (see PLAN §6.2).

        It has details.
        """

        name: ClassVar[str] = "bare"
        metric_help = MappingProxyType({})

    Bare.__module__ = "not_a_loaded_module"
    summary, details = task_summary(Bare())
    assert summary == "A reach variant with only a class docstring."
    assert details == "It has details."


def test_unknown_task_raises() -> None:
    with pytest.raises(ValueError, match="nope"):
        describe_task("nope")


@pytest.mark.parametrize("name", sorted(TASKS))
def test_every_registered_task_documents_each_metric_it_reports(name: str) -> None:
    """The `Task.metric_help` contract: `benchtop envs show` never prints an undocumented metric."""
    undocumented = [m.name for m in describe_task(name).metrics if not m.description.strip()]
    assert not undocumented, f"{name}: add these to {type(make_task(name)).__name__}.metric_help"
