# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""S26 acceptance: tiny, randomly initialised ACT and Diffusion checkpoints run end to end (slow).

The checkpoints are written by the test (`tests/plugins/benchtop_tiny_policies.py`) exactly as
`lerobot-train` saves them, then graded through `SuiteRunner` with `LeRobotCheckpointAdapter`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from benchtop_grade.adapters import LeRobotCheckpointAdapter
from benchtop_grade.errors import SuiteRunnerError
from benchtop_grade.models import EpisodeRecord, Suite
from benchtop_grade.runner import SuiteRunner
from benchtop_sim.env import EnvConfig

if TYPE_CHECKING:
    from pathlib import Path

    from benchtop_grade.runner import SuiteRun

pytestmark = pytest.mark.slow

SALT = "s26-checkpoint"
PUSH_STATE = 14
"""Width of `push`'s `environment_state` (two free bodies, position + quaternion each)."""


@pytest.fixture(scope="module")
def act_state(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from benchtop_tiny_policies import save_tiny_act

    return save_tiny_act(tmp_path_factory.mktemp("act") / "pretrained_model", environment_state=PUSH_STATE)


@pytest.fixture(scope="module")
def diffusion_state(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from benchtop_tiny_policies import save_tiny_diffusion

    return save_tiny_diffusion(
        tmp_path_factory.mktemp("diffusion") / "pretrained_model", environment_state=PUSH_STATE
    )


def _run(
    adapter: LeRobotCheckpointAdapter, *, workers: int = 1, episodes: int = 3, **config: object
) -> SuiteRun:
    values: dict[str, object] = {"cameras": (), "episode_length": 12}
    values.update(config)
    runner = SuiteRunner(SALT, env_config=EnvConfig(**values), workers=workers, progress=False)  # type: ignore[arg-type]
    suite = Suite(id="nominal", task="push", split="train", episodes=episodes)
    return runner.run(suite, adapter)


def _same(left: tuple[EpisodeRecord, ...], right: tuple[EpisodeRecord, ...]) -> bool:
    return [record.model_dump() for record in left] == [record.model_dump() for record in right]


def _state_adapter(path: Path, **options: object) -> LeRobotCheckpointAdapter:
    return LeRobotCheckpointAdapter(path, policy_inputs=["state", "environment_state"], ref="tiny", **options)  # type: ignore[arg-type]


@pytest.mark.parametrize("fixture", ["act_state", "diffusion_state"])
def test_a_tiny_checkpoint_grades_end_to_end(fixture: str, request: pytest.FixtureRequest) -> None:
    path: Path = request.getfixturevalue(fixture)
    adapter = _state_adapter(path)
    assert adapter.needs_environment_state
    run = _run(adapter)
    assert run.complete
    assert run.result is not None
    assert run.result.n == 3
    assert len(run.episodes) == 3
    # A random policy never solves `push`, so every episode runs its full length: none failed in act().
    assert [record.steps for record in run.episodes] == [12, 12, 12]
    again = _run(_state_adapter(path))
    assert _same(run.episodes, again.episodes)


def test_diffusion_results_do_not_depend_on_the_worker_count(diffusion_state: Path) -> None:
    """Diffusion samples noise from torch: the per-episode seed makes 1 and 2 workers agree exactly."""
    one = _run(_state_adapter(diffusion_state), workers=1, episodes=4)
    two = _run(_state_adapter(diffusion_state), workers=2, episodes=4)
    assert [record.steps for record in one.episodes] == [12] * 4
    assert _same(one.episodes, two.episodes)


def test_a_checkpoint_the_rubric_does_not_allow_is_refused_before_any_episode(act_state: Path) -> None:
    with pytest.raises(SuiteRunnerError, match="do not grant `environment_state`"):
        LeRobotCheckpointAdapter(act_state, policy_inputs=["state"], ref="tiny")


def test_an_environment_that_cannot_feed_the_checkpoint_stops_the_suite(tmp_path: Path) -> None:
    from benchtop_tiny_policies import save_tiny_act

    path = save_tiny_act(tmp_path / "pretrained_model", environment_state=7)  # trained on `reach`
    adapter = LeRobotCheckpointAdapter(path, policy_inputs=["state", "environment_state"], ref="tiny")
    with pytest.raises(SuiteRunnerError, match="has 14 values; the checkpoint reads 7"):
        _run(adapter)


@pytest.mark.render
def test_an_image_checkpoint_grades_end_to_end_with_a_renamed_camera(tmp_path: Path) -> None:
    """ACT on the front camera, trained as `top`: LeRobot's --rename_map equivalent maps front -> top."""
    from benchtop_tiny_policies import save_tiny_act, save_tiny_diffusion

    act = save_tiny_act(tmp_path / "act", cameras={"top": (48, 64)})
    diffusion = save_tiny_diffusion(tmp_path / "diffusion", cameras={"front": (48, 64), "wrist": (48, 64)})
    renamed = LeRobotCheckpointAdapter(
        act,
        policy_inputs=["state", "front"],
        image_size=(48, 64),
        rename_map={"observation.images.front": "observation.images.top"},
        ref="act",
    )
    both = LeRobotCheckpointAdapter(
        diffusion, policy_inputs=["state", "front", "wrist"], image_size=(48, 64), ref="dp"
    )
    assert renamed.inputs.cameras == ("front",)
    for adapter in (renamed, both):
        run = _run(adapter, episodes=2, cameras=("front", "wrist"), image_size=(48, 64), episode_length=6)
        assert run.complete
        assert len(run.episodes) == 2
        assert [record.steps for record in run.episodes] == [6, 6]
