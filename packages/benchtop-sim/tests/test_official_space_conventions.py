# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`pick_place` speaks the conventions of LeRobot's official SO-101 MuJoCo Space (S16).

The Space is `lerobot/so101-tabletop-mujoco` (https://huggingface.co/spaces/lerobot/so101-tabletop-mujoco,
Apache-2.0). Its conventions were read from its `env.py` at revision
`4f090101b57675e6f97c1c262655b30773d95bf3` (last modified 2026-11-19) on 2026-12-01 and are written below as
literals, so our code is never checked against itself. Unit tests never touch the network; to re-check a
newer revision, read its `env.py` and update these literals and `docs/guides/official-space.md` together.

What must match is everything a policy or a dataset depends on: the `LEROBOT_SIM` key set, the joint names and
order, the units, the home pose, the camera names, the image layout, the observation and action shapes and
dtypes, the control rate and the per-step `is_success`. What may differ (the scene, the default image size,
extra `info` keys, the action bounds a policy never reaches) is listed in the guide.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pytest
from gymnasium import spaces

from benchtop_sim import JOINT_NAMES, LEROBOT_SIM, BenchtopEnv, EnvConfig, PickPlaceTask, make_task
from benchtop_sim.envhub import export
from benchtop_sim.so101 import HOME, JOINT_LIMITS

if TYPE_CHECKING:
    from collections.abc import Iterator

# ---------------------------------------------------------------- the Space, revision 4f09010 (literals)

SPACE_JOINTS: Final = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
SPACE_JOINT_NAMES: Final = [f"{joint}.pos" for joint in SPACE_JOINTS]
SPACE_LEROBOT_SIM: Final[dict[str, Any]] = {
    "fps": 30,
    "control_mode": "position",
    "semantics": "so101-joint-degrees-v1",
    "state_names": SPACE_JOINT_NAMES,
    "action_names": SPACE_JOINT_NAMES,
    "robot_type": "so_follower",
}
SPACE_HOME: Final = (0.0, -60.0, 60.0, 35.0, 0.0, 30.0)
SPACE_CAMERAS: Final = ("front", "wrist")  # observation keys (its MJCF wrist camera is named "wrist_cam")
SPACE_IMAGE: Final = (480, 640, 3)  # SO101Env(observation_height=480, observation_width=640), uint8 HWC
SPACE_STATE_BOUND: Final = 360.0  # agent_pos and action: spaces.Box(-360.0, 360.0, (6,), np.float32)
SPACE_METADATA: Final = {"render_modes": ["rgb_array"], "render_fps": 30}
SPACE_FPS: Final = 30


@pytest.fixture(scope="module")
def env() -> Iterator[BenchtopEnv]:
    """`pick_place` at the Space's image size, with its default options otherwise.

    Nothing renders until the first reset (ADR-015), so only the `render` test below resets it.
    """
    built = BenchtopEnv(
        make_task("pick_place"), EnvConfig(image_size=SPACE_IMAGE[:2]), render_mode="rgb_array"
    )
    yield built
    built.close()


@pytest.fixture(scope="module")
def stepper() -> Iterator[BenchtopEnv]:
    """`pick_place` without cameras, for the stepping tests that need no OpenGL."""
    built = BenchtopEnv(make_task("pick_place"), EnvConfig(cameras=()))
    yield built
    built.close()


def test_lerobot_sim_is_the_spaces_key_for_key_and_in_order() -> None:
    # Ours is read-only, so its name lists are tuples; the same values in the same order.
    ours = [(key, list(value) if isinstance(value, tuple) else value) for key, value in LEROBOT_SIM.items()]
    assert ours == list(SPACE_LEROBOT_SIM.items())


def test_the_exported_env_py_declares_exactly_the_spaces_lerobot_sim(tmp_path: Path) -> None:
    """What LeRobot reads from a `pick_place` export is the Space's dict, value types included."""
    folder = export("pick_place", tmp_path / "pick_place").path
    spec = importlib.util.spec_from_file_location("hub_env_official_space_test", folder / "env.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with pytest.warns(UserWarning, match="already imported"):  # this process imported benchtop_sim first
        spec.loader.exec_module(module)
    assert module.TASK == "pick_place"
    assert module.LEROBOT_SIM == SPACE_LEROBOT_SIM
    assert list(module.LEROBOT_SIM) == list(SPACE_LEROBOT_SIM)
    assert all(type(module.LEROBOT_SIM[key]) is type(value) for key, value in SPACE_LEROBOT_SIM.items())


def test_joints_units_and_home_pose_match() -> None:
    assert list(JOINT_NAMES) == SPACE_JOINT_NAMES
    assert HOME == SPACE_HOME
    assert [limit.unit for limit in JOINT_LIMITS] == ["deg"] * 5 + ["percent"]
    gripper = JOINT_LIMITS[-1]
    assert (gripper.lerobot_min, gripper.lerobot_max) == (0.0, 100.0)  # 0 = closed, 100 = open


def test_observation_has_the_spaces_keys_shapes_and_dtypes(env: BenchtopEnv) -> None:
    observation = env.observation_space
    assert isinstance(observation, spaces.Dict)
    # environment_state is opt-in, and off by default: the Space has none.
    assert set(observation.spaces) == {"pixels", "agent_pos"}
    pixels = observation["pixels"]
    assert isinstance(pixels, spaces.Dict)
    assert tuple(pixels.spaces) == SPACE_CAMERAS
    for camera in SPACE_CAMERAS:
        image = pixels[camera]
        assert (image.shape, image.dtype) == (SPACE_IMAGE, np.dtype(np.uint8))
    state = observation["agent_pos"]
    assert (state.shape, state.dtype) == ((6,), np.dtype(np.float32))


@pytest.mark.render
def test_a_reset_returns_frames_and_state_in_the_spaces_layout(env: BenchtopEnv) -> None:
    obs, info = env.reset(seed=0)
    for camera in SPACE_CAMERAS:
        frame = obs["pixels"][camera]
        assert (frame.shape, frame.dtype) == (SPACE_IMAGE, np.uint8)
        assert frame.std() > 0, f"the {camera} camera renders a blank image"
    assert (obs["agent_pos"].shape, obs["agent_pos"].dtype) == ((6,), np.float32)
    assert info["is_success"] is False
    np.testing.assert_allclose(obs["agent_pos"], SPACE_HOME, atol=env.config.joint_noise + 0.5)


def test_action_space_has_the_spaces_shape_dtype_and_fits_inside_its_bounds(env: BenchtopEnv) -> None:
    action = env.action_space
    assert isinstance(action, spaces.Box)
    assert (action.shape, action.dtype) == ((6,), np.dtype(np.float32))
    # Every action our env advertises is one the Space accepts, so a policy moves between them unchanged.
    assert np.all(action.low >= -SPACE_STATE_BOUND)
    assert np.all(action.high <= SPACE_STATE_BOUND)


def test_an_action_beyond_the_joint_limits_is_clipped_as_the_space_clips_it(stepper: BenchtopEnv) -> None:
    """The Space accepts any target in ±360 and clips it to the actuator range; so must we, not raise."""
    env = stepper
    env.reset(seed=1)
    target = np.array([300.0, -300.0, 300.0, -300.0, 300.0, 250.0], dtype=np.float32)
    for _ in range(3):
        obs, _, _, _, info = env.step(target)
    assert isinstance(info["is_success"], bool)
    low = np.array([limit.lerobot_min for limit in JOINT_LIMITS])
    high = np.array([limit.lerobot_max for limit in JOINT_LIMITS])
    assert np.all(obs["agent_pos"] >= low - 2.0)
    assert np.all(obs["agent_pos"] <= high + 2.0)


def test_control_rate_render_metadata_and_step_duration_match(env: BenchtopEnv) -> None:
    assert env.metadata["render_fps"] == SPACE_FPS
    assert env.metadata["render_modes"] == SPACE_METADATA["render_modes"]
    assert env.config.fps == SPACE_FPS
    # Both use substeps = max(1, round(1 / (fps * timestep))) and then timestep = 1 / (fps * substeps).
    assert env.substeps * env.model.opt.timestep == pytest.approx(1.0 / SPACE_FPS, rel=1e-12)


def test_is_success_is_a_bool_on_every_step(stepper: BenchtopEnv) -> None:
    env = stepper
    env.reset(seed=2)
    hold = np.array(SPACE_HOME, dtype=np.float32)
    for _ in range(3):
        _, _, terminated, truncated, info = env.step(hold)
        assert isinstance(info["is_success"], bool)
        assert terminated is info["is_success"]
        assert truncated is False


# ---------------------------------------------------------------- what differs, and the options that close it

SPACE_EPISODE_LENGTH: Final = 3600  # SO101Env(episode_length=3600)
SPACE_JOINT_NOISE: Final = 2.0  # DEFAULTS["randomize"]["joints"], degrees either way of HOME
GUIDE: Final = Path(__file__).resolve().parents[3] / "docs" / "guides" / "official-space.md"


def test_the_differences_the_guide_states_are_our_defaults() -> None:
    config = EnvConfig()
    assert config.image_size == (128, 128)
    assert config.joint_noise == 3.0
    assert PickPlaceTask.episode_length == 450
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    assert f"within ± {SPACE_JOINT_NOISE:g}° of home; Benchtop within ± {config.joint_noise:g}°" in text
    assert f"The Space allows {SPACE_EPISODE_LENGTH} steps" in text
    assert "450 steps (15 s) for `pick_place`" in text
    assert "The Space renders 480 × 640; Benchtop 128 × 128" in text


def test_the_guides_options_make_pick_place_match_the_space() -> None:
    """The JSON the guide passes in `--env.make_env_kwargs` is accepted and gives the Space's settings."""
    text = GUIDE.read_text(encoding="utf-8")
    match = re.search(r"--env\.make_env_kwargs='(\{[^']*\})'", text)
    assert match, "the guide's example command lost its --env.make_env_kwargs"
    options = json.loads(match.group(1))
    config = EnvConfig(**options)
    assert config.image_size == SPACE_IMAGE[:2]
    assert config.episode_length == SPACE_EPISODE_LENGTH
    assert config.joint_noise == SPACE_JOINT_NOISE
    env = BenchtopEnv(make_task("pick_place"), config)  # nothing renders before the first reset
    try:
        pixels = env.observation_space["pixels"]
        assert isinstance(pixels, spaces.Dict)
        assert all(pixels[camera].shape == SPACE_IMAGE for camera in SPACE_CAMERAS)
        # LeRobot reads the step limit from gymnasium's `_max_episode_steps`.
        assert env._max_episode_steps == SPACE_EPISODE_LENGTH
    finally:
        env.close()
