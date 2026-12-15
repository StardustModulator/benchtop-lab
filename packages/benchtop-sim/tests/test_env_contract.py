# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`BenchtopEnv` without rendering: spaces, episode semantics, info, physics timing, errors and close().

Everything here runs with `cameras=()` so no OpenGL context is needed; pixel observations, `render()`
and the full `check_env` are covered by `test_env_render.py`.
"""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Any, ClassVar

import gymnasium as gym
import mujoco
import numpy as np
import numpy.typing as npt
import pytest
from gymnasium.utils.env_checker import check_env

from benchtop_sim.env import ENV_METRICS, BenchtopEnv, EnvConfig
from benchtop_sim.scene import ObjectSpec, SceneSpec
from benchtop_sim.so101 import HOME, JOINT_NAMES, LEROBOT_SIM
from benchtop_sim.task import InitState, ObjectPose, Task, TaskStatus
from benchtop_sim.testing import PROBE_CUBE, ProbeTask
from benchtop_sim.units import LEROBOT_MAX, LEROBOT_MIN, lerobot_to_ctrl

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchtop_sim.regions import Region

OPEN = np.array([*HOME[:5], 100.0], dtype=np.float32)
STAY = np.array(HOME, dtype=np.float32)
STATE_ONLY = EnvConfig(cameras=())


def make(config: EnvConfig = STATE_ONLY, task: Task | None = None, **kwargs: Any) -> BenchtopEnv:
    return BenchtopEnv(task if task is not None else ProbeTask(), config, **kwargs)


# ---------------------------------------------------------------- spaces and observations


def test_action_space_is_six_joints_in_lerobot_units() -> None:
    env = make()
    space = env.action_space
    assert isinstance(space, gym.spaces.Box)
    assert space.shape == (6,)
    assert space.dtype == np.float32
    np.testing.assert_array_equal(space.low, LEROBOT_MIN.astype(np.float32))
    np.testing.assert_array_equal(space.high, LEROBOT_MAX.astype(np.float32))
    assert space.low[5] == 0.0
    assert space.high[5] == 100.0


def test_state_only_observation_keys_dtypes_and_shapes() -> None:
    env = make(EnvConfig(cameras=(), environment_state=True))
    obs, info = env.reset(seed=0)
    assert set(obs) == {"agent_pos", "environment_state"}
    assert obs["agent_pos"].dtype == np.float32
    assert obs["agent_pos"].shape == (6,)
    assert obs["environment_state"].dtype == np.float32
    assert obs["environment_state"].shape == (7,)
    assert env.observation_space.contains(obs)
    assert "pixels" not in env.observation_space.spaces
    assert set(info) == {"is_success", "stage", "metrics"}


def test_pixel_spaces_follow_the_configured_cameras_and_size() -> None:
    env = make(EnvConfig(cameras=("wrist", "front"), image_size=(48, 64)))
    pixels = env.observation_space["pixels"]
    assert isinstance(pixels, gym.spaces.Dict)
    assert set(pixels) == {"wrist", "front"}  # Gymnasium sorts Dict keys
    for space in pixels.values():
        assert isinstance(space, gym.spaces.Box)
        assert space.shape == (48, 64, 3)
        assert space.dtype == np.uint8
    assert "environment_state" not in env.observation_space.spaces


def test_agent_pos_starts_at_home_within_the_joint_noise() -> None:
    env = make(EnvConfig(cameras=(), joint_noise=3.0))
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        assert np.all(np.abs(obs["agent_pos"] - np.array(HOME, dtype=np.float32)) <= 3.0 + 1e-4)
    noiseless = make(EnvConfig(cameras=(), joint_noise=0.0))
    obs, _ = noiseless.reset(seed=0)
    np.testing.assert_allclose(obs["agent_pos"], HOME, atol=1e-4)


def test_environment_state_is_the_sampled_cube_pose() -> None:
    env = make(EnvConfig(cameras=(), environment_state=True))
    obs, _ = env.reset(seed=11)
    expected = ProbeTask().sample_init(_objects_stream(11), "in_distribution").objects[PROBE_CUBE.name]
    np.testing.assert_allclose(obs["environment_state"], [*expected.pos, *expected.quat], atol=1e-6)


def _objects_stream(seed: int) -> np.random.Generator:
    from benchtop_sim.rng import RngStreams

    return RngStreams.from_seed(seed).objects


def test_lerobot_attributes() -> None:
    env = make()
    assert env.task == "probe"
    assert isinstance(env.task_def, ProbeTask)
    assert env.task_description in {"Open the gripper.", "Open the gripper wide.", "Open your hand."}
    assert env._max_episode_steps == ProbeTask.episode_length
    assert dict(LEROBOT_SIM) == env.LEROBOT_SIM
    assert env.LEROBOT_SIM["action_names"] == JOINT_NAMES
    assert env.metadata["render_fps"] == 30
    assert env.metadata["render_modes"] == ["rgb_array"]
    assert env.render_mode is None


def test_fps_and_episode_length_are_configurable() -> None:
    env = make(EnvConfig(cameras=(), fps=15, episode_length=7))
    assert env._max_episode_steps == 7
    assert env.LEROBOT_SIM["fps"] == 15
    assert env.metadata["render_fps"] == 15
    assert BenchtopEnv.metadata["render_fps"] == 30  # the class default is untouched


def test_instruction_comes_from_the_language_stream() -> None:
    env = make()
    descriptions = set()
    for seed in range(20):
        env.reset(seed=seed)
        descriptions.add(env.task_description)
    assert len(descriptions) > 1


# ---------------------------------------------------------------- physics timing


@pytest.mark.parametrize(("fps", "substeps"), [(30, 7), (15, 13), (60, 3), (200, 1), (1000, 1)])
def test_substeps_make_exactly_one_control_period(fps: int, substeps: int) -> None:
    # The Menagerie timestep is 5 ms; substeps = max(1, round(1 / (fps * 0.005))).
    env = make(EnvConfig(cameras=(), fps=fps))
    assert env.substeps == substeps
    assert env.model.opt.timestep * env.substeps == pytest.approx(1.0 / fps, rel=1e-12)
    env.reset(seed=0)
    for step in range(1, 4):
        env.step(STAY)
        assert env.data.time == pytest.approx(step / fps, rel=1e-9)


def test_action_is_applied_as_actuator_targets() -> None:
    env = make()
    env.reset(seed=0)
    action = np.array([10.0, -50.0, 50.0, 20.0, 5.0, 60.0], dtype=np.float32)
    env.step(action)
    np.testing.assert_allclose(env.data.ctrl[:6], lerobot_to_ctrl(action))


def test_out_of_range_actions_are_clipped_like_a_servo() -> None:
    env = make()
    env.reset(seed=0)
    env.step(np.array([500.0, -500.0, 500.0, 500.0, 500.0, 900.0]))
    expected = np.where([True, False, True, True, True, True], LEROBOT_MAX, LEROBOT_MIN)
    np.testing.assert_allclose(env.data.ctrl[:6], lerobot_to_ctrl(expected))


def test_arm_holds_its_initial_pose_without_new_targets() -> None:
    # The initial ctrl equals the initial qpos, so repeating the observed position keeps the arm still.
    env = make(EnvConfig(cameras=(), joint_noise=0.0))
    obs, _ = env.reset(seed=0)
    for _ in range(30):
        obs, *_ = env.step(obs["agent_pos"])
    np.testing.assert_allclose(obs["agent_pos"][:5], HOME[:5], atol=2.0)


# ---------------------------------------------------------------- episode semantics and info


def test_success_terminates_on_the_first_step_it_holds() -> None:
    env = make()
    _, info = env.reset(seed=0)
    assert info == {"is_success": False, "stage": "", "metrics": {"success": 0.0, "stage_reached": 0.0}}
    history = []
    while True:
        _, reward, terminated, truncated, info = env.step(OPEN)
        history.append((reward, terminated, truncated, info["is_success"]))
        if terminated or truncated:
            break
    assert terminated
    assert not truncated
    assert info["is_success"] is True
    assert info["stage"] == "held"
    assert reward == 1.0
    assert all(h == (0.0, False, False, False) for h in history[:-1])
    metrics = info["metrics"]
    assert metrics["success"] == 1.0
    assert metrics["stage_reached"] == 3.0
    assert metrics["time_to_success"] == pytest.approx(env.elapsed_steps / 30)
    assert metrics["gripper_opening"] >= 90.0


def test_without_success_the_episode_is_truncated_at_the_step_limit() -> None:
    env = make(EnvConfig(cameras=(), episode_length=5))
    env.reset(seed=0)
    for step in range(1, 6):
        _, reward, terminated, truncated, info = env.step(STAY)
        assert not terminated
        assert truncated == (step == 5)
        assert reward == 0.0
        assert info["is_success"] is False
        if step < 5:
            assert "time_to_success" not in info["metrics"]
    # On truncation the time limit is reported (right-censored), so LeRobot's zero-fill cannot show 0 s.
    assert info["metrics"]["time_to_success"] == pytest.approx(5 / 30)
    assert info["metrics"]["success"] == 0.0
    assert env.elapsed_steps == 5


def test_info_metrics_are_plain_floats_lerobot_can_record() -> None:
    env = make()
    env.reset(seed=0)
    _, _, _, _, info = env.step(STAY)
    assert set(ENV_METRICS) - {"time_to_success"} <= set(info["metrics"])
    assert all(type(value) is float for value in info["metrics"].values())


def test_stage_is_the_furthest_reached_and_never_goes_back() -> None:
    env = make(
        task=ProbeTask(open_at=90.0, hold_steps=1000), config=EnvConfig(cameras=(), episode_length=100)
    )
    env.reset(seed=0)
    stages = []
    for _ in range(25):
        stages.append(env.step(OPEN)[4]["stage"])
    assert stages[-1] == "open"
    assert "opening" in stages
    _, _, _, _, info = env.step(STAY)  # closing again does not undo the stage
    assert info["stage"] == "open"
    assert info["metrics"]["stage_reached"] == 2.0
    assert env.stage == "open"


def test_step_after_the_end_or_before_reset_is_an_error() -> None:
    env = make(EnvConfig(cameras=(), episode_length=1))
    with pytest.raises(RuntimeError, match="call reset\\(\\) before the first step"):
        env.step(STAY)
    env.reset(seed=0)
    env.step(STAY)
    with pytest.raises(RuntimeError, match="the episode is over"):
        env.step(STAY)
    env.reset()
    env.step(STAY)  # a new episode can be stepped again


@pytest.mark.parametrize(
    "action", [np.zeros(5), np.zeros(7), np.zeros((2, 6)), [0, 0, 0, 0, 0, np.nan], [np.inf] * 6]
)
def test_malformed_actions_are_rejected(action: Any) -> None:
    env = make()
    env.reset(seed=0)
    with pytest.raises(ValueError, match=r"6|six|NaN|infinite"):
        env.step(action)


def test_reset_rejects_options_and_bad_seeds() -> None:
    env = make()
    env.reset(options={})  # empty options are allowed (Gymnasium's checker passes them)
    with pytest.raises(ValueError, match="takes no options"):
        env.reset(options={"init": 1})
    with pytest.raises(ValueError, match="episode seed"):
        env.reset(seed=-1)


# ---------------------------------------------------------------- determinism (state only)


def _rollout(env: BenchtopEnv, seed: int, steps: int = 20) -> list[npt.NDArray[np.float32]]:
    obs, _ = env.reset(seed=seed)
    trace = [np.concatenate([obs["agent_pos"], obs["environment_state"]])]
    actions = np.random.default_rng(1234).uniform(LEROBOT_MIN, LEROBOT_MAX, size=(steps, 6))
    for action in actions:
        obs, _, terminated, truncated, _ = env.step(action.astype(np.float32))
        trace.append(np.concatenate([obs["agent_pos"], obs["environment_state"]]))
        if terminated or truncated:
            break
    return trace


def test_same_seed_gives_bitwise_identical_episodes_across_instances() -> None:
    config = EnvConfig(cameras=(), environment_state=True)
    first = _rollout(make(config), seed=5)
    second = _rollout(make(config), seed=5)
    assert len(first) == len(second)
    for a, b in zip(first, second, strict=True):
        assert a.tobytes() == b.tobytes()


def test_reset_with_the_same_seed_repeats_the_episode_in_one_instance() -> None:
    env = make(EnvConfig(cameras=(), environment_state=True))
    first = _rollout(env, seed=9)
    _rollout(env, seed=10)  # an episode in between leaves no trace
    second = _rollout(env, seed=9)
    assert [a.tobytes() for a in first] == [b.tobytes() for b in second]


def test_different_seeds_give_different_initial_states() -> None:
    env = make(EnvConfig(cameras=(), environment_state=True))
    starts = {_rollout(env, seed=seed, steps=0)[0].tobytes() for seed in range(10)}
    assert len(starts) == 10


def test_unseeded_resets_continue_the_seeded_sequence() -> None:
    env = make(EnvConfig(cameras=(), environment_state=True))
    env.reset(seed=3)
    seeds_a = [env.reset()[0]["environment_state"].tobytes() for _ in range(3)]
    episode_seeds_a = env.episode_seed
    env.reset(seed=3)
    seeds_b = [env.reset()[0]["environment_state"].tobytes() for _ in range(3)]
    assert seeds_a == seeds_b
    assert env.episode_seed == episode_seeds_a
    assert len(set(seeds_a)) == 3


def test_an_unseeded_episode_can_be_replayed_from_its_recorded_seed() -> None:
    env = make(EnvConfig(cameras=(), environment_state=True))
    obs, _ = env.reset()
    seed = env.episode_seed
    assert seed is not None
    replay, _ = make(EnvConfig(cameras=(), environment_state=True)).reset(seed=seed)
    assert obs["environment_state"].tobytes() == replay["environment_state"].tobytes()
    assert obs["agent_pos"].tobytes() == replay["agent_pos"].tobytes()


def test_noise_and_jitter_settings_do_not_move_the_objects() -> None:
    # Each concern has its own stream: turning joint noise or camera jitter off or up leaves the cube alone.
    def cube(config: EnvConfig) -> bytes:
        return bytes(make(config).reset(seed=21)[0]["environment_state"].tobytes())

    base = cube(EnvConfig(cameras=(), environment_state=True))
    assert cube(EnvConfig(cameras=(), environment_state=True, joint_noise=0.0)) == base
    assert cube(EnvConfig(cameras=(), environment_state=True, joint_noise=10.0)) == base
    assert cube(EnvConfig(cameras=(), environment_state=True, camera_jitter_m=0.0)) == base


def test_camera_jitter_is_bounded_and_restored_every_reset() -> None:
    env = make(EnvConfig(cameras=(), camera_jitter_m=0.01))
    front = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    wrist = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    pristine = env.model.cam_pos.copy()
    positions = []
    for seed in range(20):
        env.reset(seed=seed)
        positions.append(env.model.cam_pos[front].copy())
        assert np.all(np.abs(env.model.cam_pos[front] - pristine[front]) <= 0.01)
        np.testing.assert_array_equal(env.model.cam_pos[wrist], pristine[wrist])
    assert len({p.tobytes() for p in positions}) == 20
    env.reset(seed=0)
    first = env.model.cam_pos[front].copy()
    env.reset(seed=0)
    np.testing.assert_array_equal(env.model.cam_pos[front], first)  # no accumulation across resets
    still = make(EnvConfig(cameras=(), camera_jitter_m=0.0))
    still.reset(seed=0)
    np.testing.assert_array_equal(still.model.cam_pos, pristine)


# ---------------------------------------- Gymnasium checker (the render check is in test_env_render)


@pytest.mark.filterwarnings("ignore:.*recommend using a symmetric and normalized space")
@pytest.mark.filterwarnings("ignore:.*Box observation space (minimum|maximum) value is")
def test_gymnasium_check_env_passes_state_only() -> None:
    # Unregistered (no spec), so Gymnasium skips its observation-equality asserts here; the render test
    # runs the checker on a registered env, and the determinism tests below compare bits directly.
    check_env(make(EnvConfig(cameras=(), environment_state=True)), skip_render_check=True)


# ---------------------------------------------------------------- lazy renderer and close()


def test_no_renderer_is_created_without_cameras_or_render_calls() -> None:
    env = make()
    env.reset(seed=0)
    env.step(STAY)
    assert not env._renderer.is_open


def test_render_without_render_mode_warns_and_returns_none() -> None:
    env = make()
    env.reset(seed=0)
    with pytest.warns(UserWarning, match="render_mode='rgb_array'"):
        assert env.render() is None


def test_render_needs_reset_and_a_known_camera() -> None:
    env = make(render_mode="rgb_array")
    with pytest.raises(RuntimeError, match="reset"):
        env.render()
    env.reset(seed=0)
    with pytest.raises(ValueError, match="unknown camera"):
        env.render("top")


def test_close_is_idempotent_and_safe_before_reset() -> None:
    env = make()
    env.close()
    env.close()
    for call in (lambda: env.reset(seed=0), lambda: env.step(STAY), env.render):
        with pytest.raises(RuntimeError, match="closed"):
            call()


def test_close_after_an_episode_releases_the_renderer() -> None:
    env = make()
    env.reset(seed=0)
    env.step(STAY)
    env.close()
    assert not env._renderer.is_open
    with pytest.raises(RuntimeError, match="closed"):
        env._renderer.render(env.data, "front")


# ---------------------------------------------------------------- configuration and task errors


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"cameras": ("front", "front")}, "twice"),
        ({"image_size": (128,)}, "image_size"),
        ({"image_size": (0, 128)}, "image_size"),
        ({"image_size": (128.0, 128)}, "image_size"),
        ({"fps": 0}, "fps"),
        ({"fps": True}, "fps"),
        ({"episode_length": 0}, "episode_length"),
        ({"joint_noise": -1.0}, "joint_noise"),
        ({"camera_jitter_m": float("nan")}, "camera_jitter_m"),
    ],
)
def test_env_config_rejects_bad_values(kwargs: Mapping[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        EnvConfig(**kwargs)


def test_env_rejects_unknown_cameras_render_modes_and_oversized_images() -> None:
    with pytest.raises(ValueError, match="unknown camera"):
        make(EnvConfig(cameras=("top",)))
    with pytest.raises(ValueError, match="render_mode"):
        make(render_mode="human")
    with pytest.raises(ValueError, match="offscreen buffer"):
        make(EnvConfig(image_size=(481, 640)))


class _Static(Task):
    """A task whose scene has no movable object and that misbehaves on request."""

    name = "static"
    stages = ("a", "b")
    episode_length = 10

    def __init__(self, stage: str | None = None, metrics: Mapping[str, float] | None = None) -> None:
        self._stage = stage
        self._metrics = dict(metrics or {})
        self.place: Mapping[str, ObjectPose] = {}
        self.region: Region | None = None

    def scene_spec(self) -> SceneSpec:
        marker = ObjectSpec("marker", "sphere", (0.01,), pos=(0.2, 0.0, 0.1), movable=False, collide=False)
        return SceneSpec(objects=(marker,))

    def instruction(self, rng: np.random.Generator) -> str:
        return "Look."

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        self.region = region
        return InitState(objects=self.place)

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        return TaskStatus(success=False, stage=self._stage)

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        return self._metrics


def test_environment_state_needs_a_movable_object() -> None:
    with pytest.raises(ValueError, match="has none"):
        make(EnvConfig(cameras=(), environment_state=True), task=_Static())


def test_tasks_may_only_place_movable_objects() -> None:
    task = _Static()
    task.place = {"marker": ObjectPose((0.0, 0.0, 0.1))}
    with pytest.raises(ValueError, match="not a movable or mocap object"):
        make(task=task).reset(seed=0)


def test_tasks_must_report_their_own_stages_and_metric_names() -> None:
    env = make(task=_Static(stage="c"))
    env.reset(seed=0)
    with pytest.raises(ValueError, match="not one of its stages"):
        env.step(STAY)
    env = make(task=_Static(metrics={"success": 1.0}))
    env.reset(seed=0)
    with pytest.raises(ValueError, match="must not report the environment's own"):
        env.step(STAY)


@pytest.mark.parametrize(
    ("attribute", "value", "match"),
    [
        ("name", "", "`name`"),
        ("stages", (), "`stages`"),
        ("stages", ["a"], "`stages`"),
        ("stages", ("a", "a"), "twice"),
        ("episode_length", 0, "`episode_length`"),
        ("episode_length", 1.5, "`episode_length`"),
    ],
)
def test_env_checks_the_task_class_attributes(attribute: str, value: object, match: str) -> None:
    task = _Static()
    setattr(task, attribute, value)
    with pytest.raises(ValueError, match=match):
        make(task=task)


def test_env_needs_a_task_object() -> None:
    with pytest.raises(TypeError, match="needs a benchtop_sim Task"):
        BenchtopEnv("probe")  # type: ignore[arg-type]


# ---------------------------------------------------------------- pixels through a fake renderer (no OpenGL)


class _FakeRenderer:
    """Stands in for `mujoco.Renderer`: each image encodes the camera and the simulation time."""

    instances: ClassVar[list[_FakeRenderer]] = []

    def __init__(self, model: mujoco.MjModel, height: int, width: int) -> None:
        self.model, self.height, self.width = model, height, width
        self.camera = ""
        self.time = 0.0
        self.closed = False
        _FakeRenderer.instances.append(self)

    def update_scene(self, data: mujoco.MjData, camera: str) -> None:
        self.camera, self.time = camera, float(data.time)

    def render(self) -> npt.NDArray[np.uint8]:
        value = (sum(map(ord, self.camera)) + round(self.time * 30)) % 256
        return np.full((self.height, self.width, 3), value, dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_renderer(monkeypatch: pytest.MonkeyPatch) -> type[_FakeRenderer]:
    _FakeRenderer.instances = []
    monkeypatch.setattr(mujoco, "Renderer", _FakeRenderer)
    return _FakeRenderer


def test_the_renderer_is_created_once_on_the_first_observation(fake_renderer: type[_FakeRenderer]) -> None:
    env = make(EnvConfig(image_size=(24, 32)))
    assert fake_renderer.instances == []  # constructing the env creates no GL context
    obs, _ = env.reset(seed=0)
    assert len(fake_renderer.instances) == 1
    assert (fake_renderer.instances[0].height, fake_renderer.instances[0].width) == (24, 32)
    assert set(obs["pixels"]) == {"front", "wrist"}
    assert obs["pixels"]["front"].shape == (24, 32, 3)
    assert obs["pixels"]["front"][0, 0, 0] != obs["pixels"]["wrist"][0, 0, 0]
    assert env.observation_space.contains(obs)
    next_obs, *_ = env.step(STAY)
    assert len(fake_renderer.instances) == 1
    assert not np.array_equal(next_obs["pixels"]["front"], obs["pixels"]["front"])  # a new frame per step
    env.close()
    assert fake_renderer.instances[0].closed


def test_only_the_configured_cameras_are_rendered(fake_renderer: type[_FakeRenderer]) -> None:
    env = make(EnvConfig(cameras=("wrist",)))
    obs, _ = env.reset(seed=0)
    assert set(obs["pixels"]) == {"wrist"}
    assert fake_renderer.instances[0].camera == "wrist"


def test_render_defaults_to_the_first_observed_camera(fake_renderer: type[_FakeRenderer]) -> None:
    env = make(EnvConfig(cameras=("wrist", "front")), render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    np.testing.assert_array_equal(env.render(), obs["pixels"]["wrist"])
    np.testing.assert_array_equal(env.render("front"), obs["pixels"]["front"])
    state_only = make(render_mode="rgb_array")
    state_only.reset(seed=0)
    state_only.render()
    assert fake_renderer.instances[-1].camera == "front"


def test_a_missing_gl_context_says_how_to_fix_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_gl(*args: object, **kwargs: object) -> None:
        raise mujoco.FatalError("gladLoadGL error")

    monkeypatch.setattr(mujoco, "Renderer", no_gl)
    monkeypatch.setenv("MUJOCO_GL", "glfw")
    env = make(EnvConfig(cameras=("front",)))
    with pytest.raises(RuntimeError, match=r"MUJOCO_GL=glfw.*MUJOCO_GL=egl.*benchtop doctor"):
        env.reset(seed=0)


# ---------------------------------------------------------------- regressions and integration details


class _Recorder(_Static):
    """Succeeds on the first step without naming a stage, and records the order of its hooks."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def sample_init(self, rng: np.random.Generator, region: Region) -> InitState:
        self.calls.append("sample_init")
        return super().sample_init(rng, region)

    def begin_episode(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.calls.append("begin_episode")

    def instruction(self, rng: np.random.Generator) -> str:
        self.calls.append("instruction")
        return "Look."

    def evaluate(self, model: mujoco.MjModel, data: mujoco.MjData) -> TaskStatus:
        self.calls.append("evaluate")
        return TaskStatus(success=True)

    def metrics(self, model: mujoco.MjModel, data: mujoco.MjData) -> Mapping[str, float]:
        self.calls.append("metrics")
        return {}


def test_success_without_a_stage_still_reaches_the_last_stage() -> None:
    # Regression (S06 review): TaskStatus(success=True) with stage=None used to report stage "".
    env = make(task=_Recorder())
    env.reset(seed=0)
    _, _, terminated, _, info = env.step(STAY)
    assert terminated
    assert info["stage"] == _Static.stages[-1]
    assert info["metrics"]["stage_reached"] == len(_Static.stages)


def test_task_hooks_are_called_in_the_documented_order() -> None:
    task = _Recorder()
    env = make(task=task)
    task.calls.clear()  # construction asks for a default instruction
    env.reset(seed=0)
    env.step(STAY)
    assert task.calls == ["sample_init", "begin_episode", "instruction", "evaluate", "metrics"]


def test_sync_vector_env_aggregates_stage_and_metrics() -> None:
    # Gymnasium's vector envs (and LeRobot's eval on top of them) stack every info key per sub-env.
    vector = gym.vector.SyncVectorEnv([make, make])
    try:
        vector.reset(seed=[0, 1])
        _, _, _, _, info = vector.step(np.stack([OPEN, STAY]))
        assert info["stage"].dtype == object
        assert info["is_success"].shape == (2,)
        assert info["metrics"]["success"].shape == (2,)
        for _ in range(10):
            _, _, terminated, _, info = vector.step(np.stack([OPEN, STAY]))
            if terminated[0]:
                break
        assert terminated[0]
        assert not terminated[1]
        assert info["metrics"]["_time_to_success"].tolist() == [True, False]
        assert info["stage"][0] == "held"
    finally:
        vector.close()


def test_numpy_scalars_are_accepted_and_stored_as_python_numbers() -> None:
    numpy_values: dict[str, Any] = {
        "image_size": (np.int64(64), np.int32(48)),
        "fps": np.int64(30),
        "episode_length": np.int16(9),
    }
    config = EnvConfig(cameras=(), **numpy_values)
    assert config.image_size == (64, 48)
    assert type(config.fps) is int
    assert type(config.episode_length) is int
    assert make(config)._max_episode_steps == 9
    with pytest.raises(ValueError, match="joint_noise"):
        EnvConfig(joint_noise=True)


def test_an_env_pickles_after_rendering_and_renders_again(fake_renderer: type[_FakeRenderer]) -> None:
    env = make(EnvConfig(cameras=("front",)))
    obs, _ = env.reset(seed=0)
    clone = pickle.loads(pickle.dumps(env))  # noqa: S301 (our own object)
    assert not clone._renderer.is_open
    again, _ = clone.reset(seed=0)
    np.testing.assert_array_equal(again["pixels"]["front"], obs["pixels"]["front"])


@pytest.mark.parametrize("region", ["in_distribution", "extrapolation"])
def test_the_configured_region_reaches_sample_init(region: Region) -> None:
    task = _Static()
    make(EnvConfig(cameras=(), region=region), task=task).reset(seed=0)
    assert task.region == region


def test_unknown_region_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown `region`"):
        EnvConfig(region="nowhere")  # type: ignore[arg-type]


class _Mocap(_Static):
    """A scene with a mocap marker and a movable cube, to check placement and `environment_state`."""

    def scene_spec(self) -> SceneSpec:
        marker = ObjectSpec(
            "marker", "sphere", (0.01,), pos=(0.2, 0.0, 0.1), movable=False, collide=False, mocap=True
        )
        return SceneSpec(objects=(marker, PROBE_CUBE))


def test_tasks_place_mocap_objects_and_environment_state_reports_them() -> None:
    task = _Mocap()
    task.place = {"marker": ObjectPose((0.21, -0.05, 0.12), (0.0, 1.0, 0.0, 0.0))}
    env = make(EnvConfig(cameras=(), environment_state=True), task=task)
    obs, _ = env.reset(seed=0)
    assert obs["environment_state"].shape == (14,)
    np.testing.assert_allclose(
        obs["environment_state"][:7], [0.21, -0.05, 0.12, 0.0, 1.0, 0.0, 0.0], atol=1e-6
    )
    np.testing.assert_allclose(obs["environment_state"][7:10], PROBE_CUBE.pos, atol=1e-6)
    # Physics never moves a mocap body: it stays put while the cube settles under gravity.
    for _ in range(5):
        obs, *_ = env.step(np.asarray(HOME, dtype=np.float32))
    np.testing.assert_allclose(obs["environment_state"][:3], [0.21, -0.05, 0.12], atol=1e-7)
    # The next reset starts from the ObjectSpec pose again when the task does not place the marker.
    task.place = {}
    obs, _ = env.reset(seed=1)
    np.testing.assert_allclose(obs["environment_state"][:3], [0.2, 0.0, 0.1], atol=1e-7)


def test_cameras_given_as_a_string_are_refused_plainly() -> None:
    # Regression: tuple("front") split the name into letters: "unknown camera(s) ['f', 'r', ...]".
    with pytest.raises(ValueError, match=r"tuple of camera names, such as \('front',\)"):
        EnvConfig(cameras="front")  # type: ignore[arg-type]
