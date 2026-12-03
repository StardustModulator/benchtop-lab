# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Broken datasets on purpose: plant known problems in a clean synthetic dataset (ADR-041).

Each `Problem` is one mistake people make when they record robot data (a joint recalibrated, frames dropped,
the gripper's units flipped, ...), planted so that the dataset doctor reports it and nothing else: exactly
its intended check finds it, with its intended severity, naming exactly the planted episodes (dataset-wide
problems name none). Tests pin that contract for every problem, so the fixtures double as the doctor's
regression suite, and lessons (P2's planted problems, P7's debugging clinic) reuse them.

```python
from benchtop_data import diagnose
from benchtop_data.broken import broken_dataset

broken = broken_dataset("idle-start", "gripper-chatter", seed=3)
report = diagnose(broken.dataset, config=broken.config)
print([(p.problem.check_id, p.episodes) for p in broken.planted])  # what was planted, and where
```

Everything is drawn from generators seeded from `seed`, so the same names and seed give the same dataset.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from benchtop_core.compat import FeatureSpec
from benchtop_data.checks.calibration import fingerprint
from benchtop_data.config import CoverageConfig, DoctorConfig
from benchtop_data.coverage import Rectangle
from benchtop_data.dataset import ACTION, ENVIRONMENT_STATE, STATE, DoctorDataset, EpisodeData
from benchtop_data.scoring import Severity
from benchtop_data.stats import dataset_stats
from benchtop_data.synthetic import SUCCESS, synthetic_dataset
from benchtop_data.synthetic_video import FRONT, CameraPose, attach_tracks, film_episode, frozen, with_gain
from benchtop_data.vision import measure_frames

__all__ = [
    "PROBLEMS",
    "WORKSPACE",
    "BrokenDataset",
    "Need",
    "Planted",
    "Problem",
    "broken_dataset",
]

type FloatArray = npt.NDArray[np.float64]
type UInt8Array = npt.NDArray[np.uint8]
type Need = Literal["positions", "video", "reference"]
"""What a problem needs besides state, action, success labels and statistics (which every dataset has)."""

WORKSPACE: Final = Rectangle(x=(0.15, 0.30), y=(-0.12, 0.12))
"""Where the synthetic cube starts (metres, arm frame) when a problem needs object positions (D11)."""

_LAG: Final = 2
_FPS: Final = 30.0


@dataclass(slots=True)
class _Draft:
    """A dataset being broken: its episodes by position, and its camera frames once filmed."""

    dataset: DoctorDataset
    rng: np.random.Generator
    frames: list[list[UInt8Array]] = field(default_factory=list)
    refilmed: set[int] = field(default_factory=set)
    stale_stats: bool = False

    def episode(self, position: int) -> EpisodeData:
        return self.dataset.episodes[position]

    def put(self, position: int, episode: EpisodeData) -> None:
        episodes = list(self.dataset.episodes)
        episodes[position] = episode
        self.dataset = replace(self.dataset, episodes=tuple(episodes))

    def columns(self, position: int, **values: FloatArray) -> None:
        episode = self.episode(position)
        self.put(position, replace(episode, values=MappingProxyType({**episode.values, **values})))

    def resize(self, position: int, rows: npt.NDArray[np.intp]) -> None:
        """Keep (or repeat) these rows of an episode, restamped at the frame rate; success stays last."""
        episode = self.episode(position)
        values = {name: array[rows] for name, array in episode.values.items()}
        if SUCCESS in values:
            values[SUCCESS] = np.zeros_like(values[SUCCESS])
            values[SUCCESS][-1] = 1.0
        frames = len(rows)
        self.put(
            position,
            replace(
                episode,
                declared_length=frames,
                timestamp=np.arange(frames, dtype=np.float32).astype(np.float64) / self.dataset.fps,
                frame_index=np.arange(frames, dtype=np.int64),
                values=MappingProxyType(values),
            ),
        )


type _Plant = Callable[[_Draft, tuple[int, ...]], None]


@dataclass(frozen=True, slots=True)
class Problem:
    """One kind of mistake that can be planted.

    Attributes:
        name: Identifier, e.g. `idle-start`.
        check_id: The check that must find it, e.g. `D4`.
        severity: The severity of the finding it must cause.
        summary: What was done to the data, in one sentence.
        episodes: How many episodes it is planted in; `0` for a problem of the whole dataset (the finding
            then names no episodes, or every episode when the check reports a habit episode by episode).
        needs: What the clean dataset must carry for the check to run (object positions, camera frames, a
            calibration reference).
        names_every_episode: Whether the finding lists every episode (a dataset-wide habit) instead of none.
    """

    name: str
    check_id: str
    severity: Severity
    summary: str
    episodes: int
    needs: frozenset[Need]
    plant: _Plant = field(repr=False, compare=False)
    names_every_episode: bool = False

    @property
    def video(self) -> bool:
        """Whether it is planted in the camera frames (after filming) rather than in the joint data."""
        return "video" in self.needs

    @property
    def writable(self) -> bool:
        """Whether `benchtop_data.writer.write_dataset` can store it in a LeRobot dataset folder.

        Camera problems cannot (the writer stores no videos), nor dropped frames (LeRobot's writer stamps
        frame *k* at *k* / fps, which closes the gap).
        """
        return not self.video and self.name != "dropped-frames"


@dataclass(frozen=True, slots=True)
class Planted:
    """A problem as planted in one dataset.

    Attributes:
        problem: Which problem.
        episodes: The episode indices the finding must name, ascending: the episodes it was planted in, every
            episode for a habit the check reports episode by episode, none for a dataset-wide problem.
    """

    problem: Problem
    episodes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BrokenDataset:
    """A synthetic dataset with known problems planted in it.

    Attributes:
        dataset: The dataset.
        planted: What was planted, in the order asked for.
        config: The doctor settings to check it with (the default thresholds; the cube's start area when
            the dataset has object positions).
        seed: The seed it was built from.
    """

    dataset: DoctorDataset
    planted: tuple[Planted, ...]
    config: DoctorConfig
    seed: int


# ---------------------------------------------------------------------------------------------- planting


def _renamed_joints(draft: _Draft, _: tuple[int, ...]) -> None:
    names = tuple(f"joint_{k}" for k in range(6))
    features = dict(draft.dataset.features)
    for key in (STATE, ACTION):
        features[key] = replace(features[key], names=names)
    draft.dataset = replace(draft.dataset, features=MappingProxyType(features))


def _wrong_fps(draft: _Draft, _: tuple[int, ...]) -> None:
    draft.dataset = replace(draft.dataset, fps=draft.dataset.fps * 2)


def _dropped_frames(draft: _Draft, positions: tuple[int, ...]) -> None:
    for position in positions:
        episode = draft.episode(position)
        stamps = np.asarray(episode.timestamp, np.float64).copy()
        start = episode.length // 2
        stamps[start:] += 6 / draft.dataset.fps  # six frames missing halfway
        draft.put(position, replace(episode, timestamp=stamps))


def _abandoned(draft: _Draft, positions: tuple[int, ...]) -> None:
    for position in positions:
        draft.resize(position, np.arange(round(0.6 * draft.dataset.fps)))


def _idle_start(draft: _Draft, positions: tuple[int, ...]) -> None:
    # The operator started recording a second early; the episode timer then cut the end off (same length).
    for position in positions:
        length = draft.episode(position).length
        wait = round(1.0 * draft.dataset.fps)
        draft.resize(position, np.concatenate([np.zeros(wait, np.intp), np.arange(length - wait)]))


def _flip_gripper(draft: _Draft, _: tuple[int, ...]) -> None:
    for position in range(len(draft.dataset.episodes)):
        episode = draft.episode(position)
        flipped = {}
        for name in (STATE, ACTION):
            values = episode.values[name].copy()
            values[:, 5] = 100.0 - values[:, 5]
            flipped[name] = values
        draft.columns(position, **flipped)


def _lagging_actions(draft: _Draft, _: tuple[int, ...]) -> None:
    shift = 6  # the action recorded 6 frames late: it now trails the state by 4 frames
    for position in range(len(draft.dataset.episodes)):
        action = draft.episode(position).values[ACTION]
        late = np.concatenate([np.repeat(action[:1], shift, axis=0), action[:-shift]])
        draft.columns(position, **{ACTION: late})


def _jitter(draft: _Draft, positions: tuple[int, ...]) -> None:
    for position in positions:
        clean = draft.episode(position).values[ACTION]
        shaky = clean.copy()
        shaky[:, :5] += draft.rng.normal(0.0, 1.0, (len(clean), 5))  # a shaky hand on the leader arm
        # never past where the clean episode went, so no joint leaves its range because of the shaking
        shaky[:, :5] = np.clip(shaky[:, :5], clean[:, :5].min(axis=0), clean[:, :5].max(axis=0))
        draft.columns(position, **{ACTION: shaky})


def _gripper_chatter(draft: _Draft, positions: tuple[int, ...]) -> None:
    for position in positions:
        episode = draft.episode(position)
        action, state = episode.values[ACTION].copy(), episode.values[STATE].copy()
        start = len(action) // 2
        span = np.arange(start, min(start + round(draft.dataset.fps), len(action)))
        square = np.where((span - start) // 3 % 2 == 0, 30.0, 0.0)  # open and close every 0.1 s
        action[span, 5] = square
        state[span, 5] = np.maximum(square, 25.0) + 0.05
        draft.columns(position, **{ACTION: action, STATE: state})


def _failed(draft: _Draft, positions: tuple[int, ...]) -> None:
    for position in positions:
        labels = draft.episode(position).values[SUCCESS]
        draft.columns(position, **{SUCCESS: np.zeros_like(labels)})


def _two_strategies(draft: _Draft, positions: tuple[int, ...]) -> None:
    # Every reach goes round an obstacle: most on one side, the planted episodes on the other (D10).
    for position in range(len(draft.dataset.episodes)):
        episode = draft.episode(position)
        reach = round(0.45 * episode.length)
        swing = np.zeros(episode.length)
        side = 1.0 if position in positions else -1.0
        swing[:reach] = side * 60.0 * np.sin(np.linspace(0.0, np.pi, reach)) ** 2
        action, state = episode.values[ACTION].copy(), episode.values[STATE].copy()
        action[:, 0] += swing
        state[:, 0] += np.concatenate([np.zeros(_LAG), swing[:-_LAG]])  # the state follows 2 frames later
        draft.columns(position, **{ACTION: action, STATE: state})


def _same_place(draft: _Draft, _: tuple[int, ...]) -> None:
    centre = np.array([np.mean(WORKSPACE.x), np.mean(WORKSPACE.y)])
    for position in range(len(draft.dataset.episodes)):
        places = draft.episode(position).values[ENVIRONMENT_STATE].copy()
        places[:, :2] = centre + draft.rng.normal(0.0, 0.0005, 2)
        draft.columns(position, **{ENVIRONMENT_STATE: places})


def _same_start_pose(draft: _Draft, _: tuple[int, ...]) -> None:
    # Every episode starts exactly at the home pose; the correction fades out over the first second, so the
    # rest of each reach (and where it ends) is unchanged.
    for position in range(len(draft.dataset.episodes)):
        episode = draft.episode(position)
        fade = np.clip(1.0 - np.arange(episode.length) / draft.dataset.fps, 0.0, 1.0)[:, None]
        offset = np.asarray(_HOME_ARM) - episode.values[ACTION][0, :5]
        moved = {}
        for name in (STATE, ACTION):
            values = episode.values[name].copy()
            values[:, :5] += fade * offset
            moved[name] = values
        draft.columns(position, **moved)


def _camera_moved(draft: _Draft, positions: tuple[int, ...]) -> None:
    for position in positions:
        draft.frames[position] = film_episode(
            draft.dataset, position, pose=CameraPose(shift_x=0.04), seed=_FILM_SEED
        )
        draft.refilmed.add(position)


def _exposure(draft: _Draft, positions: tuple[int, ...]) -> None:
    for position in positions:
        draft.frames[position] = with_gain(draft.frames[position], [1.6] * len(draft.frames[position]))
        draft.refilmed.add(position)


def _frozen(draft: _Draft, positions: tuple[int, ...]) -> None:
    for position in positions:
        start = len(draft.frames[position]) // 3
        draft.frames[position] = frozen(draft.frames[position], start, start + 15)  # stalled for 0.5 s
        draft.refilmed.add(position)


def _stale_stats(draft: _Draft, _: tuple[int, ...]) -> None:
    draft.stale_stats = True


def _recalibrated(draft: _Draft, _: tuple[int, ...]) -> None:
    offset = np.array([0.0, 0.0, 0.0, 12.0, 0.0, 0.0])  # wrist_flex reads 12 degrees off
    for position in range(len(draft.dataset.episodes)):
        episode = draft.episode(position)
        draft.columns(position, **{name: episode.values[name] + offset for name in (STATE, ACTION)})


_HOME_ARM: Final = (0.0, -60.0, 60.0, 35.0, 0.0)
_FILM_SEED: Final = 5


def _problem(
    name: str,
    check_id: str,
    severity: Severity,
    summary: str,
    plant: _Plant,
    *,
    episodes: int = 0,
    needs: Sequence[Need] = (),
    every: bool = False,
) -> Problem:
    return Problem(name, check_id, severity, summary, episodes, frozenset(needs), plant, every)


_W, _E = Severity.WARNING, Severity.ERROR

PROBLEMS: Final[Mapping[str, Problem]] = MappingProxyType(
    {
        p.name: p
        for p in (
            _problem(
                "renamed-joints",
                "D1",
                _E,
                "The joint names were replaced by joint_0 … joint_5.",
                _renamed_joints,
            ),
            _problem(
                "wrong-fps", "D2", _E, "meta/info.json says 60 fps; the frames are 30 fps apart.", _wrong_fps
            ),
            _problem(
                "dropped-frames",
                "D2",
                _W,
                "Six frames went missing halfway through.",
                _dropped_frames,
                episodes=1,
            ),
            _problem("abandoned-episode", "D3", _W, "Recording stopped after 0.6 s.", _abandoned, episodes=1),
            _problem("idle-start", "D4", _W, "The arm waits 1 s before it moves.", _idle_start, episodes=3),
            _problem(
                "flipped-gripper",
                "D5",
                _W,
                "The gripper reads 100 when closed and 0 when open.",
                _flip_gripper,
                every=True,
            ),
            _problem(
                "lagging-actions",
                "D6",
                _W,
                "Every action was logged 6 frames late.",
                _lagging_actions,
                every=True,
            ),
            _problem(
                "jittery-actions",
                "D7",
                _W,
                "The commands shake by about 1° from frame to frame.",
                _jitter,
                episodes=1,
            ),
            _problem(
                "gripper-chatter",
                "D8",
                _W,
                "The gripper opens and closes every 0.1 s for a second.",
                _gripper_chatter,
                episodes=1,
            ),
            _problem("failed-episodes", "D9", _W, "Episodes that failed were kept.", _failed, episodes=2),
            _problem(
                "mixed-strategies",
                "D10",
                _W,
                "Most reaches swing 60° round one side, a few round the other.",
                _two_strategies,
                episodes=5,
            ),
            _problem(
                "same-place",
                "D11",
                _W,
                "The cube starts in the same spot every time.",
                _same_place,
                needs=("positions",),
            ),
            _problem(
                "same-start-pose",
                "D12",
                _W,
                "Every episode starts from exactly the same pose.",
                _same_start_pose,
            ),
            _problem(
                "camera-moved",
                "D13",
                _W,
                "The front camera was knocked sideways.",
                _camera_moved,
                episodes=2,
                needs=("video",),
            ),
            _problem(
                "exposure-jump",
                "D14",
                _W,
                "The front camera's exposure jumped up.",
                _exposure,
                episodes=1,
                needs=("video",),
            ),
            _problem(
                "frozen-frames",
                "D15",
                _W,
                "The front camera stalled for half a second.",
                _frozen,
                episodes=1,
                needs=("video",),
            ),
            _problem(
                "stale-stats",
                "D16",
                _W,
                "meta/stats.json was computed before the data changed.",
                _stale_stats,
            ),
            _problem(
                "recalibrated-arm",
                "D17",
                _W,
                "The wrist was recalibrated: it reads 12° off.",
                _recalibrated,
                needs=("reference",),
                every=True,
            ),
        )
    }
)
"""Every problem that can be planted, by name, in check order."""

_ALONE: Final[Mapping[str, str]] = MappingProxyType(
    {
        "renamed-joints": "stops most other checks from running",
        "wrong-fps": "changes what every timing-based check measures",
    }
)
"""Problems that cannot be combined with others, and why."""

_RESHAPING: Final = ("abandoned-episode", "idle-start")
"""Problems that cut or pad an episode, so a check of a habit (D5, D6, D17) may not judge it there."""

_STAGES: Final = (
    # what the arm did, then which frames were kept, then what the metadata says
    "mixed-strategies", "same-start-pose", "flipped-gripper", "recalibrated-arm", "jittery-actions",
    "gripper-chatter", "failed-episodes", "same-place",
    "lagging-actions", "abandoned-episode", "idle-start", "dropped-frames",
    "renamed-joints", "wrong-fps", "stale-stats", "camera-moved", "exposure-jump", "frozen-frames",
)  # fmt: skip


# ---------------------------------------------------------------------------------------------- building


def broken_dataset(
    *names: str,
    n_episodes: int = 20,
    seed: int = 0,
    needs: Sequence[Need] = (),
) -> BrokenDataset:
    """Build a clean synthetic SO-101 dataset and plant problems in it.

    Each problem goes into its own episodes (drawn from the seed), so several problems never touch the same
    episode, and the doctor reports each with its own check. With no names, the dataset is clean: every check
    that runs passes.

    Args:
        *names: Problems to plant (keys of `PROBLEMS`), at most one per check.
        n_episodes: Episodes in the dataset (at least 10, and at least twice the episodes the problems use).
        seed: Seed of every random draw; the same names and seed give the same dataset.
        needs: Extra things the dataset should carry even without a problem that needs them, e.g. camera
            frames (`"video"`) for a clean counterpart of a vision problem.

    Returns:
        The dataset, what was planted, and the doctor settings to check it with.

    Raises:
        ValueError: If a name is unknown or repeated, two problems belong to the same check,
            `renamed-joints` or `wrong-fps` is combined with another problem (they change what other
            checks see), or
            there are too few episodes.
    """
    problems = _validated(names, n_episodes)
    wanted: set[Need] = set(needs).union(*(p.needs for p in problems))
    pick = np.random.default_rng([seed, 35])
    dataset = synthetic_dataset(n_episodes, seed=seed, success_labels=True)
    if "video" in wanted:
        dataset = _swept(dataset)
    if "positions" in wanted:
        dataset = _with_positions(dataset, np.random.default_rng([seed, 37]))
    reference = fingerprint(dataset) if "reference" in wanted else None
    draft = _Draft(dataset, np.random.default_rng([seed, 38]))
    pool = list(range(n_episodes))
    planted: list[Planted] = []
    chosen: dict[str, tuple[int, ...]] = {}
    for problem in problems:
        positions = tuple(sorted(int(k) for k in pick.choice(pool, size=problem.episodes, replace=False)))
        pool = [k for k in pool if k not in positions]
        chosen[problem.name] = positions
    for problem in problems:
        positions = chosen[problem.name]
        named = tuple(range(n_episodes)) if problem.names_every_episode else positions
        planted.append(Planted(problem, tuple(dataset.episodes[k].index for k in named)))
    for problem in sorted(problems, key=lambda p: _STAGES.index(p.name)):
        if not problem.video:
            problem.plant(draft, chosen[problem.name])
    draft.dataset = _restat(draft.dataset, stale=draft.stale_stats)
    if "video" in wanted:
        draft.frames = [film_episode(draft.dataset, k, seed=_FILM_SEED) for k in range(n_episodes)]
        for problem in problems:
            if problem.video:
                problem.plant(draft, chosen[problem.name])
        tracks = {k: {FRONT: measure_frames(frames)} for k, frames in enumerate(draft.frames)}
        draft.dataset = attach_tracks(draft.dataset, tracks)
    label = f"synthetic://so101-pick?seed={seed}" + (f"&broken={','.join(names)}" if names else "")
    final = replace(
        draft.dataset,
        source=label,
        path=label,
        declared_frames=sum(episode.length for episode in draft.dataset.episodes),
        calibration_reference=reference,
    )
    config = (
        DoctorConfig(coverage=CoverageConfig(area=WORKSPACE)) if "positions" in wanted else DoctorConfig()
    )
    return BrokenDataset(dataset=final, planted=tuple(planted), config=config, seed=seed)


def _validated(names: Sequence[str], n_episodes: int) -> list[Problem]:
    unknown = [name for name in names if name not in PROBLEMS]
    if unknown:
        raise ValueError(f"unknown problem {unknown[0]!r}; choose from: {', '.join(PROBLEMS)}")
    if len(set(names)) != len(names):
        raise ValueError("each problem can be planted once")
    problems = [PROBLEMS[name] for name in names]
    checks = [p.check_id for p in problems]
    clash = next((c for c in checks if checks.count(c) > 1), None)
    if clash is not None:
        both = [p.name for p in problems if p.check_id == clash]
        raise ValueError(f"{' and '.join(both)} are both found by {clash}; plant one problem per check")
    alone = next((name for name in names if name in _ALONE), None)
    if alone is not None and len(names) > 1:
        raise ValueError(f"{alone} {_ALONE[alone]}; plant it on its own")
    habit = next((p.name for p in problems if p.names_every_episode), None)
    reshaping = next((name for name in names if name in _RESHAPING), None)
    if habit is not None and reshaping is not None:
        raise ValueError(
            f"{habit} is reported in every episode, but {reshaping} leaves some too short or too still to "
            "judge; plant them separately"
        )
    if "mixed-strategies" in names and any(p.video for p in problems):
        raise ValueError(
            "mixed-strategies cannot be combined with camera problems: filmed datasets sweep the arm, which "
            "hides the two routes"
        )
    used = sum(p.episodes for p in problems)
    if n_episodes < max(10, 2 * used):
        raise ValueError(
            f"{n_episodes} episodes are too few: use at least {max(10, 2 * used)}, "
            "so most episodes stay clean"
        )
    return problems


def _swept(dataset: DoctorDataset) -> DoctorDataset:
    """Sweep the shoulder 25° back and forth every 2 s, so the arm moves visibly in most frames (D13–D15).

    The plain pick moves about 0.3° a frame: filmed, consecutive pictures barely differ, which D15 cannot
    tell from a stalled camera. The state follows the command 2 frames later, as everywhere else.
    """
    episodes = []
    for episode in dataset.episodes:
        seconds = np.arange(episode.length) / dataset.fps
        sweep = 25.0 * np.sin(2 * np.pi * seconds / 2.0)
        values = dict(episode.values)
        action, state = values[ACTION].copy(), values[STATE].copy()
        action[:, 0] += sweep
        state[:, 0] += np.concatenate([np.zeros(_LAG), sweep[:-_LAG]])
        values[ACTION], values[STATE] = action, state
        episodes.append(replace(episode, values=MappingProxyType(values)))
    return replace(dataset, episodes=tuple(episodes))


def _with_positions(dataset: DoctorDataset, rng: np.random.Generator) -> DoctorDataset:
    """Add `observation.environment_state` with the cube's start position, spread evenly over `WORKSPACE`."""
    starts = np.column_stack(
        [rng.uniform(*WORKSPACE.x, len(dataset.episodes)), rng.uniform(*WORKSPACE.y, len(dataset.episodes))]
    )
    episodes = []
    for episode, (x, y) in zip(dataset.episodes, starts, strict=True):
        places = np.tile([x, y, 0.0125], (episode.length, 1))
        episodes.append(
            replace(episode, values=MappingProxyType({**episode.values, ENVIRONMENT_STATE: places}))
        )
    features = {
        **dataset.features,
        ENVIRONMENT_STATE: FeatureSpec(dtype="float32", shape=(3,), names=("cube.x", "cube.y", "cube.z")),
    }
    return replace(dataset, episodes=tuple(episodes), features=MappingProxyType(features))


def _restat(dataset: DoctorDataset, *, stale: bool) -> DoctorDataset:
    """Attach statistics of the data, or (stale) of only its first half, as if the rest came later (D16)."""
    names = tuple(name for name in (STATE, ACTION, ENVIRONMENT_STATE) if name in dataset.features)
    source = replace(dataset, episodes=dataset.episodes[: len(dataset.episodes) // 2]) if stale else dataset
    computed = dataset_stats(source, names)
    return replace(dataset, stats=MappingProxyType({k: MappingProxyType(v) for k, v in computed.items()}))
