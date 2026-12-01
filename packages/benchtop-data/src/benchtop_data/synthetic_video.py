# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Synthetic camera videos for testing the vision checks (D13–D15) without decoding real video.

A seeded procedural scene (a textured table: rectangles of many shades on a soft gradient) is filmed by a
static camera whose pose can be nudged per episode, while a two-segment "arm" driven by the episode's
`observation.state` (shoulder pan, shoulder lift, elbow and wrist flex) moves across it. Sensor noise is added
per frame. Tests break the frames with the helpers here (`with_gain`, `blurred`, `frozen`) and attach the
measurements with `attach_frames`; `with_cameras` films every episode of a dataset, and `reference_film`
is the shared clean film the tests start from.
"""

import functools
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

import numpy as np
import numpy.typing as npt

from benchtop_core.compat import FeatureSpec
from benchtop_data.dataset import STATE, DoctorDataset
from benchtop_data.synthetic import replace_episode, synthetic_dataset
from benchtop_data.vision import CameraTrack, measure_frames

__all__ = [
    "FRONT",
    "CameraPose",
    "Filmed",
    "Scene",
    "attach_frames",
    "attach_tracks",
    "blurred",
    "film_dataset",
    "film_episode",
    "film_wrist",
    "frozen",
    "reference_film",
    "with_cameras",
    "with_gain",
    "with_sweep",
]

type UInt8Array = npt.NDArray[np.uint8]
type FloatArray = npt.NDArray[np.float64]

FRONT: Final = "observation.images.front"
"""LeRobot's name for the SO-101's front camera."""

_RECTANGLES: Final = 60
_ARM_SHADE: Final = 35.0
_ARM_WIDTH: Final = 0.035  # of the image width
_UPPER: Final = 0.32
_LOWER: Final = 0.26
_HAND: Final = 0.08


@dataclass(frozen=True, slots=True)
class CameraPose:
    """How far the camera has moved from where it was mounted.

    Attributes:
        shift_x: Image shift to the right, as a fraction of the image width.
        shift_y: Image shift downwards, as a fraction of the image width.
        rotation_deg: Image rotation about its centre, in degrees.
        zoom: Image zoom factor about its centre.
    """

    shift_x: float = 0.0
    shift_y: float = 0.0
    rotation_deg: float = 0.0
    zoom: float = 1.0


@dataclass(frozen=True, slots=True)
class Scene:
    """A seeded table top, filmed at `height` × `width` pixels.

    Attributes:
        seed: Seed of the layout.
        height: Image height in pixels.
        width: Image width in pixels.
        noise: Standard deviation of the per-pixel sensor noise, in luma levels.
    """

    seed: int = 0
    height: int = 120
    width: int = 160
    noise: float = 2.0

    def _layout(self) -> tuple[FloatArray, FloatArray]:
        rng = np.random.default_rng([self.seed, 7])
        boxes = rng.uniform(0.0, 1.0, (_RECTANGLES, 4))
        boxes[:, 2:] = 0.03 + 0.12 * boxes[:, 2:]  # half sizes, as a fraction of the width
        shades = rng.uniform(40.0, 215.0, _RECTANGLES)
        return boxes, shades

    def render(self, state: FloatArray, pose: CameraPose, rng: np.random.Generator) -> UInt8Array:
        """Film one frame of the arm at joint positions `state` (degrees) from a camera at `pose`.

        Args:
            state: One row of `observation.state` (SO-101 order, degrees): the pan turns the arm, the lift
                stretches its upper segment (seen from above), the elbow and wrist flex bend the others.
            pose: Where the camera is.
            rng: Source of the sensor noise.

        Returns:
            An RGB `uint8` frame.
        """
        world_x, world_y = self._world(pose)
        boxes, shades = self._layout()
        image = 120.0 + 40.0 * (world_x - 0.5) + 25.0 * (world_y - 0.375)
        aspect = self.height / self.width
        for (cx, cy, hx, hy), shade in zip(boxes, shades, strict=True):
            inside = (np.abs(world_x - cx) <= hx) & (np.abs(world_y - cy * aspect) <= hy * 0.75)
            image = np.where(inside, shade, image)
        points = self.arm(state)
        for start, stop in itertools.pairwise(points):
            image = np.where(_near(world_x, world_y, start, stop) <= _ARM_WIDTH / 2, _ARM_SHADE, image)
        image = image + rng.normal(0.0, self.noise, image.shape)
        luma = np.clip(np.rint(image), 0, 255).astype(np.uint8)
        return np.repeat(luma[:, :, None], 3, axis=2)

    def arm(self, state: FloatArray) -> list[FloatArray]:
        """The arm's base, elbow, wrist and hand points on the table (fractions of the width), from above."""
        base = np.array([0.5, self.height / self.width * 0.95])
        pan = np.radians(90.0 + float(state[0]))
        elbow = pan + np.radians(float(state[2]) - 60.0)
        wrist = elbow + np.radians(float(state[3]) - 35.0)
        upper = _UPPER * (1.0 + (float(state[1]) + 60.0) / 90.0)
        joint = base + upper * np.array([np.cos(pan), -np.sin(pan)])
        tip = joint + _LOWER * np.array([np.cos(elbow), -np.sin(elbow)])
        return [base, joint, tip, tip + _HAND * np.array([np.cos(wrist), -np.sin(wrist)])]

    def _world(self, pose: CameraPose) -> tuple[FloatArray, FloatArray]:
        """Table coordinates (fractions of the width) seen by each pixel of a camera at `pose`."""
        ys, xs = np.mgrid[0 : self.height, 0 : self.width].astype(np.float64)
        centre = complex((self.width - 1) / 2, (self.height - 1) / 2)
        pixels = xs + 1j * ys
        a = pose.zoom * np.exp(1j * np.radians(pose.rotation_deg))
        shift = complex(pose.shift_x, pose.shift_y) * self.width
        world = (pixels - centre - shift) / a + centre  # invert: pixel = a·(world − centre) + centre + shift
        return world.real / self.width, world.imag / self.width


def _near(x: FloatArray, y: FloatArray, start: FloatArray, stop: FloatArray) -> FloatArray:
    """Distance of each point to the segment from `start` to `stop`."""
    direction = stop - start
    length = float(direction @ direction) or 1.0
    t = np.clip(((x - start[0]) * direction[0] + (y - start[1]) * direction[1]) / length, 0.0, 1.0)
    return np.asarray(np.hypot(x - start[0] - t * direction[0], y - start[1] - t * direction[1]), np.float64)


def film_episode(
    dataset: DoctorDataset,
    position: int,
    *,
    scene: Scene | None = None,
    pose: CameraPose | None = None,
    seed: int = 0,
) -> list[UInt8Array]:
    """Film one episode: one frame per row of its `observation.state`.

    Args:
        dataset: The dataset (it must have `observation.state`).
        position: Position of the episode in `dataset.episodes`.
        scene: The table (default `Scene()`).
        pose: Where the camera is (default: where it was mounted).
        seed: Seed of the sensor noise (combined with the episode index).

    Returns:
        The frames, RGB `uint8`.
    """
    episode = dataset.episodes[position]
    state = episode.get(STATE)
    if state is None:
        raise ValueError(f"episode {episode.index} has no {STATE} to film")
    rng = np.random.default_rng([seed, episode.index])
    chosen, where = scene or Scene(), pose or CameraPose()
    return [chosen.render(row, where, rng) for row in state]


def with_sweep(
    dataset: DoctorDataset, *, amplitude_deg: float = 25.0, period_s: float = 2.0
) -> DoctorDataset:
    """Add a shoulder-pan sweep to every episode's state: a teleoperated arm moving clearly in most frames.

    The plain synthetic pick moves about 0.3° per frame, below what D15 counts as moving (1° per frame).
    Episode *k*'s sweep starts at phase *k* radians, so episodes differ.

    Args:
        dataset: The dataset (it must have `observation.state`).
        amplitude_deg: Amplitude of the pan sweep, in degrees.
        period_s: Period of the sweep, in seconds.

    Returns:
        The new dataset; the original is unchanged.
    """
    for position, episode in enumerate(dataset.episodes):
        state = episode.get(STATE)
        if state is None:
            raise ValueError(f"episode {episode.index} has no {STATE} to sweep")
        swept = state.copy()
        seconds = np.arange(episode.length) / dataset.fps
        swept[:, 0] += amplitude_deg * np.sin(2 * np.pi * seconds / period_s + position)
        dataset = replace_episode(dataset, position, **{STATE: swept})
    return dataset


def film_wrist(
    dataset: DoctorDataset, position: int, *, scene: Scene | None = None, zoom: float = 3.0, seed: int = 0
) -> list[UInt8Array]:
    """Film one episode from a camera riding on the arm: it looks down at the hand, turning with the forearm.

    Every frame sees another part of the table, so the brightness and sharpness follow the view, not the
    camera's settings: the case `DoctorConfig.camera.arm_mounted` is for.

    Args:
        dataset: The dataset (it must have `observation.state`).
        position: Position of the episode in `dataset.episodes`.
        scene: The table (default `Scene()`).
        zoom: Magnification of the view against the static camera's.
        seed: Seed of the sensor noise (combined with the episode index).

    Returns:
        The frames, RGB `uint8`.
    """
    episode = dataset.episodes[position]
    state = episode.get(STATE)
    if state is None:
        raise ValueError(f"episode {episode.index} has no {STATE} to film")
    rng = np.random.default_rng([seed, episode.index])
    chosen = scene or Scene()
    centre = complex((chosen.width - 1) / 2, (chosen.height - 1) / 2)
    frames = []
    for row in state:
        tip, hand = chosen.arm(row)[-2:]
        heading = float(np.degrees(np.arctan2(-(hand[1] - tip[1]), hand[0] - tip[0])))
        a = zoom * np.exp(1j * np.radians(90.0 - heading))
        shift = -a * (complex(hand[0], hand[1]) * chosen.width - centre) / chosen.width
        pose = CameraPose(shift.real, shift.imag, 90.0 - heading, zoom)
        frames.append(chosen.render(row, pose, rng))
    return frames


def with_gain(frames: Sequence[UInt8Array], gains: Sequence[float] | FloatArray) -> list[UInt8Array]:
    """Multiply each frame's brightness by a factor (an exposure or lighting change), clipped to 0–255."""
    return [
        np.clip(np.rint(frame.astype(np.float64) * gain), 0, 255).astype(np.uint8)
        for frame, gain in zip(frames, gains, strict=True)
    ]


def blurred(frame: UInt8Array, radius: int = 2) -> UInt8Array:
    """Box-blur a frame (motion or focus blur) with a (2·radius+1)² window."""
    image = frame.astype(np.float64)
    size = 2 * radius + 1
    for axis in (0, 1):
        pad = [(0, 0)] * image.ndim
        pad[axis] = (radius, radius)
        cumulative = np.cumsum(np.pad(image, pad, mode="edge"), axis=axis)
        cumulative = np.concatenate(
            [np.zeros_like(np.take(cumulative, [0], axis=axis)), cumulative], axis=axis
        )
        upper = np.take(cumulative, np.arange(size, cumulative.shape[axis]), axis=axis)
        lower = np.take(cumulative, np.arange(0, cumulative.shape[axis] - size), axis=axis)
        image = (upper - lower) / size
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def frozen(frames: Sequence[UInt8Array], start: int, stop: int) -> list[UInt8Array]:
    """Repeat frame `start` up to (not including) `stop`: a camera that stalled."""
    return [frames[start] if start <= index < stop else frame for index, frame in enumerate(frames)]


def attach_frames(
    dataset: DoctorDataset, position: int, camera: str, frames: Sequence[UInt8Array]
) -> DoctorDataset:
    """Measure frames and attach them to one episode as a camera's track (declaring the camera if needed).

    Args:
        dataset: The dataset.
        position: Position of the episode in `dataset.episodes`.
        camera: Camera feature name, e.g. `observation.images.front`.
        frames: The episode's frames.

    Returns:
        The new dataset; the original is unchanged.
    """
    return attach_tracks(dataset, {position: {camera: measure_frames(frames)}}, frame_shape=frames[0].shape)


def attach_tracks(
    dataset: DoctorDataset,
    tracks: Mapping[int, Mapping[str, CameraTrack]],
    *,
    frame_shape: tuple[int, ...] | None = None,
) -> DoctorDataset:
    """Attach measured camera tracks to episodes (by position), declaring any new camera feature."""
    features = dict(dataset.features)
    episodes = list(dataset.episodes)
    for position, by_camera in tracks.items():
        for camera, track in by_camera.items():
            if camera not in features:
                shape = tuple(frame_shape or (track.height, track.width, 3))
                features[camera] = FeatureSpec(
                    dtype="video", shape=shape, names=("height", "width", "channels")[: len(shape)]
                )
        merged = {**episodes[position].cameras, **by_camera}
        episodes[position] = replace(episodes[position], cameras=MappingProxyType(merged))
    return replace(dataset, features=MappingProxyType(features), episodes=tuple(episodes))


def with_cameras(
    dataset: DoctorDataset,
    cameras: Sequence[str] = ("observation.images.front",),
    *,
    scene: Scene | None = None,
    poses: Mapping[int, CameraPose] | None = None,
    seed: int = 0,
) -> DoctorDataset:
    """Film every episode with each camera and attach the measurements.

    Args:
        dataset: The dataset (it must have `observation.state`).
        cameras: Camera feature names; each films the same scene (with its own noise).
        scene: The table (default `Scene()`).
        poses: Camera pose per episode position (default: where it was mounted).
        seed: Seed of the sensor noise.

    Returns:
        The dataset with a camera track per episode and camera.
    """
    tracks: dict[int, dict[str, CameraTrack]] = {}
    for position in range(len(dataset.episodes)):
        pose = (poses or {}).get(position)
        tracks[position] = {
            camera: measure_frames(
                film_episode(dataset, position, scene=scene, pose=pose, seed=seed * 1000 + offset)
            )
            for offset, camera in enumerate(cameras)
        }
    return attach_tracks(dataset, tracks)


@dataclass(frozen=True, slots=True)
class Filmed:
    """A dataset filmed by one camera, keeping the frames so tests can break them.

    Attributes:
        dataset: The dataset, with a measured track of `camera` on every episode.
        frames: Each episode's frames, by position.
        camera: The camera feature name.
    """

    dataset: DoctorDataset
    frames: tuple[list[UInt8Array], ...]
    camera: str = FRONT

    def with_frames(self, position: int, frames: Sequence[UInt8Array]) -> DoctorDataset:
        """The dataset with one episode's camera re-measured from other frames."""
        return attach_tracks(self.dataset, {position: {self.camera: measure_frames(frames)}})


def film_dataset(
    dataset: DoctorDataset, *, camera: str = FRONT, scene: Scene | None = None, seed: int = 0
) -> Filmed:
    """Film every episode with one static camera and keep the frames (see `Filmed`)."""
    frames = tuple(
        film_episode(dataset, position, scene=scene, seed=seed) for position in range(len(dataset.episodes))
    )
    tracks = {position: {camera: measure_frames(frames[position])} for position in range(len(frames))}
    return Filmed(dataset=attach_tracks(dataset, tracks), frames=frames, camera=camera)


@functools.cache
def reference_film() -> Filmed:
    """A clean six-episode synthetic dataset filmed by one static front camera (built once per process).

    It takes seconds to film, so tests share it; nothing in it is mutable through the public API (breaking
    helpers such as `with_gain` and `Filmed.with_frames` return new objects).
    """
    return film_dataset(synthetic_dataset(6, seed=21, stats=True), seed=5)
