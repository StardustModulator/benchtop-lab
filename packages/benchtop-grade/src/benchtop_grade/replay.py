# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`ReplayAdapter`: play back a recorded `(T, 6)` action array for each seed."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from benchtop_grade.errors import PolicyActError, SuiteRunnerError
from benchtop_grade.policy_adapter import PolicyAdapter, check_ref
from benchtop_sim.so101 import NUM_JOINTS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from benchtop_grade.models import PolicyKind
    from benchtop_sim.env import BenchtopEnv

__all__ = ["Pad", "ReplayAdapter"]

Pad = Literal["hold", "error"]
"""What a replay does when the episode outlasts the recording: repeat the last action, or fail the episode."""


class ReplayAdapter(PolicyAdapter):
    """Play a recorded action sequence for each seed.

    Each recording is a `(T, 6)` array of joint targets in LeRobot units, one row per control step. When
    the episode runs longer than the recording, `pad="hold"` repeats the last action and `pad="error"`
    fails that episode. Seeds with no recording are refused before the first episode, not mid-suite.

    Args:
        episodes: Seed → actions. A seed of `0` and an array of shape `(T, 6)`.
        ref: Name recorded in the results. A relative path or a short name, never an absolute path.
        pad: `"hold"` (default) or `"error"`.

    Raises:
        SuiteRunnerError: If a recording is empty, the wrong shape, non-finite, or `ref` cannot be stored.
    """

    kind: PolicyKind = "replay"

    def __init__(
        self, episodes: Mapping[int, npt.ArrayLike], *, ref: str = "replay", pad: Pad = "hold"
    ) -> None:
        if pad not in ("hold", "error"):
            raise SuiteRunnerError(
                f"ReplayAdapter pad must be 'hold' or 'error', got {pad!r}.",
                cause="Those are the only ways to finish an episode that outlasts its recording.",
                fix="Use pad='hold' to repeat the last action, or pad='error' to fail the episode.",
            )
        self.ref = check_ref(ref)
        self.pad: Pad = pad
        self._episodes = _recordings(episodes)
        self._actions: npt.NDArray[np.float32] | None = None
        self._index = 0

    @classmethod
    def from_path(cls, path: str | Path, *, ref: str | None = None, pad: Pad = "hold") -> ReplayAdapter:
        """Load recordings from a `.npz` archive or a directory of `{seed}.npy` files.

        Args:
            path: `episodes.npz` whose keys are seed numbers, or a directory of `0.npy`, `1.npy`, ...
                each of shape `(T, 6)`. Archives are loaded with `allow_pickle=False`.
            ref: Name to record. Defaults to a relative form of `path` (the file name, when `path` is
                absolute, so the results file does not contain a home directory).
            pad: `"hold"` or `"error"`, as in the constructor.

        Returns:
            An adapter holding every recording in memory. Each worker receives its own copy.

        Raises:
            SuiteRunnerError: If the path is missing, empty, or not the shape the constructor requires.
        """
        file = Path(path)
        recordings = _read_replay(file)
        recorded = ref if ref is not None else _ref_from_path(file)
        return cls(recordings, ref=recorded, pad=pad)

    def missing_seeds(self, seeds: Sequence[int]) -> list[int]:
        """Seeds that have no recording, in the order given."""
        return [seed for seed in seeds if seed not in self._episodes]

    def bind(self, env: BenchtopEnv) -> None:
        """Nothing to build: the recordings are already in memory. `env` is unused."""
        del env

    def reset(self, obs: Mapping[str, object], info: Mapping[str, object]) -> None:
        """Select the recording for `info["seed"]`.

        Raises:
            PolicyActError: If `seed` is missing from `info` or from the recordings.
        """
        del obs
        seed = info.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise PolicyActError(
                f"ReplayAdapter.reset() needs info['seed'] to be an integer, got {seed!r}.",
                cause="The suite runner is what puts the episode seed in info.",
                fix="Reset the adapter through SuiteRunner, which sets info['seed'] before reset().",
            )
        try:
            self._actions = self._episodes[seed]
        except KeyError:
            raise PolicyActError(
                f"No recording for seed {seed}.",
                cause="The replay was built without that seed.",
                fix="Add the seed to the recordings, or run a suite whose seeds are all recorded.",
            ) from None
        self._index = 0

    def act(self, obs: Mapping[str, object], info: Mapping[str, object]) -> npt.NDArray[np.float32]:
        """The next recorded target, or the last one again when `pad` is `"hold"`.

        Raises:
            PolicyActError: If `reset` was not called, or the recording has ended and `pad` is `"error"`.
        """
        del obs, info
        actions = self._actions
        if actions is None:
            raise PolicyActError(
                "ReplayAdapter.act() was called before reset().",
                cause="The recording is chosen from the episode seed in reset().",
                fix="Call reset(obs, info) with the info dict from the runner (it carries 'seed').",
            )
        if self._index >= len(actions):
            if self.pad == "hold":
                held: npt.NDArray[np.float32] = np.array(actions[-1], dtype=np.float32, copy=True)
                return held
            raise PolicyActError(
                f"The recording has {len(actions)} actions and the episode asked for another.",
                cause="pad='error' refuses to invent actions after the recording ends.",
                fix="Record a longer episode, shorten the suite's episode length, or use pad='hold'.",
            )
        chosen: npt.NDArray[np.float32] = np.array(actions[self._index], dtype=np.float32, copy=True)
        self._index += 1
        return chosen

    def close(self) -> None:
        """Forget which recording was selected. The stored episodes stay."""
        self._actions = None
        self._index = 0

    def __getstate__(self) -> dict[str, object]:
        return {"ref": self.ref, "pad": self.pad, "episodes": self._episodes}

    def __setstate__(self, state: dict[str, object]) -> None:
        ref = state.get("ref")
        pad = state.get("pad")
        episodes = state.get("episodes")
        if (
            not isinstance(ref, str)
            or pad not in ("hold", "error")
            or not isinstance(episodes, dict)
            or not all(_is_recording(seed, actions) for seed, actions in episodes.items())
        ):
            # Playing a default here would grade the wrong policy without saying so.
            raise SuiteRunnerError(
                "A ReplayAdapter arrived in a worker in a state it cannot play.",
                cause="The pickled adapter was corrupted or built by a different version of benchtop-grade.",
                fix="Rebuild the adapter with ReplayAdapter(...) or ReplayAdapter.from_path(...) and rerun.",
            )
        self.kind = "replay"
        self.ref = ref
        self.pad = pad
        self._episodes = episodes
        self._actions = None
        self._index = 0


def _is_recording(seed: object, actions: object) -> bool:
    """Whether a pickled entry is what `_recordings` stores: a seed and a finite `(T, 6)` float32 array."""
    return (
        isinstance(seed, int)
        and not isinstance(seed, bool)
        and seed >= 0
        and isinstance(actions, np.ndarray)
        and actions.dtype == np.float32
        and actions.ndim == 2  # noqa: PLR2004  (steps × joints)
        and actions.shape[0] > 0
        and actions.shape[1] == NUM_JOINTS
        and bool(np.all(np.isfinite(actions)))
    )


def _recordings(episodes: Mapping[int, npt.ArrayLike]) -> dict[int, npt.NDArray[np.float32]]:
    """Copy every recording into a `float32` array of shape `(T, 6)`."""
    if not episodes:
        raise SuiteRunnerError(
            "ReplayAdapter needs at least one recording (seed → actions).",
            cause="There are no actions to play.",
            fix=(
                "Pass {seed: array} with each array shaped (steps, 6), "
                "or ReplayAdapter.from_path('episodes.npz')."
            ),
        )
    stored: dict[int, npt.NDArray[np.float32]] = {}
    for raw_seed, actions in episodes.items():
        seed: object = raw_seed
        if isinstance(seed, np.integer):
            seed = int(seed)  # numpy integer keys, as np.load or np.arange produce
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise SuiteRunnerError(
                f"Replay seeds must be integers >= 0, got {seed!r}.",
                cause="A seed is the integer passed to env.reset(seed=...).",
                fix="Use the same integers the suite will run, for example {0: actions}.",
            )
        stored[seed] = _trajectory(actions, seed=seed)
    return stored


def _trajectory(actions: npt.ArrayLike, *, seed: int) -> npt.NDArray[np.float32]:
    """One recording as `(T, 6)` `float32`."""
    try:
        array = np.asarray(actions, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise SuiteRunnerError(
            f"Recording for seed {seed} is not a numeric array.",
            cause=str(exc),
            fix="Save a float array of shape (steps, 6), one row per control step.",
        ) from exc
    if array.ndim != 2 or array.shape[1] != NUM_JOINTS or array.shape[0] < 1:  # noqa: PLR2004
        raise SuiteRunnerError(
            f"Recording for seed {seed} has shape {array.shape}; expected (steps, 6) with at least one step.",
            cause="Each row is one action: six joint targets in LeRobot units.",
            fix="Reshape the recording to (steps, 6) and include every step you want played.",
        )
    if not bool(np.all(np.isfinite(array))):
        raise SuiteRunnerError(
            f"Recording for seed {seed} contains NaN or infinity.",
            cause="A joint target has to be a real number of degrees (or a gripper opening).",
            fix="Replace the non-finite values and reload the recording.",
        )
    return array.copy()


def _read_replay(path: Path) -> dict[int, npt.NDArray[np.float32]]:
    """Load an `.npz` archive or a directory of `{seed}.npy` files."""
    if not path.exists():
        raise SuiteRunnerError(
            f"Replay path {path} does not exist.",
            cause="The file or directory has not been created, or the path is misspelled.",
            fix="Pass the .npz file or the directory of seed .npy files that you recorded.",
        )
    if path.is_dir():
        return _read_directory(path)
    if path.suffix != ".npz":
        raise SuiteRunnerError(
            f"Replay path {path} is not a .npz file or a directory of .npy files.",
            cause="Those are the two layouts ReplayAdapter.from_path reads.",
            fix="Pass episodes.npz, or a directory that contains 0.npy, 1.npy and so on.",
        )
    try:
        with np.load(path, allow_pickle=False) as archive:
            keys = list(archive.files)
            loaded = {key: np.asarray(archive[key]) for key in keys}
    except (OSError, ValueError) as exc:
        raise SuiteRunnerError(
            f"Could not read replay archive {path}: {exc}.",
            cause="The file is not a NumPy .npz archive, or it was saved with pickle.",
            fix="Save it with numpy.savez('episodes.npz', **{str(seed): actions}) and do not pickle objects.",
        ) from exc
    return _recordings({_seed_key(key, path): value for key, value in loaded.items()})


def _read_directory(path: Path) -> dict[int, npt.NDArray[np.float32]]:
    """Load `{seed}.npy` files. Dotfiles are ignored; anything else is an error."""
    unexpected = sorted(
        child.name for child in path.iterdir() if not child.name.startswith(".") and child.suffix != ".npy"
    )
    if unexpected:
        listed = ", ".join(unexpected[:5])
        raise SuiteRunnerError(
            f"Replay directory {path} contains {listed}, which is not a seed .npy file.",
            cause=(
                "Every file in the directory is taken to be a recording, "
                "so an extra file would be skipped silently."
            ),
            fix="Leave only files named <seed>.npy, for example 0.npy, in that directory.",
        )
    files = sorted(child for child in path.iterdir() if child.suffix == ".npy")
    if not files:
        raise SuiteRunnerError(
            f"Replay directory {path} has no .npy files.",
            cause="There is one file per seed, named after the seed.",
            fix="Save each recording with numpy.save(directory / f'{seed}.npy', actions).",
        )
    loaded: dict[int, npt.NDArray[np.float32]] = {}
    for child in files:
        seed = _seed_key(child.stem, child)
        try:
            loaded[seed] = np.load(child, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise SuiteRunnerError(
                f"Could not read {child}: {exc}.",
                cause="The file is not a NumPy .npy array, or it was saved with pickle.",
                fix=(
                    f"Rewrite it with numpy.save({str(child)!r}, actions) where actions has shape (steps, 6)."
                ),
            ) from exc
    return _recordings(loaded)


def _seed_key(text: str, where: Path) -> int:
    """A file key or stem that is exactly the decimal spelling of a seed (`"0"`, not `"00"` or `"-1"`)."""
    if not (text.isascii() and text.isdecimal()) or text != str(int(text)):
        raise SuiteRunnerError(
            f"Replay name {text!r} in {where} is not a seed.",
            cause="A recording is named with the episode seed: the key '0' in an archive, or the file 0.npy.",
            fix="Rename it to the seed with no leading zeros, for example 0.npy.",
        )
    return int(text)


def _ref_from_path(path: Path) -> str:
    """A storable ref for a replay path: the relative path, or just the name when it is absolute."""
    if path.is_absolute():
        return check_ref(path.name)
    text = path.as_posix()
    if ".." in Path(text).parts:
        return check_ref(path.name)
    return check_ref(text)
