# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P2 chapter 5: trim the still frames at the start of every episode, and keep Benchtop's recording log.

Copy starter/trim.py to outputs/trim.py, complete the three TODOs, and run it from the project folder:

    mv outputs/pick_place-teleop outputs/pick_place-teleop-untrimmed
    uv run python outputs/trim.py outputs/pick_place-teleop-untrimmed outputs/pick_place-teleop
    uv run benchtop data check outputs/pick_place-teleop

The finished script is solution/trim.py; try it yourself first.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np  # noqa: F401  (used once TODO 1 is done)

from benchtop_data import DoctorConfig
from benchtop_data.checks.idle import idle_run  # noqa: F401  (TODO 1)
from benchtop_data.dataset import ACTION, STATE, EpisodeData, load_dataset  # noqa: F401  (TODO 1)
from benchtop_data.writer import write_dataset

KEEP_SECONDS = 1.0  # leave a moment of the start pose: a policy should see the arm before it moves
LOG = Path("meta") / "benchtop" / "recording.json"


def still_frames(episode: EpisodeData, tolerance_deg: float) -> int:
    """How many frames an episode starts with while the arm is still (what the doctor's D4 measures)."""
    # TODO 1: put the state and the action side by side, one row per frame, and count the leading frames
    #   whose every joint stays within tolerance_deg of the first frame.
    #   Hint: np.concatenate([a, b], axis=1) joins columns; idle_run(values, tolerance) counts the frames,
    #   with one tolerance per column: np.full(columns, tolerance_deg).
    raise NotImplementedError("TODO 1: count the still frames at the start of the episode")


def cut_start(episode: EpisodeData, cut: int) -> EpisodeData:
    """The episode without its first `cut` frames, its clock and frame numbers starting again at 0."""
    # TODO 2: slice every feature in episode.values from row `cut` on, and restart the timestamps (seconds)
    #   and frame indices at 0. Chapter 2: every frame is one row of every feature, at the same position.
    #   EpisodeData is frozen: return replace(episode, values=..., timestamp=..., frame_index=...,
    #   declared_length=...) instead of assigning to it; the last three may be None.
    raise NotImplementedError("TODO 2: cut the first `cut` frames of every feature")


def trim(source: Path, out: Path, keep_seconds: float = KEEP_SECONDS) -> list[int]:
    """Write a copy of `source` to `out` without the still start of each episode beyond `keep_seconds`.

    Returns:
        The frames cut from each episode, in episode order.
    """
    log = json.loads((source / LOG).read_text(encoding="utf-8"))
    dataset = load_dataset(source)
    tolerance = DoctorConfig().idle.tolerance_deg
    keep = round(keep_seconds * dataset.fps)
    # never cut a whole episode: at least its last frame stays
    cuts = [
        min(max(0, still_frames(episode, tolerance) - keep), episode.length - 1)
        for episode in dataset.episodes
    ]
    episodes = tuple(cut_start(episode, cut) for episode, cut in zip(dataset.episodes, cuts, strict=True))
    # stats=None: LeRobot's writer computes the statistics of the frames that are left (chapter 2)
    trimmed = replace(dataset, episodes=episodes, stats=None)
    write_dataset(trimmed, out, repo_id=log.get("repo_id"), task=log["episodes"][0]["task"])
    # TODO 3: copy the recording log into the new folder, with each episode's "frames" reduced by its cut,
    #   so the doctor still knows the task and region, and the checker still knows which episodes succeeded.
    #   write_dataset already wrote a log describing the new folder's files: read it, replace its "repo_id",
    #   "config", "episodes" and "discarded" with the source log's (episodes with the new frame counts),
    #   write it back as JSON to out / LOG, then return cuts.
    raise NotImplementedError("TODO 3: copy the recording log, with each episode's new frame count")


if __name__ == "__main__":
    if len(sys.argv[1:]) != len(("source", "out")):
        sys.exit("usage: python outputs/trim.py <dataset folder> <new folder>")
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    cuts = trim(source, out)
    trimmed = [f"{k} ({cut})" for k, cut in enumerate(cuts) if cut]
    print(f"Trimmed {len(trimmed)} of {len(cuts)} episodes, {sum(cuts)} frames in all, into {out}")
    print("Episodes trimmed (frames cut):", ", ".join(trimmed) or "none")
