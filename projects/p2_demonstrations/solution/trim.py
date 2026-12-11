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

import numpy as np

from benchtop_data import DoctorConfig
from benchtop_data.checks.idle import idle_run
from benchtop_data.dataset import ACTION, STATE, EpisodeData, load_dataset
from benchtop_data.writer import write_dataset

KEEP_SECONDS = 1.0  # leave a moment of the start pose: a policy should see the arm before it moves
LOG = Path("meta") / "benchtop" / "recording.json"


def still_frames(episode: EpisodeData, tolerance_deg: float) -> int:
    """How many frames an episode starts with while the arm is still (what the doctor's D4 measures)."""
    motion = np.concatenate([episode.values[STATE], episode.values[ACTION]], axis=1)
    return idle_run(motion, np.full(motion.shape[1], tolerance_deg))


def cut_start(episode: EpisodeData, cut: int) -> EpisodeData:
    """The episode without its first `cut` frames, its clock and frame numbers starting again at 0."""
    values = {name: array[cut:] for name, array in episode.values.items()}
    timestamp = None if episode.timestamp is None else episode.timestamp[cut:] - episode.timestamp[cut]
    frame_index = None if episode.frame_index is None else episode.frame_index[cut:] - cut
    length = None if episode.declared_length is None else episode.declared_length - cut
    return replace(
        episode, values=values, timestamp=timestamp, frame_index=frame_index, declared_length=length
    )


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
    for entry, cut in zip(log["episodes"], cuts, strict=True):
        entry["frames"] = int(entry["frames"]) - cut
    written = json.loads((out / LOG).read_text(encoding="utf-8"))  # the new folder's own files and checkpoint
    written.update({key: log[key] for key in ("repo_id", "config", "episodes", "discarded") if key in log})
    (out / LOG).write_text(json.dumps(written, indent=2) + "\n", encoding="utf-8")
    return cuts


if __name__ == "__main__":
    if len(sys.argv[1:]) != len(("source", "out")):
        sys.exit("usage: python outputs/trim.py <dataset folder> <new folder>")
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    cuts = trim(source, out)
    trimmed = [f"{k} ({cut})" for k, cut in enumerate(cuts) if cut]
    print(f"Trimmed {len(trimmed)} of {len(cuts)} episodes, {sum(cuts)} frames in all, into {out}")
    print("Episodes trimmed (frames cut):", ", ".join(trimmed) or "none")
