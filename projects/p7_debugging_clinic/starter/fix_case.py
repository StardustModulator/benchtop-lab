# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
r"""P7 chapter 4: fix a clinic case at its source, in a copy, and leave the deployment alone.

The program reads a case folder, applies one fix to every episode of its dataset, and writes a fixed copy
(the dataset, with its statistics recomputed from the new data, plus the case's `case.json` and `BRIEF.md`):

    uv run python starter/fix_case.py outputs/cases/case-N --fix stale-stats --out outputs/fixes/case-N
    uv run python starter/fix_case.py outputs/cases/case-N --fix calibration-offset \
        --joint JOINT --offset SHIFT --out outputs/fixes/case-N
    uv run python starter/fix_case.py outputs/cases/case-N --fix mixed-strategies \
        --drop "1, 3, 7" --out outputs/fixes/case-N

`--fix` is the fault you diagnosed; `--joint` and `--offset` (calibration-offset) are the joint and the shift
D17 printed, sign included; `--lag` (action-lag) is D6's lead in frames, rounded; `--drop` (mixed-strategies)
is the episode list `lesson/code/probes.py --episodes` prints for the strategy you drop.

Each fix is a function from one episode's columns (feature name → array with one row per frame) to the fixed
columns; the program does the rest (reading, renumbering frames, the success label, writing). Fill in the six
TODOs; each is one to five lines of numpy. Until a TODO is done its fix stops with its hint. To check your
functions on small made-up episodes, run from the project folder:

    P7_CHECK=starter uv run pytest tests/test_p7_fix.py -q

Two faults need no TODO: `stale-stats` is fixed by writing the data again (the statistics are always
recomputed), and `mixed-strategies` by dropping one strategy's episodes (`--drop`, the list
`lesson/code/probes.py --episodes` prints). `camera-moved` is not a dataset fault: it is fixed in training
(P4's augmentation), so this program refuses it.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from benchtop_data import DoctorDataset

Columns = dict[str, npt.NDArray[np.float64]]
"""One episode: feature name → array of shape (frames, components), every array the same length."""

STATE: Final = "observation.state"
ACTION: Final = "action"
ENVIRONMENT: Final = "observation.environment_state"
SUCCESS: Final = "next.success"
FPS: Final = 30
JOINTS: Final = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
"""The SO-101's joints in column order: `observation.state` and `action` have one column each."""
GRIPPER: Final = JOINTS.index("gripper")
STILL: Final = 1e-6
"""Two frames closer than this in every state and action number are the same frame (an idle arm)."""


# TODO 1 ---------------------------------------------------------------------------------------------------
def undo_calibration_offset(columns: Columns, joint: str, offset: float) -> Columns:
    """Subtract the shift `offset` (degrees, as D17 reports it) from one joint, in state and action."""
    raise NotImplementedError(
        "TODO 1 (undo_calibration_offset): the joint's column is its position in JOINTS. Return new "
        "columns in which STATE and ACTION have `offset` taken off that column (work on copies: leave the "
        "input arrays alone). D17's shift is how far the data read off the reference arm, so removing it "
        "puts the joint back."
    )


# TODO 2 ---------------------------------------------------------------------------------------------------
def realign_actions(columns: Columns, lag: int) -> Columns:
    """Pair each state with the action logged `lag` frames later; drop the last `lag` frames (no action)."""
    raise NotImplementedError(
        "TODO 2 (realign_actions): the action that belongs to frame t was logged at frame t + lag. Pair "
        "them up: the action column starts `lag` rows later, so every column becomes `lag` rows shorter "
        "(the last frames have no action left)."
    )


# TODO 3 ---------------------------------------------------------------------------------------------------
def trim_idle_start(columns: Columns) -> Columns:
    """Drop the frames at the start that repeat the first frame, keeping the last of them."""
    raise NotImplementedError(
        "TODO 3 (trim_idle_start): a still frame repeats frame 0 in every state and action number (within "
        "STILL). Find the first frame that differs from frame 0 and keep the columns from the frame just "
        "before it. If no frame ever differs, return the columns unchanged."
    )


# TODO 4 ---------------------------------------------------------------------------------------------------
def resample_to_30fps(columns: Columns) -> Columns:
    """The frames were kept at 15 fps: put a frame halfway between each pair, interpolated linearly."""
    raise NotImplementedError(
        "TODO 4 (resample_to_30fps): n frames kept at 15 fps cover the same time as 2n - 1 frames at 30 "
        "fps: the kept frames sit at times 0, 1, ..., n - 1 and the new ones at 0, 0.5, 1, .... "
        "Interpolate each column of each array linearly at the new times (`np.interp` works one column at "
        "a time)."
    )


# TODO 5 ---------------------------------------------------------------------------------------------------
def unflip_gripper(columns: Columns) -> Columns:
    """Put the gripper back on the SO-101 convention (0 closed, 100 open), in the state and the action."""
    raise NotImplementedError(
        "TODO 5 (unflip_gripper): on the SO-101, 0 is closed and 100 open; this data says the opposite. "
        "Return new columns in which the GRIPPER column of STATE and ACTION is reflected about 50 (work "
        "on copies)."
    )


# TODO 6 ---------------------------------------------------------------------------------------------------
def park_tracker(columns: Columns, tracker: slice, parked: Sequence[float]) -> Columns:
    """Make the tracker read the parked leader in every frame, as it will at deployment."""
    raise NotImplementedError(
        "TODO 6 (park_tracker): `tracker` selects the tracker's columns of ENVIRONMENT. Return new "
        "columns in which, in every row, those columns hold `parked`, and nothing else changes (work on a "
        "copy)."
    )


# ----------------------------------------------------------------------------------------------------------
# Everything below is done for you: reading the case, applying a fix to every episode, writing the copy.


def _degrees(text: str) -> float:
    """A number of degrees as typed or as copied from the doctor (which prints a proper minus sign, −)."""
    return float(text.replace("\N{MINUS SIGN}", "-").removesuffix("°"))


FIXES: Final = (
    "calibration-offset",
    "action-lag",
    "idle-start",
    "wrong-fps",
    "flipped-gripper",
    "leader-in-view",
    "stale-stats",
    "mixed-strategies",
)
"""The faults this program fixes, with the TODO that fixes each first."""


def _episode_fix(args: argparse.Namespace, dataset: DoctorDataset) -> Callable[[Columns], Columns]:
    """The per-episode fix the command line asks for (the identity for the two that change no frame)."""
    if args.fix == "calibration-offset":
        if args.joint not in JOINTS[:-1] or args.offset is None:
            raise SystemExit(
                "calibration-offset needs --joint (an arm joint) and --offset (D17's shift, signed)."
            )
        return lambda columns: undo_calibration_offset(columns, args.joint, args.offset)
    if args.fix == "action-lag":
        if args.lag is None or args.lag < 1:
            raise SystemExit("action-lag needs --lag: how many frames late the action was logged.")
        return lambda columns: realign_actions(columns, args.lag)
    if args.fix == "leader-in-view":
        spec = dataset.features.get(ENVIRONMENT)
        names = list(spec.names or ()) if spec is not None else []
        if "tracker.x" not in names:
            raise SystemExit("leader-in-view: this dataset has no tracker.* columns to park.")
        start = names.index("tracker.x")
        parked = _parked()
        return lambda columns: park_tracker(columns, slice(start, start + 3), parked)
    single = {
        "idle-start": trim_idle_start,
        "wrong-fps": resample_to_30fps,
        "flipped-gripper": unflip_gripper,
    }
    return single.get(args.fix, dict)


def _parked() -> tuple[float, float, float]:
    from benchtop_lab.clinic.record import rest_tracker  # noqa: PLC0415  (builds the simulator once)

    return rest_tracker()


def fix_dataset(
    dataset: DoctorDataset, fix: Callable[[Columns], Columns], drop: Sequence[int]
) -> DoctorDataset:
    """Apply `fix` to every episode not in `drop`, renumber, and forget the old statistics."""
    from benchtop_data.dataset import EpisodeData  # noqa: PLC0415

    episodes: list[EpisodeData] = []
    for episode in dataset.episodes:
        if episode.index in drop:
            continue
        columns = fix({name: np.asarray(values, np.float64) for name, values in episode.values.items()})
        frames = {len(values) for values in columns.values()}
        if len(frames) != 1:
            raise ValueError(f"the fix left columns of different lengths: {sorted(frames)}")
        (length,) = frames
        if SUCCESS in columns:  # a demonstration succeeds on its last frame, wherever that now is
            columns[SUCCESS] = np.zeros((length, 1))
            columns[SUCCESS][-1] = 1.0
        episodes.append(
            EpisodeData(
                index=len(episodes),
                declared_length=length,
                timestamp=np.arange(length, dtype=np.float64) / FPS,
                frame_index=np.arange(length, dtype=np.int64),
                values=columns,
            )
        )
    return replace(
        dataset,
        fps=float(FPS),
        episodes=tuple(episodes),
        declared_episodes=len(episodes),
        declared_frames=sum(e.length for e in episodes),
        stats=None,  # LeRobot computes them again from the fixed frames
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Fix a case into a copy; exit 1 (with the hint) while the TODO it needs is not done."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case", type=Path, help="the case folder, e.g. outputs/cases/case-6")
    parser.add_argument("--fix", required=True, choices=[*FIXES, "camera-moved"], help="the fault to fix")
    parser.add_argument("--out", type=Path, required=True, help="the fixed copy, e.g. outputs/fixes/case-6")
    parser.add_argument("--joint", help="calibration-offset: the joint, e.g. elbow_flex")
    parser.add_argument("--offset", type=_degrees, help="calibration-offset: the shift D17 reports, e.g. -15")
    parser.add_argument("--lag", type=int, help="action-lag: D6's lead in frames, rounded, e.g. 5")
    parser.add_argument("--drop", default="", help='mixed-strategies: episodes to drop, e.g. "1, 3, 5"')
    args = parser.parse_args(argv)
    if args.fix == "camera-moved":
        print("camera-moved is fixed in training, not in the data: see P4's augmentation.", file=sys.stderr)
        return 2
    try:
        drop = sorted({int(item) for item in args.drop.replace(",", " ").split()})
    except ValueError:
        print(f'--drop takes episode numbers, e.g. "1, 3, 5"; got {args.drop!r}.', file=sys.stderr)
        return 2
    if args.out.resolve() == args.case.resolve() or args.out.exists():
        print(f"{args.out} exists: fix into a new folder, never over the case.", file=sys.stderr)
        return 2
    return _run(args, drop)


def _run(args: argparse.Namespace, drop: list[int]) -> int:
    from benchtop_data import load_dataset  # noqa: PLC0415
    from benchtop_data.writer import write_dataset  # noqa: PLC0415
    from benchtop_lab.clinic.harness import read_case  # noqa: PLC0415

    case = read_case(args.case)
    if case.vision:
        print("The vision case's dataset holds video; its fix is a training setting.", file=sys.stderr)
        return 2
    reference = args.case / case.dataset / "meta" / "benchtop" / "calibration-reference.json"
    dataset = load_dataset(
        args.case / case.dataset, calibration_reference=reference if reference.is_file() else None
    )
    try:
        fixed = fix_dataset(dataset, _episode_fix(args, dataset), drop)
    except NotImplementedError as todo:
        print(f"Not done yet: {todo}", file=sys.stderr)
        print(
            "Check your function with: P7_CHECK=starter uv run pytest tests/test_p7_fix.py -q",
            file=sys.stderr,
        )
        return 1
    staging = args.out.with_name(f".{args.out.name}.partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    write_dataset(fixed, staging / case.dataset, repo_id=dataset.repo_id, task=case.instruction)
    for name in ("case.json", "BRIEF.md"):
        if (args.case / name).is_file():
            shutil.copy2(args.case / name, staging / name)
    staging.rename(args.out)
    kept = f", {len(drop)} episodes dropped" if drop else ""
    print(
        f"Fixed {args.case.name} ({args.fix}): {len(fixed.episodes)} episodes, {fixed.n_frames} frames{kept}."
    )
    print(f"Wrote {args.out}. Next: check that the symptom is gone (P7 chapter 4's table).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
