<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Reflections (reference solution, seed 0)

## method

The case that took longest was case-1. The doctor scored it 100, the same as case-2 and case-3, so my first
suspicion was the deployment rather than the data, and with no cameras the only deployment fault left would
have been a moved camera, which a state case cannot have. That ruled the deployment out and sent me back to
the files. The frame counts were normal and so were the joint speeds, which ruled out a wrong frame rate and
idle starts. What finally pinned it was comparing every input across the six cases: case-1's tracker moved
218 mm in a median episode while every other tracker stood still, and the doctor had printed, as an info
finding only for case-1, where the tracker starts. A reading that follows the commanded gripper while
recording and sits still at deployment is a shortcut. I fixed it by making the tracker read the parked
leader in every frame of a copy (`fix_case.py --fix leader-in-view`), and the probes then showed 0 mm of
tracker travel, like the other cases. Next time I would run the probes on every input before anything else,
because comparing cases with each other is cheaper than any training run and found the three faults the
doctor could not see.

## new_case

My case is `swapped-wrist` (outputs/new-case.patch): the wrist_flex and wrist_roll columns trade places in
every state and every action. On a real SO-101 this happens when the motors are given their IDs: the setup
assigns them one at a time, and connecting the wrist roll motor when the script asks for the wrist flex (or
swapping two cables afterwards) gives each motor the other's name. The arm still moves, so nothing looks
broken while recording; but a policy trained on such data commands the wrong motor at deployment on a
correctly set-up arm.

A learner can find it with the dataset doctor. Its calibration fingerprint check (D17) compares the pose the
arm rests in before it moves with the deployment arm's. With the columns swapped, wrist_flex reads where
wrist_roll rests and the other way round, so both joints show up as shifted at once, by equal and opposite
amounts; the clinic's doctor test holds the case to a D17 warning and nothing else. That pattern is the clue
that separates a swap from `calibration-offset` (option 1 on the sheet), which shifts a single joint. The
doctor has limits here: D17 needs a calibration reference from the deployment arm, and it sees nothing if the
two joints happen to rest at the same angle. On a real arm, calibrating after the IDs were crossed would also
swap the two joints' ranges, so D5 (joint limits) might fire as well. Without a reference, plot the two
columns against a known-good recording: each wrist joint traces the other's curve.

The fix is to swap the two columns back, in `observation.state` and in `action`, and recompute the
statistics; on the arm itself, set the IDs again. The test
`test_swapped_wrist_trades_the_wrist_flex_and_wrist_roll_columns` builds the case and its clean variant from
the same seeds and checks that swapping the columns back gives the clean data exactly; the clinic's existing
doctor test then holds the case to `doctor_check="D17"`. The fault is added with `assigned=False`, so no
learner's six cases change. I have not opened a pull request.
