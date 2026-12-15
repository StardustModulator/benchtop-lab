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
arm rests in before it moves with the deployment arm's, and the two wrist joints rest at different angles, so
both show up as shifted at once: on seed 0, wrist_flex.pos by −35.7° and wrist_roll.pos by +35.7°. On seeds
0, 11 and 12 the doctor warned on D17 alone, score 93. Two joints shifted by exactly opposite amounts is the
clue that separates a swap from a recalibration of one joint (option 1), which shifts a single joint. A plot of the two columns against the
clean variant would show the same thing.

The fix is to swap the two columns back, in `observation.state` and in `action`, and recompute the
statistics; on the arm itself, set the IDs again. The test
`test_swapped_wrist_trades_the_wrist_flex_and_wrist_roll_columns` builds the case and its clean variant from
the same seeds and checks that swapping the columns back gives the clean data exactly; the clinic's existing
doctor test then holds the case to `doctor_check="D17"`. The fault is added with `assigned=False`, so no
learner's six cases change. I have not opened a pull request.
