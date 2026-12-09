<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Reflections (worked example, seed 0)

## method

The case that took longest was case-1. The doctor scored it 100, the same as case-2 and case-3, so my first
suspicion was the deployment rather than the data, and with no cameras the only deployment fault left would
have been a moved camera, which a state case cannot have. That ruled the deployment out and sent me back to
the files. The frame counts were normal and so were the joint speeds, which ruled out a wrong frame rate and
idle starts. What finally pinned it was comparing every input across the six cases: case-1's tracker moved
218 mm in a median episode while every other tracker stood still, and the doctor had printed, as an info
finding only for case-1, where the tracker starts. A reading that follows the commanded gripper while
recording and sits still at deployment is a shortcut. Next time I would run the probes on every input before
anything else, because comparing cases with each other is cheaper than any training run and found the three
faults the doctor could not see.
