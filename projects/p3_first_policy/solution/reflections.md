<!-- SPDX-License-Identifier: CC-BY-4.0 -->

## scaling_prediction

- 25 demonstrations: 3 of 30
- 50 demonstrations: 6 of 30
- 100 demonstrations: 9 of 30

Why: the 400-demonstration MLP completed 14 of 30 practice seeds, so I expect fewer with less data, but not
in proportion. With 20,000 steps at every size, 25 demonstrations are seen about 780 times, so the network
memorises those trajectories and has few recoveries to copy once it drifts off them: compounding error
should hit hardest there. Each doubling adds new cube and box positions and more pushed-and-recovered
moments, so I expect roughly three more successes per doubling, flattening towards 400.
