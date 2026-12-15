---
title: "P2 · 4. Coverage and consistency"
description: Measure where the cube started across your demonstrations on D11's 3×3 grid, and see with real numbers why a policy that averages two contradictory ways of acting follows neither.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P2 · Chapter 4 of 7
{ .eyebrow }

# Coverage and consistency

Two questions decide whether a set of demonstrations can teach: did they show every situation the policy
will meet, and did they show one way of handling each? The first is **coverage**, the second
**consistency**. This chapter measures both, and the first measurement is a Pass bar.
{ .lead }

The [Coverage and consistency](../../concepts/coverage-and-consistency.md) primer has the ideas in two
pages; here you put numbers on them.

## Coverage: did the demonstrations go everywhere?

A policy learns where to reach from where the objects were in its demonstrations. If the cube never started
on the left of the table, the policy has no example of what to do there, and nothing in training tells you
so: the loss only measures the situations that are in the data.

The dataset doctor's check **D11** measures coverage. It reads where the cube was on the first frame of
every episode (from `observation.environment_state`), lays a grid of 3 × 3 **cells** over the task's
training region (three rings by distance from the base, three slices by direction), and counts the starts in
each cell. P2's Pass bar is that the cube starts in at least 80&nbsp;% of the cells, which on a 3 × 3 grid
means at least 8 of the 9.

!!! question "Predict"

    The expert's episodes start at random spots of the region. How many of the 9 cells will the first 3
    episodes cover? The first 25? All 100?

**Run.** Save this as `outputs/coverage.py`:

```python
import sys
from pathlib import Path

from benchtop_data.checks.workspace import start_positions
from benchtop_data.config import DoctorConfig
from benchtop_data.coverage import grid_coverage
from benchtop_data.dataset import load_dataset
from benchtop_lab.data.workspace import recorded_area

root = Path(sys.argv[1])
first = int(sys.argv[2]) if len(sys.argv) > 2 else None  # optional: only the first N episodes
recorded = recorded_area(root)  # the task's training region, from the recording log
if recorded is None or recorded.area is None:
    sys.exit(f"{root} has no recorded region: record it with benchtop demo or benchtop teleop")
positions = start_positions(load_dataset(root))
if positions is None:
    sys.exit(f"{root} has no object positions (observation.environment_state)")
_, cube = positions.points("cube")
settings = DoctorConfig().coverage  # D11's grid: 3 x 3
grid = grid_coverage(
    cube[:first], recorded.area, rows=settings.rows, cols=settings.cols, margin=settings.margin_m
)
print("area:", recorded.area.describe())
print("cube starts per cell (rows: near to far; columns: right to left):")
print(grid.counts)
print(f"coverage: {grid.occupied} of {grid.cells} cells = {grid.occupied / grid.cells:.2f}")
```

```bash
uv run python outputs/coverage.py outputs/pick_place-expert 3
uv run python outputs/coverage.py outputs/pick_place-expert 25
uv run python outputs/coverage.py outputs/pick_place-expert
```

```text
area: radius 0.17–0.27 m, yaw −45 to 45°
cube starts per cell (rows: near to far; columns: right to left):
[[0 0 1]
 [0 2 0]
 [0 0 0]]
coverage: 2 of 9 cells = 0.22
⋮
[[4 0 5]
 [1 5 2]
 [1 2 5]]
coverage: 8 of 9 cells = 0.89
⋮
[[11  3 10]
 [10 14 11]
 [13 11 17]]
coverage: 9 of 9 cells = 1.00
```

<figure markdown>
  ![The first 3 episodes put the cube in 2 of the 9 cells, the first 25 in 8, all 100 in 9; the near, middle cell fills last and holds only 3 of the 100 starts.](assets/coverage.svg){ width="520" }
  <figcaption>Where the cube starts in the expert's first 3, 25 and 100 episodes, seen from above with
  the arm's base below the figure. Each dot is one episode's start; the number in a cell is how many
  starts it holds, and an empty cell is hatched with a dashed edge. The grid splits distance and direction
  into equal steps, so the near cells are smaller than the far ones.</figcaption>
</figure>

**Explain.**

- **Three episodes cover two cells** (two of them started in the same one). A policy trained on them has
  seen the cube in two small patches of the table. That is the *known-bad* value the Pass bar was
  calibrated to reject.
- **Twenty-five episodes cover eight cells,** just enough for the bar: the near, middle-direction cell is
  still empty. **A hundred cover all nine.** Coverage grows quickly at first and slowly at the end, because
  the last empty cell is found only by luck.
- **The cells are not equal, and neither are the counts.** The grid splits the region into equal steps of
  distance and angle, so the near ring is smaller than the far one: each near cell holds 9.4&nbsp;% of the
  area, each far cell 12.8&nbsp;%. An even spread of 100 starts would put about 9 in the near, middle cell;
  it got 3. Random starts are lumpy, and D11 knows it: it warns only when a row, column or cell holds so
  few starts for its size that chance alone is an unlikely explanation. Here it did not warn.
- **Coverage is a property of the starts, not of the policy.** It says the data *could* teach every part
  of the region, not that a policy learns it. P3 measures the second.
- **This script is the measurement P2 grades.** The doctor's D11 judges the same grid, but it prints a
  finding only when something is wrong, not the fraction. P2's checker computes the fraction the same
  way and shows it on your report card (the page `benchtop grade` writes, chapter 7); this script is how you know your number before you grade.

!!! tip "Your teleoperated dataset too"

    Run the same script on the dataset from chapter 3. In the reference run, ten episodes of the first
    fourteen seeds cover 6 of the 9 cells (0.67); your numbers will differ with the seeds you kept. That is
    enough for the teleoperated dataset's grade, which does not include coverage, and a reminder that a
    small hand-recorded dataset leaves gaps however carefully each episode is driven.

## Consistency: did the demonstrations agree?

Consistency is the other direction: in the same situation, did the demonstrator always act the same way?
Two ways that both work (going round an obstacle on the left or on the right, grasping the cube from the
front or the side) are each fine. Mixed in one dataset, they can be worse than either.

The reason is in how behaviour cloning trains. For each frame, the policy is pushed to make its predicted
action close to the recorded one, on average over the dataset. When the same observation appears with two
different recorded actions, the prediction that is closest *on average* (in squared error, the usual
regression loss and the default of P3's MLP, a plain multi-layer neural network) is their **mean**, which lies between them. A policy that can
represent only one action per observation learns that in-between action, which no demonstrator ever took.
The [Averaging contradictory demonstrations](../../concepts/averaging-demonstrations.md) primer works
through it, and what changes with other losses.

`benchtop data broken` can plant this problem in a synthetic dataset, so you can see the numbers:

```bash
uv run benchtop data broken mixed-strategies --out outputs/two-ways
uv run benchtop data check outputs/two-ways --only D10
```

```text
✓ Wrote 20 episodes to outputs/two-ways with 1 planted problem.
⋮
  ▲ warning  D10 · Episodes follow 2 different strategies
    Episodes 2, 5, 8, 10, 19
    Compared by dynamic time warping, the shapes of the arm paths (action) of all 20 episodes fall
    into 2 well-separated groups of 15 and 5 episodes. The closest episodes of different groups are
    3.1 times further apart than neighbouring episodes usually are (27.1° per point against 8.7°).
    ⋮
    largest groups bend apart most in shoulder_pan.pos, by up to 119.8°. A policy that represents
    one way of acting may average the strategies into a path that follows neither.
```

**D10** (strategy consistency) compares the shape of every episode's path with every other's, using
*dynamic time warping* (a way of lining up two paths that move at different speeds), and looks for groups.
Here it found the planted two: most reaches swing the shoulder one way round, five swing it the other.

!!! question "Predict"

    The usual group swings `shoulder_pan` to about −58°, the other to about +58°. Fifteen episodes go one
    way and five the other. What does the average of all twenty do?

**Run.** Save this as `outputs/average.py`; it resamples each episode's `shoulder_pan` command to 11 points
from start to end and averages them per group:

```python
import sys

import numpy as np
import pandas as pd

frames = pd.read_parquet(sys.argv[1] + "/data")
other_way = {int(e) for e in sys.argv[2].split(",")}  # the minority group D10 named
pan = {  # shoulder_pan command over each episode, resampled to 11 points from start to end
    int(e): np.interp(np.linspace(0, 1, 11), np.linspace(0, 1, len(g)), np.stack(g["action"])[:, 0])
    for e, g in frames.groupby("episode_index")
}
usual = np.mean([p for e, p in pan.items() if e not in other_way], axis=0)
unusual = np.mean([p for e, p in pan.items() if e in other_way], axis=0)
everyone = np.mean(list(pan.values()), axis=0)
np.set_printoptions(precision=0, suppress=True, linewidth=100)
print("usual way  ", np.round(usual) + 0.0)
print("other way  ", np.round(unusual) + 0.0)
print("average    ", np.round(everyone) + 0.0)
```

```bash
uv run python outputs/average.py outputs/two-ways 2,5,8,10,19
```

```text
usual way   [  0. -26. -58. -43.  -5.   0.   0.   0.   0.   0.   0.]
other way   [ 0. 25. 58. 43.  6.  0.  0.  0.  0.  0.  0.]
average     [  0. -13. -29. -22.  -3.   0.   0.   0.   0.   0.   0.]
```

<figure markdown>
  ![Fifteen episodes swing the shoulder to about −60° and five to about +60°; the mean of all twenty swings only to about −30°, a path no episode took, while the median follows the fifteen.](assets/averaging.svg){ width="520" }
  <figcaption>The same data at full resolution: every episode's <code>shoulder_pan</code> command (thin
  lines: the fifteen that swing down in solid blue, the five that swing up in dashed orange), the mean of all
  twenty (thick, solid) and their median (thick, dashed). Line style, not only colour, tells every group apart.
  The figure follows your system's light or dark setting.</figcaption>
</figure>

**Explain.** Each group makes a wide swing, 58° to one side. The average swings only 29°, half as far, a path
that none of the twenty demonstrations took. With ten episodes each way it would hardly swing at all and go
straight through the middle: in a task with an obstacle in the middle, the one place the demonstrators
went round. That is what "averaging contradictory demonstrations" means, and it is why a dataset should
either show one way consistently or show several ways on purpose, with enough of each, for a policy that
can represent several (P5 is about those).

**What about ACT?** The mean is what a squared-error loss learns, as P3's MLP does. ACT trains its actions
with an *absolute* (L1) error instead, and the prediction closest on average in absolute error is the
**median**, not the mean. Here, 15 against 5, the median follows the majority, so ACT would mostly swing
the usual way and ignore the other five. With ten each way the median is any value between the two, and
nothing pulls ACT towards either side. ACT's other tools do not rescue an even split: the latent variable
that records which way a demonstration went in training is set to zero when LeRobot runs the policy, so
ACT cannot pick a way by chance; its chunks only keep a choice once something has made it. The
[primer](../../concepts/averaging-demonstrations.md) adds the median row to the table above.

Your expert dataset passed D10: the expert has one way of doing `pick_place`. In chapter 3 you saw that a
person's episodes differ more; whether they differ in *strategy* or only in *speed* is what D10 tells apart.

**You keep:** your expert dataset's coverage (1.00, if your run matched this one). Next:
[Trim and filter](05-trim-and-filter.md).
