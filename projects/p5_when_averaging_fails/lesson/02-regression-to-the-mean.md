---
title: "P5 · 2. Regression to the mean"
description: Why one prediction trained with mean squared error lands between two equally common answers, and what happens in the simulator when the arm follows the average of the left-route and right-route experts.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P5 · Chapter 2
{ .eyebrow }

# Regression to the mean

A policy trained to imitate both routes with squared error is pushed towards the action halfway between them.
On this task, halfway between "around the left end" and "around the right end" is the wall. This chapter
shows that twice: once with five numbers, once with the arm.
{ .lead }

## One observation, two answers

The policies of P3 were trained by **regression**: given an observation, output one action, and make the
**mean squared error** (MSE), the average of the squared differences between the output and the
demonstrated action, as small as possible over the training set. When every demonstration of a given
observation shows the same action, the smallest error is that action, and regression works.

Now take the moment just after the lift. Suppose, to keep the numbers simple, that half the demonstrations
then turn the base (`shoulder_pan`) to +40&nbsp;degrees and half to −40, from what is, to the policy, the same
observation. The policy must output one number for that observation.

!!! question "Predict"

    Which single output has the lowest mean squared error against those demonstrations: +40, −40, or
    something else? And if the loss were the mean *absolute* error instead, would the answer change?

**Run.** The program scores five candidate outputs against 1,000 such demonstrations, 500 each way:

```bash
uv run python lesson/code/regression_to_the_mean.py
```

<!-- benchtop:output reference/regression_to_the_mean.txt -->
```text
demonstrations: 500 turn to +40, 500 turn to -40
prediction      MSE  mean |error|
       -40     3200          40.0
       -20     2000          40.0
        +0     1600          40.0
       +20     2000          40.0
       +40     3200          40.0
lowest MSE: +0 degrees, the mean of the targets, an action no demonstration took
mean |error| is 40.0 for every prediction between -40 and +40: it cannot choose either
```

**Explain.** Predicting +40 is exactly right for half the demonstrations and off by 80&nbsp;degrees for the
other half, which squared is 6,400; averaged, 3,200. Predicting 0 is off by 40 for every demonstration, which
squared is 1,600. Squaring punishes one big miss more than two medium ones, so MSE prefers to be a little
wrong everywhere: its minimum is always the **mean** of the targets. That is *regression to the mean*, and
here the mean, 0, is an action no demonstration ever took. Mean absolute error does not rescue it: it scores
every output between −40 and +40 the same, 40.0, so nothing pushes it towards either answer. The fault is in
asking for one number when the honest answer is "one of two".

A real network is not told "these observations are the same"; it sees images and joint angles that differ a
little between demonstrations. But nothing in them predicts the coin (chapter&nbsp;1), so wherever the two
routes part, a network trained with MSE is pulled to the middle in the same way.

## The averaged arm

What does the middle look like? You do not need to train anything to find out. `lesson/code/blends.py`
holds three stand-ins for a trained policy, built from the scripted expert. Each runs the expert twice on the
same observation, once committed to the left end and once to the right, and mixes their two commands (joint
position targets, in degrees):

- `LeftOnly` sends the left expert's command: a policy that has learned only one of the two modes;
- `AverageOfTwo` sends the average of the two commands, every step: the action MSE pulls towards;
- `Blend(w)` sends `w` times the left command plus `1 − w` times the right one, for any `w` from 0 to 1
  (`Blend(0)` is the "right only" row below).

These read the object poses, like the expert itself. They are not policies you could train; they are
experiments that show what averaging *does*, with nothing learned in the way. They also average *joint
angles*, command by command, as a policy does, not positions in space: halfway between two arm poses is not
always halfway between where the two grippers are.

!!! question "Predict"

    The left expert and the right expert both succeed on every seed. Will their average also succeed, now
    and then? If not, where will the cube end up?

**Run.** Five seeds, three stand-ins each:

```bash
uv run python lesson/code/average_two_experts.py
```

<!-- benchtop:output reference/average_two_experts.txt -->
```text
seed  policy      success  route  steps on wall
   0  left only   True     left               0
   0  right only  True     right              0
   0  average     False    none             277
⋮
   4  left only   True     left               0
   4  right only  True     right              0
   4  average     False    none             290
```

**Explain.** The average never succeeds and never gets the cube around either end (route `none`), and it
spends most of the episode against the wall: 277 to 290 of its 450 control steps (about three fifths) end in
contact (look at
the full output for seeds 1 to 3). The figure below shows why, for seed&nbsp;0, from above.

<figure class="chart-figure">
<div class="chart-scroll" tabindex="0" role="region" aria-labelledby="fig-p5-paths">
--8<-- "projects/p5_when_averaging_fails/lesson/figures/paths.svg"
</div>
<figcaption id="fig-p5-paths">The cube's path seen from above for seed&nbsp;0, with the arm below the picture.
The left-route and right-route experts lift the cube, carry it around opposite ends of the wall and set it
down in the goal circle. The average of their two commands carries it straight towards the middle of the
wall and stops there, pressed against it. Data: <code>reference/blends.json</code>.</figcaption>
</figure>

The two experts agree on the first part of the job (reach, grasp, lift), so their average does it too. As
soon as they part, one carrying the cube parallel to the wall to the left and the other to the right, the sideways
parts of their commands cancel and only the forward part is left: straight at the wall. That is
the D10 warning of chapter&nbsp;1, made visible.

## How much mixing is too much?

A trained policy is unlikely to land exactly on the average. It might lean towards one route. So the
measurement behind the next figure runs `Blend(w)` for eleven weights, from all-right (`w`&nbsp;=&nbsp;0) to
all-left (`w`&nbsp;=&nbsp;1), on the same ten seeds.

!!! question "Predict"

    Draw the curve you expect before you look: success against `w`. Is it a V, a U, or something steeper? And
    is it symmetric about 0.5?

**Run.** The tool lives in the repository's `tools/` folder, two levels up. It re-runs the 110 episodes
without cameras and, unlike every other command in this project, rewrites files in the repository itself:
the record the figures are drawn from and the figures. The simulator is deterministic, so afterwards
`git status` should show nothing changed (if it does, `git checkout -- .` restores the committed files):

```bash
uv run python ../../tools/p5_lesson_figures.py --measure
git status --short .
```

<figure class="chart-figure">
<div class="chart-scroll" tabindex="0" role="region" aria-labelledby="fig-p5-sweep">
--8<-- "projects/p5_when_averaging_fails/lesson/figures/sweep.svg"
</div>
<figcaption id="fig-p5-sweep">Success of <code>Blend(w)</code> on seeds 0–9 for each weight <code>w</code> on the
left route's command, with 95&nbsp;% Wilson intervals, and how many episodes touched the wall. Ten episodes per
row make wide intervals: the shape is the point, not the exact rates.
Data: <code>reference/blends.json</code>.</figcaption>
</figure>

**Explain.** The curve is a U with a flat, deep floor. A little of the other route does no harm (`w` = 0.1
and 0.9 succeed on all ten seeds), but every weight from 0.2 to 0.7 fails every seed, and each of those
episodes touches the wall. It is not symmetric: at 0.8, seven of ten succeed (six of the ten touched the wall
on the way), while at 0.2 none do. The two routes are not mirror images, because the expert grasps the cube
the same way whichever way it goes (its jaws point along the wall towards the same end), which is a likely reason
why leaning on one route is not the same as leaning on the other.

The lesson for a learned policy is that *partly* averaging is already fatal: it does not need to output the
exact mean to end up in the wall. A policy for this task has to **commit** to one route per episode, and do
so consistently for the whole way around. Chapter&nbsp;3 shows how to measure whether it does.

Do not read the sweep as a forecast for a trained policy, though. `Blend(w)` keeps the same mix all
episode, whatever happens. A real policy acts in a loop: if it leans slightly left, the cube moves slightly
left, and its next observation shows a cube that is already on its way around the left end, which may be
enough for it to commit. The stand-ins have no such feedback; they show what averaging does, not how often
a trained policy will do it.

**You keep:** the paths figure, as the picture of what you are trying to avoid.
