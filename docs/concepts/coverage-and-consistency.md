---
title: Coverage and consistency
description: The two properties that decide whether demonstrations can teach a policy, how the dataset doctor measures each (D11 and D10), and how many episodes coverage takes.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Concepts · Primer
{ .eyebrow }

# Coverage and consistency

A policy trained by **behaviour cloning** (copying the actions in demonstrations from the observations they
were taken in) can only do what its demonstrations showed, where they showed it. Two properties of a dataset
decide how much that is: **coverage**, whether the demonstrations visited every situation the policy will
meet, and **consistency**, whether they handled each situation the same way.
{ .lead }

## Coverage

**Coverage** is how much of the space of starting situations the demonstrations span. For a pick-and-place
task, the situation is mostly where the objects start; for a real robot it also includes lighting, the
start pose of the arm and the objects themselves.

A policy is good at situations close to its demonstrations and unreliable far from them, and nothing in
training tells you which is which: the training loss is measured only on the situations in the data. Gaps
in coverage show up as failures in one part of the table, and they are invisible until the policy is
evaluated there.

**How it is measured.** The dataset doctor's check D11 reads each object's start position, lays a grid of
3 × 3 cells over the region the starts should cover, and counts the starts per cell. It warns when a row,
column or cell holds improbably few for its share of the area (an exact binomial test), or when the objects
never moved at all. P2 also grades the plain fraction of occupied cells.

**Worked example.** Random starts over `pick_place`'s training region, measured for the calibration record
[`baselines/calibration/p2-dataset.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p2-dataset.json)
(P2's lesson measures the 3-, 25- and 100-episode rows again):

| Episodes | Cells with at least one cube start | Fraction |
| ---: | ---: | ---: |
| 3 | 2 of 9 | 0.22 |
| 25 | 8 of 9 | 0.89 |
| 50 | 9 of 9 | 1.00 |
| 100 | 9 of 9 | 1.00 |

Coverage climbs fast, then slowly: the last empty cell is filled only by luck. Random starts are also
lumpy, so after 100 episodes one cell held 3 starts where an even spread would put 9. Coverage on a coarse
grid is a floor, not a guarantee: 9 of 9 cells can still hide a corner of one cell that no episode visited.

## Consistency

**Consistency** is whether the demonstrations agree: the same situation, the same way of acting. A
demonstrator who sometimes goes round an obstacle on the left and sometimes on the right, or who grasps a
cube from the front in some episodes and from the side in others, is *inconsistent*, even if every episode
succeeds.

Inconsistency is not always wrong (a task may genuinely have two good solutions), but it changes what a
policy needs to be able to represent. A policy that predicts one action per observation, trained with a
squared-error loss, learns the average of the ways it was shown, which can be no way at all
([Averaging contradictory demonstrations](averaging-demonstrations.md)).

**How it is measured.** The dataset doctor's check D10 compares the shape of every episode's arm path with
every other's, lining up paths that move at different speeds (*dynamic time warping*), and looks for groups
that are much further from each other than episodes within a group are. It reports the groups, their typical
episodes and the joint in which they differ most.

Speed is not strategy: a person whose episodes last 6 to 10 seconds where an expert's all last about 8.7 is
*variable* but can still be consistent, and D10 passes such a dataset.

## The trade-off

More demonstrators, more sessions and more improvisation buy coverage and cost consistency; one careful
demonstrator, or a scripted expert, buys consistency and risks coverage (and never shows a recovery from a
mistake, because it makes none). Good datasets are planned for both: spread the starts on purpose, and agree
on one way of doing the task before recording.

## Where it is used

- [P2 · Coverage and consistency](../projects/p2_demonstrations/04-coverage-and-consistency.md) measures
  both on your own datasets.
- [Dataset doctor checks](../reference/dataset-doctor.md), D10 and D11, have the exact rules.
- Mandlekar et al., [*What Matters in Learning from Offline Human Demonstrations for Robot
  Manipulation*](https://arxiv.org/abs/2108.03298) (2021), compares datasets from one and from several
  demonstrators.
