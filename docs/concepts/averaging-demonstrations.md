---
title: Averaging contradictory demonstrations
description: Why a policy that predicts one action per observation, trained to minimise its average error, learns a path between two contradictory ways of acting, with the numbers from a two-strategy dataset.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Concepts · Primer
{ .eyebrow }

# Averaging contradictory demonstrations

When demonstrations handle the same situation in two different ways, a policy trained to copy them can end up
doing neither. This page shows why, with the numbers from a dataset in which most reaches swing one way and a
few swing the other.
{ .lead }

## One observation, two answers

Behaviour cloning trains a policy $\pi$ to predict the recorded action $a$ from the observation $o$, by
minimising a loss averaged over the dataset. Suppose one observation appears with two recorded actions:
$a_1$ in a fraction $p$ of the demonstrations and $a_2$ in the rest. For a single prediction $\hat a$:

- With **squared error** (L2), the loss is $p\,(\hat a - a_1)^2 + (1-p)\,(\hat a - a_2)^2$, smallest at the
  **mean**, $\hat a = p\,a_1 + (1-p)\,a_2$. For an even split, exactly halfway.
- With **absolute error** (L1), the loss is smallest at the **median**: the majority's action when one way is
  clearly more common, and *any* value between the two when the split is even.

Neither loss can say "either $a_1$ or $a_2$, but not in between", because the policy outputs a single action.
A real network makes things less tidy still: it is a smooth function of its input, so a minority strategy
recorded in one part of the table pulls the predictions in neighbouring situations towards it too.

## A worked example

`benchtop data broken mixed-strategies` writes 20 synthetic SO-101 episodes in which 15 swing the shoulder to
one side on the way to the target and 5 swing it to the other. Resampling each episode's `shoulder_pan`
command to 11 points and averaging, as in P2's lesson:

| Point along the episode | 0 | 1 | 2 | 3 | 4 | 5–10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| The 15 (degrees) | 0 | −26 | −58 | −43 | −5 | 0 |
| The 5 (degrees) | 0 | 25 | 58 | 43 | 6 | 0 |
| Mean of all 20 (L2) | 0 | −13 | −29 | −22 | −3 | 0 |
| Median of all 20 (L1) | −1 | −25 | −55 | −35 | 3 | 7 |

<figure markdown>
  ![Fifteen episodes swing the shoulder to about −60° and five to about +60°; the mean of all twenty swings only to about −30°, while the median follows the fifteen.](../projects/p2_demonstrations/assets/averaging.svg){ width="520" }
  <figcaption>Every episode's <code>shoulder_pan</code> command, the mean of all twenty (thick, solid) and
  their median (thick, dashed), from P2's chapter 4.</figcaption>
</figure>

The mean swings 29°, half of either strategy: a path that no demonstration took, and in a task with an obstacle
in the middle, the one path every demonstrator avoided. The median follows the majority here, because 15 to 5
is a clear majority; with 10 and 10 it would have no preferred answer at all. The last columns are not a
third strategy: after the swing, each episode settles on its own target, between −40° and +35° here. Those
targets average about 0 in both groups, and their middle value is 7°. (The averages are over whole episodes
resampled in time, a simplification: what a policy averages is the action for each observation.)

Which row applies depends on the loss. An MLP trained with squared error, like P3's first policy, learns the
mean. **ACT** trains its actions with an L1 loss, so it leans to the median: it follows a clear majority, and
with an even split it has no reason to prefer either way or the middle.

## What to do about it

1. **Find it.** The dataset doctor's check D10 groups episodes by the shape of their paths and names the
   minority group. Watch one typical episode of each group.
2. **If one way was intended,** delete or re-record the others. A dataset that shows one way consistently is
   the easiest to learn from.
3. **If both ways are wanted,** keep them, record enough of each, and use a policy that can represent more
   than one action per observation. *Diffusion Policy* (Chi et al., 2023) learns the whole distribution of
   actions and samples one mode at a time. *ACT* (Zhao et al., 2023) is only part of the way there: in
   training, a latent variable carries which way each demonstration went, but at inference LeRobot sets it
   to zero, so ACT cannot pick a way by sampling. What ACT does keep is a choice once made: it predicts a
   chunk of actions at a time and plays it out. P5, *When averaging fails*, measures how well each does.

## Where it is used

- [P2 · Coverage and consistency](../projects/p2_demonstrations/04-coverage-and-consistency.md) computes the
  table above from the dataset.
- [Coverage and consistency](coverage-and-consistency.md), the companion primer.
- Florence et al., [*Implicit Behavioral Cloning*](https://arxiv.org/abs/2109.00137) (2021), and Chi et al.,
  [*Diffusion Policy*](https://arxiv.org/abs/2303.04137) (2023), on multimodal actions;
  Zhao et al., [*Learning Fine-Grained Bimanual Manipulation with Low-Cost
  Hardware*](https://arxiv.org/abs/2304.13705) (2023), the ACT paper.
