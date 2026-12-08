---
title: Multimodal demonstrations
description: When the same observation is followed by different right actions, why one prediction trained with squared error lands between them, and the families of policies that keep every mode instead.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Multimodal demonstrations

Demonstrations disagree more often than one might think: two people grasp a mug by different sides, a robot
goes around an obstacle either way. When they disagree about what to do in the same situation, a policy that
outputs a single best guess is pushed towards an action none of them took.
{ .lead }

## What a mode is

Think of the demonstrations as samples from a distribution: for each observation $o$, a distribution
$p(a \mid o)$ over the actions $a$ a demonstrator might take. When every demonstrator would do the same
thing, $p(a \mid o)$ has one narrow peak. When there are several distinct good choices, it has several
separated peaks, and each peak is a **mode**. A distribution with more than one mode is **multimodal**.

Multimodality is a property of the *task and the demonstrators*, not of the policy. On `obstacle_place` it is
built in: Benchtop Lab's scripted expert goes around the wall's left or right end on a fair coin that never
looks at the scene, so for the same observation, $p(a \mid o)$ has a "left" mode and a "right" mode of
equal weight. The dataset doctor's check D10 finds such groups in a recorded dataset by comparing whole arm
paths.

## Why squared error averages

A regression policy $\pi(o)$ outputs one action per observation. Trained to minimise the **mean squared
error** (MSE) $\mathbb{E}\,\lVert a - \pi(o) \rVert^2$ over the demonstrations, its best possible output for each
observation is the mean of $p(a \mid o)$:

$$
\pi^*(o) = \mathbb{E}[a \mid o].
$$

The reason is one line of algebra: for any guess $g$,
$\mathbb{E}\lVert a - g\rVert^2 = \mathbb{E}\lVert a - \bar a\rVert^2 + \lVert \bar a - g\rVert^2$ with
$\bar a = \mathbb{E}[a \mid o]$, and only the second term depends on $g$. With two equally likely modes at
$+40$ and $-40$ degrees, the mean is $0$: an action that lies between the modes, where the distribution may
have no mass at all. Trading squared error for absolute error does not help: its minimum is the *median*,
and with two equal modes every value between them is a median, so nothing pulls the output to either one.

| Prediction | Mean squared error | Mean absolute error |
| ---: | ---: | ---: |
| −40 | 3,200 | 40.0 |
| −20 | 2,000 | 40.0 |
| 0 | 1,600 | 40.0 |
| +20 | 2,000 | 40.0 |
| +40 | 3,200 | 40.0 |

*Half the targets at +40, half at −40; recorded in
`projects/p5_when_averaging_fails/reference/regression_to_the_mean.txt`.*

Whether the average is harmless depends on the task. If two demonstrators grip a handle 2&nbsp;mm apart, the
average grip is fine. If they go around an obstacle on opposite sides, the average goes into it.

## Measured on `obstacle_place`

P5 builds the average without training anything: it runs the left-route and the right-route expert on the
same observation and sends a mix of their two joint-position commands, $w$ times the left one plus $1 - w$
times the right one. On seeds 0–9 (`projects/p5_when_averaging_fails/reference/blends.json`):

| Mix | Successes of 10 | Episodes touching the wall |
| --- | ---: | ---: |
| Right expert ($w = 0$) | 10 | 0 |
| Plain average ($w = 0.5$) | 0 | 10 |
| Left expert ($w = 1$) | 10 | 0 |

Every mix from $w = 0.2$ to $0.7$ fails every seed: partly averaging is already enough to drive the cube into
the wall. P5's chapter&nbsp;2 draws the paths and the whole sweep.

## Policies that keep the modes

Several families of policies represent a whole distribution instead of its mean:

- **Mixtures.** Output the parameters of several Gaussians and their weights (a *mixture density network*),
  then sample a component when acting.
- **Discretised actions.** Cut each action dimension, or short action sequences, into bins or tokens and
  predict a categorical distribution over them, which can put probability on two separate bins.
- **Latent variables.** Feed the network an extra random input that selects the mode, as a conditional
  variational autoencoder (CVAE) does. ACT has one; note that LeRobot's ACT, like the ACT paper, fixes that
  input at zero when it acts, so whether it keeps both modes then is an empirical question.
- **Denoising.** Learn to turn noise into a sample of the distribution, step by step: Diffusion Policy
  (see [Diffusion Policy](diffusion-policy.md)) and flow-matching policies such as SmolVLA's action expert.

A policy that keeps the modes still has to **commit**: after choosing "left", the next decisions must
continue left. Predicting a chunk of actions at once (see [Action chunking](action-chunking.md)) and
conditioning on the last few observations both help.

## How to measure it

Success alone hides it: a policy that always takes one route can succeed every time. Measure the modes
themselves. P5 records each episode's route and reports **mode coverage**: both routes used, and each
route's share of the successful episodes, with its [Wilson interval](wilson-interval.md). Its Merit
band is 25–75&nbsp;% per route. A policy that averages shows up instead as failures with route `none` and
contact with the wall.

## Where to go next

- [P5 · When averaging fails](../projects/p5_when_averaging_fails/index.md) shows the averaged path, measures
  mode coverage and compares Diffusion Policy with ACT.
- [Diffusion Policy](diffusion-policy.md): the denoising family in detail.

## References

- C. M. Bishop. *Mixture density networks*. Technical report NCRG/94/004, Aston University, 1994.
- C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel and S. Song. *Diffusion Policy: visuomotor policy
  learning via action diffusion*. RSS 2023.
- T. Z. Zhao, V. Kumar, S. Levine and C. Finn. *Learning fine-grained bimanual manipulation with low-cost
  hardware* (ACT). RSS 2023.
