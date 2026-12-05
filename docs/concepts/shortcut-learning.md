---
title: Shortcut learning and out-of-distribution tests
description: Why a policy can learn an easy cue that works on its training data and fails elsewhere, and how Benchtop Lab's visual perturbation suites test for it one factor at a time on held-out seeds.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Shortcut learning and out-of-distribution tests

A policy that succeeds on episodes like its training data may have learned the task, or may have learned a
cue that merely happened to go with the task in every example it saw. Only a test that breaks the coincidence
tells the two apart.
{ .lead }

## Terms

Shortcut
:   A cue that predicts the right action on the training data but is not the reason the action is right; for
    example "the cube is the only orange thing in view" when every demonstration had only one orange thing.

Shortcut learning
:   A network adopting a shortcut because it is easier to pick up than the intended cue. Nothing in training
    can reveal it: on training-like data, the shortcut and the real cue give the same answers.

In distribution, out of distribution (OOD)
:   Inputs drawn the same way as the training data, and inputs that differ from it in some respect. A
    *controlled* OOD test changes one known factor and nothing else.

Perturbation
:   In Benchtop Lab, a controlled change to an episode, named `family:severity` (e.g. `lighting:2`), drawn from
    the episode's seed. The **visual** families (`lighting`, `camera_pose`, `distractors`, `textures`) change
    only what the cameras see: the cube's pose, the physics and so the outcome of any fixed sequence of actions
    are identical with and without them.

Robustness profile
:   A policy's success on the nominal suite beside its success under each perturbation, each with an interval.

## Worked example: few pixels, hard test

P4 measured how much each visual family changes the first frame of 20&nbsp;episodes, against the same
episode without it ([chapter&nbsp;5](../projects/p4_seeing_is_believing/05-shortcuts-and-robustness.md)).
At severity&nbsp;2, the share of front-camera pixels that visibly change is:

| Family | Pixels visibly changed (front) | In the default training augmentation? |
| --- | ---: | --- |
| `lighting` | 91.1&nbsp;% | partly (brightness, contrast, hue) |
| `textures` | 50.1&nbsp;% | no |
| `camera_pose` | 26.4&nbsp;% | partly (small shifts and turns) |
| `distractors` | 2.2&nbsp;% | no |

If difficulty followed pixel distance, `distractors` would be the easiest test. It can be the hardest for a
vision policy, because it targets a likely shortcut: a policy that learned "reach for the object that is
not the box" now has two or three candidates (at severity&nbsp;2 in colours far from the cube's, at
severity&nbsp;3 one a near-copy of it), and nothing in its training ever made it choose. `lighting`
moves almost every pixel but keeps every object in place, and the augmentation has shown the policy dimmer and
tinted scenes already. *How far* an input moves matters less than *which cue* the change breaks.

## How Benchtop Lab tests for shortcuts

- **One factor at a time.** Each suite changes one family; a drop is attributable to it.
- **Same physics.** A visual perturbation changes only the images, so on a given seed the episode is
  physically the one it would be without it: a visual drop is a perception failure, not a harder episode.
- **Held-out seeds.** Exam seeds never appear in training or practice (ADR-028), so a policy cannot have
  memorised them.
- **Intervals, not single numbers.** A drop counts only when the [difference of two success
  rates](comparing-policies.md) excludes zero.
- **Ablations.** Removing an input (P4 removes the wrist camera) and grading again on the same seeds shows
  what that input contributed, and which suites depended on it.

## Further reading

- Geirhos et al., [*Shortcut learning in deep neural networks*](https://arxiv.org/abs/2004.07780) (2020).
- Tobin et al., [*Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real
  World*](https://arxiv.org/abs/1703.06907) (2017), the case for randomising appearance during training.
- Used in [P4 · Seeing is believing](../projects/p4_seeing_is_believing/index.md).
