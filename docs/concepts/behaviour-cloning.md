---
title: Behaviour cloning and compounding error
description: Behaviour cloning as supervised learning, why its small mistakes compound into covariate shift, and how noise-injected demonstrations (DART) teach a policy to recover.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Behaviour cloning and compounding error

Behaviour cloning trains a policy to copy an expert, one frame at a time, exactly as you would train any
supervised model. It is the simplest way to learn a skill from demonstrations, and it fails in one
characteristic way: small mistakes push the robot into states the expert never showed it.
{ .lead }

## Copying an expert is supervised learning

A **demonstration** is a recording of an expert doing the task: at every frame, what the robot observed
and what the expert commanded. In a LeRobot dataset of `pick_place` those are `observation.state` (six joint
positions), `observation.environment_state` (the cube's and the box's positions and orientations) and `action`
(the six joint targets the expert sent at 30 frames a second).

A **policy** $\pi_\theta$ maps an observation $o$ to an action $a$; $\theta$ are its weights. **Behaviour
cloning** (BC) fits $\theta$ so that the policy's action is close to the expert's on every recorded frame,
for example by minimising the mean squared error

$$
\mathcal{L}(\theta) = \frac{1}{N} \sum_{i=1}^{N} \lVert \pi_\theta(o_i) - a_i \rVert^2
$$

over the $N$ frames of the dataset. That is regression, nothing more: the frames are treated as independent
examples, shuffled into batches, and the **training loss** $\mathcal{L}$ measures how well the policy
predicts the expert *on the expert's own frames*.

## Why the loss does not predict success

At test time nobody hands the policy the expert's frames. The policy acts, the arm moves, and the next
observation depends on what the policy just did. If its first action is off by half a degree, the second
observation is one the expert's recording never contained, and the policy's prediction there may be off by
more. Errors feed the next input; they **compound**.

The formal name is **covariate shift**: the distribution of observations the policy meets when it acts
differs from the distribution it was trained on. Ross and Bagnell (2010) showed that a behaviour-cloned
policy that errs with probability $\epsilon$ per step can, in the worst case, make a number of mistakes
over an episode that grows with the *square* of the episode length $T$, roughly $T^2 \epsilon$; Ross,
Gordon and Bagnell (2011) showed that training on the states the policy actually visits (DAgger, below)
brings that down to linear in $T$. A `pick_place` episode is about 260 frames long, so $T^2$ is large.

```mermaid
---
title: Compounding error
accTitle: Compounding error
accDescr: The expert's path and the policy's path start together; each small mistake moves the policy to a state the expert never visited, so the next mistake is larger and the paths diverge.
---
flowchart LR
  s0["start state<br/>(seen in training)"] --> s1["small error<br/>(nearly seen)"]
  s1 --> s2["larger error<br/>(rarely seen)"]
  s2 --> s3["unfamiliar state<br/>(never seen)"]
  s3 --> f["failure:<br/>jitter, missed grasp"]
```

This is why Benchtop Lab grades a policy by running it, not by its loss. Two policies with the same final
loss can differ by tens of points of success; a loss that keeps falling can hide a policy that never lifts
the cube.

## Teaching recovery: noise-injected demonstrations

If the policy fails because it never saw how to come back from a mistake, show it. **DART** (Disturbances
for Augmenting Robot Trajectories, Laskey et al., 2017) records demonstrations while *disturbing the
executed action*: the arm is pushed slightly off the expert's path, while the dataset records, at every
frame, the target the expert wanted. Each disturbed state then comes labelled with an action that points back
towards the expert's path.

`benchtop demo --noise 1.0` does this for the scripted experts: it adds a smooth random disturbance with a
standard deviation of 1° to each arm joint's executed target (never the gripper's) and keeps the expert's
clean targets in the dataset. The `pick_place` expert does not replan: it computes its whole motion once, at
the start of the episode, and the arm's position controller pulls the disturbed arm back towards each
planned target. When a push makes the grasp miss, nothing corrects it, the episode times out and is left
out, as any failed demonstration is (61 of the 461 tried for P3's dataset).

## Measured on `pick_place`

These are calibration grades of one recipe (an MLP predicting 30-step action chunks, the same training loop each
time) on P3's 100 exam seeds, recorded in
[`baselines/calibration/p3-exam.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-exam.json):

| Demonstrations | Exam successes | 95% interval | Episodes failed by `jitter` |
| --- | ---: | --- | ---: |
| 400 clean | 19 / 100 | <span class="interval">[0.13, 0.28]</span> | 72 |
| 1,000 clean | 35 / 100 | <span class="interval">[0.26, 0.45]</span> | 24 |
| 400 with 1.0° noise | 54 / 100 | <span class="interval">[0.44, 0.63]</span> | 14 |

`jitter` is the [failure category](failure-taxonomy.md#jitter) for an arm that shakes: its joint motion is
far less smooth than any demonstration's (the root-mean-square *jerk*, the rate of change of acceleration, of at least 40,000&nbsp;deg/s³). A policy in a state
between demonstrated ones gets predictions that disagree from one chunk to the next, and the arm jumps
between them. Noise-injected demonstrations cut those failures from 72 to 14 at the same data volume, and beat
two and a half times as much clean data. Each recipe was trained once, so a part of each gap may be the
training run's luck; P3 measures that too.

??? example "Explain: why not just collect more clean data?"

    More clean demonstrations cover more *start* states, but every one of them follows the expert's own
    path, so the states just off that path stay rare. Noise-injected demonstrations put training data
    exactly where a slightly wrong policy ends up. That is the idea behind DAgger (Ross et al., 2011),
    which asks an expert, online, to label the states the *policy* visits; DART gets similar data without
    needing the expert online during training.

## Where to go next

- [Action chunking](action-chunking.md): another answer to compounding error, predicting several actions
  at once.
- [Normalization statistics](normalization.md): what the policy actually sees as input.
- [P3 · Your first policy](../projects/p3_first_policy/index.md) trains both policies and measures all of
  this on held-out seeds.

## References

- S. Ross and J. A. Bagnell. *Efficient reductions for imitation learning.* AISTATS 2010.
- S. Ross, G. Gordon and J. A. Bagnell. *A reduction of imitation learning and structured prediction to
  no-regret online learning* (DAgger). AISTATS 2011.
- M. Laskey, J. Lee, R. Fox, A. Dragan and K. Goldberg. *DART: Noise injection for robust imitation
  learning.* CoRL 2017.
