---
title: Action chunking
description: Predicting several actions at once, how many of them to play before predicting again, what ACT and temporal ensembling add, and what each choice measured on pick_place.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Action chunking

A policy does not have to choose one action per frame. It can predict the next few dozen actions at once and
play them before it looks again. That one change makes behaviour-cloned policies smoother and cuts the number
of decisions in which an error can compound.
{ .lead }

## Chunks, and how many to play

An **action chunk** is a sequence of $k$ future actions $a_t, a_{t+1}, \dots, a_{t+k-1}$ predicted from one
observation $o_t$. Two numbers describe how a chunking policy runs; in LeRobot's configuration they are:

| Setting | Meaning | Example |
| --- | --- | --- |
| `chunk_size` | How many actions the policy predicts from one observation ($k$) | 30, one second at 30&nbsp;fps |
| `n_action_steps` | How many of them are played before the policy predicts a new chunk | 30: play the whole chunk |

Training is unchanged in spirit: the target for frame $t$ is the expert's next $k$ actions, and the loss
compares the whole predicted chunk with them. With `chunk_size = n_action_steps = 1` you get the plain
one-action-per-frame policy of the [behaviour cloning](behaviour-cloning.md) primer.

Why it helps:

- **Fewer decisions to get wrong.** A 260-frame episode played in chunks of 30 takes 9 decisions, not 260,
  so there are fewer steps at which a small error feeds into the next input.
- **Smooth, consistent motion.** One prediction yields a coherent second of motion. A per-frame policy in a
  state between two demonstrations can alternate between them, and the arm shakes (the `jitter` failure).
- **Pauses and timing.** Demonstrations contain moments where the expert waits (for the gripper to close,
  say). A single observation often cannot tell "wait" from "go"; a chunk carries the whole timing.

The cost is that the policy plays the rest of a chunk *open loop*: if the cube slips in frame 3 of 30, the
policy notices only when it looks again, 27 frames later.

## ACT and temporal ensembling

**ACT** (Action Chunking with Transformers, Zhao et al., 2023) is a policy built around chunks: a
transformer encoder reads the observation, a decoder outputs the whole chunk at once, and during training a
small conditional variational autoencoder (CVAE) gives the decoder a latent "style" variable so that
demonstrations that do the same thing in different ways are not averaged into one blurry action. At test time
the latent is set to zero.

ACT can also replay its chunks with **temporal ensembling**: it predicts a new chunk at *every* step
(`n_action_steps = 1`) and averages, for the current step, all the actions that earlier chunks predicted for
it, with weights $w_i = e^{-m i}$ where $w_0$ belongs to the *oldest* prediction ($m$ is
`temporal_ensemble_coeff`; 0.01 in the ACT paper, which gives older predictions slightly more weight). That smooths the motion and keeps the policy reacting every frame, at 30 times the inference cost.

## Measured on `pick_place`

These were graded on 30 `val` seeds while P3's recipes were tuned
([`baselines/calibration/p3-tuning.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-tuning.json));
each row is one training run on clean demonstrations, so read the intervals before the counts:

| Policy (state + object poses) | Demonstrations | How chunks are played | `val` successes | 95% interval |
| --- | --- | --- | ---: | --- |
| MLP, chunks of 30 | 400 | all 30 | 8 / 30 | <span class="interval">[0.14, 0.44]</span> |
| the same checkpoint | 400 | first 10 of each 30 | 2 / 30 | <span class="interval">[0.02, 0.21]</span> |
| ACT, chunks of 30 | 100 | all 30 | 4 / 30 | <span class="interval">[0.05, 0.30]</span> |
| the same checkpoint | 100 | first 10 of each 30 | 1 / 30 | <span class="interval">[0.01, 0.17]</span> |
| the same checkpoint | 100 | temporal ensembling, $m = 0.01$ | 3 / 30 | <span class="interval">[0.03, 0.26]</span> |

The same MLP checkpoint failed by `jitter` 20 times when it played whole chunks and 26 times when it
re-planned every 10 frames: on these policies, looking more often meant switching between disagreeing
plans more often. ACT behaved differently: re-planning every 10 frames and temporal ensembling (a new
chunk every frame) both left it hesitating, 11 `timeout_hesitation` failures each against 1 when it played
whole chunks, while ensembling removed its `jitter` failures entirely (7 → 0). Re-planning often, averaged
or not, can leave the arm between two plans, following neither.

!!! note "Thirty episodes cannot rank most of these"

    Every interval in the table overlaps the others. Only the exam grades of P3, with 100 seeds per policy,
    set its thresholds; the [comparison primer](comparing-policies.md) shows how to tell when a difference
    is real.

## Where to go next

- [P3 · Your first policy](../projects/p3_first_policy/index.md) trains an MLP and ACT with 30-step chunks
  and compares them.
- [Normalization statistics](normalization.md): what ACT and the MLP see as input.

## References

- T. Z. Zhao, V. Kumar, S. Levine and C. Finn. *Learning fine-grained bimanual manipulation with low-cost
  hardware* (ACT). RSS 2023.
- LeRobot's `ACTConfig` and `ACTTemporalEnsembler` (`lerobot.policies.act`), which define
  `chunk_size`, `n_action_steps` and `temporal_ensemble_coeff`.
