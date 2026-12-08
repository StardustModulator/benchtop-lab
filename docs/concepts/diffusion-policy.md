---
title: Diffusion Policy
description: How Diffusion Policy turns random noise into an action sequence by repeated denoising, what it is trained to predict, why that keeps several modes, and the speed–quality trade-off of DDPM and DDIM sampling in LeRobot.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Diffusion Policy

Diffusion Policy does not predict an action. It learns to clean noise off an action sequence, and acts by
starting from pure noise and cleaning it, step by step, into a sequence that looks like a demonstration. The
same idea generates images; here it generates robot motions, and it keeps every mode of the demonstrations.
{ .lead }

## Adding noise: the forward process

Take a demonstrated action sequence $A^0$ (in LeRobot's default, a **horizon** of 64 actions of the six joints). Choose a noise level $k$ between 1 and $K$ (LeRobot's default $K$ is 100) and a sample of
Gaussian noise $\varepsilon$ the same shape as $A^0$. The noisy sequence is

$$
A^k = \sqrt{\bar\alpha_k}\,A^0 + \sqrt{1 - \bar\alpha_k}\,\varepsilon,
$$

where the **noise schedule** $\bar\alpha_k$ falls from nearly 1 at $k = 1$ (barely any noise) to nearly 0 at
$k = K$ (nothing of $A^0$ is left). No learning is involved: this is how training examples are made.

## Learning to denoise

A network $\varepsilon_\theta(A^k, k, o)$ sees the noisy sequence, the noise level and the observation $o$,
and is trained to predict the noise that was added, with the squared error

$$
\mathcal{L} = \mathbb{E}\,\big\lVert \varepsilon - \varepsilon_\theta(A^k, k, o) \big\rVert^2.
$$

This is LeRobot's `prediction_type: epsilon` (it can also predict $A^0$ itself, `sample`). In LeRobot the
network is a 1-D U-Net over the time axis of the action sequence, conditioned on the observation through
FiLM layers (a per-channel scale and shift computed from the observation), and the observation is the last
`n_obs_steps` frames, two by default, each camera's image encoded by its own ResNet-18 (LeRobot 0.7's default: a separate encoder per camera).

Squared error usually averages (see [Multimodal demonstrations](multimodal-actions.md)), and it does here
too, but over something narrower. Because $A^k$ is a known mix of $A^0$ and $\varepsilon$, predicting the noise
is the same as predicting the clean sequence from the noisy one: the best $\varepsilon_\theta$ corresponds to
$\mathbb{E}[A^0 \mid A^k, k, o]$, the average of the demonstrations that could have produced *this* noisy
sequence. At high noise that average lies between the modes. At low noise $A^k$ already shows which mode it
is near, and the average given it lies inside that mode. (That is also why `prediction_type: sample`, which
predicts $A^0$ directly, works as well.)

## Acting: the reverse process

To act, start from $A^K \sim \mathcal{N}(0, I)$, pure noise. For $k = K, K-1, \dots, 1$: predict the noise
with $\varepsilon_\theta(A^k, k, o)$, remove the right fraction of it, and (in DDPM) add back a little fresh
noise. Each step is one pass through the network, a **denoising step**. The last step leaves an action
sequence $A^0$. Each step moves only a little towards the current average, and the
next step's average is taken given the new, slightly less noisy sequence, so the sample drifts into one mode
and is then cleaned within it. The random start, and in DDPM the fresh noise of each step, decide which mode;
the denoising makes the sample a clean member of that mode instead of a blend.

Diffusion Policy then plays the first `n_action_steps` actions of the sequence (32 of 64 by default) and
plans again from the new observation: a **receding horizon**. Because each new plan is conditioned on the
last two observations, in which the arm is already moving one way, it tends to continue that way.

## Speed against quality

The reverse process runs $K$ network passes per plan in **DDPM** (*denoising diffusion probabilistic models*),
LeRobot's default: 100. **DDIM** (*denoising diffusion implicit models*) trains the same way but samples on a
subset of the noise levels, deterministically, so `num_inference_steps` can be much smaller than $K$:

| Sampler | Network passes per plan | Per 290-step episode, 32 actions per plan |
| --- | ---: | ---: |
| DDPM, all 100 levels (LeRobot's default) | 100 | about 1,000 |
| DDIM, 10 steps (P5's recipe) | 10 | about 100 |

Fewer, larger steps cost some sample quality: each step must remove more noise at once. The number is chosen
when the policy acts, not when it trains. How many seconds a pass takes depends on the hardware; P5's GPU
recipe has not been timed on a T4 yet (ADR-051).

## LeRobot's settings

From `DiffusionConfig` in LeRobot 0.7, read by P5's `policy_facts.py`
(`projects/p5_when_averaging_fails/reference/policy-facts.txt`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `n_obs_steps` | 2 | observations per call |
| `horizon` | 64 | actions denoised per call |
| `n_action_steps` | 32 | actions played before the next call |
| `noise_scheduler_type` | DDPM | training and sampling scheme |
| `num_train_timesteps` | 100 | noise levels $K$ |
| `num_inference_steps` | None | denoising steps per call (None: all $K$) |
| `prediction_type` | epsilon | the network predicts the noise |

## Where to go next

- [P5 · When averaging fails](../projects/p5_when_averaging_fails/index.md) trains Diffusion Policy and ACT
  on two-route demonstrations and measures which one averages.
- [Action chunking](action-chunking.md): ACT's way of predicting many actions at once.

## References

- C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel and S. Song. *Diffusion Policy: visuomotor policy
  learning via action diffusion*. RSS 2023.
- J. Ho, A. Jain and P. Abbeel. *Denoising diffusion probabilistic models*. NeurIPS 2020.
- J. Song, C. Meng and S. Ermon. *Denoising diffusion implicit models*. ICLR 2021.
- LeRobot's `DiffusionConfig` and `DiffusionPolicy` (`lerobot.policies.diffusion`).
