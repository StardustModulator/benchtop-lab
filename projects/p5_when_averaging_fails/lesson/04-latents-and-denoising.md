---
title: "P5 · 4. Latents and denoising"
description: How ACT's variational latent and Diffusion Policy's denoising each try to keep more than one right answer, LeRobot 0.7's settings for both read from the installed code, and what denoising costs every time the robot acts.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P5 · Chapter 4
{ .eyebrow }

# Latents and denoising

Chapter&nbsp;2 showed that one output per observation, trained by regression, is the wrong shape of answer for
this task. There are two well-known ways out, and LeRobot ships one policy for each: give the network an
extra input that says *which* answer to give (ACT's latent), or teach it to *sample* an answer (Diffusion
Policy). This chapter explains both, then reads their settings from the LeRobot you installed.
{ .lead }

## ACT: a latent that names the answer

You met ACT in P3: a transformer that reads the observation and outputs a **chunk** of future actions at
once, 100 of them by default, executed before it looks again ([action chunking](../../concepts/action-chunking.md)).
P3 mentioned the other half of its design, a **conditional variational autoencoder** (CVAE); here it
matters.

While ACT trains, a second, small encoder looks at the *demonstrated* chunk, the actions the expert actually
took next, and squeezes it into a short vector `z`, the **latent**. The main network then predicts the chunk
from the observation *and* `z`. If two demonstrations share an observation but go different ways, `z` can
carry the difference ("this one goes left") so the network does not have to average. A second loss term,
the **Kullback–Leibler (KL) divergence**, pulls the encoder's `z` values towards a standard normal
distribution, so that they stay small and centred on zero; `kl_weight` sets how hard.

The catch is at the robot. When the policy acts there is no demonstrated chunk to encode, so something else
has to stand in for `z`.

!!! question "Predict"

    What should ACT use for `z` when it acts: a random draw from the standard normal, so that it picks a route
    at random, or a fixed value? And if it is fixed, which value, and what will that do to the two routes?

**Run.** `policy_facts.py` reads LeRobot's defaults for both policies from the installed package, and checks
in ACT's source code what it feeds the network as `z` outside training:

```bash
uv run python policy_facts.py
```

<!-- benchtop:output reference/policy-facts.txt -->
```text
LeRobot 0.7.0
ACT
  chunk_size           100      actions predicted per call
  n_action_steps       100      actions executed before the next call
  use_vae              True     train with the variational (CVAE) encoder
  latent_dim           32       size of the latent z
  kl_weight            10.0     weight of the KL term in the loss
  latent at inference  zeros    z when the policy acts (not training)
⋮
```

**Explain.** LeRobot's ACT acts with `z` set to zeros, the centre of the distribution the KL term pulled the
latents towards; the ACT paper does the same. That makes ACT **deterministic**: the same observation always
gives the same chunk. Whatever the latent learned about routes during training, at the robot ACT always asks
for the answer at the centre. That might be one clean route (the network learned that "zero" means, say,
left), or it might be something between the two, like `Blend(w)` in chapter&nbsp;2. Which one you get is an
empirical question, and it is the question the Distinction answers.

Three more details decide which. First, ACT's reconstruction loss is the mean *absolute* error, not the
squared error. Chapter&nbsp;2 showed that, with exactly half the demonstrations each way, this loss is
indifferent among every output between the two modes; but its best answer is the *median*, so as soon as one
route is even slightly more common in the training set (yours will be close to, not exactly, half and half),
the best single answer jumps to that route. That predicts **collapse** onto one route rather than averaging.
Second, the KL term with `kl_weight` 10 pushes hard on the latents; if it wins, the encoder stops putting the
route into `z` at all (*posterior collapse*), and then `z` = 0 tells the network nothing about routes. Third,
ACT executes a whole chunk before it looks again (the command in chapter&nbsp;5 uses 50-action chunks, as in
P4 (P3 used 30): 1.7&nbsp;seconds at 30 frames a second): once a chunk starts around one end, the arm keeps going
that way for a while, which helps it commit to whatever it chose.

## Diffusion Policy: sample, then clean up

Diffusion Policy takes the other road. It never outputs "the" action for an observation; it learns to turn
random noise into a plausible action sequence, and a different noise gives a different, equally plausible
sequence. The [Diffusion Policy](../../concepts/diffusion-policy.md) primer goes through it slowly; in brief:

- **Training.** Take a demonstrated sequence of actions, add Gaussian noise to it at a random strength *k*
  (from barely any to so much that nothing of the original is left), and train a network to predict the
  noise that was added, given the noisy sequence, *k* and the observation. The loss is the squared error on
  the noise.
- **Acting.** Start from pure noise, the size of an action sequence. Ask the network what noise it sees,
  remove a little of it, and repeat, from the strongest noise level down to none. Each repetition is one
  **denoising step**, one pass through the network. What is left is an action sequence.

Squared error is back, so why does it not average? It does average, but over something narrower. The noise
and the clean sequence are tied together (the noisy sequence is a known mix of the two), so predicting the
noise is the same as predicting the clean sequence *given the noisy one*: the network learns the average of
the demonstrations that could have produced this particular noisy sequence. When the noise is strong, that
average does lie between the routes, but acting only takes a small step towards it. As the noise is removed
the sequence itself starts to show which route it is near, and from then on the average given it lies inside
that route. Many small steps from a random start (with, in the default scheme, a little fresh noise added at
each) therefore end in one mode, not between them. Run it twice from different noise and you can get both
routes; each run gives one clean route, not their average.

!!! question "Predict"

    LeRobot's Diffusion Policy predicts a 64-step **horizon** of actions per call and executes 32 of
    them before it plans again. By default it denoises with every one of its 100 training noise levels. How
    many network passes is that for an episode of about 290 control steps (one demonstration's length)? And
    what would you change to make it ten times cheaper?

**Run.** The second half of the same output:

<!-- benchtop:output reference/policy-facts.txt -->
```text
Diffusion Policy
  n_obs_steps          2        observations the policy sees per call
  horizon              64       actions denoised per call
  n_action_steps       32       actions executed before the next call
  noise_scheduler_type DDPM     training and sampling scheme
  num_train_timesteps  100      noise levels in training
  num_inference_steps  None     denoising steps per call (None: all of them)
  prediction_type      epsilon  what the network predicts
```

**Explain.** About 290 steps at 32 actions per call is 10 calls (rounding up), and each call is 100 network
passes with the default **DDPM** scheme (*denoising diffusion probabilistic models*): about 1,000 passes per
episode, where ACT needs one per chunk: 6 with 50-action chunks. Only the
U-Net denoiser repeats; the camera encoders run once per call. But the default U-Net (249&nbsp;million
parameters, `reference/policy-facts.txt`) is itself several times the size of ACT's whole network
(52&nbsp;million), so each pass costs more than one of ACT's, and there are far more of them. `prediction_type: epsilon` confirms that the network
predicts the noise (written ε, *epsilon*), not the action. `n_obs_steps: 2` means each call sees the current
observation and the one before it, so the policy can tell which way the arm is already moving.

## Denoising by hand

You can check that argument yourself on the smallest possible version of the problem. Shrink every
demonstration to one number: how far to the side the cube passes the wall, about &minus;1 on the left route
and +1 on the right, with a little jitter. Anything between &minus;0.5 and +0.5 hits the wall.
`starter/denoise_by_hand.py` draws 200 such demonstrations, each route chosen by a fair coin as in
chapter&nbsp;1, and leaves you four small functions to write, in order:

1. `regression_answer`: the one number a policy trained by squared error gives (chapter&nbsp;2).
2. `add_noise`: training's noising, √ᾱ of the clean value plus √(1&nbsp;&minus;&nbsp;ᾱ) of the noise, where
   ᾱ (*alpha bar*) is how much of the clean signal is left at a noise level: close to 1 at the weakest
   strength *k* above, close to 0 at the strongest.
3. `ideal_denoiser`: the average of the demonstrations *that could have produced* a given noisy number, each
   weighted by how likely it was to produce it. A Diffusion Policy's network learns to approximate exactly
   this from data; here it is computed, so nothing is trained.
4. `ddim_step`: one **DDIM** step (*denoising diffusion implicit models*, the idea behind the scheme the
   P5 notebook acts with): work out the noise that the clean guess implies, then mix the guess and that
   noise at the next, weaker noise level.

The rest of the program (the noise schedule, LeRobot's `squaredcos_cap_v2`, and the loop that denoises
1,000 samples from pure noise, strongest noise first) is written for you. LeRobot spaces its ten DDIM levels
a little differently and clips each clean guess to [&minus;1,&nbsp;1]; the program's docstring says where
that matters. Each unfinished function stops the program with a hint.
To check your four functions, run `P5_CHECK=starter uv run pytest tests/test_p5_denoise.py -q`: the tests
check what each function does, not how it is written.

!!! question "Predict"

    With all four done, the program reports three answers: the regression's one number, the denoiser run
    in a single step from pure noise, and the same denoiser run in ten small steps. For each, what share of
    the answers lands on the left route, the right route and the wall?

**Run.** From the project folder (`solution/denoise_by_hand.py` is the finished version):

```bash
uv run python starter/denoise_by_hand.py
```

<!-- benchtop:output reference/denoise-by-hand.txt -->
```text
Denoising by hand: 200 demonstrations, 89 left (about -1), 111 right (about +1).
The wall is -0.5 < a < 0.5.
  regression (squared error)        one answer +0.10: in the wall
  denoise, 1 step, 1000 samples     left   0.0%  right   0.0%  wall 100.0%
  denoise, 10 steps, 1000 samples   left  45.5%  right  54.4%  wall   0.1%
```

**Explain.** Regression gives one answer, the mean of the demonstrations: +0.10, slightly right of centre
because the coin gave 111 right and 89 left, and in the wall. The one-step denoiser does no better: from pure
noise every demonstration is about equally likely to have produced the sample, so its weighted average is
that same mean, and squared error has averaged again. Ten small steps are different. The first step moves
each sample only a little towards the mean; by the next, the sample is slightly nearer one route, so that
route's demonstrations get more of the weight, and each later step pulls it further in. The samples end on
a route, in close to the demonstrations' own split (45.5&nbsp;% left against 89 of 200, 44.5&nbsp;%), with one
sample in a thousand left in the wall. That is Merit's mode coverage in miniature: both routes, each in
proportion. Try `--steps 2` or `--steps 3` to see how fast the share in the wall falls between one step and
ten.

## Speed against quality

A thousand network passes per episode is slow on a CPU and still noticeable on a GPU; grading 100 exam
episodes multiplies it. The P5 recipe therefore changes two settings (chapter&nbsp;5 shows them in the
training command):

- `--policy.noise_scheduler_type=DDIM`: DDIM (the scheme of the exercise above) trains the same way, but
  can skip noise levels when it samples, taking larger steps;
- `--policy.num_inference_steps=10`: so each call takes 10 denoising steps instead of 100, ten times fewer
  network passes.

Fewer, larger steps cost some precision: each step has to remove more noise at once, and a sample can end
less clean than with 100 small steps. For this task the recipe bets that 10 are enough. That is a
**speed–quality trade-off**, and it is set when the policy acts, not when it trains: you can grade the same
checkpoint with more or fewer steps (see
[Common failures](common-failures.md#the-policy-acts-very-slowly) for how).

!!! note "How long a call takes is not measured here"

    How many seconds a denoising step takes depends on the GPU, the image size and the batch. No reference run
    of P5 on a T4 has been timed yet (ADR-051); when one is, its timing will appear here.

**You keep:** the two policies' settings, and a prediction: which of the two will touch the wall more?
Write it down; chapter&nbsp;5 asks for it.
