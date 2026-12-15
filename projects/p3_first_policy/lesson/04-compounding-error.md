---
title: "P3 · 4. Compounding error"
description: Why a behaviour-cloned policy with a tiny training loss fails on states the expert never visited, what the measured runs on pick_place show, and how noise-injected demonstrations fix most of it.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P3 · Chapter 4 of 8
{ .eyebrow }

# Compounding error

Your MLP predicts the expert's actions almost perfectly on the expert's own frames, and still fails a large
share of the practice seeds. This chapter explains why, with runs measured on this task, and why the
demonstrations you recorded in chapter 1 were deliberately pushed off course.
{ .lead }

## The policy writes its own test set

During training, every input comes from the expert's trajectory. During an episode, every input after the
first comes from *the policy's own* trajectory. If the policy's action at frame $t$ is slightly off, the
observation at frame $t+1$ is one the expert never produced, and the network's prediction there is less
reliable. That error moves the arm further from anything in the dataset, and so on: errors **compound**.

The textbook name is **covariate shift**: the inputs at test time come from a different distribution than
the inputs at training time, because the policy, not the expert, chose the actions that led to them. The
[behaviour cloning primer](../../concepts/behaviour-cloning.md) gives the classic result: the expected number of mistakes can grow
with the *square* of the episode length.

## Evidence: graded on its own training seeds

A calibration run trained an early MLP (10-step chunks, 100 *clean* demonstrations, no pushes) and graded it on 20
of the very seeds it was trained on: the same start positions of cube and box as 20 of its demonstrations
([`p3-tuning.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-tuning.json),
run `mlp_m1_train`).

!!! question "Predict"

    The policy has seen a perfect demonstration from each of these 20 start states and was trained to
    imitate it. How many of the 20 do you expect it to complete?

??? example "Run (recorded) and explain"

    It succeeded on **4 of 20**. Starting from exactly the demonstrated state is not enough: after a few
    frames of slightly-off actions the arm is somewhere the demonstration never went. On 30 unseen practice
    seeds the same policy succeeded twice. The gap between "seen start" and "unseen start" is small next to
    the gap between "predicting the expert" and "being the expert".

## Evidence: what the demonstrations change

The same MLP recipe as your chapter 2 run (30-step chunks), trained once on each dataset and graded on P3's
100 exam seeds during calibration
([`p3-exam.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/calibration/p3-exam.json)):

| Demonstrations | Exam successes | 95% interval | `jitter` failures | `missed_grasp` failures |
| --- | ---: | --- | ---: | ---: |
| 400 clean | 19 / 100 | <span class="interval">[0.13, 0.28]</span> | 72 | 0 |
| 1,000 clean | 35 / 100 | <span class="interval">[0.26, 0.45]</span> | 24 | 17 |
| 400 with `--noise 1.0` (yours) | 54 / 100 | <span class="interval">[0.44, 0.63]</span> | 14 | 19 |

<figure class="chart-figure">
<div class="chart-scroll" tabindex="0" role="region" aria-labelledby="fig-p3-demonstrations">
--8<-- "projects/p3_first_policy/lesson/figures/demonstrations.svg"
</div>
<figcaption id="fig-p3-demonstrations">The same MLP recipe trained on three sets of demonstrations and graded on the 100 exam seeds, with 95% Wilson intervals. Noise-injected demonstrations beat two and a half times as many clean ones. Data: <code>baselines/calibration/p3-exam.json</code>.</figcaption>
</figure>

!!! question "Predict"

    Before reading the explanation: why would 400 demonstrations with deliberate mistakes in them beat
    1,000 perfect ones?

??? example "Explain"

    Clean demonstrations all follow the expert's own path, so the states *next to* that path, which is where
    a slightly wrong policy ends up, are almost absent from the data. More clean data covers more start
    positions but not more recoveries. The pushes in `--noise 1.0` put the arm a little off the path in
    every episode, and the dataset labels each of those off-path states with the expert's planned target,
    which points back to the path (the idea is DART, Laskey et al., 2017). The policy learns what to do *after* a mistake, which is exactly the situation compounding
    error creates.

    The failure categories tell the same story. With clean data, most failures are `jitter`: the arm shakes
    between two predictions in a state the data does not cover. With pushed data, `jitter` falls from 72 to
    14 and `missed_grasp` becomes the largest category (19 of the 46 failures), a precision problem at the end of the reach
    rather than a lost policy. Note that 1,000 clean demonstrations also cut `jitter` to a third: more data does
    help, just less per demonstration.

!!! note "One training run each"

    Each row is a single training run, and a different training seed moves the result. For the last row's
    recipe that was measured: three training seeds gave 54, 56 and 59 of 100 (see
    [chapter 6](06-compare-on-the-exam.md#one-run-is-one-sample)). The differences in this table, 16 and 35
    points, are much larger than that 5-point spread, and the intervals of the first and last rows do not
    overlap.

## What else reduces compounding error

- **Action chunking**: fewer, longer decisions, so fewer chances to drift. That is chapter 5.
- **DAgger** (Ross et al., 2011): run the policy, ask the expert what it *should* have done in the states
  the policy visited, add those labels, retrain. Very effective, but it needs an expert you can ask about
  any state. Benchtop Lab's `pick_place` expert plans its motion once per episode, so it cannot, and a human
  teleoperator rarely has the patience.
- **More, more varied data**: helps, at a cost (the second row).

!!! tip "Optional experiment"

    Record 400 clean demonstrations, train the chapter 2 recipe on them, and practice-grade the result,
    each into its own folder so nothing of chapter 2 is overwritten:

    ```bash
    uv run benchtop demo pick_place --cameras none --episodes 400 --max-attempts 1000 \
      --out outputs/demos-clean --repo-id local/pick_place-clean-400
    OMP_NUM_THREADS=2 uv run lerobot-train \
      --policy.type=benchtop_mlp --policy.discover_packages_path=benchtop_core.policies.mlp \
      --policy.hidden_dims='[256,256,256]' --policy.chunk_size=30 --policy.n_action_steps=30 \
      --policy.optimizer_lr=0.001 --policy.device=cpu --policy.push_to_hub=false \
      --dataset.repo_id=local/pick_place-clean-400 --dataset.root=outputs/demos-clean \
      --steps=20000 --batch_size=256 --num_workers=2 --save_freq=20000 --log_freq=1000 \
      --trackio.enable=false --output_dir=outputs/train/mlp-clean --job_name=mlp-clean
    uv run benchtop grade . --policy mlp=outputs/train/mlp-clean/checkpoints/last/pretrained_model \
      --suites practice --no-videos --out outputs/grade-mlp-clean
    ```

    The calibration run of that recipe scored 8 of 30 practice seeds, against 14 of 30 for the reference
    run on pushed data (chapter 3); compare with your own chapter 3 number. It costs about as much
    computing as chapter 2 and is not graded, but nothing makes the point as well as your own two report
    cards side by side.

Write one or two sentences in your notes: *why not just collect more clean data?* You will use it in the
Distinction reflection.
