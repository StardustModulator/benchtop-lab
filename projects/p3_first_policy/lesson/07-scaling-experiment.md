---
title: "P3 · 7. The scaling experiment"
description: Predict, then measure, how the MLP's success grows with the number of demonstrations (25, 50 and 100), and learn which differences 30 practice seeds can and cannot resolve.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P3 · Chapter 7 of 8
{ .eyebrow }

# The scaling experiment

How many demonstrations does a policy need? Everyone has a guess; few people measure it. In this chapter you
write your prediction down first, then train the chapter 2 recipe on 25, 50 and 100 demonstrations and plot
what happened, with intervals.
{ .lead }

## The design

| Choice | Setting | Why |
| --- | --- | --- |
| Policy | the chapter 2 MLP recipe, unchanged | change one variable at a time |
| Data | 25, 50 and 100 demonstrations with `--noise 1.0`; your chapter 2 policy (400 demonstrations) as the fourth point | the same recording settings as your graded policy |
| Training budget | 20,000 steps of 256 samples at every size | the same number of updates, so only the data differs |
| Measurement | the `practice` suite: 30 `val` seeds | cheap, and it keeps the exam seeds unseen |

The demonstrations come from the same seeds in the same order, and the expert and its pushes are seeded per
episode, so the 25-demonstration dataset is exactly the first 25 episodes of the 50, and so on: each size
*adds* data, nothing else changes.

Keeping the step count fixed means a small dataset is seen many more times (about 790 passes for 25
demonstrations, against 49 for 400). That is a choice, not the only reasonable one; say in your explanation
whether you think it helped or hurt the small sizes.

## Predict first

!!! question "Predict, and write it down before any run"

    For 25, 50 and 100 demonstrations, how many of the 30 practice seeds will the MLP complete? Your
    400-demonstration policy from chapter 2 is the fourth point: its practice grade in chapter 3 (the
    reference run completed 14 of 30). Write the three numbers, and one or two sentences on *why*, as the
    `scaling_prediction` section of `reflections.md` now, one line per size. If you have no
    `reflections.md` yet, copy the template first; it has the three headings the grader looks for, with
    a `?` for each prediction:

    ```bash
    cp starter/reflections.md reflections.md
    ```

    The section looks like this; replace each `?` with a whole number from 0 to 30 (for example
    `- 25 demonstrations: 12 of 30`, a format example, not a hint):

    ```markdown
    ## scaling_prediction

    - 25 demonstrations: ? of 30
    - 50 demonstrations: ? of 30
    - 100 demonstrations: ? of 30

    Why: …
    ```

The grade checks that each prediction was saved before that size's practice grade ran. That is not bureaucracy: a prediction
written after the result is a rationalisation, and the gap between what you expected and what happened is
the most useful thing this experiment can teach you.

## Run it

!!! info "The longest computing of the project"

    Three training runs as long as chapter 2's (34&nbsp;minutes each on the reference machine: the step
    count, not the dataset, sets the time), plus a short recording and a practice grade of about a minute
    per size: about two hours in all. Start it and leave it, overnight if you like.

The starter code has a script that runs the experiment for you. First, with your predictions saved, ask it
for the plan; `--dry-run` checks the predictions and prints every command without running any:

```bash
uv run python starter/scaling.py --dry-run
```

```text
25 demonstrations
$ uv run benchtop demo pick_place --cameras none --episodes 25 --noise 1.0 --max-attempts 1000 --out outputs/scaling/demos-25 --repo-id local/pick_place-noise-25
$ OMP_NUM_THREADS=2 uv run lerobot-train --policy.type=benchtop_mlp … --output_dir=outputs/scaling/mlp-25 --job_name=mlp-25
Prediction read from reflections.md: 3 of 30.
$ uv run benchtop grade . --policy mlp=outputs/scaling/mlp-25/checkpoints/last/pretrained_model --suites practice --no-videos --out outputs/scaling/grade-25
…
Dry run: nothing was run or written.
```

This is the reference run's plan, so it reads that run's prediction for 25 demonstrations (3 of 30); yours
prints your own number.

(The `…` stands for the rest of chapter 2's training flags and for the 50 and 100 blocks.) If a size has no
prediction yet, the script refuses to start, before anything runs:

```text
reflections.md has no prediction for 25 demonstrations.
Likely cause: Every size needs its prediction in the scaling_prediction section before it runs.
Next step: Add the line `- 25 demonstrations: <successes> of 30` under `## scaling_prediction` in reflections.md, then run the script again.
```

Then run it for real:

```bash
uv run python starter/scaling.py
```

For each size it records the demonstrations, trains, reads your prediction for that size again, and
practice-grades the checkpoint, printing each command before it runs. Your chapter 2 policy, trained on the
400 demonstrations in `outputs/demos-noise`, is practice-graded as a fourth point with no prediction (add
`--no-baseline` to leave it out): the same checkpoint on the same 30 seeds as chapter 3, so it scores what
it scored there. After every size the script rewrites the two hand-in files:

| File | What it holds |
| --- | --- |
| `outputs/scaling.json` | one row per size: demonstrations, your prediction and when it was read, the dataset, checkpoint and grade it came from, successes and the 95% interval |
| `outputs/scaling.svg` | practice success against demonstrations on a logarithmic axis, with intervals and your predictions |

You can stop it at any time with ++ctrl+c++: finished datasets, checkpoints and grades are kept, and running
the same command carries on from the first unfinished step. If memory is short, `--workers 2` gives each
practice grade fewer worker processes.

??? note "What the script runs, if you would rather type it"

    These are the chapter 1, 2 and 3 commands with the size in every path, once per size:

    ```bash
    for N in 25 50 100; do
      uv run benchtop demo pick_place --cameras none --episodes $N --noise 1.0 \
        --max-attempts 1000 --out outputs/scaling/demos-$N --repo-id local/pick_place-noise-$N
      OMP_NUM_THREADS=2 uv run lerobot-train \
        --policy.type=benchtop_mlp --policy.discover_packages_path=benchtop_core.policies.mlp \
        --policy.hidden_dims='[256,256,256]' --policy.chunk_size=30 --policy.n_action_steps=30 \
        --policy.optimizer_lr=0.001 --policy.device=cpu --policy.push_to_hub=false \
        --dataset.repo_id=local/pick_place-noise-$N --dataset.root=outputs/scaling/demos-$N \
        --steps=20000 --batch_size=256 --num_workers=2 --save_freq=20000 --log_freq=1000 \
        --trackio.enable=false --output_dir=outputs/scaling/mlp-$N --job_name=mlp-$N
      uv run benchtop grade . --policy mlp=outputs/scaling/mlp-$N/checkpoints/last/pretrained_model \
        --suites practice --no-videos --out outputs/scaling/grade-$N
    done
    ```

    Typing them gives you the same datasets, checkpoints and grades, but not the two hand-in files: run
    `uv run python starter/scaling.py` afterwards. It finds every finished step, runs nothing again, and
    writes `outputs/scaling.json` and `outputs/scaling.svg`. It reads your predictions at that point, after
    the grades you typed, so `scaling_predicted` does not count them. To have a size's prediction count,
    delete its `outputs/scaling/grade-N` folder before you run the script: it then grades that size again
    just after reading the prediction (about a minute per size).

## Reading the result

Open `outputs/scaling.svg`. It plots success against the number of demonstrations on a logarithmic axis
(each doubling of the data is the same step), with each point's 95% interval and your prediction beside it.
(The reference figure below lays the same data out as one row per size.)

!!! question "Before you explain it"

    With 30 episodes per point, a Wilson interval is about ±0.17 (0.34 wide) in the middle of the range, and
    the interval for the *difference* of two such points is wider still: about ±0.24 for 15 of 30 against
    15 of 30. Which of your differences between neighbouring sizes are larger than that? Use the
    [comparison primer](../../concepts/comparing-policies.md) rather than eyeballing overlaps: two
    intervals can overlap and the difference still be resolved, or not overlap by much and be fragile.

Things worth discussing in your `scaling_explanation`:

- Where the curve rises fastest, and whether 30 seeds per point can show it.
- Whether more of the *same kind* of data is what this policy lacks, given chapter 4's table (1,000 clean
  demonstrations: 35 of 100 on the exam; 400 pushed ones: 54).
- What you would run next, and how many episodes it would need to give a clear answer.

## The reference run

Open this after your own run, not before your prediction: the point of predicting is to find out
what *you* expected.

<details class="example" markdown="1">
<summary>The reference run (open it after your own run)</summary>

The reference run of the script, with the predictions in the reference solution's reflections, recorded
[`reference/scaling.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p3_first_policy/reference/scaling.json)
and the practice grades beside it. Its 400-demonstration row is the chapter 3 practice grade of the
reference policy (`baselines/calibration/p3-lesson.json`): that checkpoint was trained on a dataset
outside the project folder, so the script left it out, and `scaling.json` has three rows where yours will
have four.

| Demonstrations | Predicted | Completed of 30 | 95% interval |
| ---: | ---: | ---: | --- |
| 25 | 3 | 3 | [0.03, 0.26] |
| 50 | 6 | 3 | [0.03, 0.26] |
| 100 | 9 | 10 | [0.19, 0.51] |
| 400 (your chapter 2 policy) | – | 14 | [0.30, 0.64] |

<figure class="chart-figure">
<div class="chart-scroll" tabindex="0" role="region" aria-labelledby="fig-p3-scaling">
--8<-- "projects/p3_first_policy/lesson/figures/scaling.svg"
</div>
<figcaption id="fig-p3-scaling">The reference run of the scaling script: practice success of the chapter 2 MLP recipe at 25, 50 and 100 noise-injected demonstrations, each with its 95% Wilson interval and the prediction written before it ran, and chapter 3's 400-demonstration policy as the last row. Every interval spans more than a fifth of the axis: 30 seeds per point resolve only large steps. Data: <code>reference/scaling.json</code> and <code>baselines/calibration/p3-lesson.json</code>.</figcaption>
</figure>

!!! question "Explain before you read on"

    Is the flat step from 25 to 50 demonstrations a real plateau? Work out the interval of the difference
    for 3 of 30 against 3 of 30, and for 3 of 30 against 10 of 30.

??? success "The intervals, worked out"

    Of the three steps between neighbouring sizes, only one is resolved at 95% (Newcombe): 50 to 100
    demonstrations, +0.23 with an interval of +0.02 to +0.42, and only just. The step from 25 to 50 is
    zero, −0.17 to +0.17, and the step from 100 to 400 is +0.13, −0.11 to +0.36: with 30 seeds per point
    neither can be told apart from no change. Further apart, the differences grow and are resolved (25
    against 100: +0.23, +0.02 to +0.42; 25 or 50 against 400: +0.37, +0.14 to +0.55).

    Hold even the resolved steps loosely. Three comparisons at 95% each give roughly three chances in
    twenty that one of them is a fluke, and a lower end of +0.02 would not survive a correction for that.
    Each size was also trained once, so training-seed variance is not in these intervals (the
    400-demonstration recipe scored 54, 56 and 59 of 100 on the exam with three seeds). And the sizes were
    graded on the same 30 seeds; an interval that pairs the seeds would be a little narrower than these
    unpaired ones. Your own run will give other numbers, since training on another machine does not repeat
    bit for bit; that is why each claim needs its interval.

</details>
