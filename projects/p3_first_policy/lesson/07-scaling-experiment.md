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
| Data | 25, 50 and 100 demonstrations with `--noise 1.0`; your 400 from chapter 1 as the fourth point | the same recording settings as your graded policy |
| Training budget | 20,000 steps of 256 samples at every size | the same number of updates, so only the data differs |
| Measurement | the `practice` suite: 30 `val` seeds | cheap, and it keeps the exam seeds unseen |

The demonstrations come from the same seeds in the same order, and the expert and its pushes are seeded per
episode, so the 25-demonstration dataset is exactly the first 25 episodes of the 50, and so on: each size
*adds* data, nothing else changes.

Keeping the step count fixed means a small dataset is seen many more times (about 780 passes for 25
demonstrations, against 49 for 400). That is a choice, not the only reasonable one; say in your explanation
whether you think it helped or hurt the small sizes.

## Predict first

!!! question "Predict, and write it down before any run"

    For 25, 50 and 100 demonstrations, how many of the 30 practice seeds will the MLP complete? Your 400
    demonstration policy's practice grade from chapter 3 is the fourth point (the reference run completed
    14 of 30). Write the three numbers, and one or two sentences
    on *why*, as the `scaling_prediction` section of `reflections.md` now, one line per size:

    ```markdown
    ## scaling_prediction

    - 25 demonstrations: 4 of 30
    - 50 demonstrations: 7 of 30
    - 100 demonstrations: 10 of 30

    Why: …
    ```

    (Those numbers are placeholders, not a hint.)

The grade checks that each prediction was saved before its run. That is not bureaucracy: a prediction
written after the result is a rationalization, and the gap between what you expected and what happened is
the most useful thing this experiment can teach you.

## Run it

!!! info "The longest computing of the project"

    Three training runs as long as chapter 2's, plus three practice grades of about a minute each. Run
    them one after another, overnight if you like.

For each size $N$ in 25, 50 and 100, record the demonstrations, train, and practice-grade:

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

These are the chapter 1 and 2 commands with the size in every path, once per size. Each grade writes a
`results.json` with the successes and the Wilson interval.

!!! info "Automated by the starter code"

    P3's starter code adds a scaling script that runs these steps for every size, refuses to start a size
    whose prediction is missing, and writes the three hand-in files from your grades: `outputs/scaling.json`
    (one row per size: demonstrations, prediction, successes, interval), `outputs/scaling.svg` (success
    against demonstrations, with intervals and your predictions) and `checks.json` (`scaling_sizes` and
    `scaling_predicted`, which Merit reads). Until it is in your copy, run the commands above and keep each
    `results.json`.

## Reading the result

Plot success against the number of demonstrations on a logarithmic axis (25, 50, 100, 400 are roughly evenly
spaced on one), with each point's 95% interval and your prediction beside it.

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

The reference numbers for this experiment are *provisional*: they are measured with the scaling script and
recorded in the repository when it lands; until then, your own run is the measurement.
