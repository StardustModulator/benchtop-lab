# Your first policy: ✓ Merit

*Benchtop Lab report card for `p3_first_policy` · Official grade · 2026-11-29*

`act_state` succeeded on **18 of 20** `nominal` episodes: a success rate of **0.90**, with a 95% interval of [0.70, 0.97].

| Success · nominal | Lower bound | Criteria met | Episodes | Failures |
| --- | --- | --- | --- | --- |
| 0.90 | 0.70 | 4 of 5 | 60 | 20 |

## Grade and criteria

| Level | Criterion | Result | Detail |
| --- | --- | --- | --- |
| Pass | Success lower bound on `nominal` ≥ 0.60 | ✓ Met | lower bound 0.70 ≥ 0.60 |
| Merit | Artifact `scaling_plot` handed in | ✓ Met | – |
| Merit | Artifact `comparison` handed in | ✓ Met | – |
| Distinction | Success lower bound on `nominal` ≥ 0.80 | ✕ Not met | lower bound 0.70 < 0.80 |
| Distinction | Reflection `scaling_explanation`, at least 150 words | ✓ Met | 212 words (at least 150) |

## Next experiment: towards Distinction

| Still needed | Measured | To close the gap |
| --- | --- | --- |
| Success lower bound on `nominal` ≥ 0.80 | lower bound 0.70 < 0.80 | Needs 20 of 20 successes on `nominal`; `act_state` had 18, so 2 more. |

- **Missed grasp** (1 of 2). 1 of 2 failed episodes of `act_state` on `nominal`. The gripper reached the object but never held it. Furthest stage, most often: `grasp`. If all 1 had succeeded, the run would have had 19 of 20: a lower bound of 0.76, still short of 0.80.
  Change to test: Add demonstrations of the final approach, slowed down near the object. Compare with: 1 of 20 episodes ended this way and 18 of 20 succeeded. Keep the change only if the first number falls and the second rises. Watch first: nominal 1018.
- **Dropped in transport** (1 of 2). 1 of 2 failed episodes of `act_state` on `nominal`. The object was grasped, then fell in the air. Furthest stage, most often: `transport`. If all 1 had succeeded, the run would have had 19 of 20: a lower bound of 0.76, still short of 0.80.
  Change to test: Add demonstrations that grip firmly and carry slowly. Compare with: 1 of 20 episodes ended this way and 18 of 20 succeeded. Keep the change only if the first number falls and the second rises. Watch first: nominal 1019.

Change one thing, and try it on practice (validation) seeds first. Repeating the exam until it passes tunes the policy to the exam, and the grade stops meaning anything.

Grade the next attempt:

```bash
benchtop grade p3_first_policy --policy act_state=outputs/train/act_state/checkpoints/last/pretrained_model --policy mlp_bc=outputs/train/mlp_bc/checkpoints/last/pretrained_model
```

## Success by suite

Rates with 95% Wilson intervals. Thresholds apply to the interval's lower bound. For example, on `nominal`'s 20 episodes a lower bound of at least 0.60 needs 17 or more successes; this run had 18.

| Policy | Suite | Condition | Successes | Rate [95% CI] | Width | To ±0.05 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `act_state` | `nominal` | exam | 18/20 | 0.90 [0.70, 0.97] | ±0.14 | ≈ 141 episodes |
| `act_state` | `mass` | exam · object mass 2 | 7/10 | 0.70 [0.40, 0.89] | ±0.25 | ≈ 320 episodes |
| `mlp_bc` | `nominal` | exam | 11/20 | 0.55 [0.34, 0.74] | ±0.20 | ≈ 377 episodes |
| `mlp_bc` | `mass` | exam · object mass 2 | 4/10 | 0.40 [0.17, 0.69] | ±0.26 | ≈ 366 episodes |

## Comparisons

Policies differ only when the 95% Newcombe interval excludes zero.

| Suite | Policies | Rates | Difference [95% CI] | Reading |
| --- | --- | ---: | ---: | --- |
| `nominal` | `act_state` − `mlp_bc` | 0.90 − 0.55 | +0.35 [+0.07, +0.57] | `act_state` is better |

## Robustness

Change in success rate against the unperturbed suite of the same task.

| Policy | Suite | Perturbation | Baseline | Rate | Change [95% CI] |
| --- | --- | --- | --- | ---: | ---: |
| `act_state` | `mass` | object mass · severity 2 | `nominal` (0.90) | 0.70 | −0.20 [−0.51, +0.08] |
| `mlp_bc` | `mass` | object mass · severity 2 | `nominal` (0.55) | 0.40 | −0.15 [−0.45, +0.20] |

## Stage funnel

Episodes that got at least as far as each stage.

**`nominal`**

| Stage | `act_state` | `mlp_bc` |
| --- | ---: | ---: |
| reach | 20/20 (1.00) | 20/20 (1.00) |
| grasp | 20/20 (1.00) | 19/20 (0.95) |
| transport | 19/20 (0.95) | 17/20 (0.85) |
| place | 18/20 (0.90) | 15/20 (0.75) |
| release | 18/20 (0.90) | 13/20 (0.65) |

**`mass`**

| Stage | `act_state` | `mlp_bc` |
| --- | ---: | ---: |
| reach | 10/10 (1.00) | 10/10 (1.00) |
| grasp | 10/10 (1.00) | 9/10 (0.90) |
| transport | 9/10 (0.90) | 7/10 (0.70) |
| place | 8/10 (0.80) | 6/10 (0.60) |
| release | 7/10 (0.70) | 5/10 (0.50) |

## Failure taxonomy

| Category | What happened | `act_state` | `mlp_bc` |
| --- | --- | ---: | ---: |
| Missed grasp | The gripper reached the object but never held it. | 2 of 5 (0.40 [0.12, 0.77]) | 4 of 15 (0.27 [0.11, 0.52]) |
| Dropped in transport | The object was grasped, then fell in the air. | 2 of 5 (0.40 [0.12, 0.77]) | 3 of 15 (0.20 [0.07, 0.45]) |
| Misplaced | The object was moved but did not end at the goal. | 1 of 5 (0.20 [0.04, 0.62]) | 3 of 15 (0.20 [0.07, 0.45]) |
| Never reached | The gripper never got to the object or target. | 0 of 5 (0.00 [0.00, 0.43]) | 2 of 15 (0.13 [0.04, 0.38]) |
| Not released | The object got to the goal, but the gripper never let go. | 0 of 5 (0.00 [0.00, 0.43]) | 3 of 15 (0.20 [0.07, 0.45]) |

## Failure gallery

- **Missed grasp**: `act_state` · `nominal` seed 1018, 450 steps, reached `grasp`.
- **Dropped in transport**: `act_state` · `nominal` seed 1019, 450 steps, reached `transport`.
- **Misplaced**: `act_state` · `mass` seed 2009, 450 steps, reached `place`.
- **Missed grasp**: `mlp_bc` · `nominal` seed 1011, 450 steps, reached `grasp`.
- **Dropped in transport**: `mlp_bc` · `nominal` seed 1012, 450 steps, reached `transport`.
- **Misplaced**: `mlp_bc` · `nominal` seed 1013, 450 steps, reached `place`.
- **Not released**: `mlp_bc` · `nominal` seed 1014, 450 steps, reached `release`.
- **Never reached**: `mlp_bc` · `nominal` seed 1015, 450 steps, reached `reach`.
- **Missed grasp**: `act_state` · `mass` seed 2007, 450 steps, reached `grasp`.
- **Dropped in transport**: `act_state` · `mass` seed 2008, 450 steps, reached `transport`.
- **Missed grasp**: `mlp_bc` · `nominal` seed 1016, 450 steps, reached `grasp`.
- **Dropped in transport**: `mlp_bc` · `nominal` seed 1017, 450 steps, reached `transport`.
- **Misplaced**: `mlp_bc` · `nominal` seed 1018, 450 steps, reached `place`.
- **Not released**: `mlp_bc` · `nominal` seed 1019, 450 steps, reached `release`.
- **Never reached**: `mlp_bc` · `mass` seed 2008, 450 steps, reached `reach`.
- **Missed grasp**: `mlp_bc` · `mass` seed 2004, 450 steps, reached `grasp`.
- **Dropped in transport**: `mlp_bc` · `mass` seed 2005, 450 steps, reached `transport`.
- **Misplaced**: `mlp_bc` · `mass` seed 2006, 450 steps, reached `place`.
- **Not released**: `mlp_bc` · `mass` seed 2007, 450 steps, reached `release`.
- **Missed grasp**: `mlp_bc` · `mass` seed 2009, 450 steps, reached `grasp`.

## Reflections

### `scaling_explanation` (11 words)

*Explain why success changed with the number of demos.*

> More demos covered more object positions.
>
> The heavy cube still slipped.

## Reproduce this run

**Policy `act_state`**

|  |  |
| --- | --- |
| Kind | LeRobot checkpoint |
| Loaded from | `outputs/train/act_state/checkpoints/last/pretrained_model` |
| Weights | sha256 `c0ffee00c0ffee00c0ffee00c0ffee00c0ffee00c0ffee00c0ffee00c0ffee00` |
| type | act |
| chunk size | 100 |
| n action steps | 100 |
| inputs | state |

**Policy `mlp_bc`**

|  |  |
| --- | --- |
| Kind | LeRobot checkpoint |
| Loaded from | `outputs/train/mlp_bc/checkpoints/last/pretrained_model` |
| Weights | sha256 `beefcafebeefcafebeefcafebeefcafebeefcafebeefcafebeefcafebeefcafe` |
| type | mlp_bc |
| hidden dims | 256, 256 |
| inputs | state |

Re-run the grade:

```bash
benchtop grade p3_first_policy --policy act_state=outputs/train/act_state/checkpoints/last/pretrained_model --policy mlp_bc=outputs/train/mlp_bc/checkpoints/last/pretrained_model
```

Verify these results:

```bash
benchtop grade p3_first_policy --verify outputs/benchtop/grade/p3_first_policy/results.json
```

Rebuild this report:

```bash
benchtop report outputs/benchtop/grade/p3_first_policy/results.json
```

**Run**

|  |  |
| --- | --- |
| Project | p3_first_policy |
| Run | official |
| Finished | 2026-11-29 16:30 UTC |
| Benchtop | benchtop-grade 0.1.0 · benchtop-sim 0.1.0 |
| Tasks | pick_place v1 |
| Exam salt | p3_first_policy |
| Seed list | sha256 9b8a7c6d5e4f30211203f4e5d6c7b8a99a8b7c6d5e4f30211203f4e5d6c7b8a9 |
| Rubric | sha256 3f1c9a5e0b7d2468ace13579bdf02468ace13579bdf02468ace13579bdf02468 |

**Machine**

|  |  |
| --- | --- |
| OS | Linux 6.12.0 (x86_64) |
| Python | CPython 3.12.8 |
| CPU | x86_64 · 8 logical · 31.3 GB RAM |
| Device | cpu · GPU none |
| Rendering | egl |
| Packages | benchtop-grade 0.1.0, benchtop-sim 0.1.0, lerobot 0.7.0, mujoco 4.0.0 |
| Git commit | not recorded |

---

Generated by Benchtop Lab from `results.json`. Intervals are 95% Wilson intervals (Newcombe for differences), recomputed from the episode counts.
