---
title: "P5 · Common failures"
description: What goes wrong in P5 (the scripted stand-ins, grading obstacle_place, reading mode coverage, training Diffusion Policy and ACT on a notebook GPU or a CPU), why, and the command that fixes it.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P5 · Troubleshooting
{ .eyebrow }

# Common failures

Each entry is a symptom you can see, its usual cause and the fix. The ones marked *seen while writing this
lesson* happened on the reference machine; the rest are the grader's, `mode_coverage.py`'s and LeRobot's own
checks, quoted from their code.
{ .lead }

## `Could not create an offscreen OpenGL context` { #could-not-create-an-offscreen-opengl-context }

*Seen while writing this lesson.* `benchtop grade` stops on its first seed with
`RenderingUnavailableError: Could not create an offscreen OpenGL context for rendering (MUJOCO_GL=<unset>)`,
after a few `GLFWError` warnings.

**Cause.** P5's rubric grants the `front` and `wrist` cameras, so every graded episode renders them, even for
a policy (such as the stand-ins of chapter&nbsp;3) that never looks at them. A machine without a display
needs MuJoCo told which headless renderer to use.

**Fix.** On Linux, set `MUJOCO_GL=egl` (or `MUJOCO_GL=osmesa` without a GPU) for the command, then check
rendering with `uv run benchtop doctor`; macOS and Windows render without it. Rerun the same command with the
variable set, and the seeds already finished stay in the checkpoint:

```bash
MUJOCO_GL=egl PYTHONPATH=lesson/code uv run benchtop grade practice.yaml \
  -p diffusion=blends:LeftOnly -p act=blends:AverageOfTwo --no-videos --out outputs/benchtop/grade/stand-ins
```

## `No module named 'blends'` { #no-module-named-blends }

`benchtop grade` cannot load the stand-ins of chapter&nbsp;3: `-p diffusion=blends:LeftOnly` fails to import
`blends`.

**Cause.** `blends.py` lives in `lesson/code/`, which is not on Python's import path.

**Fix.** Put it there for the one command, from the project folder: `PYTHONPATH=lesson/code uv run benchtop
grade ...`, exactly as chapter&nbsp;3 writes it.

## The grade is slow, even for a policy that ignores the cameras { #the-grade-is-slow }

*Seen while writing this lesson.* Chapter&nbsp;3's practice grade of two scripted stand-ins, 60 episodes in
all, took more than 25&nbsp;minutes on the 8-core reference machine while other jobs kept it busy (chapter&nbsp;3
quotes the timed run), far longer than recording 20 state-only demonstrations.

**Cause.** Rendering two cameras on every control step costs far more than the physics, and an episode in
which the cube is stuck against the wall runs its full 15 seconds (450 steps) instead of about 9.7.

**Fix.** Nothing is wrong. Grade on the notebook machine, or overnight; an interrupted grade resumes from its
checkpoint when you rerun the same command. Keep `--workers` at its default (one fewer than your processors).

## `mode_coverage.py`: an episode "has no route" { #an-episode-has-no-route }

`mode_coverage.py` exits with `episode of seed ... has no route. mode_coverage.py reads results of
obstacle_place; grade with P5's rubric.yaml or practice.yaml.`

**Cause.** The `results.json` came from another task's rubric (P3's or P4's, say), whose episodes have no
`route` metric.

**Fix.** Point it at a run graded with P5's `rubric.yaml` or `practice.yaml`; their run folders are under
`outputs/benchtop/grade/`.

## `mode_coverage.py`: "No policy was graded on suite" { #no-policy-was-graded-on-suite }

`mode_coverage.py --suite exam` exits with `No policy was graded on suite 'exam'. Suites in this file:
nominal.`

**Cause.** `--suite` takes a suite's `id` from the rubric, not its split: P5's only suite is `nominal`, on the
`val` split in `practice.yaml` and the `exam` split in `rubric.yaml`.

**Fix.** Leave `--suite` out (it reads the first suite) or pass `--suite nominal`.

## Pass, but no Merit: one route has every success { #pass-but-no-merit }

The report card shows Pass met and the two *Route share* rows not met: one route has 100&nbsp;% of the
successes (or more than 75&nbsp;%).

**Cause.** The policy has **collapsed** onto one mode: it learned one of the two routes and always takes it,
like `LeftOnly` in chapter&nbsp;3. It does not average, so it succeeds, but it has not learned the
demonstrations' distribution. For Diffusion Policy, look for a training set that is far from half and half
(the demo command's `Routes` line) or a very short training run; a policy that has not finished learning one
mode is unlikely to have learned two.

**Fix.** Check the route count of your demonstrations and the training length first. Remember the band is
compared with the share's point estimate: with few successes, a fair policy's share can land outside it by
chance, so read the interval `mode_coverage.py` prints before you retrain anything.

## Training is much slower than 4 hours { #training-is-much-slower-than-4-hours }

The step counter advances, but at this rate 50,000 steps will not finish in a session.

**Cause.** Usually the GPU is waiting for data: decoding two videos per sample on the CPU takes longer than
the update on the GPU. LeRobot's log line shows it: `data_s` (the longest wait for a batch in the last 100
steps) is a large share of `updt_s + data_s`.

**Fix.** Match `--num_workers` to the machine's cores (4 on Kaggle, 2 on Colab). If it is still too slow, save
progress more often (`--save_freq=5000`) so a session limit does not cost you the run, and resume from the
last save with
`lerobot-train --config_path=outputs/train/checkpoints/last/pretrained_model/train_config.json --resume=true`.

## `You must provide at least one image or the environment state among the inputs` { #you-must-provide-at-least-one-image }

`lerobot-train --policy.type=diffusion` stops before training with this `ValueError`.

**Cause.** Diffusion Policy needs something to see the scene with: a camera, or the object poses. The
training set has neither, usually because the object poses were removed (chapter&nbsp;5's step&nbsp;2) from a
dataset recorded with `--cameras none`.

**Fix.** For the GPU path, record with both cameras before removing the poses. For the CPU path, train on the
state-only recording as it is, without removing anything.

## The policy acts very slowly { #the-policy-acts-very-slowly }

Each graded episode of `diffusion` takes much longer than one of `act`, far beyond what rendering explains.

**Cause.** The checkpoint denoises with all 100 noise levels on every call (LeRobot's default, chapter&nbsp;4),
because the training command did not set `--policy.noise_scheduler_type=DDIM` and
`--policy.num_inference_steps=10`. The checkpoint's `config.json` shows `"num_inference_steps": null`.

**Fix.** Retrain with the recipe's flags (chapter&nbsp;5). Or, untested here: both settings are used only
when the policy acts, and DDIM was designed to sample from a model trained with DDPM's noise levels, so a
copy of the checkpoint folder with `"noise_scheduler_type": "DDIM"` and `"num_inference_steps": 10` in its
`config.json` should act ten times faster without retraining. Grade the copy on the practice seeds first and
compare its success with the original's before you trust it.
