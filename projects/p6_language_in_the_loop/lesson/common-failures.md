---
title: "P6 · Common failures"
description: What goes wrong in P6 (grading the scripted listeners, recording sort demonstrations, fine-tuning SmolVLA on a notebook GPU and grading it), why, and the command that fixes it.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P6 · Troubleshooting
{ .eyebrow }

# Common failures

Each entry is a symptom you can see, its usual cause and the fix. The ones marked *seen while writing this
lesson* happened on the reference machine; the rest are the grader's, LeRobot's and PyTorch's own checks,
quoted from their code, and the patterns to look for in a report card.
{ .lead }

## `No module named 'listeners'` { #no-module-named-listeners }

*Seen while writing this lesson.* Grading the warm-up of chapter&nbsp;1 stops before its first episode:

```text
✕ Could not import 'listeners:Deaf': No module named 'listeners'.
  The module is not installed, or the name is misspelled.
```

**Cause.** The grader runs each policy in worker processes, which import `listeners.py` by module name.
Python finds a module in the folders of its search path, and the project folder is not on it.

**Fix.** Put it there for the one command, from the project folder, as chapter&nbsp;1 does:

```bash
PYTHONPATH=. uv run benchtop grade warmup.yaml -p deaf=listeners:Deaf -p swapped=listeners:Swapped \
  -p parrot=listeners:Parrot -p expert=expert --no-videos --out outputs/warmup
```

## Offscreen rendering is not available { #offscreen-rendering-is-not-available }

*Seen while writing this lesson.* `benchtop demo sort` without `--cameras none` stops on a machine without a
display:

```text
✕ Offscreen rendering is not available here, so the cameras cannot be recorded.
```

**Cause.** Recording cameras needs an OpenGL context, and on a headless Linux machine MuJoCo needs to be told
which one: `MUJOCO_GL=egl` with a GPU driver, `MUJOCO_GL=osmesa` without.

**Fix.** Chapter&nbsp;2 needs no cameras, so add `--cameras none`. When you do want cameras, set the backend
and check it with the doctor: `MUJOCO_GL=egl uv run benchtop doctor`. The notebook sets `MUJOCO_GL=egl` for
you.

## The expert leaves an episode out { #the-expert-leaves-an-episode-out }

*Seen while writing this lesson.* `benchtop demo` prints `failure … left out` for a seed and tries another
(chapter&nbsp;2's run left out seed&nbsp;0).

**Cause.** Not a failure of yours. With `--noise 1` the expert's actions are deliberately perturbed (so the
policy sees recoveries, P3), and now and then the noise makes it miss. A dataset keeps successful episodes
only, so the policy never imitates a failure.

**Fix.** None needed. `--max-attempts` bounds how many seeds it may try; raise it if the command stops
before it has saved enough episodes.

## CUDA out of memory during training { #cuda-out-of-memory-during-training }

`lerobot-train` stops with `torch.OutOfMemoryError: CUDA out of memory` in the notebook's step&nbsp;3.

**Cause.** The recipe's estimate is 13.0&nbsp;GiB of the about 15&nbsp;GiB usable on a T4 at batch 32
(chapter&nbsp;5), with little room to spare. A larger `--batch_size`, a second process on the same GPU, a GPU with less memory, or running
in full fp32 instead of the notebook's fp16 can push it over.

**Fix.** Restart the notebook's session so nothing else holds GPU memory, check that the training command
the notebook printed has `--accelerator.mixed_precision=fp16`, and if it still fails, halve the batch size
and double the steps (`--batch_size=16 --steps=20000`) so the policy sees the same number of samples. Note
the change in your reflections.

## The grader says the checkpoint is a PEFT adapter { #the-grader-says-the-checkpoint-is-a-peft-adapter }

`benchtop grade` stops before the first episode with:

```text
✕ '…' is a PEFT adapter, which Benchtop Lab cannot grade yet.
```

**Cause.** You trained with a `--peft.*` flag (chapter&nbsp;4), and LeRobot saved only the adapter: the
small `B` and `A` matrices and a pointer to the base model. The grader needs every weight in one checkpoint
folder, and does not assemble a model from an adapter and a base fetched from elsewhere.

**Fix.** Hand in a checkpoint from the P6 recipe, which trains without LoRA. Merging an adapter into its
base model (the PEFT library's `merge_and_unload`) and saving a full LeRobot checkpoint from it is beyond
this project: keep a LoRA run as an experiment to write about, not as the policy you hand in.

## The grader cannot import `transformers` { #the-grader-cannot-import-transformers }

Grading your SmolVLA checkpoint on your own machine stops before the first episode with an error that names
the `transformers` module, or the first load stops trying to reach `huggingface.co`.

**Cause.** SmolVLA needs LeRobot's `smolvla` extra (`transformers` and friends), which the repository's
environment does not install; the notebook does. And the first load of a SmolVLA checkpoint fetches
SmolVLM2's configuration and processor from the Hugging Face Hub.

**Fix.** Grade in the notebook (chapter&nbsp;6), or install the extra once, with an internet connection for
the first load:

```bash
uv pip install 'lerobot[smolvla]>=0.7,<0.8'
```

`uv sync` removes it again, so run it after any `uv sync`.

## The grader refuses the checkpoint's inputs { #the-grader-refuses-the-checkpoints-inputs }

`benchtop grade` stops before the first episode, saying the checkpoint reads something the rubric does not
grant:

```text
the checkpoint reads …, but the rubric's policy_inputs do not grant `environment_state`
```

**Cause.** The policy was trained on the recorded dataset *before* the object poses were removed, so it
expects `observation.environment_state`: it knows where every cube is and would not need the words to find
them. P6's rubric grants the cameras, the joint state and the instruction only.

**Fix.** Train on the copy made by the notebook's step&nbsp;2 (`local/p6_smolvla-train`), never on
`local/p6_smolvla`.

## The camera names do not match { #the-camera-names-do-not-match }

`benchtop grade` stops before the first episode, saying the environment does not render a camera the
checkpoint reads, such as `camera1`.

**Cause.** A SmolVLA checkpoint fine-tuned from `smolvla_base` reads `observation.images.camera1` and
`camera2` (chapter&nbsp;3), while the environment renders `front` and `wrist`. Without `--rename-map` the
names do not meet.

**Fix.** Pass the same map you trained with, exactly as chapter&nbsp;6 does:

```bash
uv run benchtop grade . --policy smolvla=outputs/smolvla --device auto \
  --rename-map '{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
```

## Every row puts the same cube in the box { #every-row-puts-the-same-cube-in-the-box }

The confusion matrix of your policy looks like chapter&nbsp;1's `deaf` listener: one column full, whatever
the instruction named.

**Cause.** The policy is not using the instruction. Things to check, in order: that the training set's
episodes carry different tasks (`uv run python instructions.py <dataset folder>` lists them; a dataset where
every episode has the same task teaches nothing about words); that training started from `smolvla_base`
(`--policy.path`), not from random weights (`--policy.type`); and that it ran its full 10,000 steps. A policy
that has not yet learned the task at all often fails in one habitual way first.

**Fix.** Correct whichever of the three it was and fine-tune again. Grade on `practice.yaml` (validation
seeds) until the diagonal appears, then on the exam.

## Swapped cells in the matrix { #swapped-cells-in-the-matrix }

Two colours trade places, like chapter&nbsp;1's `swapped` listener, while the other two rows are clean.

**Cause.** Either the policy cannot tell the two cubes apart in 128-pixel images (look at two frames from
the dataset: under the scene's lighting some pairs are closer than they look in daylight), or it has not
grounded one of the two words. Check whether the swap is the same in `nominal` and `held_out`: if it is,
the wording is not to blame.

**Fix.** This is a finding to explain in your reflections, not something to hide. If you train again, more
demonstrations of the two confused colours help more than more steps.
