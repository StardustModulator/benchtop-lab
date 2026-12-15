---
title: "P4 · Common failures"
description: What goes wrong in P4 (looking at augmentation, training ACT from images on a notebook GPU, and grading vision policies), why, and the command that fixes it.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P4 · Troubleshooting
{ .eyebrow }

# Common failures

Each entry is a symptom you can see, its usual cause and the fix. The ones marked *seen while writing this
lesson* happened on the reference machine; the rest are the grader's and LeRobot's own checks, quoted from
their code.
{ .lead }

## `Repository Not Found` from `lerobot-imgtransform-viz` { #repository-not-found-from-lerobot-imgtransform-viz }

*Seen while writing this lesson.* Pointing LeRobot's augmentation viewer at your local dataset with `--root`
fails with a request to the Hugging Face Hub:

```text
Repository Not Found for url: https://huggingface.co/api/datasets/local/p4_act_vision-train/refs.
```

Setting `HF_HUB_OFFLINE=1` only changes the error to `OfflineModeIsEnabled`.

**Cause.** In LeRobot&nbsp;0.7 the viewer builds its dataset from `--repo_id` alone and ignores `--root`, so
it looks for the dataset in its default home and then on the Hub.

**Fix.** Give it a home in which the dataset sits under its repository id, as chapter&nbsp;3 does:

```bash
mkdir -p outputs/lerobot-home/local
ln -sfn "$PWD/outputs/train-set" outputs/lerobot-home/local/p4_act_vision-train
HF_LEROBOT_HOME="$PWD/outputs/lerobot-home" uv run lerobot-imgtransform-viz \
  --repo_id=local/p4_act_vision-train --image_transforms.enable=true
```

## The expert leaves an episode out { #the-expert-leaves-an-episode-out }

*Seen while writing this lesson.* `benchtop demo` prints `failure … left out` for a seed and tries another.

**Cause.** Not a failure of yours. With `--noise 1` the expert's actions are deliberately perturbed (so the
policy sees recoveries), and now and then a perturbed run misses its 450-step limit. Only successful episodes
are saved, so a policy never imitates a failure.

**Fix.** Nothing to fix. If many seeds fail (more than one in five), check that you did not raise `--noise`;
`--max-attempts` caps how many seeds are tried.

## `No accelerated backend detected. Using default cpu` { #no-accelerated-backend-detected }

*Seen while writing this lesson* (on a machine without a GPU, where it is expected). In a notebook it means
your training is running on the CPU and will take many times longer than planned.

**Cause.** The notebook has no GPU: on Kaggle the accelerator was left at *None*; on Colab the runtime type is
*CPU*.

**Fix.** Kaggle: *Settings → Accelerator → GPU T4 x2*. Colab: *Runtime → Change runtime type → T4 GPU*. Then
restart and run all; the notebook's first cells print the GPU they found.

## Training is much slower than 4 hours { #training-is-much-slower-than-4-hours }

The step counter advances, but at this rate 40,000 steps will not finish in a session.

**Cause.** Usually the GPU is waiting for data: decoding two videos and augmenting every frame on the CPU
takes longer than the update on the GPU. LeRobot's log line shows it: `data_s` is a large share of
`updt_s + data_s`.

**Fix.** Move the augmentation to the GPU with `--dataset.image_transforms.backend=gpu` (chapter&nbsp;3), and
match `--num_workers` to the machine's cores (4 on Kaggle, 2 on Colab). If it is still too slow, save
progress more often (`--save_freq=5000`) so a session limit does not cost you the run, and resume from the
last save with
`lerobot-train --config_path=outputs/train/checkpoints/last/pretrained_model/train_config.json --resume=true`.

## The checkpoint reads object poses { #the-checkpoint-reads-object-poses }

`benchtop grade` stops before any episode runs, saying that the checkpoint reads
`observation.environment_state` "but the rubric's policy_inputs do not grant `environment_state`".

**Cause.** The policy was trained on the recorded dataset, which still holds the object poses the expert
used, instead of the copy without them.

**Fix.** Remove the feature (chapter&nbsp;1) and train again on that copy. There is no way to grade the
existing checkpoint in P4: a policy that reads the poses is not a vision policy.

## The camera input is the wrong size { #the-camera-input-is-the-wrong-size }

`benchtop grade` refuses with "the front camera input is 96x96; the rubric renders 128x128" (or another pair
of sizes).

**Cause.** The demonstrations were recorded at a different `--height`/`--width` from the rubric's
`image_size` (128 × 128), so the policy was built for that size.

**Fix.** Record at 128 × 128, as the notebook does, and train again. Resizing a trained policy's inputs at
test time is exactly the kind of quiet change this project teaches you to distrust.

## The pretrained weights do not download { #the-pretrained-weights-do-not-download }

Training stops at the start while fetching `resnet18-….pth` from `download.pytorch.org`.

**Cause.** The notebook has no Internet access (Kaggle's *Internet* switch is off, or the account is not
phone-verified, which Kaggle requires before it allows Internet).

**Fix.** Turn *Settings → Internet* on (after verifying the account). Training without the ImageNet weights
(`--policy.pretrained_backbone_weights=null`) runs, but it is a different recipe: the encoder starts from
random numbers and 200 demonstrations are rarely enough to make up for it.

## Practice and exam disagree { #practice-and-exam-disagree }

Suppose your practice profile said 70&nbsp;% on `distractors` and the exam says 55&nbsp;%.

**Cause.** Mostly sample size. Practice uses 30 validation seeds per suite, whose interval reaches about
±16&nbsp;points either side of 70&nbsp;%; the exam's 100 seeds narrow that to about ±9. Different seeds also mean different cube
positions and different distractor placements.

**Fix.** None needed: the exam is the measurement, practice was a preview. Report the exam's numbers, with
their intervals, in your reflections.
