---
title: "P6 · 5. Train on a free GPU"
description: Fine-tune SmolVLA from smolvla_base on 200 sort demonstrations with the P6 notebook on a free T4, what each flag of the recipe does, what fits in the T4's memory, and the predictions to write down before you grade.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P6 · Chapter 5
{ .eyebrow }

# Train on a free GPU

The fine-tune runs unattended in a notebook. Before it starts, you write down what you expect it to do, so
that the report card can surprise you.
{ .lead }

## The recipe

`notebooks/p6_smolvla.ipynb`, at the root of the repository, runs the whole recipe top to bottom. The
[GPU notebooks guide](../../guides/gpu-notebooks.md) walks through opening it: on Kaggle choose *GPU T4 x2*
and switch *Internet* on (the notebook downloads `smolvla_base`); on Colab choose the *T4 GPU* runtime; then
*Run all*. The notebook installs Benchtop Lab with LeRobot's `smolvla` extra, picks the mixed precision your
GPU supports (`fp16` on a T4, which has no fast `bf16`) and runs four commands in its run folder, which it
prints and keeps in the Python variable `ROOT` (`/kaggle/working/p6_smolvla` on Kaggle,
`/content/p6_smolvla` on Colab). Written with `outputs/` for that folder, they are:

```bash
# 1. Record 200 successful demonstrations with both cameras (chapter 2's dataset, with cameras)
benchtop demo sort --episodes 200 --cameras front,wrist --height 128 --width 128 --noise 1 \
  --max-attempts 600 --out outputs/data/recorded --repo-id local/p6_smolvla
# 2. Remove the object poses: the policy sees cameras, joints and words only
lerobot-edit-dataset --repo_id=local/p6_smolvla --root=outputs/data/recorded \
  --new_repo_id=local/p6_smolvla-train --new_root=outputs/data/train \
  --operation.type=remove_feature "--operation.feature_names=['observation.environment_state']"
# 3. Fine-tune SmolVLA from smolvla_base (chapters 3 and 4)
lerobot-train --policy.path=lerobot/smolvla_base --policy.load_vlm_weights=false \
  --policy.empty_cameras=1 --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=local/p6_smolvla-train --dataset.root=outputs/data/train \
  '--rename_map={"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --steps=10000 --batch_size=32 --num_workers=4 --seed=1000 \
  --output_dir=outputs/train --job_name=p6_smolvla
# 4. A practice grade on 30 validation seeds (not the exam), from a rubric the notebook writes
benchtop grade outputs/practice-rubric.yaml --policy outputs/train/checkpoints/last/pretrained_model \
  --device cuda --out outputs/grade \
  --rename-map '{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
```

The training command is shortened here: the notebook adds the precision flag and turns off LeRobot's
periodic evaluation and upload (`--env_eval_freq=0 --eval_steps=0`, `--trackio.enable=false`), and prints the
exact command before it runs it. What the SmolVLA flags do:

| Flag | Why |
| --- | --- |
| `--policy.path=lerobot/smolvla_base` | start from the pretrained weights (chapter&nbsp;4), not `--policy.type=smolvla`, which starts from random ones |
| `--policy.load_vlm_weights=false` | the `smolvla_base` checkpoint already holds the backbone's weights; don't fetch SmolVLM2's separately |
| `--policy.empty_cameras=1` and `--rename_map` | our two cameras become `camera1` and `camera2`; a blank, masked image stands in for the third (chapter&nbsp;3) |

The recipe keeps LeRobot's defaults for everything else: the frozen backbone, chunks of 50, the learning
rate and its schedule. 10,000 steps of 32 samples is 320,000 frames, about six passes over the 52,000 frames
of 200 demonstrations, sized for a 6-hour budget on one T4.

## Will it fit?

Fine-tuning a 450-million-parameter model on a 16&nbsp;GiB GPU is tight. S39 measured the recipe's memory on
a CPU at batch sizes 1, 2 and 4 and scaled the fit to a T4 (`baselines/gpu/memory.json`): an estimated
**13.0&nbsp;GiB at batch 32, leaving 2.0&nbsp;GiB** of the T4's 16. So do not raise the batch size, and if
your run stops with *CUDA out of memory*, halve it (see [Common
failures](common-failures.md#cuda-out-of-memory-during-training)).

!!! warning "Time and memory on a T4 are estimates until measured"

    No reference run of this recipe has been timed on a T4 yet (ADR-051). The 6-hour budget and the
    13.0&nbsp;GiB are estimates. Kaggle gives about 30&nbsp;GPU hours a week, enough for one fine-tune, the
    exam and a retry.

## Write your predictions now

The `predictions` reflection (Merit) must be written *before* you grade on the exam seeds, so start it while
the notebook trains. Chapter&nbsp;6 gives the exact headings.

!!! question "Predict"

    Write numbers, not adjectives. The policy's success on each of the four colours with the training
    wordings; its wrong-object rate; which colour, if any, it will confuse with which (think about which
    cubes look alike from 128&nbsp;pixels, and which the backbone's words might confuse); and how many points
    of success it will lose on the paraphrases. Use chapter&nbsp;1's three listeners as vocabulary: do you
    expect a diagonal, a column, swapped cells, or a parrot?

**Run.** *Run all* in the notebook, and leave it. Step&nbsp;3 logs a line every 100 steps with the training
`loss`; a falling loss says the expert is learning to imitate, nothing more (P3).

**Explain.** When step&nbsp;4 finishes, open the practice report card it wrote (`outputs/grade/report.html`
in the run folder) at its *Per-instruction confusion* section, and compare it with your predictions and with
chapter&nbsp;1's shapes. This is practice: 30 validation seeds, about 7 per colour, the training wordings
only, so read it as a first look, not a verdict. A full column in one colour is worth investigating before
the exam (see [Common failures](common-failures.md#every-row-puts-the-same-cube-in-the-box)).

## Bring the checkpoint home

The fine-tuned policy is the folder `checkpoints/last/pretrained_model/` under `--output_dir`: a
`config.json`, the weights in `model.safetensors`, and the processors with their normalisation
statistics. Download it (on Kaggle, from the notebook's *Output* panel; on Colab, from the file
browser) and put it into your project folder:

```text
projects/p6_language_in_the_loop/outputs/
  smolvla/        ← {ROOT}/train/checkpoints/last/pretrained_model/ from the notebook
```

It stays on your machine: the grader reads it locally, and nothing is uploaded anywhere. To practise on both
suites, `practice.yaml` grades the training wordings *and* the paraphrases on 30 validation seeds each, as
often as you like:

```bash
uv run benchtop grade practice.yaml --policy smolvla=outputs/smolvla --device auto \
  --rename-map '{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
```

!!! note "The CPU path"

    Every command above also runs on a CPU (`--policy.device=cpu`, `--device cpu`), and the notebook has a
    CPU dry-run mode that trains for a handful of steps to check the pipeline end to end. We have not timed a
    full fine-tune or a grade of SmolVLA on a CPU: expect both to take many times longer than on a T4, so
    grade on the notebook machine if you can.

## You keep

`outputs/smolvla/`, and your written predictions.
