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
prints and keeps in `plan.root` (`/kaggle/working/p6_smolvla` on Kaggle, `/content/p6_smolvla` on Colab;
the environment variable `BENCHTOP_NOTEBOOK_ROOT` overrides it). Written with `outputs/` for that folder,
they are:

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

The training command is shortened here: the notebook adds the precision flag, logs every 100 steps and saves
only the last checkpoint (`--log_freq=100 --save_freq=<steps>`; LeRobot's own default logs every 200), and
turns off LeRobot's periodic evaluation and upload
(`--env_eval_freq=0 --eval_steps=0`, `--trackio.enable=false`), and prints the exact command before it runs it. What the SmolVLA flags do:

| Flag | Why |
| --- | --- |
| `--policy.path=lerobot/smolvla_base` | start from the pretrained weights (chapter&nbsp;4), not `--policy.type=smolvla`, which starts from random ones |
| `--policy.load_vlm_weights=false` | LeRobot's default: with `--policy.path`, every weight, the backbone's included, comes from the `smolvla_base` checkpoint, so SmolVLM2's own weights are not fetched separately (LeRobot's config comment reads the other way round; the checkpoint is what counts) |
| `--policy.empty_cameras=1` and `--rename_map` | our two cameras become `camera1` and `camera2`; a blank, masked image stands in for the third (chapter&nbsp;3) |

The recipe keeps LeRobot's defaults for everything else: the frozen backbone, chunks of 50, the learning
rate. The schedule chapter&nbsp;3 printed (1,000 warm-up steps, decay over 30,000) is longer than the run,
so LeRobot&nbsp;0.7 shrinks both by the same factor, 10,000&nbsp;/&nbsp;30,000. The last lines of
`smolvla_parts.py`'s output build LeRobot's scheduler for this run and show what it logs when training
starts: 333 warm-up steps, and decay over all 10,000.

<!-- benchtop:output reference/smolvla-parts.txt -->
```text
⋮
The schedule on the P6 recipe's 10,000-step run (what LeRobot logs when training starts)
  Auto-scaling LR scheduler: ... Scaling warmup: 1000 → 333, decay: 30000 → 10000 (scale factor: 0.333)
```

10,000 steps of 32 samples is 320,000 frames, about six passes over the roughly 52,000 frames of 200
demonstrations (chapter&nbsp;2's 16 episodes had 4,182), sized for a 6-hour budget on one T4.

## Will it fit?

Fine-tuning a 450-million-parameter model on a T4 (16&nbsp;GB, about 15&nbsp;GiB of it usable) is tight. The
recipe's memory was measured on a CPU at batch sizes 1, 2 and 4 and the fit scaled to a T4
(`baselines/gpu/memory.json`): an estimated **13.0&nbsp;GiB at batch 32, leaving 2.0&nbsp;GiB** of the usable
15. So do not raise the batch size, and if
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

## Where to grade

Grading SmolVLA renders both cameras on every step and runs the model once per chunk, so it belongs on the GPU
too: chapter&nbsp;6 grades the exam in the same notebook. The fine-tuned policy is the folder
`checkpoints/last/pretrained_model/` under `--output_dir`: a `config.json`, the weights in
`model.safetensors`, and the processors with their normalisation statistics. Keep a copy: on Kaggle, download
it from the notebook's *Output* panel; on Colab, from the file browser. Nothing is uploaded anywhere.

To practise on both suites before the exam, `practice.yaml` grades the training wordings *and* the
paraphrases on 30 validation seeds each, as often as you like. In the notebook, use chapter&nbsp;6's cell with
`practice.yaml` in place of `.`; on your own machine, with the checkpoint in `outputs/smolvla/`:

```bash
uv run benchtop grade practice.yaml --policy smolvla=outputs/smolvla --device auto \
  --rename-map '{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
```

!!! warning "Grading SmolVLA on your own machine needs LeRobot's `smolvla` extra"

    The repository's environment does not include the libraries SmolVLA needs (`transformers` among them);
    the notebook installs them. On your machine, add them once with
    `uv pip install 'lerobot[smolvla]>=0.7,<0.8'` (the command the notebook prints when they are missing;
    `uv sync` removes them again). The first time a checkpoint loads, LeRobot also fetches SmolVLM2's
    configuration and processor from the Hugging Face Hub, so that needs an internet connection; later loads
    use the cache. We have not timed a grade of SmolVLA on a CPU: expect it to take many times longer than on
    a T4.

## You keep

The fine-tuned checkpoint, and your written predictions.
