---
title: Free cloud GPUs
description: Train the P4–P6 reference policies on a free Kaggle or Colab T4 with Benchtop Lab's GPU notebooks, and dry-run them on any CPU.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Free cloud GPUs

Three projects train policies that want a GPU: ACT from cameras (P4), Diffusion Policy (P5) and SmolVLA (P6).
Each has a notebook that records demonstrations, trains, grades and saves a record of the run on one free
NVIDIA T4, the GPU that Kaggle and Google Colab give away.
{ .lead }

Reference recipes
{ .eyebrow }

| Notebook | Project | Task | Policy | Demos | Steps × batch | Budget |
| --- | --- | --- | --- | ---: | ---: | ---: |
| [`p4_act_vision`](https://github.com/StardustModulator/benchtop-lab/blob/main/notebooks/p4_act_vision.ipynb) | P4 Seeing is believing | `pick_place` | ACT, `front` + `wrist` cameras and joint state | 200 | 40,000 × 32 | 4 h |
| [`p5_diffusion`](https://github.com/StardustModulator/benchtop-lab/blob/main/notebooks/p5_diffusion.ipynb) | P5 When averaging fails | `obstacle_place` | Diffusion Policy, both cameras and joint state | 200 | 50,000 × 64 | 4 h |
| [`p6_smolvla`](https://github.com/StardustModulator/benchtop-lab/blob/main/notebooks/p6_smolvla.ipynb) | P6 Language in the loop | `sort` | SmolVLA fine-tuned from `lerobot/smolvla_base` | 200 | 10,000 × 32 | 6 h |

The step counts, times and the practice Pass bars are **provisional**: no recipe has run on a T4 yet. S40 runs
them, and each notebook writes the record that turns into the projects' thresholds.

## Before you start

Kaggle
:   Sign in with a phone-verified account (needed for Internet access), open the notebook from its link in the
    first cell (*Open in Kaggle*), then *Settings → Accelerator → GPU T4 x2* and *Settings → Internet → on*. The
    notebooks use one of the two GPUs. Everything under `/kaggle/working` is kept as the notebook's output.

Colab
:   Open the notebook (*Open in Colab*), choose *Runtime → Change runtime type → T4 GPU*, then *Run all*. Colab's
    `/content` disappears with the runtime: the last cell zips the record, logs and grade for you to download.

How much GPU time you get (checked 4 December 2026):

- **Kaggle**: about **30 GPU hours a week** ("30 hours or sometimes higher depending on demand and resources"),
  at most **12 hours per session**. Since the P100 was retired on 15 September 2026
  ([a November 2026 guide](https://fastero.com/blog/kaggle-gpu), and Kaggle's product-feedback forum) the T4 is
  Kaggle's only GPU, and users report that T4s are sometimes unavailable at busy times. Kaggle's
  [GPU documentation](https://www.kaggle.com/docs/efficient-gpu-usage) renders only in a browser; the figures
  are from its indexed text.
- **Colab** ([FAQ](https://research.google.com/colaboratory/faq.html)): free notebooks run "for at most 12
  hours", GPU access "is heavily restricted", and the limits "vary over time" and are not published.

## What a notebook does

1. **Install** Benchtop Lab from the repository (skipped when it is already installed) and set `MUJOCO_GL=egl`.
2. **Check the GPU** and choose the precision (below).
3. **Plan**: print the four commands and write a practice rubric for the run's image size.
4. **Record** demonstrations with the scripted expert, with 1° of action noise
   ([noise-injected demonstrations](demonstrations.md), ADR-048), keeping successful episodes.
5. **Strip** the object poses (`observation.environment_state`) with `lerobot-edit-dataset`, so the policy has
   to *see* where the objects are.
6. **Train** with the stock `lerobot-train` (no evaluation during training, nothing uploaded).
7. **Grade** on 30 practice (`val`) seeds with `benchtop grade`.
8. **Save** `notebook-run.json`.

Every step is an ordinary command, printed before it runs, so you can copy it into a terminal. While a step
runs the notebook samples the GPU's memory with `nvidia-smi` every two seconds and keeps the peak.

## Precision on a T4

The T4 (compute capability 7.5) has no native **bfloat16** arithmetic. The notebooks train in **fp16 mixed
precision** there (`--accelerator.mixed_precision=fp16`): weights, gradients and optimiser state stay in fp32,
most of the maths runs in fp16, and LeRobot's gradient scaler keeps small gradients from rounding to zero.
GPUs from compute capability 8.0 (A100, L4, RTX 30-series and newer) get `bf16` instead; the CPU trains in
fp32. `benchtop_core.compat.choose_precision` makes this choice.

SmolVLA needs one more flag. `lerobot/smolvla_base` stores its weights in bfloat16 and, by default, builds its
language model in bfloat16. The P6 recipe passes `--policy.load_vlm_weights=false`, which builds the whole model
in fp32 and then loads every weight from the checkpoint; fp16 autocast does the rest. It trains SmolVLA's
action expert only (LeRobot's default): the vision encoder and the language model stay frozen.

## Does it fit in 16 GB?

There is no GPU on the build machine, so `tools/gpu_memory.py` checks each recipe on the CPU: it runs the
recipe's real `lerobot-train` for two fp32 steps at three batch sizes, reads each run's peak memory, fits a
line and extrapolates to the recipe's batch. It then adds 2 bytes per parameter for autocast's fp16 copies of
the weights and 1 GiB for the CUDA context and workspaces. The CPU number also counts things that never reach
the GPU (Python, libraries, the video decoder), which errs high; it does not count the CUDA allocator's
fragmentation, which errs low. Treat the estimates as provisional.

T4 memory estimate (`baselines/gpu/memory.json`)
{ .eyebrow }

<!-- memory:start -->
| Recipe | Batch | Parameters (trained) | CPU fp32 peak | + fp16 copies + CUDA | T4 estimate | Headroom |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p4_act_vision` | 32 | 52 M (52 M) | 2.8 GiB | 1.1 GiB | 3.9 GiB | 11.1 GiB |
| `p5_diffusion` | 64 | 278 M (278 M) | 6.3 GiB | 1.5 GiB | 7.8 GiB | 7.2 GiB |
| `p6_smolvla` | 32 | 450 M (100 M) | 11.7 GiB | 1.8 GiB | 13.5 GiB | 1.5 GiB |
<!-- memory:end -->

A T4 shows 15.0 GiB to CUDA. SmolVLA's estimate is the tightest and the longest extrapolation (from batches
1–4 to 32); if a T4 run runs out of memory, halve the batch (about 8.9 GiB at 16) and double the steps. The
measured peak from a real run replaces these estimates in S40.

## Dry run on any computer

`BENCHTOP_DRY_RUN=1` runs the same cells on the CPU at a tiny size: one 64-pixel episode, two training steps at
batch 2, one graded episode, and no large downloads (no ImageNet weights; for P6 an untrained SmolVLA of the
same shape). It proves every command and flag works together, not that the policy learns.

```bash
BENCHTOP_DRY_RUN=1 MUJOCO_GL=egl uv run python tools/notebooks.py run p4_act_vision     # about 5 minutes
BENCHTOP_DRY_RUN=1 MUJOCO_GL=egl uv run python tools/notebooks.py run p5_diffusion      # about 8 minutes
BENCHTOP_DRY_RUN=1 MUJOCO_GL=egl uv run --with 'transformers>=5.22,<5.23' \
  --with 'num2words>=0.5.14,<0.6' python tools/notebooks.py run p6_smolvla
```

CI runs the P4 and P5 dry runs with the slow tests on every pull request, and the P6 one nightly (it needs
LeRobot's `smolvla` extra and SmolVLM2's configuration from the Hugging Face Hub).

## The run's record

`notebook-run.json` (format 1) holds the recipe, whether it was a dry run, the platform, the accelerator
(name, memory, compute capability, native bf16), the precision, every command, each step's minutes and GPU
memory peak (sampled every two seconds), the overall GPU peak, the practice grade (successes, the 95% Wilson lower bound and failure
categories per suite) and the Benchtop, LeRobot and torch versions.

## Licences

The notebooks and recipes are Apache-2.0. SmolVLA's weights are Apache-2.0. The P6 notebook installs
LeRobot's `smolvla` extra into the notebook's own environment, which brings `transformers` (Apache-2.0) and
`num2words` (LGPL-2.1); Benchtop Lab itself does not depend on them.

## Edit a notebook

The `.ipynb` files are generated: each notebook is its header (`notebooks/src/<name>.py`) followed by the
shared body (`notebooks/src/_body.py`), in the "percent" format (`# %%` starts a code cell, `# %% [markdown]` a
Markdown cell). Edit the sources, then rebuild; a test fails when a notebook is out of date.

```bash
uv run python tools/notebooks.py build
uv run python tools/notebooks.py check
```
