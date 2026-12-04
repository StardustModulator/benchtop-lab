# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
# Source of notebooks/p4_act_vision.ipynb; edit here, then: uv run python tools/notebooks.py build

# %% [markdown]
# # P4 · ACT from cameras: GPU reference recipe
#
# **Benchtop Lab** · reference run for *P4: Seeing is believing* · Kaggle or Colab, one NVIDIA T4
#
# This notebook trains LeRobot's **ACT** (Action Chunking with Transformers) on `pick_place` from what the
# robot *sees*, the `front` and `wrist` cameras, plus its own joint positions. It records 200 demonstrations
# with the scripted expert, trains for 40,000 steps with fp16 mixed precision, grades the policy on 30
# practice seeds and saves a record of the run.
#
# | | |
# | --- | --- |
# | Open | [in Colab](https://colab.research.google.com/github/StardustModulator/benchtop-lab/blob/main/notebooks/p4_act_vision.ipynb) · [in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/StardustModulator/benchtop-lab/blob/main/notebooks/p4_act_vision.ipynb) |
# | GPU | one NVIDIA T4, 16 GB (Kaggle "GPU T4 x2" uses one of the two) |
# | Budget | 4 hours for the whole notebook (PLAN §5); measured times are *provisional* until S40 |
# | Batch | 32 samples of two 128 × 128 images (estimated to fit in 16 GB: `baselines/gpu/memory.json`, provisional) |
# | Needs | Kaggle: a phone-verified account with Internet switched on. Colab: a T4 runtime |
#
# **Before you start.** Kaggle: *Settings → Accelerator → GPU T4 x2* and *Settings → Internet → on*. Colab:
# *Runtime → Change runtime type → T4 GPU*. Then *Run all*. Kaggle's free quota is about 30 GPU hours a
# week, at most 12 hours per session; Colab's free GPUs are not guaranteed and its limits are not published.
#
# **Dry run.** With `BENCHTOP_DRY_RUN=1` the same cells run on the CPU at a tiny size (one 64-pixel episode,
# two training steps, one graded episode). Benchtop Lab's CI runs every notebook this way.

# %%
import os

RECIPE = "p4_act_vision"
EXTRAS: tuple[str, ...] = ()
REPO = "https://github.com/StardustModulator/benchtop-lab"
REF = "main"
DRY_RUN = os.environ.get("BENCHTOP_DRY_RUN", "").strip().lower() in {"1", "true", "yes", "on"}
ROOT = os.environ.get("BENCHTOP_NOTEBOOK_ROOT", "")  # empty: /kaggle/working, /content or outputs/
