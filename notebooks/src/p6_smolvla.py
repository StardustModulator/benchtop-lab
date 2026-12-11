# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
# Source of notebooks/p6_smolvla.ipynb; edit here, then: uv run python tools/notebooks.py build

# %% [markdown]
# # P6 · SmolVLA follows instructions: GPU reference recipe
#
# **Benchtop Lab** · reference run for *P6: Language in the loop* · Kaggle or Colab, one NVIDIA T4
#
# On `sort` four coloured cubes lie on the table and the instruction ("put the red cube in the box") is the
# only thing that says which one to move. **SmolVLA** is a 450-million-parameter vision-language-action
# model: a small vision-language model reads the cameras and the instruction, and an *action expert* turns
# its features into joint targets. This notebook fine-tunes the pretrained `lerobot/smolvla_base` on 200
# demonstrations for 10,000 steps, grades it on 30 practice seeds and saves a record.
#
# | | |
# | --- | --- |
# | Open | [in Colab](https://colab.research.google.com/github/StardustModulator/benchtop-lab/blob/main/notebooks/p6_smolvla.ipynb) · [in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/StardustModulator/benchtop-lab/blob/main/notebooks/p6_smolvla.ipynb) |
# | GPU | one NVIDIA T4, 16 GB (Kaggle "GPU T4 x2" uses one of the two) |
# | Budget | 6 hours for the whole notebook (PLAN §5); times are *provisional* until a T4 run is measured (ADR-051) |
# | Precision | fp32 weights with fp16 mixed precision: the T4 has no bfloat16, the dtype SmolVLA's language model loads in by default |
# | Trains | the action expert only (LeRobot's default); the vision encoder and language model stay frozen |
# | Batch | 32 (estimated to fit in 16 GB with little headroom: `baselines/gpu/memory.json`, provisional) |
# | Needs | Kaggle: a phone-verified account with Internet switched on (the weights download from the Hugging Face Hub). Colab: a T4 runtime |
#
# **Licences.** SmolVLA's weights are Apache-2.0. The notebook installs LeRobot's `smolvla` extra, which
# brings `transformers` (Apache-2.0) and `num2words` (LGPL-2.1) into the notebook's own environment;
# Benchtop Lab itself does not depend on them.
#
# **Before you start.** Kaggle: *Settings → Accelerator → GPU T4 x2* and *Settings → Internet → on*. Colab:
# *Runtime → Change runtime type → T4 GPU*. Then *Run all*. Kaggle's free quota is about 30 GPU hours a
# week, at most 12 hours per session; Colab's free GPUs are not guaranteed and its limits are not published.
#
# **Help wanted.** This recipe's thresholds are provisional until a reference run is measured on a GPU. Set
# `MEASURE = True` in the first code cell to add that measurement (section 8), then share `notebook-run.json`
# in a [GPU reference result](https://github.com/StardustModulator/benchtop-lab/issues/new?template=gpu-result.yml)
# issue.
#
# **Hand in.** Sections 10 and 11, after the record, grade your hand-in the way P6 is graded: write your
# reflections in section 10, set `OFFICIAL_GRADE = True` in the first code cell, and section 11 grades the
# checkpoint on 100 exam seeds with the training wordings and with held-out paraphrases (lesson chapter 6).
#
# **Dry run.** With `BENCHTOP_DRY_RUN=1` the same cells run on the CPU at a tiny size (one 64-pixel episode,
# two training steps, one graded episode) with SmolVLA's architecture but untrained weights, so nothing
# large is downloaded. Benchtop Lab's nightly CI runs it this way.

# %%
import os

RECIPE = "p6_smolvla"
EXTRAS: tuple[str, ...] = ("smolvla",)
REPO = "https://github.com/StardustModulator/benchtop-lab"
REF = "main"
DRY_RUN = os.environ.get("BENCHTOP_DRY_RUN", "").strip().lower() in {"1", "true", "yes", "on"}
# True: also grade 100 exam seeds per suite, the reference measurement of ADR-051 (section 8).
MEASURE = os.environ.get("BENCHTOP_MEASURE", "").strip().lower() in {"1", "true", "yes", "on"}
# True: grade the hand-in on the project's own rubric after the record is saved (sections 10 and 11).
OFFICIAL_GRADE = os.environ.get("BENCHTOP_OFFICIAL_GRADE", "").strip().lower() in {"1", "true", "yes", "on"}
ROOT = os.environ.get("BENCHTOP_NOTEBOOK_ROOT", "")  # empty: /kaggle/working, /content or outputs/
