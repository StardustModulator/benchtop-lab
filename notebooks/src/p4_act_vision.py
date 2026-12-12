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
# with the scripted expert, trains `act_vision` for 40,000 steps with fp16 mixed precision, grades it on 30
# practice seeds, saves a record and packs the policy into `checkpoints.zip`, laid out for the project's
# `outputs/` folder. Then (section 10) it trains the **ablation** `act_front_only`, the same recipe on the
# same training set without the wrist camera, and adds it to the record and the zip.
#
# | | |
# | --- | --- |
# | Open | [in Colab](https://colab.research.google.com/github/StardustModulator/benchtop-lab/blob/main/notebooks/p4_act_vision.ipynb) · [in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/StardustModulator/benchtop-lab/blob/main/notebooks/p4_act_vision.ipynb) |
# | GPU | one NVIDIA T4, 16 GB (Kaggle "GPU T4 x2" uses one of the two) |
# | Budget | 4 hours for `act_vision` (PLAN §5) and about 4 more for the ablation (section 10); times are *provisional* until a T4 run is measured (ADR-051) |
# | Batch | 32 samples of two 128 × 128 images (estimated to fit in 16 GB: `baselines/gpu/memory.json`, provisional) |
# | Needs | Kaggle: a phone-verified account with Internet switched on. Colab: a T4 runtime |
#
# **Before you start.** Kaggle: *Settings → Accelerator → GPU T4 x2* and *Settings → Internet → on*. Colab:
# *Runtime → Change runtime type → T4 GPU*. Then *Run all*. Kaggle's free quota is about 30 GPU hours a
# week, at most 12 hours per session, enough for both trainings in one session: use *Save Version → Save & Run
# All (Commit)*, which runs without the browser open and keeps `/kaggle/working` in the version's *Output*.
# Colab's free GPUs are not guaranteed and its limits are not published: there, set `COMPARE = False` and aim
# for Pass and Merit, which need `act_vision` only (Distinction's ablation needs the second run).
#
# **Help wanted.** This recipe's thresholds are provisional until a reference run is measured on a GPU. Set
# `MEASURE = True` in the first code cell to add that measurement (section 8), then share `notebook-run.json`
# in a [GPU reference result](https://github.com/StardustModulator/benchtop-lab/issues/new?template=gpu-result.yml)
# issue.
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
# True: also grade 100 exam seeds per suite, the reference measurement of ADR-051 (section 8).
MEASURE = os.environ.get("BENCHTOP_MEASURE", "").strip().lower() in {"1", "true", "yes", "on"}
# True: also train act_front_only without the wrist camera (section 10; Distinction's ablation, ~4 more hours).
COMPARE = os.environ.get("BENCHTOP_COMPARE", "1").strip().lower() in {"1", "true", "yes", "on"}
ROOT = os.environ.get("BENCHTOP_NOTEBOOK_ROOT", "")  # empty: /kaggle/working, /content or outputs/
