<!-- SPDX-License-Identifier: CC-BY-4.0 -->

<!--
DRAFT, NOT POSTED. A "help wanted" issue for this repository (S40, ADR-051). Opening it needs the owner's
approval, recorded in docs/PROGRESS.md. To open it, delete this comment, then:
  gh issue create --title "Help wanted: fine-tune SmolVLA on a free T4 (calibrate P6's thresholds)" --label "help wanted" --body-file docs/launch/drafts/help-wanted-gpu-p6.md
-->

# Help wanted: fine-tune SmolVLA on a free T4 (calibrate P6's thresholds)

P6 (*Language in the loop*) grades SmolVLA fine-tuned to put the named cube ("put the red cube in the box") in
the box. Its bars are PLAN's values and have never been measured on a real policy, because the project has no
GPU account (decision D2). One run of the P6 notebook settles them, and also checks flags no one has run
yet: loading `lerobot/smolvla_base`, renaming the cameras and the empty third camera.

| Level | Bar (100 exam seeds) |
| --- | --- |
| Pass | Wilson 95% lower bound of success ≥ 0.50 |
| Merit | every instruction at least 40% successful, and the wrong cube in the box at most 10% of the time |

Measurement rubric: `baselines/calibration/rubrics/p6-exam100.yaml`. Recipe: 200 noise-injected
demonstrations, SmolVLA's action expert trained for 10,000 steps × 32 in fp16 autocast.

## How to help

1. Open the notebook: [in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/StardustModulator/benchtop-lab/blob/main/notebooks/p6_smolvla.ipynb) or [in Colab](https://colab.research.google.com/github/StardustModulator/benchtop-lab/blob/main/notebooks/p6_smolvla.ipynb).
2. Kaggle: *Settings → Accelerator → GPU T4 x2* and *Internet → on*. Colab: *Runtime → Change runtime type →
   T4 GPU*.
3. In the first code cell set `MEASURE = True`, then *Run all*. The recipe is sized for 6 hours; the measurement grades 100 more episodes (not timed yet).
4. Open a [GPU reference result](https://github.com/StardustModulator/benchtop-lab/issues/new?template=gpu-result.yml)
   issue and attach `notebook-run.json`, or comment here with it.

A maintainer checks the record with `uv run python tools/calibration_evidence.py adopt notebook-run.json` (it
refuses dry runs, CPU runs, practice grades, any rubric other than the committed one and unexplained changes
to the recipe), reviews it and commits it as evidence. A bar that the reference clears with its margin becomes *calibrated*; a bar it misses is re-set
from the measurement in a reviewed change, as P3's CPU bar was (ADR-048). Either way the project's rubric ships
with numbers someone actually measured.

## Good to know

- Free quotas: Kaggle gives about 30 GPU hours a week, at most 12 hours per session; Colab's free GPUs are not
  guaranteed. Estimated peak 13.0 GiB of the T4's 15 GiB, the tightest of the three: if it runs out of memory, halve the batch, double the steps and say so in the issue.
- Nothing is uploaded: the notebook passes no Hub token and pushes nothing.
- The full guide: `docs/guides/gpu-notebooks.md`, section "Help calibrate the GPU thresholds".
