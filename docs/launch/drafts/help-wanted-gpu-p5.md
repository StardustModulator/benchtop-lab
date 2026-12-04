<!-- SPDX-License-Identifier: CC-BY-4.0 -->

<!--
DRAFT, NOT POSTED. A "help wanted" issue for this repository (S40, ADR-051). Opening it needs the owner's
approval, recorded in docs/PROGRESS.md. To open it, delete this comment, then:
  gh issue create --title "Help wanted: measure P5's Diffusion Policy on a free T4 (calibrate P5's thresholds)" --label "help wanted" --body-file docs/launch/drafts/help-wanted-gpu-p5.md
-->

# Help wanted: measure P5's Diffusion Policy on a free T4 (calibrate P5's thresholds)

P5 (*When averaging fails*) grades a Diffusion Policy on `obstacle_place`, where the expert goes around either
end of a wall with equal probability. Its bars are PLAN's values and have never been measured on a real
policy, because the project has no GPU account (decision D2). One run of the P5 notebook settles them.

| Level | Bar (100 exam seeds) |
| --- | --- |
| Pass | Wilson 95% lower bound of success ≥ 0.60 |
| Merit | each route in 25% to 75% of the successful episodes |

Measurement rubric: `baselines/calibration/rubrics/p5-exam100.yaml`. Recipe: 200 noise-injected
demonstrations, Diffusion Policy (DDIM, 10 steps), 50,000 steps × 64 in fp16.

## How to help

1. Open the notebook: [in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/StardustModulator/benchtop-lab/blob/main/notebooks/p5_diffusion.ipynb) or [in Colab](https://colab.research.google.com/github/StardustModulator/benchtop-lab/blob/main/notebooks/p5_diffusion.ipynb).
2. Kaggle: *Settings → Accelerator → GPU T4 x2* and *Internet → on*. Colab: *Runtime → Change runtime type →
   T4 GPU*.
3. In the first code cell set `MEASURE = True`, then *Run all*. The recipe is sized for 4 hours; the measurement grades 100 more episodes (not timed yet).
4. Open a [GPU reference result](https://github.com/StardustModulator/benchtop-lab/issues/new?template=gpu-result.yml)
   issue and attach `notebook-run.json`, or comment here with it.

A maintainer checks the record with `uv run python tools/calibration_evidence.py adopt notebook-run.json` (it
refuses dry runs, CPU runs, practice grades, any rubric other than the committed one and unexplained changes
to the recipe), reviews it and commits it as evidence. A bar that the reference clears with its margin becomes *calibrated*; a bar it misses is re-set
from the measurement in a reviewed change, as P3's CPU bar was (ADR-048). Either way the project's rubric ships
with numbers someone actually measured.

## Good to know

- Free quotas: Kaggle gives about 30 GPU hours a week, at most 12 hours per session; Colab's free GPUs are not
  guaranteed. Estimated peak 8.9 GiB of the T4's 15 GiB (`baselines/gpu/memory.json`).
- Nothing is uploaded: the notebook passes no Hub token and pushes nothing.
- The full guide: `docs/guides/gpu-notebooks.md`, section "Help calibrate the GPU thresholds".
