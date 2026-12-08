<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P3 reference run

The outputs P3's lesson and tests quote, from the reference run of the project on the reference machine
(8 CPUs, no GPU, Linux, shared with other build lanes) in December 2026. The checkpoints and datasets
themselves are not kept: they are large, and chapters 1, 2, 5 and 7 regenerate them.

| File | Chapter | Made by (from the project folder) |
| --- | --- | --- |
| `scaling.json`, `scaling.svg` | 7 | `uv run python starter/scaling.py`, with `solution/reflections.md` as `reflections.md` (its `outputs/scaling.json` and `outputs/scaling.svg`) |
| `scaling/grade-25/results.json`, `-50`, `-100` | 7 | the script's practice grades, `outputs/scaling/grade-N/results.json` |
| `grade.txt`, `checks.json`, `results.json` | 8 | `NO_COLOR=1 COLUMNS=120 uv run benchtop grade . --policy mlp=outputs/train/mlp/checkpoints/last/pretrained_model --policy act=outputs/train/act/checkpoints/last/pretrained_model --no-videos --workers 3 --out outputs/reference-grade` and its run folder |

`scaling.json` has three rows, not four: the reference MLP was trained on a dataset outside the project
folder (S38's), so the script added no 400-demonstration point; chapter 7's table takes that row from the
chapter 3 practice grade in `p3-lesson.json`. `scaling.svg` is redrawn from `scaling.json` whenever the plot
code changes (`benchtop_lab.scaling.scaling_svg`); the numbers are the run's.

The two graded policies are the calibration checkpoints of chapter 6 (MLP `checkpoint_sha256` `ff4ef97…`,
ACT `4e894d8…`; see `baselines/calibration/p3-lesson.json`). `checks.json` holds the two scaling checks
P3's checker measured from the scaling files and the runs they name; the grade earns Distinction with every
criterion met. `grade.txt` is the command's output with the progress lines and trailing spaces removed;
nothing else was edited.

`tests/test_p3_reference.py` keeps these files consistent with each other, the rubric, the solution's
reflections and chapter 7, re-scores the recorded grade with the current grader, and checks that the solution
hand-in still earns Distinction.
