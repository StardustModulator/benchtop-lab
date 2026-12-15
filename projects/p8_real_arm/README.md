<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P8 · Real arm capstone (optional, hardware)

By the end of this project you will have taken a policy from simulation to a real SO-101: checked the arms'
calibration, recorded and trained on real demonstrations, deployed the policy with `lerobot-rollout`, and
measured it honestly on 20 planned, filmed trials, with a sim twin to compare it against.

| Budget | |
| --- | --- |
| Time | 15–25&nbsp;hours over several sessions (estimate, provisional), plus about 4&nbsp;GPU hours per policy (provisional) |
| Compute | A laptop to record and run the policy; a GPU to train (a free Kaggle or Colab notebook works) |
| Hardware | SO-101 leader and follower, a front USB camera (a wrist camera if you have one), a 3&nbsp;cm cube, a small box, the printed grid mat, a desk lamp |
| Prerequisites | P3 and P4 (P2 helps); both arms assembled, their motors set up (`lerobot-setup-motors`), not counted in the time above |
| Graded on | Calibration < 3°, a dataset the doctor passes and a real lower bound ≥ 40% on 20 filmed trials (Pass); a nine-zone success map (Merit); a sim-versus-real comparison (Distinction). All provisional until measured on a real arm |

## Learning objectives

1. Verify that a leader and a follower agree to within 3° on every joint, and explain why an offset both arms
   share needs a different test.
2. Record real demonstrations that the dataset doctor passes, spread evenly over the nine
   zones of the mat.
3. Deploy a trained policy with `lerobot-rollout`, slowly first, with the power plug as the emergency stop.
4. Measure a real policy on 20 planned trials and report its success rate with a 95% interval and a zone map.
5. Compare the same recipe in simulation and on the bench, and name the differences that explain the gap.

## The lesson

Read it on the docs site (Projects › P8) or here:

1. [Calibrate and check](lesson/01-calibrate-and-check.md)
2. [The sim twin](lesson/02-the-sim-twin.md)
3. [Record real demonstrations](lesson/03-record-real-demonstrations.md)
4. [Train both policies](lesson/04-train-both-policies.md)
5. [Deploy with lerobot-rollout](lesson/05-deploy-with-lerobot-rollout.md)
6. [Evaluate and hand in](lesson/06-evaluate-and-hand-in.md)

and [Common failures](lesson/common-failures.md). Links between lesson pages and the rest of the docs work
on the site; on GitHub, use the list above.

## Deliverables

Work in this folder. Everything you produce goes to `outputs/`, `checks.json` and `reflections.md`; git
ignores all three. `uv run benchtop grade .` reads them and writes your report card (chapter 6).

| File | From | Graded for |
| --- | --- | --- |
| `outputs/calib-check/calib-check.json` | `benchtop real calib-check` (chapter 1) | Pass: every joint passes, largest arm-joint offset < 3° |
| `outputs/real-dataset/` | `lerobot-record` (chapter 3) | Pass: at least 50 episodes |
| `outputs/real-dataset-doctor/doctor-report.json` | `benchtop data check --video --out` (chapter 3) | Pass: no error |
| `outputs/real-eval/real-eval.json` | `benchtop real eval --calib-check` (chapter 6) | Pass: the checked follower, ≥ 20 complete trials, lower bound ≥ 40%, a video file of its own for every trial |
| `outputs/real-eval/zone-heatmap.svg` | the same | Merit: all nine zones tested |
| `outputs/sim-twin-dataset/` | `lerobot-record` with the sim twin (chapter 2) | Distinction |
| `outputs/sim-grade/results.json` | `benchtop grade` with P4's rubric (chapter 4) | Distinction: the full `nominal` grade of the checkpoint you trained on the twin's data |
| `reflections.md` | you | Merit: `zones` (≥ 150 words); Distinction: `sim_vs_real` (≥ 250 words) |

`rubric.yaml` holds the exact criteria. P8's checker (`benchtop_lab.checkers.p8_real_arm`) measures every
check from these files; a `checks.json` you wrote is ignored. `starter/reflections.md` is the template for
your reflections and `solution/reflections.md` a model answer about an example hand-in (made-up numbers
and videos). `reference/` holds the recorded output that the lesson quotes, and `tests/` checks the rubric, the
checker, the lesson and an end-to-end grade.

## Safety

This project moves a real arm. Read [Safety with a real arm](../../docs/guides/real-arm-safety.md) before
chapter 3, and keep a hand near the follower's power plug whenever a policy runs.
