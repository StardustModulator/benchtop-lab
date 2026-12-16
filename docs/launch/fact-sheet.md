<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Launch fact sheet

Every number and factual claim the launch drafts in `drafts/` may use, each with the file that proves it.
A draft may only state what is in this table; if you want a new claim, add it here first with its source.
`tests/test_launch_assets.py` re-reads the P3 numbers from their `results.json` and checks them against this
page, so a regenerated reference run cannot leave a stale number in a post.

Written by S69 on 2026-12-15 and refreshed on 2026-12-16 against `main` at `17043af` (S01–S68 landed,
including the S68 security and licence audit). S70 re-checked it for the 1.0.0 release on 2026-12-16: every
row still holds, the release rows below were added, and `launch_assets.py check` passes. **Refresh before posting**: check every row against the tagged
release, and re-run `uv run python tools/launch_assets.py check`.

## The project

| Claim | Value | Source |
| --- | --- | --- |
| What it is | Free, open-source, graded, simulation-first robot-learning projects for the SO-101 arm, on LeRobot 0.7 and MuJoCo | `README.md`, `docs/PLAN.md` §1 |
| Release | Version 1.0.0, the first tagged release (0.1.0 was prepared, never tagged); install from source. Say "1.0" only once the owner has created the `v1.0.0` tag | `docs/project/releases/v1.0.0.md`, `pyproject.toml` |
| Release checks | The six packages' wheels and sdists build and pass `twine check --strict`; the wheels install into an empty Python 3.12 environment and run; pip-audit found no known vulnerability (CPU and default flavours) on 2026-12-16 | v1.0.0 release notes, "Checked for this release" |
| Licences | Code Apache-2.0, content CC BY 4.0 | `LICENSE`, `LICENSE-CONTENT`, ADR-003 |
| Cost | No paid tier, licence key, telemetry, tracking or sign-up | ADR-001, `CLAUDE.md` hard rules |
| Projects | Nine: P0 Setup and tour, P1 Kinematics and a scripted expert, P2 Demonstrations that teach, P3 Your first policy, P4 Seeing is believing, P5 When averaging fails, P6 Language in the loop, P7 Debugging clinic, P8 Real arm capstone (optional, hardware) | `projects/`, `README.md` |
| What you need | Python and basic PyTorch; no robot, no GPU for P0–P3 and P7 | `README.md` "Who it is for", project table |
| GPU projects | P4–P6 need a GPU and come with Colab/Kaggle notebooks, **tested at dry-run size only** (no full GPU run by the build); their thresholds, and P3's ACT-state bar, are **provisional** (decision D2, ADR-051, ADR-067). Never say the notebooks "work" on a GPU | `docs/PROGRESS.md` blockers D2, D11, M7 row; S39 entry |
| P6 | Fine-tunes SmolVLA (LoRA); no SmolVLA policy has been graded by the build (ADR-066) | `docs/PROGRESS.md` S54 entry |
| P7 status | Complete: lesson, checker, starter, solution and a deployment harness (`benchtop clinic deploy`). Its restore bar (a fixed policy within 10 points of the clean one) is **unmeasured**: no clinic policy has been trained, and the end-to-end test grades the solution with *synthetic* deployment records (ADR-071). Never say a fix was shown to restore a policy | `docs/PROGRESS.md` S57 entry, ADR-071, `README.md` status |
| Quickstart time | Fresh clone to a first graded result (the README's quickstart, grading the scripted expert on P1's practice exam) in **13 s** on Ubuntu 24.04 (Docker, 4 CPUs) and **24 s** on a GitHub macOS arm64 runner (3 CPUs, no offscreen rendering), **downloads excluded**; the time covers `benchtop --version`, `benchtop doctor` and the grade together (the grade alone: 2.9 s and 4.2 s), against a 10-minute budget; a nightly job re-runs it. P0–P3's end-to-end tests also passed on that Ubuntu image (P0 is not proven on macOS: GitHub's macOS runners cannot render). Say "seconds after the install", never "under a minute" without the download caveat | `docs/guides/fresh-machine.md`, ADR-070, `docs/PROGRESS.md` S63 entry (run 49467538239) |
| P5 | Diffusion Policy against ACT; the solution's Distinction is unverified until a GPU or CPU baseline run (ADR-064) | `docs/PROGRESS.md` M8 row |
| CI | Every PR runs lint, type checks, import contracts and the default test suite with an 85% coverage floor, plus the `slow` and `render` suites; a nightly matrix (Ubuntu and macOS) and a LeRobot-`main` canary run separately (ADR-072) | `.github/workflows/`, ADR-072 |
| Licence and secret audit | Every locked dependency's licence is checked against an allowlist in CI (173 packages: 141 allowed, 32 in the exceptions for D10 and D12, both still waiting on the owner's decision, 0 violations); every file carries REUSE licence information; no secret in the git history (gitleaks over all 1,251 commits at the audit); a CycloneDX SBOM is built in CI. Say "audited", never "every dependency is permissively licensed" | `docs/project/audit.md`, ADR-073, `docs/PROGRESS.md` S68 entry |

## The simulator (`benchtop-sim`)

| Claim | Value | Source |
| --- | --- | --- |
| Tasks | Seven: `reach`, `push`, `pick_lift`, `pick_place`, `sort` (language-conditioned), `stack`, `obstacle_place` | `packages/benchtop-sim/src/benchtop_sim/tasks/`, v0.1.0 release notes |
| Conventions | LeRobot `so_follower` joint names, degrees, gripper 0–100, 30 fps absolute position targets, `front` and `wrist` cameras | `CLAUDE.md` SO-101 conventions, PLAN §6.1 |
| Perturbations | Eight families (lighting, camera pose, distractors, textures, object mass, friction, action noise, latency) at three severities | `benchtop_sim.perturbations.FAMILIES`, `SEVERITIES` |
| Seed splits | Train / val / held-out exam seeds per task | `benchtop_sim/splits.py` |
| Scripted experts | 200/200 successes in distribution over seeds 0–199 for six of seven tasks, 198/200 for `push`; 193–200 of 200 in the extrapolation ring (MuJoCo 4.0.1) | `docs/project/releases/v0.1.0.md` |
| LeRobot export | `benchtop envs export <task>` writes an EnvHub folder that `lerobot-eval`, `lerobot-record --robot.type=sim` and `lerobot-teleoperate` use | v0.1.0 release notes |

## The grader (`benchtop-grade`)

| Claim | Value | Source |
| --- | --- | --- |
| Statistics | Success rate with a 95% Wilson interval; thresholds apply to the **lower bound**; two policies compared with a Newcombe interval of the difference | PLAN §7.2, `docs/concepts/` primers |
| Outputs | `results.json` and a self-contained HTML report card (no network fetches, light and dark themes, prints to A4/Letter), stage funnel, failure taxonomy, failure videos | `packages/benchtop-grade/src/benchtop_grade/report/` |
| Agreement with lerobot-eval | One CI test grades one real ACT checkpoint with both on the same seeds: both 2/8 with the same successful episodes, interval [0.07, 0.59] (and 0/3 in the outer region). Say exactly that; do not generalise to "all deterministic policies" | `tests/test_grade_matches_lerobot_eval.py`, v0.1.0 release notes |
| Success checks | Tested against the obvious fakes: a placed object must be released and at rest inside the target, so throwing it in or holding it above the box does not count | PLAN §6.3, `packages/benchtop-sim/tests/test_success_scenarios.py`, `test_box.py` |
| Why the lower bound | Example: 7 successes of 10 has a 95% Wilson interval of [0.40, 0.89] | `docs/concepts/wilson-interval.md` (formula); computed |
| Verify | `benchtop grade --verify` re-checks someone else's `results.json` | v0.1.0 release notes |

## The dataset doctor and the clinic

| Claim | Value | Source |
| --- | --- | --- |
| Doctor findings | Every finding comes with a fix | `README.md` (`benchtop-data` row), `docs/reference/dataset-doctor.md` |
| Doctor checks | 17 (D1–D17): schema, FPS and timestamps, length outliers, idle frames, joint limits and units, action–state lag, smoothness, gripper chatter, success labels, strategy consistency, workspace coverage, start-pose diversity, camera stability, exposure and blur, frozen frames, statistics sanity, calibration fingerprint | `docs/reference/dataset-doctor.md` |
| Hardware path | A calibration checker, sim-twin teleoperation with your real leader arm, and a standard real-robot evaluation protocol with a printable grid mat; tested against mocks, never on a real arm by the build (D5) | `README.md` "What you get", P8, `docs/reference/calib-check.md`, `real-eval.md` |
| Same code path | The sim has the same observation and action interface and units as LeRobot's `so_follower`, so the same code path runs in sim and on the real arm (the sim-to-real gap still applies) | `README.md` (`benchtop-sim` row) |
| Clinic diagnoses | Nine: calibration offset, camera moved, leader arm in view, mixed strategies, wrong fps, stale statistics, action lag, idle start, flipped gripper; cases are generated from a seed | `projects/p7_debugging_clinic/reference/clinic-list.txt` |

## P3 reference run (the report card in the screenshots)

All on CPU (8 CPUs, no GPU), `pick_place`, the 100 held-out exam seeds; from
`projects/p3_first_policy/reference/results.json` and `grade.txt`, explained in P3 chapter 6.

| Claim | Value | Source |
| --- | --- | --- |
| Training data | 400 noise-injected scripted-expert demonstrations of `pick_place` (`pick_place-noise-400`), the same for both policies | P3 chapters 1 and 5, `baselines/calibration/p3-seeds.json` |
| MLP | 54/100, rate 0.54, 95% interval [0.44, 0.63] | `reference/results.json` |
| ACT (state only) | 26/100, rate 0.26, 95% interval [0.18, 0.35] | same |
| Difference | MLP − ACT = +0.28, 95% interval [+0.14, +0.40]: the MLP is better | same, `comparisons` |
| Grade | Distinction, 9 of 9 criteria met; Pass needs a lower bound ≥ 0.30 | same, `grade` |
| Where ACT lost | Both reach the cube (99 and 97 of 100); the MLP closes its gripper on it in 72 episodes, ACT in 31; ACT's failures are 66 `missed_grasp` and no `jitter` | P3 chapter 6 |
| Why (hypothesis, not finding) | ACT saw 256,000 training samples against the MLP's 5.1 million; its loss was still falling | P3 chapter 6 |
| Training luck | The same MLP recipe with training seeds 1000 / 2000 / 3000: 54, 56, 59 of 100 | `baselines/calibration/p3-seeds.json`, P3 chapter 6 |
| Scaling (practice seeds, 30 each) | 25 demonstrations → 3/30, 50 → 3/30, 100 → 10/30 | `reference/scaling.json` |

## Never claim

- Star counts, user numbers, testimonials, "used by" lists or course adoptions: there are none yet.
- Real-robot success rates: no real SO-101 has been evaluated by the build (decision D5).
- Calibrated P4–P6 thresholds or a graded SmolVLA: both are provisional (D2, D11, ADR-066).
- That every dependency is permissively licensed: the LGPL `qpsolvers` (optional extra, D10) and the NVIDIA CUDA
  wheels that PyTorch's Linux wheels pull in (D12) are exceptions that wait on the owner's decision (ADR-073). If D12 moves the default install to CPU
  torch, redo the audit row's counts before posting.
- `pip install benchtop-lab`: not on PyPI until the owner approves D4. Install from source.
- A public docs site URL: only once decision D9 publishes it.
- Comparisons with other courses or their prices.
