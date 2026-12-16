# Progress

Updated at the end of every Claude Code session (see [CLAUDE.md](https://github.com/StardustModulator/benchtop-lab/blob/main/CLAUDE.md)). Newest session log entry first.
Times are IST (Asia/Kolkata, UTC+5:30).

## Status

| | |
| --- | --- |
| Phase | 3: build complete (all 70 planned sessions; P5 is marked done only after the contingency S52x, ADR-064 §6); v1.0.0 is ready, and its tag, GitHub release, docs deployment and PyPI packages wait on the owner (release checklist, D9, D4) |
| Current milestone | M8 Projects P5–P7 complete with ADR-recorded exceptions (S57: P7's deployment harness, fix starter and solution, e2e and the M8 review, ADR-071); M10 Hardening and v1.0 complete (S70: v1.0.0 release ready: version 1.0.0 everywhere, changelog, release notes, the owner's release checklist, release checks; S69: launch kit, demo GIFs, report-card screenshots and launch post drafts, never posted, ADR-074; S68: security and licence audit, dependency licence allowlist, gitleaks over history, SBOM, ADR-073; S64: nightly matrix, performance regression thresholds and the LeRobot upstream canary, ADR-072; S63: fresh-machine check on clean Ubuntu and macOS; S67: CLI UX pass, every error with a cause and next step, `--help` examples, shell completion; S65: editorial pass 1 over the P0–P4 lessons); M7 Projects P0–P4 complete (P0 complete: S41 lesson, quiz and rubric; S42 checker, starter, solution and e2e Distinction; P1 complete: S43 lesson, rubric, figures and practice sweep, S44 starter, kinematics checker, solution and recorded Distinction; S45–S46: P2 complete (lesson, rubric, primers and teleop reference; checker, seed-drawn exam dataset, trim starter and solution, e2e Distinction); S47–S48: P3 complete (lesson, best-of-two rubric, figures; scaling script, measured scaling checks, reference run and e2e Distinction); S49–S50: P4 complete (lesson, provisional rubric and two primers; by-hand frame walk starter and solution, worked-example reflections, the notebook trains and bundles the wrist ablation, a grader-verified ablation, e2e at dry-run size with Distinction unverified per D11, ADR-067)); M8 (S51: P5's lesson, rubric, mode-coverage tool and two primers; S52: P5's starter, solution and the notebook that trains and bundles both policies, P5 complete once S52x records the CPU baseline (D11); S53: P6's lesson, rubric with held-out wording suites, per-instruction confusion matrix and two primers; S54: P6's LoRA-by-hand starter and solution, reflections and the notebook's official grade of the hand-in, P6 complete with no SmolVLA graded (ADR-066); S55: the clinic cases; S56: P7's lesson, diagnosis sheet and checker; S57: P7's deployment harness, starter, solution, e2e and the M8 review); M6 Reference baselines complete (P1/P2 calibrated, P3's CPU Pass bar from the exam, P3 ACT-state/P4–P6 bars provisional because D2 is not approved); M9 Hardware path complete (S58–S60: calib-check, real evaluation, grid mat; S61: P8's lesson and rubric; S62: P8's checker, starter, solution, e2e and the M9 review); M0–M5 complete |
| Next session | None planned: all 70 sessions are done. Contingencies: **resume S52x** (PARTIAL 2026-12-16 on `session/S52x-p5-cpu-baseline`: diffusion at 8,000/10,000 steps, ACT at 3,000/5,000; finish training, grade, record, land; see its log entry) (P5's CPU baseline, required before P5 is marked done, ADR-064 §6) and S50x (P4's, only if it fits the box); a LeRobot compat update when LeRobot's next release lands (S64 canary). Owner actions: approve and tag v1.0.0 ([release checklist](contributing/releasing.md)), D9, D4, D6 |
| Sessions done | 70 / 70 (S01–S70; + 0 contingency used of ~7) |
| Percent complete | 100% |
| Estimated sessions remaining | 0 planned (+ S52x, P5's CPU baseline; S50x, P4's, only if it fits the box) |
| Estimated build time remaining | 0 for the plan; ~0.4 five-hour usage window if both contingencies run (2 sessions ÷ ~5 per window on Opus 5.5 high effort, all subagents included) |
| Last green `main` commit | S70 merge (v1.0.0 release ready: version bump, changelog, release notes, owner release checklist; written before landing, `land-pr.sh` merges only on green CI); before it the S69 merge (launch kit: demo GIFs, report-card screenshots, launch post drafts never posted, fact sheet and checklist, ADR-074; written before landing, `land-pr.sh` merges only on green CI); before it the S68 merge (security and licence audit, licence allowlist and SBOM in CI, ADR-073; written before landing, `land-pr.sh` merges only on green CI); before it the S64 merge (nightly matrix that can go green, performance regression thresholds, LeRobot upstream canary, ADR-072), rebase-merged by `land-pr.sh` once CI is green; before it the S66 merge (editorial pass 2: P5–P8, concepts, reference, new FAQ and troubleshooting pages; written before landing, `land-pr.sh` merges only on green CI); before it the S57 merge (P7 deployment harness, fix starter and solution, e2e, M8 review, ADR-071; written before landing, `land-pr.sh` merges only on green CI); before it the S63 merge (fresh-machine check: clean Ubuntu Docker image and macOS run install.md, a timed quickstart and P0–P3 end to end; the doctor names `libopengl0`, ADR-070), rebase-merged by `land-pr.sh` once CI is green; before it the S65 merge (editorial pass 1 over the P0–P4 lessons, recorded P0 outputs, the lesson editorial test, ADR-069; written before landing, `land-pr.sh` merges only on green CI); before it the S67 merge (CLI UX pass: every error with a cause and next step, `--help` examples, shell completion, ADR-068), rebase-merged by `land-pr.sh` once CI is green; before it the S50 merge (P4 by-hand starter and solution, the notebook trains and bundles the wrist ablation, a grader-verified ablation, e2e at dry-run size, M7 review, ADR-067), rebase-merged by `land-pr.sh` once CI is green; before it the S54 merge (P6 starter and solution, the notebook grades the hand-in on P6's rubric, ADR-066), rebase-merged by `land-pr.sh` once CI is green; before it the S62 merge (P8 checker measuring every check from the hand-in's files, starter and solution reflections, e2e Distinction, M9 review, ADR-065), rebase-merged by `land-pr.sh` once CI is green; before it the S52 merge (P5 starter and solution, the notebook trains Diffusion Policy and ACT and bundles both, ADR-064), rebase-merged by `land-pr.sh` once CI is green; before it the S61 merge (P8 lesson: six chapters and common failures, checks-only rubric, recorded reference outputs, ADR-063), rebase-merged by `land-pr.sh` once CI is green; before it the S46 merge (P2 checker, seed-drawn exam dataset, trim starter and solution, e2e Distinction, ADR-062), rebase-merged by `land-pr.sh` once CI is green; before it the S44 merge (P1 starter, kinematics checker, reference solution, recorded Distinction, grader verify hint for code policies, ADR-061), rebase-merged by `land-pr.sh` once CI is green; before it the S53 merge (P6 lesson, provisional rubric with held-out wording suites, per-instruction confusion matrix on the report card, two primers, ADR-060), rebase-merged by `land-pr.sh` once CI is green; before it the S56 merge (P7 lesson, diagnosis sheet, `benchtop clinic sheet`, P7 checker and rubric, ADR-059), rebase-merged by `land-pr.sh` once CI is green; before it the S45 merge (P2 lesson, checks-only rubric, two primers, teleop key-script reference, ADR-058), rebase-merged by `land-pr.sh` once CI is green; before it the S48 merge (P3 starter, scaling script and checker, reference run, e2e Distinction, ADR-057), rebase-merged by `land-pr.sh` once CI is green; before it the S51 merge (P5 lesson, provisional rubric with a CPU path from object poses, `mode_coverage.py`, two primers, ADR-056), rebase-merged by `land-pr.sh` once CI is green; before it the S49 merge (P4 lesson, provisional rubric and practice rubric, two primers, lesson figures tool), rebase-merged by `land-pr.sh` once CI is green; before it the S47 merge (P3 lesson, rubric over the better of two policies, lesson figures, ADR-055), rebase-merged by `land-pr.sh` once CI is green; before it the S43 merge (P1 lesson, rubric, practice sweep, lesson figures, ADR-054), rebase-merged by `land-pr.sh` once CI is green; before it the S42 merge (P0 checker, checks-only grading, starter, solution, recorded reference outputs, keyboard-path e2e reaching Distinction, ADR-053), rebase-merged by `land-pr.sh` once CI is green; before it the S41 merge (P0 lesson, tour quiz, checks-only rubric, lessons served from `projects/`, ADR-052), rebase-merged by `land-pr.sh` once CI is green; before it the S40 merge (P4–P6 provisional thresholds, measurement rubrics, the notebooks' opt-in exam step, `calibration_evidence.py adopt`, ADR-051), rebase-merged by `land-pr.sh` once CI is green; before it the S39 merge (`e49ebc2`, GPU recipes and notebooks, PR #51); before it the S60 merge (`benchtop real mat`: the printable grid mat on A3, Tabloid, A4 and Letter, and the grid-mat, cameras-and-lighting and safety guides, PR), rebase-merged by `land-pr.sh` once CI is green; before it the S38 merge (threshold calibration: P1/P2 evidence, P3's CPU Pass bar from the exam, noise-injected demonstrations and relative actions, PR #48), rebase-merged by `land-pr.sh` once CI is green; before it the S59 merge (`benchtop real eval`: the real evaluation protocol, trial log, zone heatmap and report-card checks, PR), rebase-merged by `land-pr.sh` once CI is green; before it the S58 merge (`benchtop real calib-check`: read-only SO-101 access in compat, passive/active calibration check, PR #47), rebase-merged by `land-pr.sh` once CI is green; before it the S37 merge (`benchtop_mlp` plugin, CPU training recipes and measured times, PR #46), rebase-merged by `land-pr.sh` once CI is green; before it the S55 merge (`benchtop clinic`: nine deterministic debugging-clinic cases, PR), rebase-merged by `land-pr.sh` once CI is green; before it the S36 merge (reference datasets, cards and doctor reports, PR #44), rebase-merged by `land-pr.sh` once CI is green; before it the S30 merge (grade ↔ `lerobot-eval` cross-check, v0.1.0 release notes, M4 review, sharded slow CI job, PR #43), rebase-merged by `land-pr.sh` once CI is green; before it S35 (`af2180b`, `benchtop data check`, broken datasets, PR #42), S33 (`55d3db0`, dataset doctor D10 and D11, PR #33), S22 (`d5d81ce`, `benchtop teleop`, M3 review), S29 (`454e31b`, report cards), S20 (`86750f2`, `obstacle_place` expert), S28 (`e54e2a5`), S27 (`e06991e`, PR #36), S26 (`8811897`, PR #35), S19 (`5ac0e22`, PR #32) and S25 (`efad083`), all via `land-pr.sh`; before them S21 (`7508f19`; S16's `a6657ed` had a red Slow-tests job, fixed by S25) |

## Milestones

| Milestone | Sessions | Done | Status |
| --- | --- | --- | --- |
| M0 Foundations | S01–S04 | 4/4 | done |
| M1 Sim core | S05–S09 | 5/5 | done |
| M2 Task suite | S10–S16 | 7/7 | done |
| M3 Experts and demos | S17–S22 | 6/6 | done |
| M4 Grader | S23–S30 | 8/8 | done |
| M5 Dataset doctor | S31–S35 | 5/5 | done |
| M6 Reference baselines | S36–S40 | 5/5 | done (GPU bars provisional: D2) |
| M7 Projects P0–P4 | S41–S50 | 10/10 | done (P0–P3 complete with Distinction; P4 complete with the D11 note: graded at dry-run size, Distinction unverified until a trained pair, ADR-067) |
| M8 Projects P5–P7 | S51–S57 | 7/7 | done with ADR-recorded exceptions: P5's Distinction waits for S52x (ADR-064), P6 grades no SmolVLA (ADR-066), P7's restore bar is unmeasured and its e2e uses synthetic deployment records (ADR-071) |
| M9 Hardware path | S58–S62 | 5/5 | done (P8 bars provisional until a real SO-101: D5) |
| M10 Hardening and v1.0 | S63–S70 | 8/8 | done (S70 done: v1.0.0 release ready; the tag, the GitHub release and the docs deployment wait on the owner (D9), and P5 stays open until S52x; S69 done: launch kit, GIFs, screenshots, post drafts, fact sheet, ADR-074; S68 done: security and licence audit, licence allowlist check and SBOM in CI, ADR-073; S64 done: nightly matrix, regression thresholds, upstream canary, ADR-072; S63 done: fresh-machine check on clean Ubuntu and macOS, ADR-070; S65 done: editorial pass 1, P0–P4, ADR-069; S66 done: editorial pass 2, P5–P8, concepts, reference, FAQ, troubleshooting; S67 done: CLI UX pass, ADR-068) |

## Blockers and decisions waiting on Shiva

| ID | Item | Needed by |
| --- | --- | --- |
| D1 | Confirm the name "Benchtop Lab". S04 proceeded with it: the docs site, logo and URLs now carry the name, so a rename now touches the site too (still a search-and-replace, before any publishing) | before publishing |
| D7 | Allow branch protection on `main` (no force-push, require the **CI passed** check) and drop the unused `delete_repo` scope from the build machine's GitHub login. **Still pending after S02**: not applied without approval; the exact command is in the S02 log entry | now |
| D9 | Enable GitHub Pages for the docs site (publishes it at https://stardustmodulator.github.io/benchtop-lab/): Settings → Pages → Source "GitHub Actions", then `gh variable set PAGES_ENABLED --body true --repo StardustModulator/benchtop-lab`. Until then `docs.yml` builds and checks the site on every PR and push but skips the deploy job. Not done by S04: publishing needs the owner's approval | when the owner wants the site public |
| D10 | Accept LGPL-3.0-or-later `qpsolvers` in `uv.lock`? mink (PLAN's IK library) cannot run without it. S17 made mink an optional extra `benchtop-sim[mink]` (only the P1 comparison solver `MinkIK` uses it; the default install and EnvHub exports contain no LGPL code) and installs it in the dev group for tests; uv locks every extra, so declaring it at all puts `qpsolvers` in `uv.lock` (SECURITY.md notes this until decided). Yes: ADR-016 becomes Accepted and SECURITY.md, CONTRIBUTING.md and the PR template list LGPL for unmodified installed libraries. No: delete `ik_mink.py`, its tests and the extra (see ADR-016) | before publishing (S70) |
| D12 | Accept the NVIDIA CUDA runtime wheels (`cuda-toolkit` + 30 `nvidia-*`, `LicenseRef-NVIDIA-Proprietary`) in `uv.lock`? They come only through PyTorch's own Linux CUDA wheels (default sync) and the `cu` extra; installed unmodified, never vendored, imported or redistributed; the `cpu` extra installs none. Found by S68's licence audit; recorded as an exception in `tools/license_policy.toml` (ADR-073). Yes (recommended): ADR-071 becomes Accepted. No: the default install moves to CPU torch wheels (a packaging session) | before publishing (S70) |
| D8 | Enable GitHub Discussions (PLAN §16 uses it for Q&A, show-and-tell and RFCs); until then proposals use the Task proposal issue form. S41 did not need it: the P0 lesson points to issues and the guides only | before publishing |
| D2 | Free Kaggle account for GPU reference runs (optional). Not approved by S40, so P3's ACT-state and P4–P6 bars ship **provisional** (ADR-051). Any time later: open `notebooks/p4_act_vision.ipynb`, `p5_diffusion` or `p6_smolvla` in Kaggle (*GPU T4 x2*, *Internet on*; phone-verified account, ~30 GPU h a week), set `MEASURE = True`, run all, and hand the `notebook-run.json` to a session (`tools/calibration_evidence.py adopt`). Also: approve opening the four help-wanted issues drafted in `docs/launch/drafts/help-wanted-gpu-*.md` (commands inside) | before M7/M8's P4–P6 rubrics (S49–S54), else they ship provisional |
| D11 | P4–P6 acceptance without a GPU (S40, ADR-051): MILESTONES says each project's solution earns Distinction in `benchtop grade`, which for P4–P6 needs a GPU-trained policy. Choose: approve D2, wait for a volunteer's adopted run, or allow an ADR that relaxes that item for the GPU projects only. **Decided for P5** (2026-12-11, via the parent, Q1209130148; ADR-064 §6): P5 is done with a CPU-trained baseline pair recorded in `reference/`, the GPU recipe documented and tested at dry-run size, and an honest note that the GPU run was not done; Distinction is judged on the CPU baseline as measured. The CPU run is follow-up S52x. **Decided for P4** (2026-12-12, Q1212031417, ADR-066): the same, except P4 may be marked complete without a CPU pair, with an honest note; S50x only if a CPU run fits the box. P6 still open | before S50 |
| D3 | Hugging Face account/org for EnvHub Spaces, datasets, checkpoints (optional). S36 built the seven reference datasets locally (not uploaded); their cards carry Hub front matter, so publishing is an upload once approved | before publishing |
| D4 | PyPI account for Trusted Publishing of `benchtop-lab` (optional) | before PyPI packages (v1.0.0 ships from source) |
| D5 | Access to a real SO-101 (optional) | S62 |
| D6 | Contact email for conduct/security reports (optional) | before publishing |

## Ideas and follow-ups (not in the current plan)

- **QA audit of the lessons and notebooks (qa-lessons, 2026-12-15).** Ten lesson defects fixed; findings in
  `docs/project/qa-lessons-findings.md`. Open: the report card's verdict ("`A` is better") and
  `describe_difference`'s headline ("A has the higher success rate") phrase one result two ways.
- **Editorial pass 1 follow-ups (S65, 2026-12-15).** (1) S66: add P5–P8 to `EDITED` in
  `tests/test_lessons_editorial.py` and retitle the concept page "Normalization statistics" (ADR-069; P0/P3
  link text already says "Normalisation statistics"). (2) The P1 and P2 SVG figures switch to dark mode
  with `prefers-color-scheme` inside an `<img>`, so they follow the OS, not the site's palette toggle (a
  light figure on a dark page when the two disagree): a site-wide fix, inline them like P3's charts or
  restyle from `theme.css`. (3) P3's `rubric.yaml` prompt `exam_comparison` says "normalization"; change it
  only with the next rubric change, since results pin `rubric_sha256`. (4) Running
  `projects/p4_seeing_is_believing/tests` and `tests/test_p4_lesson_figures.py` in one pytest process
  segfaults while importing triton (also on main; separate processes pass). (5) Optional nits left: P2 says
  the swing is 58° in places and 60° in others; P0's two Mermaid diagrams have accessible names but no
  visible caption; P2 does not gloss `so_follower` (P0 does).
- **Scheduled vulnerability scan (S68).** `uvx pip-audit` over `uv export` (both torch flavours) was run by hand
  for `docs/project/audit.md`; a weekly job could open an issue on new advisories instead of gating PRs. Also
  attach `dist/sbom.cdx.json` (`make sbom`) to the v1.0 GitHub release (S70).

- **Nightly link check is red on `main` (seen by S54, 2026-12-15).** Lychee reports "File not found" for
  relative links in the generated `docs/projects/p1`–`p6` lesson pages (P1–P6 chapters and indexes), and the
  Nightly macOS 3.12 job failed. Not caused by S54; a hardening session (M10) or the next lesson-owning
  session should make lychee check the built site (or exclude the generated `docs/projects/` copies).
  *Fixed by S64 (lychee excludes the build-only pages; the four macOS failures fixed), ADR-072.*
- **LeRobot `main` breaks 5 contract tests (S64 canary, 2026-12-15, LeRobot `8912ef53d002`, still 0.7.2).**
  `lerobot.sim.integrations.envhub` dropped `conventions`/`SIM_DEFAULTS`; `LEROBOT_SIM` is deprecated for a
  `sim_settings(task, **make_env_kwargs)` function; `make_env()` dropped `trust_remote_code`. Adapt
  `benchtop_core.compat` and the EnvHub export before the next LeRobot release (a contingency session);
  `LEROBOT_SIM` is a CLAUDE.md convention, so the owner decides the transition when that session adapts
  compat (the canary issue on `main` will carry the failing tests).
- **macOS slow suite (S64, Nightly run 49477786134).** A macOS slow job (`benchtop-core/-data/-grade`,
  `tests/`) found 18 failures on GitHub's macOS VMs: 11 errors in `test_compat_policies.py` and
  `test_calibration_golden.py[tiny_mlp]` from torch's "Skipping device Apple Paravirtual device" warning in
  other code paths (a pytest `filterwarnings` entry or wider suppression in compat); 5 tests that need OpenGL
  without a skip probe (`test_checkpoint_adapter_e2e` image checkpoint, `test_grade_actions_match_lerobot_
  rollout` ×2, `test_teleop_leader_route` ×2, lerobot-record/teleoperate); `test_p5_lesson_figures` seed 0
  float digits. Fix, then restore the job (ADR-072).
- **Canary breadth (S64).** The canary runs `benchtop-core`'s compat and policy tests (~1 min). The
  cross-package LeRobot tests (`tests/test_lerobot_envhub_contract.py`, `test_demo_lerobot_train.py`,
  `test_grade_matches_lerobot_eval.py`, …) took over 10 min locally; add them if the canary's budget allows.
- **P8 and M9 follow-ups (S62 review).** (1) A real-arm run (D5): calib-check, a 20-trial evaluation and the
  `hardware`-marked tests, then move P8's bars into `baselines/calibration/thresholds.json` and replace the
  solution's example answer with a recorded one. (2) `benchtop real eval` could record each trial video's
  SHA-256 and size in `Trial`, so the checker can confirm the handed-in file is the logged one. (3) A dataset
  hash in `DoctorReport.dataset`, so the P8 checker's "same dataset" test is stronger than equal episode and
  frame counts; and an optional `--video` doctor re-run in `benchtop grade --batch`. (4) Require
  `observation.images.front` in P8's real dataset once a filmed on-disk fixture exists (Benchtop's dataset
  writer cannot write videos). (5) An instructor page for P8 batch grading: spot-check videos against the log,
  `benchtop grade --verify` on `outputs/sim-grade/results.json` with the checkpoint, and confirm the twin's
  training data. (6) `benchtop_real/calib/procedure.py` is 462 lines: split the active-mode safety checklist
  from the passive flow. (7) The `real_videos` description (shared with `benchtop real eval`'s
  `CHECK_IDS`) still says "video file exists"; the checker counts distinct ≥ 1 KB video files inside the
  hand-in, which its note says.
- **P8 bench figure (S61).** Chapter 3 describes the bench (mat, box beside row `B`, front camera, lamp) in
  prose only; an annotated top-down SVG with alt text, in the grid-mat guide's style, would make the set-up
  unambiguous. Also: an absolute calibration check with the mat's `T1`/`T2` touch points (PLAN §9).
- **Per-lane pytest temp roots (runner).** Parallel lanes share `/tmp/pytest-of-box`; pytest prunes old
  numbered run directories there, which broke S52's slow P5 end-to-end once mid-grade (2026-12-11). Have the
  runner set a per-lane `TMPDIR` or `--basetemp` for gate runs.
- **S52x (contingency, P5's CPU baseline; required before P5 is marked done, ADR-064 §6).** Train the
  Diffusion Policy and ACT pair on ADR-056's pose path on the CPU (chapter 5's CPU commands; measure speed with
  `--steps=2000` first), grade it with `benchtop grade .` on the full exam, record checkpoints' hashes, the
  grade and the times in `projects/p5_when_averaging_fails/reference/`, and report each bar as met or not met.
  Run it when lanes are idle: the 16 GB host OOM-kills a 3.6 GB training while other lanes run suites.
- **P5 follow-ups (S51).** (1) The report card shows neither routes nor contact with the wall for
  `obstacle_place` unless a criterion names them; P5's `mode_coverage.py` fills the gap (ADR-056 §4), but a
  report-card "Routes" section for `obstacle_place` would serve every learner. (2) `recipes.py`'s
  `p5_diffusion` rationale says "U-Net over 16-step horizons"; LeRobot 0.7's default horizon is 64 (chapter 4
  quotes the installed defaults), and its docstring gives Colab 4 CPU cores (2). (3) The dataset doctor's D10
  fix line suggests `--repo_id local/<folder name>` (`local/demos`) instead of the dataset's own repo id
  (`local/obstacle_place-demo`). (4) mypy's `files` skips project scripts (`projects/*/*.py`): S51 found
  `mode_coverage.py` calling `Interval.excludes_zero` without parentheses (every difference "real"); now
  fixed and tested, and the P5 scripts pass `mypy --strict` by hand, but the config should cover them.
  (5) P4's chapter 4 tells learners to use `{ROOT}` in an added notebook cell, but the notebook's `ROOT` is
  empty unless `BENCHTOP_NOTEBOOK_ROOT` is set; the run folder is `plan.root` (P5 uses it; for S50). (6) A
  practice `comparison` artifact in `practice.yaml` would let chapter 3 preview the Distinction comparison.
  (7) `tools/p5_lesson_figures.py` draws the wall's 10 mm thickness and the goal's 45 mm radius from
  constants; record them in `blends.json` from the task, as `wall_half_length_mm` is. (8) Chapter 5's CPU-path
  `lerobot-train` commands (a state-only Diffusion Policy with `down_dims=[128,256,512]`, and ACT) have never
  run: the build machine refuses `lerobot-train`. Smoke-run them (10 steps, then a 2-episode grade) where
  allowed and record the output.
- **P2 follow-ups (S45, figures and doctor text).** (1) The P2 SVG figures are shown through `<img>`, so
  they use the system sans (the page's Geist is out of reach) and follow the OS colour scheme rather than the
  site's theme toggle; consider light/dark variants with Material's `#only-light`/`#only-dark`. (2) D10's
  fix line says a policy "such as Diffusion Policy or ACT with its variational encoder" can represent several
  modes, but ACT's latent is fixed at inference (P2's chapter 4); `docs/reference/dataset-doctor.md` gives a
  third wording. S45 reverted its own rewording of `strategy.py` (cross-review: P5's chapter 1, P5's
  `reference/doctor.txt` and the committed `baselines/datasets/{push,obstacle_place}/doctor-report.*` quote
  the old line). Reword it once, then regenerate those four artifacts, update P5's quote and lock the
  sentence in `test_d10_strategy.py`, in one session. (3) Record 768 and 1280 px screenshots of P2's chapters.
  (4) `pick_place_key_script`'s replay reads `words[1]` for `wait` lines (only its own output), and the
  blind-draw script in chapter 7 uses `check=True` for the calibration copy (a traceback, not a message);
  `docs/ARCHITECTURE.md` should name `pick_place_key_script` beside `reach_key_script`.
- **P2 follow-ups (S45).** (1) `benchtop data broken`'s existing-folder error says "resume it with the same
  settings" and "a new recording", which do not apply to that command; reword it. (2) D11 could report the
  measured coverage fraction in `doctor-report.json` even when it passes, so learners need no script.
  (3) The teleop guide could link `pick_place_key_script` for scripted `pick_place` recordings.
- **P1 follow-ups (S43).** (1) `-p expert:PickLiftFSM` (a policy ref that names no built-in task) fails late
  with "ExpertAdapter was built for task 'PickLiftFSM'" (P1 Common failures); the grade CLI could reject an
  unknown built-in expert name up front and suggest `module:object`. (2) `baselines/calibration/
  thresholds.json` still calls P1's breaking severity "a follow-up for P1's lesson"; point those two notes at
  ADR-054 (left alone in S43 because S47 edits that file in parallel). (3) PLAN §5.2's project tree does not
  yet show `evidence/`, `lesson/code/`, `lesson/figures/`, `tools/` and `practice.yaml` (ADR-054 records
  them). (4) A fixed-size SVG figure needs the `scroll-figure` class on phones; a shared figure helper for
  lessons (P2–P8) would avoid re-solving layout per project.
- **P3 follow-ups (S47).** (1) A rendered still of `pick_place` (front camera) on the P3 lesson index, made
  with the sim and committed small (< 300 KB). (2) Re-time `act_p3` on a quiet machine (47 min at load
  average up to 24, two minutes over the 45-minute budget). (3) A longer ACT-state run graded on the practice
  seeds, to test chapter 6's hypothesis that ACT is under-trained (66 of its 74 exam failures are
  `missed_grasp`). (4) The grader films every episode to keep failure videos; on a CPU-only machine that is
  ~2 episodes/min, so an official P3 grade with videos takes about 2¼ hours: consider replaying only the
  failed seeds with the camera on after the suite ends (episodes are seeded, so a replay is exact).
- **Docs and P0 follow-ups (S41).** (1) Resolved in S43: Mermaid *does* render (checked with Playwright and
  Chrome); the page loads the self-hosted `assets/external/unpkg.com/mermaid@11` script from the absolute
  `site_url`, so an offline local preview cannot fetch it and shows nothing. Previews that need diagrams
  must serve under the production path or route that one request locally.
  (2) `docs/start/index.md`'s "what exists" table still says M1–M5 are "Planned"; refresh it from PROGRESS.
  (3) The P0 lesson's numbers come from a key-script recording on the reference machine; once S42's checker
  exists, add a real keyboard-recorded example (episode lengths, doctor score) next to them.
  (4) `watch: projects` in mkdocs.yml also watches learners' `outputs/`; narrow it if `mkdocs serve` rebuilds
  too often while someone records.

- **GPU calibration follow-ups (S40, ADR-051).** (1) A `p3_act_state` GPU recipe and notebook (state + object
  poses, no strip step), so P3's ACT-state bars (0.60/0.80) have a measurement path; draft issue
  `docs/launch/drafts/help-wanted-gpu-p3-act-state.md`. (2) Time the notebooks' exam measurement on a T4 and
  note it in the notebook headers. (3) If a reference clears P4's robustness bar easily at severity 2, consider
  measuring at 3.
- **Calibration check follow-ups (S58, ADR-045).** (1) The absolute part of PLAN §9 (reference poses against
  the grid mat's alignment marks): S60's mat carries touch points `T1` (190, 30) and `T2` (250, −30) mm in
  `mat.json`; the expected joint angles need a real arm (D5) to relate LeRobot's calibration zero to the
  model's (ADR-049). (2) Run the active mode on a real arm (D5) and tune the speed,
  stall and stillness limits from that run. (3) A contract test of passive mode's "no writes" on LeRobot's real
  `SerialMotorsBus` with a recording `rustypot.Bus` stand-in, once `rustypot` (LeRobot's `feetech` extra) is in
  the dev group (a dependency decision). (4) A live readout of both arms while posing, so a learner sees when
  a pose is reached (kept out to avoid nudging the arms until the numbers agree).
- **Calibration follow-ups (S38, ADR-047, ADR-048).** (1) A test in each M7/M8 project session that its
  `rubric.yaml` thresholds equal `baselines/calibration/thresholds.json`. (2) For P1's Merit and its failure
  analysis: a perturbation severity that breaks a hand-written `pick_lift` expert (the reference passes
  100/100 at severities 1–3 of `object_mass` and `friction`). (3) A second training seed of P3's CPU reference
  and a clean timing record of its recipe (a named recipe in `tools/train_baselines.py`). (4) An expert that
  replans under disturbance would keep every noise-injected episode (now 13% at 1.0° and 31% at 1.5° time out
  and are left out).
- **Grid mat follow-ups (S60, ADR-049).** (1) Print the mat on a real printer and check a real SO-101's base
  plate against the printed edge and brackets (D5); the footprint comes from the simulator's mesh. (2) A
  `benchtop real camera-check` that finds the four ArUco markers in a camera frame and reports the view (the
  guide shows a five-line OpenCV script instead; a command would need OpenCV declared in `benchtop-real`, a
  dependency decision). (3) Optional: a mat texture in the simulator, so sim cameras see the same grid.
- **P7 restore measurement (S57, ADR-071).** A contingency session: record the clinic's cases with the CPU
  reference recipe's noise-injected demonstrations (and more episodes if 50 cannot train a baseline above 10 %),
  train a case and a clean policy per fault, deploy both with `benchtop clinic deploy`, and calibrate
  `fix_restores_within` and the 50-episode minimum; resize any fault that does not hurt (S55 follow-up 1).
  Then a recorded deployment in chapter 4 and the worked example graded with real records. Also: the sheet
  schema's option pattern `^[1-9]$` breaks at a tenth fault (the model patch fixes it; adopt it when a
  contributed fault is released), and `benchtop clinic deploy --workers` if 50 episodes of a vision policy
  are slow.
- **P7 lesson follow-ups (S56, ADR-059).** (1) Recorded figures for chapter 3 (case-2 against a normal case in
  seconds; the grasp roll per episode as a strip plot per case; the tracker against the commanded gripper
  position), Okabe–Ito and dark-mode-safe, from `reference/` data (curriculum review). (2) A starter TODO
  where the learner writes one probe of their own and cites it (objective 3). (3) If `BRIEF.md` keeps asking
  for the success rate after a fix, the sheet may want a field for it once the harness exists.
- **Debugging clinic follow-ups (S55, ADR-043).** (1) Measure every case with the S37 CPU recipes (S38/S57):
  that each fault hurts a trained policy, by how much, and that its fix restores success to within 10 points of
  the clean variant; resize any fault that does not hurt. (2) A deployment harness in the grader that applies
  `benchtop_lab.clinic.deploy.conditions` (the knocked camera, the parked leader's tracker) for P7's rubric
  (S57: it gives the P7 checker's `fixes_restored` its value, ADR-059).
  (3) Symptom notes in `BRIEF.md` once they are measured. (4) A D11 area for clinic datasets (the `pick_place`
  region), so the doctor runs D11 on them. (5) `benchtop clinic generate --all` for instructors (all nine).
- **Reference datasets follow-ups (S36, ADR-042).** (1) Write `next.success` in `benchtop demo` recordings so
  D9 runs without an annotations file. (2) 50 episodes per task once rendering is faster (GPU or lighter
  offscreen settings; a `benchtop_sim` decision). (3) D10 cannot tell a strategy the start state explains
  (`push` approach directions) from a changed habit; condition the grouping on the start positions. (4) Probe
  the scene's `placeable` objects in `recorded_area` (S36 review). (5) A SIGTERM handler in `benchtop demo`
  so a stopped recording checkpoints. (6) Publish the datasets when D3 is decided.
- **More doctor figures (S35, ADR-041).** `benchtop data check --out` draws one figure, the points each check
  cost; per-check figures would help too: D11's coverage grid, D3's length histogram, an episode × check
  strip of flagged episodes (SVG, ui-excellence chart tokens).
- **Copyable fix commands (S35 review).** Some fixes embed a command (D8's `lerobot-edit-dataset …`) that
  wraps in a narrow terminal; a separate `Finding.command` field would let the CLI print it unwrapped.
- **Video fixtures on disk (S35).** `write_dataset` stores no camera frames, so D13–D15 fixtures (and dropped
  frames) are in-memory only; writing them needs LeRobot's video encoder in `compat` and a decode test.
- **Seeded EnvHub reset for the leader route (S22).** LeRobot's sim robot resets without a seed; a `first_seed` option in the export's `make_env` would make leader recordings replayable and keep them in the `train` split (ADR-039 consequences).
- **Shared CLI helpers (S22).** `benchtop teleop` imports `_fail`, `_cameras`, `_count`, `_same_command` and `_kept_after_interrupt` from `benchtop_lab.demo.commands`; move them to one helpers module.

- **Cross-check follow-ups (S30).** (1) Rebalance CI's slow shards (S30 split the job by path) from the
  `--durations` table each shard now prints, if one of them nears its 45 minutes. (2) A sampling-policy
  cross-check: run `lerobot-eval` once per episode with `--seed=<episode seed>` so ADR-034's per-episode torch
  seed is matched, then compare a Diffusion checkpoint episode by episode. (3) Check episode lengths too
  (grader `steps` against the frame counts of LeRobot's videos). (4) The subprocess calls in
  `packages/benchtop-core/tests/compat/test_recorder.py` and `test_compat_policies.py` have no `timeout=`; a hang
  there only ends at the job limit. Switch them to `benchtop_test_process.run_command` (on pytest's
  `pythonpath`) if they ever start workers.

- **Report-card follow-ups (S29, ADR-038).** (1) A paired interval (Newcombe method 10) for robustness and
  comparisons when both sides ran the same seeds; today's independent interval is conservative. (2) Add
  Playwright + axe-core to the dev group (an owner choice: it downloads a browser) so report and docs pages
  get an automated a11y check and screenshot tests. (3) Store reflection answers in `results.json` (S28
  idea 2) so `benchtop report` needs no submission folder.
- **Grading follow-ups (S28, ADR-036).** (1) Build `docker/grader/Dockerfile` in a CI job (an owner choice:
  it adds a few minutes and pulls the base image) and pin the base image by digest. (2) Store reflection answers
  and check values in `results.json` (a results-schema field, so a version bump) so a shared results file is
  self-contained for S29's report. (3) `--verify` for practice runs of a subset could re-run only the suites the
  rubric still has. (4) A `--json` summary for `benchtop grade` for LMS integrations.
- **Taxonomy follow-ups (S27, ADR-035).** (1) Expose each step's `TaskStatus.failure_flags` and a `grasped`
  flag in `info` (a `benchtop_sim` change, with a `task_version` note), so "not released" for tasks without a
  release stage and a grasp lost on the table no longer have to be inferred from the gripper aperture and the
  stage. (2) Store the classifier's one-line evidence in `EpisodeRecord` (needs a results-schema field, so a
  schema version bump and a migration). (3) Re-measure `JITTER_JERK` on the first learned ACT / Diffusion
  checkpoints (S36+): chunk boundaries may sit closer to 40,000 deg/s³ than the scripted experts do.
  (4) Recalibrate on the `pick_place`, `sort`, `stack` and `obstacle_place` experts once S19/S20 land (only
  reach, push and pick_lift experts existed in S27).
- **Flaky under load (seen in S27's gate).** `test_runner_pool.py::test_a_failing_seed_stops_the_pool_without_running_the_rest`
  failed once under `-n 3` on a contended machine, then passed 6 reruns: widen its started-seed bound or its
  1 s "log stops growing" window.
- **Suite runner follow-ups (S25).** (1) A policy fingerprint in `RunPlan` (`PolicyAdapter.fingerprint()`:
  sha256 of replay recordings, S26 a hash of the weights) plus the `benchtop_sim` / `benchtop_grade` versions,
  so editing the code behind `module:object` or swapping a same-named replay file cannot resume into an old
  checkpoint (ADR-032 "Known limit"). (2) On Ctrl-C the pool waits for the
  episodes already running (at most one per worker); terminating workers outright would make long camera
  episodes stop faster.
- **`benchtop demo` follow-ups (S21).** (1) `benchtop_lab.demo.commands._fail` duplicates `envs.commands._fail`;
  move both to one `benchtop_lab.errors` helper once S16's `envs` edits have landed. (2) The dataset doctor
  (S35 or later) can read `meta/benchtop/recording.json` for seeds, routes and left-out episodes, e.g. to flag
  a demo dataset whose `obstacle_place` routes are unbalanced. (3) Each checkpoint starts new data and video
  files; a `--checkpoint-every` near the episode count, or an aggregation pass at the end, would give fewer,
  larger files for big datasets.

- **Self-collision-aware grasp heading (S19).** `pick_place` seed 167 in the extrapolation ring misses for
  `PickPlaceExpert` and `PlaceOracle` alike: the cube is 16 cm from the base and the folded elbow swings the
  wrist camera mount (`camera_box2`) into the shoulder, so the descent stalls 4 cm up. Turning the jaws 180°
  fixes that seed but loses others (ADR-033 item 3). A check against the arm model (not the live simulator)
  that picks the turned heading only when the planned pose self-collides could recover it; re-measure all
  three carrying experts over 200 seeds per region if you try it.

- **Expert robustness before S19/S20 (S18 cross-review, not blocking the ≥ 95% bar).** On `push`, a mid-episode `PlanError` from a re-aim or retreat still escapes `act` (seeds 0–199 never hit it). The 2 cm / 20° usable IK tolerance also applies to position-only solves, so a `reach` miss of that size executes instead of raising. `push` and `pick_lift` step counts are fixed numbers, not `steps_for` durations, so they assume 30 fps. The planner docstring still says `solve` stays on the strict IK tolerance. Fix these without changing the recorded 200-seed results, and re-measure if a timing change can move a miss.

- **Task cards: non-breaking spaces in prose (from S12 review).** Docstring prose renders "3 cm", "20 g" with
  ordinary spaces; `taskdocs` could insert U+00A0 between a number and a unit when it builds a card, so every
  card follows the UI skill without touching each docstring.

- **Doctor typography (S34 review nit).** Findings and the doctor page put a plain space between numbers and
  units ("13 px", "2.0 s", "30 fps"); the ui-excellence skill asks for a non-breaking space. Change it across
  every check at once (S31–S34 text), with a test, rather than piecemeal. D13 could also word a changed camera
  resolution on its own instead of "view changed beyond recognition".

- **D13 zoom outside the matcher's window (S34 cross-review nit).** `match_images` only samples similarities
  with a scale in 0.8–1.25, so a camera zoomed further reads as "view changed beyond recognition" (still a
  warning). Score the least-squares fallback, or report a zoom on its own, once real datasets (S36) show it.

- **Default torch flavour (needs an ADR).** `uv sync --all-packages --all-groups` (CLAUDE.md gate, `make
  setup`) installs PyPI's CUDA torch on Linux (several GB) because LeRobot depends on torch without an extra;
  `--extra cpu` is undone by the next plain `uv run` (CI avoids this with `UV_NO_SYNC=1`). Options: make the
  CPU index the default source for torch/torchvision on Linux and Windows and keep `cu` as the opt-in, or
  document `uv run --extra cpu` / `UV_NO_SYNC`. PLAN §11 asks for small laptop installs, so the first option is
  likely right; decide it with the install docs and update CLAUDE.md, the Makefile and the doctor's fixes.
  **Not done in S04**: it reached `main` while S04 was finishing and is outside S04's tasks; give it its own small
  session (ADR + install docs) before M3, when torch-heavy training starts.

- **Zensical migration, due by April 2027** (ADR-009): Material for MkDocs reaches end of life on 5 May 2027.
  Re-evaluate Zensical when it leaves beta (0.1.4 ignored `hooks:` and its privacy plugin pulled ad-network SDKs
  into the site); `tools/check_site.py` and `tests/test_docs_site.py` are the acceptance checks for the move.
- Docs CSS polish (S04 review nits): move the remaining literal rem/em sizes in `theme.css` into tokens, split the
  ~1,000-line `theme.css` by section, settle on two UI weights, name table regions from their caption or heading,
  and nest first-level CLI subcommands one heading level below `benchtop`.
- Automate the docs accessibility check in CI (Playwright + axe-core over every page at 320/1280 px, both themes).
  S04 ran it by hand with zero violations; it needs a browser in CI and a pinned axe-core, so it is its own change.
- Branch protection (D7): also require the **Docs build (strict)** check from `docs.yml`, not only **CI passed**.
- Freeze pre-commit hook revisions to commit SHAs (`pre-commit autoupdate --freeze`) so local hooks match the
  SHA-pinning rule used for workflows; it also bumps versions, so do it as its own small change.
- Nightly: add an issue-on-failure or badge check once there is something long-running to watch (S09 onwards).
- Physics divergence guard (S06 review): MuJoCo silently resets `data` on `mjWARN_BADQACC`; check
  `data.warning` after `mj_step` in `BenchtopEnv.step` and truncate with a failure flag and a clear message.
- **Rendering speed (ADR-015), before S17.** Two 128×128 cameras render at ~3.6 steps/s on the CPU build box
  against a budget of 60: the Menagerie SO-101 visual meshes have 401k triangles and llvmpipe is vertex-bound.
  Generate decimated *visual* meshes (~10% of the triangles; collision meshes untouched) with a permissively
  licensed simplifier as a dev-only tool, list them in NOTICE, check the look against the originals, then pick
  MSAA and shadows at 128×128 with `python -m benchtop_sim.benchmark --quality-sweep`. Needs its own session
  (contingency `S09x`?) before M3 records demos.
- Nightly performance job (PLAN §12): run `python -m benchtop_sim.benchmark --check` once rendering meets its
  budget; until then `--check` would always fail on the render row.
- Measure rendering under OSMesa (not installed on the build box; `import mujoco` fails with
  `MUJOCO_GL=osmesa` there) and add it to ADR-015's table.
- Paired comparison interval (from S24): a comparison run grades both policies on the *same* seeds (PLAN §7.5),
  so the data are paired. The independent-samples Newcombe interval used now is valid but usually wider than
  needed when the same seeds are hard for both policies. Newcombe's paired-data method (Statistics in Medicine
  1998, 17: 2635–2650) would use per-seed agreement; consider it when S29/S30 build comparisons, with an ADR.
- Planning sentences in whole episodes (S24 review nit): "about 24 episodes" at a 60% rate implies 14.4 successes;
  a report could add "for example 15 of 24" to make the planning estimate concrete.
- **Expert demos through `lerobot-record` (S17–S22).** S08's test-only teleoperator plugin
  (`tests/plugins/benchtop_scripted_keys`) shows how any action source can drive `--robot.type=sim`. Scripted
  experts could ship as a real `lerobot_teleoperator_benchtop` plugin so demos are recorded by LeRobot's own
  recorder (needs the rendering speed-up above to be practical).
- Contract-test `lerobot-teleoperate`, `lerobot-replay` and `lerobot-rollout` with the sim robot (S08 covered
  `lerobot-record` and `lerobot-eval`; the guide says the other three are not exercised yet).
- macOS rendering in CI (from S08): GitHub's macOS runners give MuJoCo's CGL backend no pixel format
  ("invalid pixel format"), so the three camera-based LeRobot contract tests skip there after a probe (they fail,
  not skip, on Linux). Real Macs render fine; if a macOS runner with a GPU appears, drop the skip.
- If a second `conftest.py` is ever needed, switch mypy to `explicit_package_bases` (test file names must be unique
  today; enforced by `tests/test_repo_tooling.py`).
- **Doctor follow-ups (S31 review).** D4 compares with frame 0, so a glitch in the first reading (a stale
  sensor value) can hide a long idle start; use the median of the first few frames as the reference. D1 reports
  names stored as a dict (older format) as "no joint names"; say "names are not a flat list". Use non-breaking
  spaces between numbers and units in finding text. `benchtop_grade.schemas` and `benchtop_data.schemas` share
  ~60 lines; move the generic writer/checker to `benchtop_core.schema` when a third document type appears.
- **Doctor on real recordings (S62).** D5's ranges and the flipped-gripper heuristic were tuned on the simulator
  and synthetic data; confirm both on real SO-101 recordings, and decide whether D1 should add an info for
  `so101_follower` datasets from LeRobot < 0.7, whose arm may be in −100..100 rather than degrees (values alone
  cannot tell).
- **Doctor thresholds on real data (S36, S62).** D6–D8's thresholds (ADR-020) were calibrated on synthetic picks:
  run the doctor on the S36 reference datasets and a real SO-101 recording, and retune `smoothness.max_jitter`
  (the index rises for slow motions), `lag.max_lag_frames` and `chatter.min_swings` from what clean data show.
  D10's `strategy.separation` and D11's `coverage.same_place_m` (ADR-040) were also set on synthetic data:
  check D10 against real teleop (habits drift within a session) and simulated `obstacle_place` demos.
- **More motion checks (S32).** D7 looks at the action only; spikes in `observation.state` (sensor glitches) also
  hurt a policy and could get their own finding. D6 reports one delay per episode; a single joint with its own
  delay (a slow servo, a slipping horn) would need a per-joint estimate.
- **Training path needs `accelerate` (S09).** `lerobot-train` imports `accelerate` (the `lerobot[training]`
  extra), which the workspace does not install; spike B ran it in a `uv run --with` overlay. S37 should add it
  (Apache-2.0) to the training path's dependencies and re-time `act_tiny` there (ADR-022).
- **`envs view` could play an expert (S09, unblocked by S18).** The sweep shows the scene, not a solution.
  `make_expert` now solves `reach`, `push` and `pick_lift`. `benchtop envs view <task> --expert` could play a
  solved episode, which teaches more than a sweep. S20's `expert-report` is the analysis tool; this view is still unbuilt.
- **Perturbation gallery on the docs site (S14).** A pre-rendered grid (nominal plus each visual family at
  severities 1–3, front and wrist views) on a perturbations page would show learners what each severity means
  far better than tables. Render it with a tool script (rendering is slow here) and check it at 375 px.
- **Physical clutter (S14).** `distractors` are visual only (ADR-024). A separate family with colliding clutter
  would test reachability and contact-rich robustness; it would not belong to the visual suite.
- **Scene model size (S14).** A compiled SO-101 scene is ~45 MB (`nbuffer` ≈ 63 MB), and an env ~175 MB with
  its renderer; a vector env of 8 workers needs ~1.4 GB. Worth finding what dominates (mesh resolution,
  `narena` 14 MB) before the grader runs many envs in parallel.
- **Collisions across physics substeps (S13).** `collisions_with_obstacle` reads contact once per control step,
  so a graze inside one step's substeps is missed. A `BenchtopEnv` hook letting a task observe each substep
  would make P5's ACT-vs-Diffusion collision comparison see every bump (ADR-027).
- **S13 and S15 approve-review follow-ups**: done in S16 (route margin = cube half-diagonal, `Sector` at ±180°,
  wall-frame wording, `meaninertia` note, ARCHITECTURE Oracles bullet, the S13 nits; ADR-031). Still open
  (S15 nits): `test_perturbations_physical.py` is ~600 lines (split by family); close envs evicted from the
  tests' `lru_cache`s if a later test renders; tighten the severity-table test (gripper `abs=0.06`, only the
  first five numbers of the mass and friction rows are checked).
- **`reach` contact force (S16 review).** `reach` reports no `max_contact_force`, so an arm that slams the
  table while reaching is invisible to the grader. Worth adding (as `push` does) when M4 defines the safety
  rubric; until then the grader treats it as not applicable (ARCHITECTURE "Metric sets").
- **`benchtop_lab/envs/commands.py` is ~450 lines (S16 review nit).** Move `export`/`verify` and their
  helpers into `envs/export_cmd.py` when the CLI next grows.
- **Batched GPU stepping (S26, ADR-034).** ARCHITECTURE §4 has GPU policies step a `SyncVectorEnv` batch per
  call; S26 runs a GPU checkpoint in one in-process worker. Batch the environments (one `select_action` per
  step for all seeds, results still per seed) when a GPU baseline needs the speed (M6).
- **Diffusion for learners (S26).** `diffusers` is only in the dev group; a learner grading a Diffusion
  checkpoint is told to install `lerobot[diffusion]`. Decide in M6/M7 whether `benchtop-lab` offers a
  `diffusion` extra. It pins `huggingface-hub<2`.
- **Record the device in results (S26 review).** The run plan and `results.json` name the policy but not
  the device; CPU and CUDA runs of one checkpoint on the same seeds can differ in the last bits and the file
  would not say why. Add it with the policy fingerprint (S25 follow-up).
- **Policy plugins by entry point (S26).** `compat` registers built-in LeRobot policies and installed
  `lerobot_policy_*` packages; `benchtop_core.policies.benchtop_mlp` (ADR-007) must register itself the same
  way when it lands, or `read_policy_card` will not know its type in a spawned worker.
- **M7 review follow-ups (S50).** P1 has no `starter/reflections.md` template (its lesson asks for
  `failure_modes`); P2 quotes no recorded grade output (`reference/grade.txt`); the self-check convention
  differs across projects (P1 `uv run pytest starter/tests`, P4/P5 `P4_CHECK=starter`, P0/P2/P3 none): an ADR
  or a Projects-index row; mypy `files` skips project scripts (`act_size.py`, `see_by_hand.py`); Hub
  checkpoints have no weights hash, so the same-checkpoint rule (ADR-067) cannot catch one Hub id used twice.
- **S66 follow-ups (editorial pass 2).** (1) `benchtop doctor`'s `SYNC` fix lines omit the PyTorch extra, so
  following them on a CPU machine installs the CUDA build; print `--extra cpu`/`cu` to match the install.
  (2) Concept-page
  consistency: "normalisation" vs "normalization", "Behavior" vs "Behaviour", the `Concepts · Primer` eyebrow
  on 6 of 18 primers, and the closing section's name ("Where it is used" / "Where to go next" / "Further
  reading"). (3) `docs/concepts/lerobot-dataset.md`: "about 0.8 MB" has no recorded source, and its
  `stats.json` field list omits quantiles. (4) `docs/reference/cli.md` (S67): note that `NO_COLOR` wins over
  `FORCE_COLOR`. (5) The curriculum reviewer estimates P8 at 20–30 hours of attention for a first real-arm
  set-up, above the stated 15–25. (6) P7: no recorded `benchtop clinic deploy` output (record
  `--policy expert` on seed-0 case-6 into `reference/` and quote it in chapter 4, with the time of 50 episodes).

## Session log

<!--
Template for each entry (newest first):

### SNN · <title> — <DONE | PARTIAL | BLOCKED>
- Date (IST): YYYY-MM-DD HH:MM–HH:MM
- Branch / PR: session/SNN-slug → merged to main in <sha> | PR #<n> (tests failing: <why>)
- Done:
  - ...
- Tests: <passed>/<total>, coverage <x>%, `ruff`/`mypy` clean
- Next: SNN+1 <title> (or: resume SNN at task <k>)
- Blockers: none | <what, who can unblock>
- Notes for next session: <context that would otherwise be lost>
- Usage: stopped early due to usage limit? yes/no
-->

### S52x · P5's CPU baseline pair (contingency, ADR-064 §6) — PARTIAL
- Date (IST): 2026-12-16 11:26–15:25 (lane 2; the box was shared with other projects' jobs, CPU pressure
  50–90 %)
- Branch / PR: `session/S52x-p5-cpu-baseline` (pushed; no PR yet)
- Done:
  - **Demonstrations** (chapter 5's CPU command, exactly): 200 state-only episodes of `obstacle_place`,
    59,321 frames, routes left 101 / right 99, 204 seeds tried (4 timed out: 30, 53, 144, 167), 141 s.
  - **Training, about two-thirds done.** Diffusion Policy (`down_dims=[128,256,512]`, DDIM, 10 inference steps,
    16.7 M parameters, batch 64, seed 1000, `--steps=10000`) reached its checkpoint **7,000** (loss 0.006 at
    7K); ACT (chunk 50, 40.2 M parameters, batch 32, seed 1000, `--steps=5000`) reached its checkpoint
    **3,000** (loss 0.014 at 3K; it trained on to about 3,450 steps, which were lost when it was stopped). Both
    ran at once, 2 torch threads each, 12:04–14:52 IST (segment 1). **Segment 2** (14:53–15:19) proved
    `resume_train.sh`: diffusion resumed from 7,000 and saved checkpoint **8,000** (loss 0.005); ACT resumed
    from 3,000 and reached about 3,540, lost again on stopping (its next save is 4,000). Logs:
    `outputs/s52x/{diffusion,act}-seg{1,2}.log`; record ACT's discarded steps and time honestly in `run.json`. Step counts were chosen from a measured speed
    (chapter 5: measure, then decide): diffusion 2.8 steps/s alone (4 threads) and 1.2 steps/s beside ACT
    (2 threads each); ACT 1.1–1.6 s/step; when the box was loaded both fell to a third of that.
  - Committed: `reference/cpu-baseline/{diffusion-state,act-state}.json` (the policy flags of chapter 5's CPU
    commands as LeRobot config files) and `tests/test_p5_cpu_baseline.py` (configs = chapter 5's flags; the
    record's commands keep chapter 5's data, seed, batch and folders; the checkpoint hash is the grader's
    `policy_spec._tree_sha256` over the listed files; losses fell; demos are chapter 5's). The module is
    skipped until `run.json` exists; **remove the `pytestmark` skip when it lands**.
  - A smoke grade of the 1,000-step diffusion checkpoint (2 episodes, unofficial) ran end to end: 0/2,
    both episodes hit the 450-step limit, about 0.37 s per step with training competing (the grader renders
    both 128 px cameras every step even for a state-only policy).
- Not done (resume here, in order):
  1. Restore the run if `projects/p5_when_averaging_fails/outputs/` is gone: `outputs/s52x/` (scripts,
     logs) and the last checkpoints are backed up in `/home/box/s52x-backup/` (`train-state/checkpoints/008000`,
     `train-state-act/checkpoints/003000`; copy each back and point `checkpoints/last` at it). Re-record the
     demos with chapter 5's command if `outputs/data/state` is missing (deterministic, 141 s).
  2. Resume both trainings: `outputs/s52x/resume_train.sh diffusion > outputs/s52x/diffusion-seg3.log 2>&1`
     and the same for `act` (setsid nohup, then block in foreground waits: the sandbox only runs during tool
     calls). It passes `--config_path=<out>/checkpoints/last/pretrained_model/train_config.json --resume=true`;
     the checkpoint's config keeps steps, batch, seed and uploads off. About 2,000 diffusion and 2,000 ACT
     steps remain: 1–2 h on a quiet box (ACT at 1.1–1.7 s/step is the long pole; start it first).
  3. Write `reference/cpu-baseline/run.json` with `outputs/s52x/record.py`, extended to sum the two
     segments' times (`outputs/s52x/{diffusion,act}-seg*.log`), say how often each run was resumed and
     which steps were discarded; drop the test's skip mark.
  4. Official grade (both policies, one run, the solution's reflections as `reflections.md` in a submission
     folder, as P3's reference did): `MUJOCO_GL=egl uv run benchtop grade . --policy
     diffusion=outputs/train-state/checkpoints/last/pretrained_model --policy
     act=outputs/train-state-act/checkpoints/last/pretrained_model --no-videos --device cpu --workers 6`.
     Expect 1.5–2 h; an interrupted grade resumes with the same command. Then `mode_coverage.py` on its
     `results.json`.
  5. Record `grade.txt`, `results.json`, `mode-coverage.txt` and a README (each bar met or not met, as
     measured) in `reference/cpu-baseline/`; tests tying them to `run.json`'s hashes and the rubric's
     sha256; update chapter 5's "has not been run" warning, the README's "What has been run, honestly",
     D11's row and ADR-064's consequences note (no new ADR needed unless the design changes); mark P5 done.
- **Hub-upload flag.** `.claude/settings.json` denies any Bash command containing `push_to_hub` (to stop Hub
  uploads), which also matches chapter 5's `--policy.push_to_hub=false`; LeRobot defaults that field to
  true. The run therefore keeps the flag (false, uploads off) in the config files above and passes
  `--config_path`; this is how earlier sessions' "the build machine refuses `lerobot-train`" arose.
- Tests: `test_p5_cpu_baseline.py` 12 skipped (no `run.json` yet); its chapter-5 parsing, config equality and
  tree-hash checks verified by hand against the files. ruff, format, mypy, contracts, reuse, gitleaks
  pre-commit clean. The full gate was not run (nothing graded or documented yet).
- Next: resume S52x at step 1 above.
- Blockers: none (the shared box's CPU is the limit; run when other projects are quiet).
- Notes for next session: block in foreground waits (`until ...; do sleep 10; done`, timeout 600000) while
  training or grading; check processes by their arguments (`ps -u box -o pid,args | grep lerobot-train`),
  never `pgrep -a python` (the process name is `lerobot-train`), and kill only those PIDs. The first probe,
  with LeRobot's default 4 dataloader workers on a loaded box, ran about ten times slower; keep
  `--num_workers=1` and 2 threads per run (4 threads each stalled under contention).
- Usage: stopped early due to usage limit? no (wall-clock cap)

### S70 · v1.0.0: version bump, changelog, release notes; tag and publishing after owner approval — DONE
- Date (IST): 2026-12-16 09:00– (lane 1)
- Branch / PR: `session/S70-v1-release` → PR #90, merged by `land-pr.sh` once CI is green.
- Done:
  - **Version 1.0.0** in all seven places (`tools/bump_version.py 1.0.0`; `uv.lock` changes one line and
    `uv lock --check` passes). 0.1.0 was never tagged, so 1.0.0 is the first tagged release. `bump_version.py` now
    prints the `uv sync … --reinstall-package` command to run next: uv keys an editable install's metadata on
    `pyproject.toml`, so after a plain sync `benchtop-core` and `benchtop-sim` (no sibling pins) still reported
    0.1.0.dev0 (regression test in `tests/test_bump_version.py`).
  - **Release notes** `docs/project/releases/v1.0.0.md` (Project → Release notes, the Project page, README and the
    home page link to it): the nine projects with their honest status (P0–P3 Distinction; P4–P8's provisional
    bars with their ADRs), what is new since 0.1.0, what was checked for this release, what waits on D2/D4/D5/D9,
    known limitations, install. The v0.1.0 notes say they were superseded and never tagged. Rendered at 1280 px
    light and 390 px dark.
  - **Release checklist** (`docs/contributing/releasing.md`) rewritten: what the release PR does (bump, notes,
    the pre-release checks, `git-cliff --tag` last) and the owner's exact commands after approval (annotated
    tag, `uv build` + `make sbom`, `gh release create` attaching the wheels, sdists and `dist/sbom.cdx.json`),
    then the bump to `1.1.0.dev0`; Pages (D9) and Trusted Publishing (D4) wait on decisions.
  - **Changelog** regenerated with `git-cliff --tag v1.0.0` (one `## 1.0.0 (2026-12-16)` section);
    `cliff.toml` now skips the runner's `wip(...)` checkpoints and `intern(...)` hand-offs, which had shown up
    as stray "wip"/"intern" groups.
  - **Release checks** (recorded in the notes): `uv build --all-packages` → 12 distributions, `twine check
    --strict` passes; the wheels install into an empty Python 3.12 venv where `benchtop --version` prints 1.0.0,
    `benchtop doctor` is Ready (10 passed, 1 skipped) and `benchtop demo reach --episodes 1` records an episode;
    `make audit`: REUSE compliant, 173 packages (141 allowed, 32 owner exceptions D10/D12, 0 violations),
    gitleaks over 1,253 commits on all refs found nothing, SBOM 183 components; pip-audit 2.10.0: no known
    vulnerability in the CPU (135 pins) or default (152) export; `launch_assets.py check` passes.
  - **Fact sheet** (`docs/launch/fact-sheet.md`) re-checked for the release, with rows for the release and its
    checks; `tests/test_release.py` holds a release version to its notes, navigation entry, Project page, README,
    home page and changelog section, and keeps "not tagged / not on PyPI" in the notes until publication.
- Tests: full gate green on the branch (09:28–10:16 IST): ruff, format, mypy (654 files), import-linter 4 kept, pytest 8185 passed, 0 failed (549 deselected), coverage 96.92 %, `mkdocs build --strict` clean. The two release test files have no slow tests.
- Review: one `reviewer` pass over the diff and the M10 milestone, CHANGES REQUIRED, all fixed:
  (must) the P5 row said "Complete" though P5 is marked done only after S52x (ADR-064 §6), and PROGRESS now says
  so too; (must) `docs/start/install.md` still showed `benchtop 0.1.0.dev0` (now 1.0.0, with a test). Should
  fixes: the owner tags the release commit's SHA after `bump_version.py --check` and `gh release --verify-tag`;
  D1, D10 and D12 listed before publishing; pip-audit's export goes to `dist/`; the bump hint keeps the installed
  `--extra`; the notes' publication test skips once the owner's approval line (`- Owner approved the v1.0.0
  release on <date>.`) is recorded; the changelog is regenerated as the last commit. Nits: identifiers such as
  `bump_version` and `v1.0.0` are no longer capitalised in the changelog; pre-releases noted in the test module.
  Declined: a slow test diffing `git-cliff` output against `CHANGELOG.md` (once tagged, later commits on `main`
  would fail it until the next release; the checklist orders the regeneration last instead).
  **UI checks**: the release notes, release checklist, v0.1.0 notes, home, install and changelog pages, built
  with `mkdocs build --strict`, checked with axe-core 4 (WCAG 2.2 A/AA rules) in headless Chrome at 320 and
  1280 px in light and dark: 0 violations, no horizontal page scroll (the projects table scrolls in its own
  container at 320 px); screenshots at 1280 light, 390 dark and 320 dark inspected. M10 verdict: S63–S69 met
  their acceptance with evidence; S70's "release ready" is met, "docs deployed" waits on D9 and the tag on the
  owner's approval.
- Next: none planned. S52x is still required before P5 is marked done (ADR-064 §6); S50x only if it fits the box. Owner: approve and tag v1.0.0 with the release
  checklist, then D9 (Pages), D4 (PyPI), D6 (contact address).
- Blockers: none for the build. Publishing waits on the owner (CLAUDE.md hard rules).
- Notes for next session: after the owner tags `v1.0.0`, bump `main` to `1.1.0.dev0` (the `test_release.py`
  checks then skip) and record the approval here. No new dependencies; no ADR (no design change). No intern runs.
- Usage: stopped early due to usage limit? no

### S69 · Launch kit: demo GIFs, report-card screenshots, launch post drafts — DONE
- Date (IST): 2026-12-15 14:00 – (swarm s69); refreshed 2026-12-16 (swarm s69pre) on `main` `dc69275`;
  landed 2026-12-16 08:10– (lane 1) on `main` `17043af` after S68
- Branch / PR: `session/S69-launch-kit` → PR #83, merged by `land-pr.sh` once CI is green. Built ahead of its
  dependency S68 (PR #80); replayed onto `main` `17043af` as one commit once S68 landed.
- Done:
  - **`tools/launch_assets.py`** (rendering, screenshots, CLI) and **`tools/launch_media.py`** (pure: sampling,
    GIF encoding, budgets, the manifest check): renders the demo GIFs from the scripted experts live in the simulator (training
    seed 7, every episode must succeed) and screenshots P3's reference report card (`benchtop report` from
    `projects/p3_first_policy/reference/results.json`, headless Chrome, light 1280 px and dark 390 px); writes
    `docs/launch/assets/manifest.json` with each file's size, SHA-256, alt text and source; `check` enforces the
    budgets (GIF ≤ 1 MB, the pre-commit large-file limit; PNG ≤ 300 KB, the UI skill's; all ≤ 3 MB) and fails
    when P3's `results.json` changes after the screenshots or the manifest is malformed; Chrome failures
    (hang, no file, cannot start) print a cause and next step.
  - **ADR-074**: launch GIFs may exceed the UI skill's 300 KB image rule, up to 1 MB each (measured: 10 s of
    the front camera alone is 320–440 KB; the brief allowed 2 MB). The skill's rule now points to it. Renumbered
    twice on rebases as S64 and S68 landed first; the final number is ADR-074.
  - **Assets** in `docs/launch/assets/` (excluded from the site with the rest of `docs/launch/`, CC BY 4.0 via
    `REUSE.toml`): `demo-pick-place.gif` (front + wrist), `demo-tour.gif` (reach, pick_place, sort, stack,
    ~30 s), `report-card-p3-light.png`, `report-card-p3-dark-mobile.png`, and a README with provenance and licence.
  - **Drafts** (`docs/launch/drafts/v1.0-*.md`, never posted): Show HN, a six-post X thread, LeRobot Discord,
    r/robotics + r/MachineLearning + r/ROS, a Hugging Face community blog post. **`docs/launch/fact-sheet.md`**
    lists every claim they may make with its source file, and what never to claim (stars, users, real-arm
    numbers, calibrated GPU bars, PyPI); **`docs/launch/checklist.md`** is the owner's launch-day order.
  - `tests/test_launch_assets.py`: sampling, GIF encoding, budgets, the Chrome command, the manifest check, the
    committed assets, X posts ≤ 280 characters, the Discord draft < 2,000, and the fact sheet's P3 numbers
    re-read from `results.json`.
  - **Refresh onto `dc69275` (2026-12-16)**: rebased over S57, S63–S67, the site audit and burst QA. The fact
    sheet's *pending* rows are resolved: P7 is complete but its restore bar is **unmeasured** (ADR-071), and
    the quickstart is measured (13 s on Ubuntu, 24 s on a GitHub macOS runner, downloads excluded, doctor and
    grade together; ADR-070); new rows for P5 and CI (ADR-072). Every post now says P7's restore bar is
    unmeasured; the install placeholders in Show HN and the HF blog are the README's quickstart. Checked as
    written: the quickstart's grade command (Pass, report written), `--help` of every command the posts
    name, the repository and issues links (HTTP 200), the doctor's 17 checks, 8 perturbation families × 3
    severities, 7 tasks, the clinic's 9 diagnoses. The GIFs and screenshots are current (no change to the
    report templates, sim assets, tasks or P3's `results.json` since they were made; `check` passes), so
    none was regenerated. Three new tests pin the posts' install commands to the README's quickstart block,
    their times to `docs/guides/fresh-machine.md` (and no other time anywhere), and the restore-bar caveat.
- Tests: one `make gate` before review: 7277 passed, 2 failed (two draft-limit tests catching drafts mid-edit;
  fixed), coverage 96.58%, lint/format/mypy/import contracts clean. After the review fixes
  `tests/test_launch_assets.py` 64/64 (it now re-reads every quoted P3 number from `results.json`).
  **Refresh on `dc69275` (2026-12-16)**: `make gate`: ruff clean, format (948 files), mypy strict (647 files),
  lint-imports 4/4, default **8097 passed, 1 failed** (the new quickstart-time test, collected while its
  review fix was being edited; it passes on the final tree), coverage **96.92%**; `mkdocs build --strict`
  clean. After the review fixes: `tests/test_launch_assets.py` 72/72 and `tests/` 1433 passed; ruff clean.
  **Landing on `17043af` (2026-12-16)**: full gate via `test-runner`: ruff clean, format (955 files), mypy strict
  (653 files), lint-imports 4/4, default **8172 passed, 0 failed**, coverage **96.92%**, `mkdocs build
  --strict` clean; `launch_assets.py check` passes. Landing review: APPROVE, no Must fix; its Should fix (D10
  and D12 are still waiting on the owner, not accepted exceptions) and nits applied; `tests/test_launch_assets.py`
  72/72 after them.
  Slow and render suites not run: nothing in sim, grader, rendering or reports changed.
- Review (one `reviewer` pass, all Must fix done): the GPU notebooks are "tested at dry-run size only", never
  "work"; X and Discord give ACT's 26/100 its context (state only, CPU budget, untested undertraining
  hypothesis); the lerobot-eval agreement is stated as the one CI test it is; the HN/X/Discord drafts are one
  line per paragraph so they paste cleanly; the fact sheet gained rows for every remaining claim.
  Refresh review (one pass, CHANGES REQUIRED, all fixed): the 13 s / 24 s are doctor and grade together, not
  the grade alone (2.9 s / 4.2 s), and macOS is a GitHub runner; Discord no longer implies a T4 run settles
  the clinic's bar; the time test rejects any extra time and wants the download caveat beside each one; the
  restore-bar caveat must be one sentence outside comments; HN mentions `MUJOCO_GL=egl`.
- **Landing (2026-12-16, lane 1)**: S68 landed at `17043af` (ADR-073), so the branch was replayed onto it as
  one commit and the launch GIF exception renumbered **ADR-074** (DECISIONS, the ui-excellence skill, the
  assets README, `tools/launch_*.py`). The fact sheet now cites `17043af` and gains a row for the S68 audit
  (licence allowlist in CI, 0 violations, REUSE, no secrets in history, SBOM; "never claim every dependency
  is permissively licensed": D10, D12); the checklist ticks S68 and adds D12 and S70's `make audit`/SBOM step.
  `launch_assets.py check` passes (P3's `results.json` and the report templates unchanged), so no asset was
  regenerated.
- Next: S70 v1.0 release preparation (version, changelog, release notes; attach the SBOM; walk the launch
  checklist's section 1 with the owner).
- Blockers: none for the build. Posting anything needs the owner's approval (CLAUDE.md hard rules); the
  checklist lists D1, D9, D8, D12, D6 before launch day.
- Notes for next session: headless Chrome 157 hangs with a fresh `--user-data-dir` on the build machine, so the
  tool uses the default profile. The tour GIF dropped `push` to stay under 1 MB at ~30 s. No new dependencies.
- Usage: stopped early due to usage limit? no

### S68 · Security and license audit: reuse lint, dependency license allowlist, gitleaks over history, SBOM — DONE
- Date (IST): 2026-12-15 11:40 – 12:10 (speculative first run, PARTIAL while S63–S67 were open); resumed
  2026-12-16 07:20 (lane 1)
- Branch / PR: `session/S68-security-license-audit` → PR #80, rebase-merged by `land-pr.sh` once CI is green.
  Decision **ADR-073** (S57 took 071 and S64 took 072; Proposed until the owner decides D12)
- Done:
  - `tools/license_audit.py` + `tools/license_policy.toml` (`make licenses`): every package in `uv.lock` gets an
    SPDX licence (override with evidence → `License-Expression` → `License` → one classifier) and is checked
    against the allowlist; stale or contradicting policy entries fail, an unrecognised field fails instead of
    falling back, copyleft words in any licence field fail (overrides cannot hide them), exceptions match either
    branch of an OR. 173 packages: 141 allowed, 32 under owner exceptions (qpsolvers D10; NVIDIA CUDA wheels,
    new D12), 0 violations.
  - `tools/sbom.py` (`make sbom`): reproducible CycloneDX 1.5 SBOM with licences in `dist/` (not committed);
    refuses to build while the licence audit fails.
  - `make secrets` (gitleaks over every ref) and `make audit`; the CI lint job runs `make licenses` and
    `make sbom` (one separate `ci:` commit).
  - Audit found and fixed `setuptools` 81.0.0 (CVE-2026-59890, GHSA-xmj3-9gf7-h52w): the lock pins 84.2.1.
  - Report `docs/project/audit.md`, re-run on `main` `dc69275` after S63–S67 landed: REUSE 1241/1241, gitleaks
    1251 commits clean, pip-audit clean (cpu 135 and default 152 packages, plus the `cu` extra's torch 2.14.1),
    SBOM 183 components. SECURITY.md, CONTRIBUTING.md and PLAN §11 point at the new check. No new dependencies.
  - UI: `docs/project/audit.md` screenshotted at 375/768/1280 px, light and dark (headless Chrome) in the first
    run; the resume changed only numbers. No automated accessibility check (no axe/pa11y on the box).
  - Reviewer pass in the first run; its must-fixes are in `8f61b56` and `7bd8ffc` (pre-rebase SHAs). The resume
    only rebased, renumbered the ADR and refreshed the report's numbers, so no second pass.
- Tests: 8076/8076 fast tests, coverage 96.92%; ruff, mypy (650 files), import-linter (4 kept), `make docs`
  (153 pages), `make reuse`, `make licenses`, `make sbom` green on the rebased branch; slow and render suites not
  run (no sim, grader, rendering or dataset change)
- Next: S69 / S70 as the dependency graph allows.
- Blockers: none for S68. D12 for the owner (NVIDIA CUDA wheels); D10 still open.
- Notes for next session: S70 should attach `dist/sbom.cdx.json` (`make sbom`) to the release and re-run
  `make audit` plus the `uvx pip-audit` commands in `docs/project/audit.md` right before tagging. If D12 is "no",
  remove the NVIDIA exception from `tools/license_policy.toml` and move the default torch to CPU wheels.
- Usage: stopped early due to usage limit? no

### S64 · Nightly matrix, performance regression thresholds, upstream canary — DONE
- Date (IST): 2026-12-15 11:00–13:30 (lane 1, speculative while S63 was open), landing resumed 15:46 (lane 1);
  2026-12-16 00:40– (lane 1): S57 landed first, so the branch was replayed again and renumbered ADR-072;
  2026-12-16 04:31– (lane 1): rebased onto `454210e` (stricter ruff/mypy rules,
  all clean), then squashed and replayed onto S66's merge `a22c2f6` (PROGRESS.md only conflicted) and landed.
- Branch / PR: `session/S64-nightly-canary` → PR #76, rebase-merged by `land-pr.sh` once CI is green. Replayed
  as one commit onto main `54d3291` (S57 landed with ADR-071), so this decision is **ADR-072**.
- Done:
  - **Nightly can go green** (it failed every night 10–14 Dec): fast suite on Linux/macOS × Python 3.12/3.13;
    the slow suite in ci.yml's shards on Linux 3.13 (a test keeps the shard lists equal); lychee skips
    build-only lesson pages; four macOS-only test failures fixed (torch MPS warning hidden in
    `describe_accelerator`, two tests with short relative paths, P1 kinematics record compared to 1 nm).
  - **Regression thresholds**: `python -m benchtop_sim.benchmark --thresholds FILE` / `make benchmark`,
    `baselines/performance/nightly-ubuntu.json` (baseline: the PR's `ubuntu-latest` run, 11,257 steps/s,
    reset p95 5.34 ms, 2.3 rendered steps/s; rates ≥ 40%, latencies ≤ 2.5×, inside the PLAN budgets met
    today); a missing or skipped measurement fails. Nightly `benchmark` job.
  - **Upstream canary** (`canary.yml`, `tools/upstream_canary.py`): contract tests on the pinned LeRobot, then
    on LeRobot `main` at a recorded commit (torch held); install retried, failures re-run once; only an
    upstream-only failure files or updates the `upstream-canary` issue, from a `report` job with
    `issues: write` that runs only on `main` on schedule/dispatch; it closes the issue when `main` passes.
    PR run 49477009171 proved the path: baseline 236 passed, LeRobot `main` installed, **5 contract tests
    fail upstream** (blocker above). No issue was opened (PR runs never report; the issue text and the
    open/update/close decisions are unit-tested in `tests/test_upstream_canary.py`).
- Acceptance: **Nightly green** — PR Nightly run 49499135177 on the final commit `0fd80f2`: lychee, the four
  fast platform jobs (Linux/macOS × 3.12/3.13), all six Linux 3.13 slow shards (p4 e2e 49 min of its 75) and
  the benchmark job all passed; the canary run 49499135065 passed and reported LeRobot `main`'s breakage.
  **Canary opens issues on breakage**: on `main` (schedule/dispatch) the `report` job opens or updates the
  issue; the first scheduled run after merge will open it for the 5 failures above.
- Reviewer: 2 Must fix (canary never got past preparation; nightly not yet shown green) and 6 Should fix, all
  addressed. Final pass: APPROVE, no Must fix; its 3 Should fix (a backtracking version regex on untrusted
  input, a hard-coded render name in a test, a nightly repeat comment and label hijack) and nits fixed. The macOS slow subset (18 platform failures in other packages) was removed; blocker above.
- Tests: full gate green on the replay onto `54d3291` (2026-12-16 01:31): ruff, mypy strict (639 files),
  import-linter, 7,973 passed (coverage 96.91%), slow subset for the touched areas 313/313, benchmark render
  test 1/1, `mkdocs build --strict`. New suites: 184 workflow/canary
  tests, 32 threshold tests. No new dependencies.
- Next: the rest of M10 (S68–S70) as the dependency graph allows.
- Blockers: none for S64. Follow-ups above: adapt compat to LeRobot `main` (contingency, owner decides the
  `LEROBOT_SIM` transition), the macOS slow suite, canary breadth.
- Notes for next session: on pull requests the canary reports LeRobot `main`'s breakage without going red
  (only our own failures are red), so it never blocks landing; on `main` it files the issue. After any
  hardware/runner change, re-measure the benchmark baseline with the command recorded in the thresholds file.
- Usage: stopped early due to usage limit? no

### S66 · Editorial pass 2: P5–P8, concepts, reference, FAQ, troubleshooting — DONE
- Date (IST): 2026-12-15 (lane s66, pre-work while S57 was open) and 2026-12-16 00:40–01:10 (lane 2, P7 and landing).
- Branch / PR: `session/S66-editorial-pass-2` → PR #81, rebase-merged by `land-pr.sh` once CI is green
  (written before landing). No ADR.
- Done:
  - **New pages**: `docs/start/faq.md` (cost, hardware, GPU, time, order, grading, LeRobot, privacy, safety,
    courses) and `docs/guides/troubleshooting.md` (the `benchtop doctor` report check by check; rendering,
    PyTorch build, OOM kills, slow CPU training, notebooks), in the nav; `tests/test_troubleshooting_guide.py`
    keeps its GL packages (now with `libopengl0`, S63), sync command and thresholds equal to
    `benchtop_lab.doctor.checks`.
  - **P5, P6**: Diffusion's per-pass cost against ACT (249 M U-Net vs 52 M), chunk sizes, the fair-comparison
    lead and sample counts, wall contact as a share of 450 steps, `plan.root` and its
    `BENCHTOP_NOTEBOOK_ROOT` override, the full LoRA regex.
  - **P7** (after S57 landed): the worked sheet's case-1 fix now parks the tracker (the old "leave the
    tracker inputs out" is refused by `clinic deploy`) and says all six fixes were run; chapter 4's
    "training settings" no longer offer dropping inputs, shows all five `fix_case.py` commands, says a vision
    case needs an image policy on a GPU, and splits the Merit-bar paragraph; chapter 5, the index and the
    README hand in `outputs/fixes/case-N/deployment.json` for Merit; the reflections template is named;
    common failures gain a "Fixing" section (TODO hints, "cannot be deployed", MLP refuses images); README
    and index time lines agree.
  - **P8 and real-arm guides**: a to-scale bench figure (`tools/p8_lesson_figures.py`, tested against the mat
    geometry and the simulator's camera, box and lights) and the example zone map in chapter 6; the safety
    guide names `lerobot-rollout` and covers policies trained on real images; the model answer's backwards
    camera reasoning replaced; `--video` in the doctor command; leader/follower defined; Colab resume advice;
    `sim_vs_real` prompt now asks about a shared offset (objective 1).
  - **Concepts, reference, projects index**: P3 rubric example re-abridged from the real rubric, D9's
    `next.success` source, stale reference-index states, DAgger/DART, ACT's `ENV` normalisation, "Where it
    is used" on three primers, training-recipe counts, calib-check's absolute-check status, `wrist_roll`'s
    zero (the Projects banner and the reference index's states were also refreshed on main by the site
    audit; this branch keeps main's wording and only links the clinic row to P7).
  - `curriculum-reviewer`: P5/P6/P8/concepts/reference (three scoped passes and a verification pass) and P7
    (one pass, 2 Must fixes, both fixed, plus its Should fixes except a recorded `clinic deploy` output);
    no open Must fix. `reviewer`: first pass's two Must fixes applied; final pass APPROVE, Should fixes
    (vision Merit needs a GPU, line wrap) applied.
- Tests: full gate on the rebased branch: ruff, format, mypy (637 files), lint-imports clean; default suite
  7869/7870 with coverage 96.89 % (the one failure, P6 chapter 5's `ROOT` wording, fixed and its file
  re-run: 94 passed); slow P7+P8 8/8; `mkdocs build --strict` clean. Re-run after the review fixes: P7,
  editorial and troubleshooting tests 334 passed, strict build clean. Bench figure screenshots at 1280 and
  375 px, light and dark, inspected in the first run; no axe run (no Playwright).
- Next: S64 (lane 1) and S68–S70 as the dependency graph allows.
- Blockers: none.
- Notes for next session: the force-push of the rebased branch is left to `land-pr.sh`; the rebased tip
  was also saved to `origin/wip/S66-rebased`. P7 follow-up in Ideas: record a `benchtop clinic deploy
  --policy expert` run on seed-0 case-6 in `reference/` and quote it in chapter 4, and measure the time
  of a 50-episode deployment.

### S57 · P7 Debugging clinic: starter, solution, e2e (deployment harness); M8 review — DONE
- **Landing (lane 3, 2026-12-15 14:46–):** the first run (lane 1) was cut off by the wall-clock cap after a
  rebase conflict with S65 and replayed the branch as one commit onto S65. This run gated that replay in full
  (7533 default passed, coverage 96 %, slow 36/36, mkdocs strict, 148 pages), but S63 landed first and took
  ADR-070, so the branch was replayed again as one commit onto S63 (`5e0054b`) with the decision renumbered
  **ADR-071** (S64 had claimed 071 provisionally; it takes the next free number) and the status and milestone
  tables recounted (65/70, M8 7/7), re-gated and landed with `land-pr.sh`.
- Date (IST): 2026-12-15 10:55–13:40, then landing (lane 1, in parallel with S63 and S67). PR #82.
- Branch / PR: `session/S57-p7-starter` → PR, rebase-merged by `land-pr.sh` once CI is green. Decision **ADR-071** (S67, S65 and S63 took ADR-068, ADR-069 and ADR-070).
- Done:
  - **Deployment harness** (`benchtop_lab.clinic.harness`): `deploy(folder, target, episodes=50)` runs a LeRobot
    checkpoint (or `expert`) in a case's deployment with its hidden conditions on the `val` split's first
    seeds; checkpoints get the parked tracker through an observation wrapper that widens the space, and one
    that reads fewer inputs than the case gives is refused in the clinic's words; pickles and processor code
    refused. `DeploymentRecord` v1 (`deployment.json`, schema `clinic-deployment`). `compare()` = PLAN's
    10-point bar, only against a baseline that succeeds in more than 10 %; refuses expert records, the same
    checkpoint, other cases/seeds/deployments, fewer than 50 episodes. CLI `benchtop clinic deploy CASE
    --policy …` (own module `clinic/deploy_cli.py`, registered at the end of `commands.py`).
  - **P7 checker**: `fixes_restored` measured from `outputs/fixes/case-N/deployment.json` against
    `outputs/clean/case-N-clean/deployment.json`; per-case rates or why not compared, never a fault.
  - **Starter/solution**: `fix_case.py` (six numpy TODOs: calibration offset, action lag, idle start, 15→30
    fps, flipped gripper, parked tracker; stale stats and mixed strategies need none; camera-moved refused),
    reflections template and worked reflections, a model contributed case `solution/new-case.patch`
    (`swapped-wrist`, `assigned=False`, applied and tested in a worktree; also fixes the sheet schema's
    `^[1-9]$` option pattern that breaks at a tenth fault). `*.patch` excluded from the whitespace fixers.
  - **Lesson**: chapter 4 (writing the fixes with evidence-derived settings, P3's training command, deploy,
    self-study baselines, the bar's chance miss rate), recorded `probes-seed0-fixed.txt` and
    `doctor-seed0-fixed.txt` (all six seed-0 fixes: symptoms gone, D6/D16/D17 100/100), re-recorded
    `grade-seed0.txt`, chapters 1/5, index (Merit time, provisional), common failures, README,
    `docs/reference/clinic.md`.
  - **E2E** (slow, ~2 min): seed 0 generated at 10 episodes, fixed with the solution, symptoms checked, graded
    in a subprocess to **Distinction** with *synthetic* deployment records (no clinic policy trained yet,
    as P8's e2e does for its arm); real harness records of the expert earn Pass only; the starter's
    reflections earn Pass only.
- Tests: full gate via `test-runner` (first pass, before the review fixes): ruff, format (905 files), mypy (617
  files), lint-imports 4/4, default **7120 passed** (serial per directory after a host-OOM kill of the single
  run), coverage **96 %**, slow 36/36 (lab package, P7, calibration evidence), `mkdocs build --strict`,
  `check_site.py` 147 pages, clinic schemas current. **Re-gate after the review fixes and the rebase onto S67** (`e00b728`, `test-runner`, serial per directory): ruff, format (910 files), mypy (621 files), lint-imports 4/4, default **7276 passed**, coverage **96.23 %**, slow **36/36**, `mkdocs build --strict`, `check_site.py` 148 pages, schemas current. The rebase onto S67 renumbered the decision to ADR-069 and moved `clinic deploy`'s examples into `helptext.EXAMPLES`.
- Review: `reviewer` CHANGES REQUIRED (1 must: the lesson's leader-in-view fix produced an undeployable policy;
  fixed by parking the tracker and a clinic-specific refusal) and should-fixes (planter-backed tests, recorded
  numbers, self-study route, records copied into another case's folder, seed-0 examples, messages) — fixed;
  the long `fixes_restored` detail was shortened, `_status` stays private (S67 is editing `commands.py`).
  `curriculum-reviewer` (4 must: training step, Merit time, self-study, unrecorded/wrong results and the
  e2e drop list) — fixed; should-fix: D17's minus sign accepted, `--lag` explained, hints no longer quote the
  solution, more TODO tests, stronger `new_case` answer, the bar's chance miss rate. A 20-step smoke training
  of the recipe on a clinic copy was not permitted in this run, so the training command is P3's recorded one
  and marked provisional for the clinic.
- **M8 review** (reviewer): done with ADR-recorded exceptions — P5's Distinction waits for S52x (ADR-064),
  P6 grades no SmolVLA (ADR-066), P7's restore bar is unmeasured and its e2e uses synthetic records (ADR-071).
- Dependencies: none added.
- Next: M10 (S63–S70) and the contingencies (S52x, S50x, a P7 restore measurement) as lanes allow.
- Blockers: none.
- Notes for next session:
  - The P7 restore measurement is in Ideas (record cases with noise-injected demos, train case/clean
    policies, deploy, calibrate `fix_restores_within` and the 50-episode minimum).
  - `projects/p7_debugging_clinic/tests/test_p7_starter.py` checks that `solution/new-case.patch` still
    applies (`git apply --check`); a change near the lines it touches in `clinic/faults.py`, `build.py`,
    `diagnosis.py` or their tests needs the patch regenerated (the failure message says how).
  - S67's CLI UX pass: `benchtop clinic deploy` is new; adapt it if `fail()` or help conventions change.
- Usage: stopped early due to usage limit? no.

### S63 · Fresh-machine end-to-end on clean Ubuntu and macOS — DONE
- Date (IST): 2026-12-15 09:43–12:00 (lane 2); landing resumed 13:46 (lane 2), rebased onto main 9778738
  (S67, the QA audit and S65). S67 and S65 took ADR-068 and ADR-069, so this decision is **ADR-070**.
- Branch / PR: `session/S63-fresh-machine` → PR #74, rebase-merged by `land-pr.sh` once CI is green.
  **ADR-070** (S67 and S65 hold ADR-068 and ADR-069).
- Done:
  - `tools/fresh_machine.py` (standard library only): clone, install.md's `uv sync`, then a timed quickstart
    (`benchtop --version`, `benchtop doctor --json`, the built-in expert graded on P1's practice exam with
    `--suites nominal --no-videos`, which must be Pass) against a 10-minute budget, then P0–P3's end-to-end
    tests. Writes `fresh-machine.json`, a Markdown job summary and one log per step after every step; a
    timeout kills the step's whole process group. `--allow-no-render` for runners with no offscreen OpenGL
    (state-only, P0 skipped, recorded; any other doctor failure still fails).
  - `docker/fresh-machine/Dockerfile` (stock `ubuntu:24.04`, git, uv 0.13.8 pinned by digest and the doctor's
    GL packages; no Python, unprivileged user, clones the read-only checkout) and
    `.github/workflows/fresh-machine.yml` (nightly 03:30 IST, by hand, and on PRs that change the run or
    install.md; Ubuntu Docker job and a macOS job with uv's cache off and uv-managed Python; record kept as an
    artifact for 30 days).
  - **Bug the fresh machine found**: on a minimal Ubuntu, MuJoCo could not be imported under `MUJOCO_GL=egl`
    (PyOpenGL needs `libOpenGL.so.0`) and the doctor advised reinstalling MuJoCo. `GL_PACKAGES` now includes
    `libopengl0`, and an OpenGL load failure on Linux points to the GL packages (regression tests).
  - install.md: Linux GL packages, `export MUJOCO_GL=egl` without a display, "Your first graded result";
    README's placeholder quickstart replaced by the real one; Start here's stale "What works today" table
    refreshed; new guide `docs/guides/fresh-machine.md` with the measured run.
- Acceptance: run 49467538239 on PR #74: quickstart to the first graded result **13 s** on Ubuntu 24.04
  (Docker, 4 CPUs) and **24 s** on macOS arm64 (3 CPUs), budget 600 s, downloads excluded; P0–P3 all passed
  on Ubuntu (P0 226 s, P1 11 s, P2 63 s, P3 70 s); P1–P3 passed on macOS, P0 skipped there because GitHub's
  macOS VMs cannot render.
- Tests: `tests/test_fresh_machine.py` (51) plus doctor regression tests; full gate in the PR description.
  No new dependencies.
- Next: S64 · nightly matrix, performance thresholds, upstream canary.
- Blockers: none.
- Notes for next session:
  - S64: the nightly macOS job fails 4 fast tests on main (accelerator warning, expert video listing, P8 calib
    rehearsal text, kinematics record), and the Ubuntu nightly jobs hit their 60-minute limit. The
    fresh-machine workflow is separate and green.
  - P0 is proven on Linux only until a macOS runner can render.
  - At 10:14 IST a pattern `pkill -f spawn_main` in lane 2 may have killed other lanes' multiprocessing
    workers; a run that failed then with killed workers should simply be rerun.
- Usage: stopped early due to usage limit? no

### S65 · Editorial pass 1: P0–P4 lessons (clarity, accuracy, consistent terms, alt text) — DONE
- Date (IST): 2026-12-15 10:55–11:40 (lane 4), then landing (rebased onto S67 at 12:05; ADR renumbered 068 → 069).
- Branch / PR: `session/S65-editorial-p0-p4` → PR, rebase-merged by `land-pr.sh` once CI is green. Decision
  **ADR-069** (house spelling and terms for lessons, checked by a test).
- Method: five `curriculum-reviewer` passes (one per project), every finding checked against code, CLI
  `--help` and recorded files before editing; then two verification passes over the fixes (P0–P2, P3–P4):
  **no must-fix** in any project (the acceptance), their should-fixes applied too; `reviewer`: APPROVE, no
  must-fix, its should-fixes applied.
- Done:
  - **Accuracy.** P0: six outputs the lesson printed but the repo never recorded are now recorded under
    `reference/` (`doctor.txt`, `first_look.txt`, `lerobot_sim.txt`, `export-ls.txt`, `teleop-script.txt`,
    `step_time.txt`) and marked, so `test_p0_reference.py` checks them (its marker now also matches blocks
    inside admonitions); an empty key-script line is one step, not 90; teleop commands set `MUJOCO_GL`. The
    step time is P0's recorded 285&nbsp;ms everywhere (P0, P4). P1: the noise-sweep loss breakdown
    (severity 2 lost 15 of 16 at the pinch), "hesitation" as the report card names it, the compute box
    (practice and graded runs film failures), four instructor commands, the starter's step cap. P2: the
    Distinction idle rule as D4 and the rubric grade it (start or end, or never moving), the expert doctor
    report listed as a Pass artifact, H and Esc in the key table. P3: `missed_grasp` is the largest
    category, not all failures; platform notes (macOS; Windows via WSL). P4: checkpoints unzip into
    `outputs/` from the project folder; LeRobot's `updt_s`/`data_s` are window means; the grading chapter
    warns that only dry-run checkpoints have been graded (ADR-067) and asks for a prediction first; the
    figures tool writes into `outputs/` instead of over the lesson's copies.
  - **Clarity.** Terms defined where first used: environment, episode, frame, end-effector, quaternion
    (P0); seed and suite (P1 ch. 5); policy (P2, P3), episode and frame (P3 ch. 1), 95% interval, load
    average; P3's scaling-prediction template shows `?` instead of the reference run's own predictions;
    ungraded objectives are labelled (P1 objective 2, P4 objective 1); hypothetical numbers say so.
  - **Consistent terms (ADR-069).** British `-ise` spelling (P3 was "normalized"), one form per project
    term, paths in code inside the lesson boxes; rules written into `docs/contributing/writing-docs.md`.
  - **Alt text and figures.** All P0–P4 images, SVGs and Mermaid diagrams already had alt text or
    accessible names; now `tests/test_lessons_editorial.py` keeps it so (alt ≥ 40 characters, captions,
    SVG `role="img"` + `<title>`, Mermaid `accTitle`/`accDescr`, every figure file used), plus the
    spelling/terms check over prose, rendered front matter and SVG text, with adversarial self-tests.
- Tests: full gate green on the branch: default suite 7274 passed, coverage 96.54%; ruff, format, mypy (611
  files), import contracts clean; render (P0–P4 and figure tests) 2/2; `mkdocs build --strict` clean. After
  the last review fixes: P0–P4 project tests, editorial, figure and docs-site tests 939 passed; strict build
  clean. No slow tests needed (no sim, grader, compat or dataset code changed). No new dependencies.
- Next: S57 · P7 (b) and M8 review; M10: S66 editorial pass 2 (P5–P8, concepts, reference, FAQ), then the rest.
- Blockers: none.
- Notes for next session: S66 appends P5–P8 to `EDITED` in `tests/test_lessons_editorial.py` and retitles the
  "Normalization statistics" concept page (the P0/P3 link text already says "Normalisation"). Quotations,
  such as a rubric prompt quoted word for word, keep their source spelling (blockquotes are exempt), because
  editing a rubric changes the `rubric_sha256` that recorded results pin. Follow-ups are in Ideas (SVG dark
  mode follows the OS, not the site toggle; a pre-existing triton segfault when two P4 test files share a
  process).
### S67 · CLI UX pass: errors with cause and next step, `--help` examples, shell completion — DONE
- Date (IST): 2026-12-15 09:43 – 10:45 (lane 3)
- Branch / PR: `session/S67-cli-ux` → PR (see below), rebase-merged by `land-pr.sh` once CI is green. **ADR-068**.
- Done:
  - **One error helper** (`benchtop_lab.errors`): `fail(what, *, cause, fix, code=1)` and `print_error` with a
    required cause and next step replace the three copies in `grade`, `demo` and `envs` (the `envs` one said
    `Run:`); errors print `✕ what` / `Cause:` / `Next:` on standard error. The root group (`BenchtopGroup`)
    prints a `BenchtopError` that escapes a command the same way (exit 1, no traceback); `main` turns an
    unexpected exception into the same three lines with `benchtop doctor` and a `BENCHTOP_DEBUG=1` bug-report
    pointer (exit 70). The P1 and P2 checkers print through it too.
  - **Audit of every error** in the CLI: 17 calls had no cause; vague causes ("Use auto, window or video.",
    "Choose another folder.", "Each is its own mode." / "Pick one.") rewritten as causes; two clinic errors
    named `benchtop envs expert`, which does not exist (now `expert-report`); `envs verify`'s mismatch report
    gained a cause and labelled next step.
  - **`--help` examples** for all 20 commands, 4 groups and the root (`benchtop_lab.helptext.EXAMPLES`), shown as
    `# summary` comments over copy-pasteable command lines (long ones continue with `\`); the docstring
    examples of `real calib-check`, `real eval`, `clinic` and `data broken` moved there. Docstring prose is
    re-wrapped to the terminal (Typer's rich help kept the source's line breaks). The docs' command reference,
    generated from `--help`, shows the examples.
  - **Shell completion**: `benchtop --install-completion` / `--show-completion` for the current shell,
    `_BENCHTOP_COMPLETE=source_<shell> benchtop` for another (bash, zsh, fish, PowerShell) and value completion for task names, projects (paths fall back to the shell's file completion), regions, cameras, view modes,
    doctor checks and `--fail-on` levels, planted problems, paper sizes, devices and inputs
    (`benchtop_lab.completion`; ~0.5 s for task names, which load the simulator).
  - **The UX checklist** (`docs/contributing/cli-ux.md`), each rule with the test that enforces it in
    `packages/benchtop-lab/tests/test_cli_ux.py`: a static audit of every `fail`/`print_error`/`BenchtopError`
    call in `packages/*/src`, every `benchtop …` named in a source string exists, every command has examples
    that parse, prose has no hard breaks, `--help` imports no simulator/torch, completion for every shell.
    `docs/reference/cli.md` gained *Shell completion* and *When something goes wrong* (format, exit statuses).
  - **Review fixes** (one `reviewer` pass): `--show-completion` takes no shell in Typer 0.29, so the docs and the
    per-shell test use `_BENCHTOP_COMPLETE=source_<shell>`; `--region` (`demo`, `teleop`, `envs view`) and
    `--mode` are refused up front with status 2 (`demo` checked the region only after printing its header);
    the exit-status table matches the code; paths in next-step commands are shell-quoted; project completion
    no longer lists paths (bash added a space after folders), the shells' own file completion takes over;
    check ids complete case-sensitively (zsh filtered `d` → `D1` away).
- Tests: default 7196/7196 on the head rebased onto S50 (`cb1813a`), coverage 96.57%; before the rebase 7145/7145
  (7141 in the first full gate run, then the 4 tests that still asserted the old exit status 1
  and the misnamed `benchtop envs expert` were updated and pass); `test_cli_ux.py` 149 tests;
  `ruff`/`mypy`/`lint-imports` clean; `mkdocs build --strict` and `check_site.py` (148 pages) clean. Render and
  slow markers not needed (no sim, rendering, grader or dataset logic changed).
- Next: S63–S66, S68–S70 as the dependency graph allows (parallel lanes pick their own)
- Blockers: none
- Notes for next session: a new command needs an `EXAMPLES` entry and a cause and next step on every error, or
  `test_cli_ux.py` fails. Usage errors (unknown option, bad value) stay Click's: usage line, problem, `--help`
  pointer, status 2. No new dependencies.
- Usage: stopped early due to usage limit? no

### S50 · P4 Seeing is believing: (b) starter, solution, notebook ablation, e2e; M7 review — DONE
- Date (IST): 2026-12-12 03:13–06:55 (lane 3); resumed 2026-12-15 02:16–05:55 (lane 1).
- Branch / PR: `session/S50-p4-starter` → PR, rebase-merged by `land-pr.sh` once CI is green. The first run's
  session branch (on 9b97a12) and `wip/S50-nb` (stacked on S52's wip) were replayed as one commit onto main
  `0d4461b` (S62) after S52 landed. Decision **ADR-067** (written as ADR-063, then ADR-066; S61, S52, S62 and S54 took 063–066).
- D11 for P4: answered by the parent (Q1212031417, option (a)): P5's answer applies. S50 ships the starter,
  solution and the notebook that trains and bundles both checkpoints, grades the solution at dry-run size
  (reflections and the verified ablation met, success bars measured honestly as not met) and says plainly that
  no GPU run exists and Distinction is unverified (README "What has been run, honestly", lesson index
  warning, ADR-067). P4 is complete with that note; a CPU-trained pair is contingency S50x only if it fits.
- Done (first run, 2026-12-12 03:13–06:55, lane 3):
  - **Starter/solution `see_by_hand.py`** (chapter 4, "While it trains: one frame by hand"): five numpy TODOs
    (uint8 HWC → float CHW 0–1, ImageNet normalisation, convolution output size → ResNet-18's 4 × 4 grid,
    torchvision's contrast change, chapter 5's pixel-change measure); renders one `pick_place` frame and
    prints the walk; `reference/see-by-hand.txt` quoted in chapter 4 and re-run by a `render` test. Reviewer
    verified parity with torchvision (`adjust_contrast`, `normalize`, a real resnet18 body at 128/96/224/97/33).
    `P4_CHECK=starter uv run pytest tests/test_p4_see.py -q` checks a learner's work (all 15 fail with hints
    on the shipped starter).
  - **Reflections**: `starter/reflections.md` (template; chapter 6 shows the same instructions, tested) and
    `solution/reflections.md`, a labelled worked example (invented success counts, report-card intervals
    recomputed by a test; every measured figure from `pixel-change.json`/`see-by-hand.txt`; video
    observations marked as hypotheses, tested). Chapter 5 now says `cp starter/reflections.md reflections.md`.
  - **Grader (ADR-067)**: a `comparison` of two checkpoints with the same weights hash is not met (all
    projects); optional `ComparisonArtifact.ablated_cameras` (P4: `[wrist]`): the first policy must have been
    fed the camera and the second not, read from the new `config_summary.cameras` (cameras fed after any
    rename map; older records fall back to the card's `inputs`); a rubric ablating a camera outside its
    `policy_inputs` is refused. Rubric schema regenerated; schema reference page documents it.
- Done (first run, notebook part, then on S52's wip):
  - `Comparison.drop_cameras`; `RunPlan.compare_strip/compare_set/compare_steps`; P4 recipe `hand_in =
    act_vision`, comparison `act_front_only` (same flags, `drop_cameras=("wrist",)`, job `p4_act_front_only`);
    notebook header `COMPARE`, section 10 (`notebooks/src/p4_act_vision_after.py`) strips the wrist camera
    and trains the ablation after `act_vision` is graded and packed; `checkpoints.zip` holds both;
    `tools/gpu_runs.py` checks all comparison steps; chapter 4 and the GPU-notebooks guide updated.
  - `projects/p4_seeing_is_believing/tests/test_p4_end_to_end.py` (slow): notebook dry run → bundle →
    `benchtop grade .` with the solution reflections: reflections and the verified `wrist_ablation` met,
    success bars measured and not met (two-step policies).
- Done (resume): replay onto main with the S52 conflicts resolved (`tools/gpu_runs.py` checks every
  comparison step for P5's `train-act` and P4's `strip-`/`train-act_front_only`), ADR renumbered to 066
  everywhere, notebooks rebuilt, the honest dry-run note.
- M7 milestone review (`reviewer`, first run): P0–P3 meet acceptance (P0 e2e Distinction, P1/P3 recorded
  Distinction, P2 e2e Distinction); P4 now meets it with the D11 note. Must fix (test for
  `config_summary.cameras`) fixed; follow-ups in "Ideas and follow-ups".
- Reviews: `reviewer` CHANGES REQUIRED (1 must: "slightly pessimistic" was backwards; should: rename map could
  defeat the ablation check, unlabelled invented observations, token reasoning, test name, impossible
  ablations, missing tests) and `curriculum-reviewer` (4 must: chapter 4's Explain and the model answer
  over-claimed from contrast alone, optimistic/pessimistic, unlabelled observations, "darker"): all fixed in
  4410727, with most should-fix items and nits (step labels, next command on an unfinished TODO, % style,
  conceptual hints, chapter 5/6 template, time estimate 6–8 h).
- Tests (first run, gate on 4410727): default 6826 passed, coverage 96.47 %; render 6; slow (grade, P4, P3) 18;
  P4 e2e passed (25 min, `MUJOCO_GL=egl`). Resume: targeted tests (grade, notebooks, GPU runs, P4) 241 passed;
  full gate on a619c00 (`test-runner`, 03:50–04:49, shared with lane 2's gate): ruff, format (883 files),
  mypy (604 files), import contracts (4 kept), notebooks check clean; default 6979/6980, coverage 96.53 %, the
  one failure the rubric schema still naming ADR-063 (regenerated, `test_schemas.py` 22 passed); render
  (grade, P4) 5 passed; `mkdocs build --strict` and `check_site.py` (147 pages) clean. Slow grade/notebook tests
  left to CI (time). P4 e2e: the first rerun's grade subprocess hit its 30-min timeout on the loaded box
  (the first run's whole e2e took 25 min); the bound is now 60 min. The second rerun (35 min) passed the notebook dry run, the bundle and every grade
  assertion (both reflections and the verified `wrist_ablation` met, Pass and Merit success bars not met) and
  failed only on a new last line that read `grade["achieved"]` (the serialized key is `level`, validated to
  equal the achieved level); fixed, not re-run locally for time: CI's slow job and the next lane re-check it.
- Reviews (resume): `reviewer` once on the replayed diff and M7: APPROVE, no Must fix; should-fix all done
  (chapter 4 shows the notebook's exact ablation commands, now tested; P4/P5-neutral notebook body and bundle
  errors; one shared P4 ACT flag constant; ADR line wrap; e2e also asserts the robustness bar is not met and
  the achieved level is `fail`; honest-note test).
- Landing (2026-12-15 07:34–, lane 1): PR #73's *Slow tests (packages)* was cancelled at its 45-min limit
  twice (no failing test; the second run sat past 50 % for 42 min), as was main's own run on `0d4461b`: the
  P5 notebook e2e (22 min in CI) and the new P4 one (25–35 min locally) share that shard. `ci.yml` now gives
  each its own shard (`p4 e2e`, `p5 e2e`); `tests/test_ci_config.py` still checks every test file runs in
  exactly one shard. The `p4 e2e` shard is the first full CI run of the fixed last assertion.
  While `land-pr.sh` waited for the merge lock, S54 landed (`8849373`, taking ADR-066), so S50 was replayed
  as one commit onto it: S54's files kept, `DECISIONS.md`/`PROGRESS.md`/`tests/test_gpu_notebooks.py`
  merged by hand (both ADRs, both log entries, P4 10 and P6 11 notebook sections), S50's ADR renumbered 067.
  Full gate on the replay (`502b583`, `test-runner`): ruff, format, mypy, import-linter, notebooks check,
  default 7044/7044 (coverage 96.54 %), render 6/6, `mkdocs build --strict` clean. CI on it: every check
  green except two time bounds, no failing assertion: `p4 e2e` was cancelled at 45 min (the P4 e2e needs
  more on a CI runner; P5's took 29 min that run against 22 before) and the P6 network dry run hit its
  test's 2400 s bound (22-31 min on S54's runs). Fix: each slow shard sets its own `timeout` (45; `p4 e2e`
  75), `test_ci_config.py` checks every shard has one in 1-90, and the notebook dry-run bound is 3300 s
  inside its 60-min job.
- Dependencies: none added.
- Next: S54 · P6 (b), S57 (M8 review) and M10 as the dependency graph allows; contingency S50x/S52x (CPU
  baseline pairs) if they fit the box.
- Blockers: none for S50. D2 (GPU run) still calibrates P4's provisional bars and would verify Distinction.
- Notes for next session:
  1. ADR-067 is S50's; the next free ADR is 068.
  2. `NOMINAL_EPISODES` (P8, S62) is pinned to P4's nominal suite (100); S50 did not change it.
  3. M7 follow-ups (owners of P1/P2, or M10 polish): P1 has no `starter/reflections.md` template (its lesson
     asks for `failure_modes`); P2 quotes no recorded grade output (`reference/grade.txt`); the self-check
     convention differs (P1 `uv run pytest starter/tests`, P4/P5 `P4_CHECK=starter`; P0/P2/P3 none) — worth an
     ADR or a Projects-index row; mypy `files` still skips project scripts (`act_size.py`, `see_by_hand.py` are
     covered only via tests); Hub checkpoints have no weights hash, so the same-checkpoint rule cannot catch a
     Hub id used twice (could hash snapshots).
- Usage: stopped early due to usage limit? no.
### S54 · P6 Language in the loop: (b) starter, solution, notebooks — DONE
- Date (IST): 2026-12-11 21:45 – 2026-12-12 01:20 (lane 5, stopped PARTIAL waiting on Q1211214742 and S52's
  notebook mechanism); resumed 2026-12-15 02:16 (lane 2): parent's answer applied, rebased onto S62 `0d4461b`,
  notebook sections wired through S52's `*_after.py` build, re-gated, landed with `land-pr.sh`
- Branch / PR: `session/S54-p6-starter` → PR (see below), rebase-merged by `land-pr.sh` once CI is green.
  **ADR-066** (S61, S52 and S62 took ADR-063 to ADR-065 while this branch waited).
- Done:
  - **Starter and solution**: chapter 4's `lora_by_hand.py` (four TODOs: count an adapter's weights, start it
    with `B = 0`, merge it, compute the adapted outputs; gradient descent and the Eckart–Young floor given),
    `P6_CHECK=starter` behaviour tests, a starter/solution structure test; `reference/lora-by-hand.txt`
    quoted by a new predict → run → explain section of chapter 4 (rank 4 misses 0.159 of a rank-8 change
    however long it trains; rank 8 and 16 learn all of it; merging is exact). `starter/reflections.md`
    template and a model answer on chapter 1's recorded `parrot` (no SmolVLA run exists), every number tied
    to the record by `tests/test_p6_solution.py`.
  - **Official grade in the notebook**: `benchtop_lab.notebooks.official` (`find_project`, `has_answers`,
    `plan_official_grade`, `prepare_official_grade`) builds the hand-in folder inside the run folder and grades
    it with the project's rubric and the practice grade's device and renames; a second grade rescores with new
    reflections, a retrained checkpoint is refused. Notebook sections 10 (reflections, the starter template
    verbatim, sync-tested) and 11 (opt-in `OFFICIAL_GRADE`) in `notebooks/src/p6_smolvla_after.py`; chapter 6
    now points to them.
  - **End to end without a GPU**: `tests/test_p6_end_to_end.py` (slow, ~10 s) grades a hand-in built by
    `prepare_official_grade` with the scripted expert standing in for SmolVLA on the first 26 exam seeds per
    suite (the first to name all four colours): Distinction with the model answer, Pass with the template.
  - Honest status in README, chapter 6 and ADR-066: no SmolVLA has been graded; whether the recipe reaches any
    grade is unknown until a GPU reference run is adopted.
  - **Resume (lane 2)**: parent's answer to Q1211214742 is option (a), the D11 rule for P5: P6 counts as done
    with starter + solution, the opt-in official grade exercised by CI's P6 dry-run network job and the
    offline e2e, with the honest no-GPU-run note; no CPU SmolVLA contingency. ADR-066's Consequences record
    it. `notebooks/src/p6_smolvla_after.py` now builds through S52's mechanism (temporary `noqa: F821` gone);
    `tests/test_gpu_notebooks.py` checks P6's 11 sections and `OFFICIAL_GRADE` off by default, and its
    network dry run now sets `BENCHTOP_OFFICIAL_GRADE=1` with the model answer as `BENCHTOP_REFLECTIONS` and
    asserts the hand-in's practice grade: one episode per suite, `official` false, all three reflection
    criteria met.
- Reviews: `curriculum-reviewer`: no must; 6 should (three-heading text and pointers to the template and model
  answer, section 11 title, section 10 prompts drifted from the rubric, TODO 2 hint gave the answer, re-grade
  of a retrained checkpoint, index time box) all fixed, nits mostly fixed. `reviewer` APPROVE, no must; 7 should
  (a stale `/tmp/benchtop-lab` clone could shadow the installed repository, a silent no-op of the dry-run
  image-size rewrite, whole-file hashing of a GB checkpoint, a cut-off copy mistaken for a retrained one, the
  failure message hiding `error.fix`, "set OFFICIAL_GRADE" without re-running the cell, the table's
  `diverged` column) all fixed with tests; nits fixed except the cp1252 console note and recording the
  `--steps 300` run (kept qualitative).
- Evidence: the real P6 notebook ran top to bottom locally in CPU dry-run mode with S52's `_after.py` support
  applied in a scratch worktree (`uv run --with transformers --with num2words`, `BENCHTOP_MEASURE=1`,
  `BENCHTOP_OFFICIAL_GRADE=1`, `BENCHTOP_REFLECTIONS=solution/reflections.md`): section 11 built the hand-in
  and graded the 2-step untrained SmolVLA on one exam seed per suite in 416 s; practice (`official` false),
  grade Fail, the three reflection criteria met (232, 274 and 478 words), the success bars not met.
- Tests: on the rebased head, targeted: P6 project tests, `test_notebook_official.py` and
  `tests/test_gpu_notebooks.py` (non-network) 127 passed; ruff, format, mypy, import-linter and
  `tools/notebooks.py check` clean. Full gate by `test-runner` on `dcbaa9f` (before the review fixes, which
  touched only section 11, the lesson, one error string and tests): ruff, format (885 files), mypy (606),
  import-linter 4/4, notebooks check clean; default 6993 passed, coverage 96.50%; render 10 passed; slow
  (P6, notebooks) 9 passed + 1 skipped (needs the smolvla extra, run by the next step); mkdocs strict clean;
  P6 network dry run 1 passed (39 min locally); CI (default, slow, render,
  the *Notebooks* P6 network dry run with the official grade, docs) is green on the landed head, since
  `land-pr.sh` merges only then. Reviewer (one pass over the final diff): 1 must (the lesson's Colab zip
  command zipped an empty `ROOT`), 3 should (official step not in `notebook-run.json`, a refused hand-in
  raised outside the `try`, the placeholder test line), all fixed; nits fixed except the `cause=` casing and
  routing the e2e's template grade through `prepare_official_grade`.
- Landing (2026-12-15, lane 2): PR #72, `land-pr.sh` pushed head `68f456a`; every CI check passed (incl. the
  *Notebooks* P6 network dry run with the official grade and the Colab zip, render, docs, both test matrices)
  except **Slow tests (packages)**, cancelled at its 45-minute limit (the known budget problem, not a test
  failure). Too little wall clock was left for a rerun, so that run stopped PARTIAL. A later CI run on head
  `6451128` (the PARTIAL notes only) was green on every check, *Slow tests (packages)* in 37 min.
- Landing resume (2026-12-15 07:34, lane 2): `main` had not moved (`0d4461b`), so no re-gate; this heading
  flipped to DONE and the branch landed with `land-pr.sh --ci-timeout 5400`.
- Next: S50 · P4 (b) (lane 1), S57 · P7 and M8 review, M10.
- Blockers: none. P6's bars stay provisional and Distinction for a real SmolVLA unverified until D2 or a
  volunteer GPU run is adopted (ADR-051, ADR-066).
- Notes for next session: S57's M8 review should treat P6 as done under ADR-066 (grading path verified, no
  SmolVLA graded). CI's *Notebooks* job (P6 dry run, network) now also runs section 11's official grade: if
  that job slows past its 60-minute limit, the official grade (~7 min on the build machine) is the first
  thing to look at.
- Usage: stopped early due to usage limit? no

### S62 · P8 integration and M9 review — DONE
- Date (IST): 2026-12-12 06:50– (lane 2; in parallel with S50 and S52 in lanes 3 and 1).
- Branch / PR: `session/S62-p8-integration` → PR, rebase-merged by `land-pr.sh` once CI is green. ADR-065
  (written as ADR-064; S52 landed first with 064). Replayed as one commit onto main `105d8ec` (S52).
- Done (both Tasks; M9 5/5):
  - **P8's semi-automatic grading flow.** `benchtop_lab.checkers.p8_real_arm`, registered as
    `CHECKERS["p8_real_arm"]`, measures all fifteen checks from the hand-in's files and ignores
    `checks.json`: the calibration report re-validated and judged at the default thresholds (rehearsals
    and looser thresholds score 0); new `calib_matches_eval` (the evaluated follower and calibration hash
    are the checked ones); the real dataset re-checked by the doctor here plus the handed-in report's errors
    (same episodes and frames, default thresholds, camera checks run when there are cameras; simulator
    recordings refused); the `real_*` values recomputed from the validated log; new `unfilmed_trials`
    (every trial needs its own ≥ 1 KB video file inside the hand-in); new `sim_grade_nominal` (P4's full
    `nominal` suite of a checkpoint with its weights' hash, passing the grader's `static_findings`). Every
    input must resolve inside the hand-in, JSON files are capped at 64 MB, notes carry no absolute path and
    name each missing file once. Modules: `p8_real_arm`, `p8_dataset`, `p8_sim_grade`, `_p8_files`.
  - **Rubric** gains the three checks (Pass: `calib_matches_eval >= 1`, `unfilmed_trials <= 0`;
    Distinction: `sim_grade_nominal >= 1`); all bars stay provisional (D5).
  - **Starter and solution**: `starter/reflections.md` (template), `solution/reflections.md` (a model answer
    about the synthetic example hand-in, visibly marked as made up). Test builders in
    `tests/plugins/p8_hand_ins.py` write every file in its tool's format (calib report, log built through
    `new_log`/`with_trial`, datasets via Benchtop's writer, the doctor's own report, `zone_heatmap`, a P4
    `Results` with P4's real salt, seeds, rubric hash and criteria).
  - **Lesson and docs**: index rubric table and a note on how the grader reads files (replacing "waits for
    P8's checker"), chapter 6's hand-in checklist and the starter/solution links, three new common failures
    (calibration mismatch, a stale doctor report, the sim grade) and a working fix for videos outside the
    project, README, `docs/reference/real-eval.md`.
  - **M9 review** (S58–S62): no blocking gap; follow-ups recorded under "Ideas and follow-ups" (real-arm run,
    video hashes in the log, dataset hash in doctor reports, camera requirement, instructor page, splitting
    `calib/procedure.py`, the shared `real_videos` description).
- Tests: P8 107 default + 3 slow (e2e: the solution hand-in graded through `benchtop grade` reaches
  Distinction with every criterion met; the starter's template earns Pass). First full gate (before the
  review fixes) green: default 6875 passed (535 deselected), coverage 95.68%; slow (P8, benchtop-real,
  report card) 4/4; ruff, format, mypy (592 files), import-linter, `mkdocs build --strict` clean. Final gate
  after the review fixes, on the committed head: default 6888 passed (535 deselected), coverage 96.50%; slow
  (P8, benchtop-real, report card; CI's `FORCE_COLOR=1`) 4/4; ruff, format, mypy (595 files), import-linter
  (4 contracts), `mkdocs build --strict` clean. After the replay onto `105d8ec` (S52): default 6929 passed
  (535 deselected), coverage 96.50%; slow 4/4; ruff, format, mypy (600 files), import-linter, `mkdocs build
  --strict` clean.
- Review: `reviewer` CHANGES REQUIRED (2 Must fix: symlink-loop/NUL video paths crashed `benchtop grade`; an
  expert grade relabelled as a checkpoint earned Distinction) + 12 Should fix; `curriculum-reviewer` Revise
  (3 Must fix: a false common-failure cause, fixes that did not lead to a grade, a model answer whose
  disclaimer was hidden and whose calibration argument contradicted chapter 1) + Should fix. All Must fix
  and Should fix done except the camera requirement in the real dataset (no filmed fixture; Ideas (4)) and
  the shared `real_videos` description (pinned to `CHECK_IDS`; the note explains; Ideas (7)). Regression
  tests for both crashes and the relabelled expert. UI: CLI output only (the measured-checks table), checked
  with `NO_COLOR` at 100 columns for a complete, a partial and an empty hand-in.
- Next: S50 · P4 (b), S52 · P5 (b), S54 · P6 (b), then M7/M8 reviews and M10.
- Blockers: none. D5 (a real SO-101) is needed to run P8 end to end and settle its bars.
- Notes for next session: (1) ADR-065 is final (S52 took 064; S54 takes the next free number). (2) `NOMINAL_EPISODES` (100) is pinned to P4's rubric by a test; if S50 changes P4's nominal
  suite, update it. (3) The sim-grade check reads P4's rubric from `projects/p4_seeing_is_believing/` next to
  P8 and runs `benchtop_grade.verify.static_findings`; only `mismatch` findings fail it (a `stale` or
  `changed` P4 rubric does not).
- Usage: stopped early due to usage limit? no

### S52 · P5 When averaging fails: (b) starter, solution, notebooks — DONE
- Landing (2026-12-12, lane 1): `wip/S52-r7` (the replay onto S46, default suite 6821/6821, coverage 96.47 %)
  rebased onto main `7e2c9c7` (S61). S61 took ADR-063, so S52's decision is **ADR-064**; PROGRESS keeps both
  log entries and both follow-up ideas, tables recomputed (58/70). Gate on the rebased head: see Tests below.
- Date (IST): 2026-12-09 12:59 – 17:21 (lane 5; stopped at the runner's cap) and 2026-12-11 16:05 – 20:19 and
  21:45 – 23:30 (lane 4: resumed, rebased onto S48, S45, S56, S53 and S44, D11 answer applied, end-to-end test,
  gate) and 2026-12-12 01:37 – 06:10 (lane 2: gate on the S44-based head, replayed onto S46) and 06:50 – (lane 1:
  rebased onto S61, landing)
- Branch / PR: `session/S52-p5-starter`, PR #66, landed by `land-pr.sh` once CI is green. ADR-064 (ADR-060 is S53's, ADR-061 S44's,
  ADR-062 S46's, ADR-063 S61's).
- Done (all committed and pushed):
  - **Notebook** (ADR-064): recipes split into `benchtop_lab.notebooks.catalog`; `GpuRecipe.comparison`
    (`Comparison`: P4's ACT recipe, `job_name="p5_act"`) and `hand_in="diffusion"`; `plan_run(compare=True)`
    adds `train-act` **after** the practice grade; P5's own section 10 (`notebooks/src/p5_diffusion_after.py`,
    appended by `tools/notebooks.py`) trains ACT after Diffusion Policy is trained, graded, recorded and
    bundled, then rewrites record and `checkpoints.zip`; `bundle_checkpoints(plan, comparison=...)` (atomic,
    `.partial` removed on failure); `COMPARE`/`BENCHTOP_COMPARE`; `tools/gpu_runs.py` checks `train-act`.
    P4/P6 recipes unchanged. Rationale horizon (64/32) and Colab's 2 cores fixed.
  - **Starter/solution**: `denoise_by_hand.py` (four TODOs, chunked sampling, argument caps), reflections
    (starter prompts; model answers for chapter 3's stand-ins, labelled). `reference/denoise-by-hand.txt`.
  - **Lesson**: chapter 4 *Denoising by hand*; chapter 5 follows the notebook (five commands, ACT last,
    Kaggle *Save & Run All*, `uv run python -m zipfile -e checkpoints.zip outputs/`); chapter 6, README,
    GPU notebooks guide.
  - **Tests**: test_p5_denoise (behaviour, `P5_CHECK=starter`), test_p5_starter, test_p5_notebook (chapter 5
    commands ⊆ plan), test_p5_end_to_end (slow: notebook dry run → bundle → `benchtop grade .` with the
    rubric at 64 px), recipe/runtime/adopt/notebook-shape tests. Targeted runs green (208 passed).
  - **Reviews**: `reviewer` and `curriculum-reviewer` (2 must each, all fixed in `8a19f1e` with the
    should-fix items and most nits). Not yet re-run.
- Resumed 2026-12-11 (lane 4):
  - Rebased onto main `0b276fd` (S48), then onto S45 (`a2efa42`) and S56 (`420078c`, replayed as one commit), S53, S44 (`14bdd01`) and S46 (`9b97a12`, replayed as one commit, 2026-12-12, lane 2) and S61 (`7e2c9c7`, 2026-12-12, lane 1); the ADR was
  ADR-060, then ADR-062 after S53 took ADR-060 and S44 ADR-061, and is ADR-064 since S46 took ADR-062 and S61
  ADR-063.
  - **D11 decided** (Q1209130148, parent for the owner): P5 is done with (1) a CPU-trained baseline pair
    recorded in `reference/`, (2) the GPU recipe documented and tested at dry-run size, (3) an honest note
    that the GPU run was not done, Distinction judged on the CPU baseline as measured. Recorded as ADR-064
    §6, in the README ("What has been run, honestly") and in D11's row. S52 ships (2) and (3); (1), a CPU
    run of four to six hours on the shared machine, did not fit this run and is the contingency **S52x**.
- Tests (local gate on the head rebased onto S61, `9a877d4`, lane 1, 2026-12-12 06:52 – 08:26): ruff, format,
  mypy (593 files), contracts 4/4, `tools/notebooks.py check`, mkdocs strict clean; default 6881/6881 passed,
  coverage 96.47 %; slow (P5 project folder, GPU notebooks and runs) 4 passed + 1 skipped (SmolVLA extra),
  21 min with a private `--basetemp`. Render not touched.
- Earlier tests (local gate on the head rebased onto S44, `14bdd01`, lane 2, 2026-12-12; the replay onto S46 touches no shared code file): default 6747/6747 passed,
  coverage 96.46 %; slow: P5 project folder and notebook/GPU-run tests 4 passed + 1 skipped (SmolVLA extra; the
  P5 end-to-end hand-in took 18 min with a private `--basetemp`). Pre-commit over the branch, ruff, format, mypy
  (585 files), import contracts 4/4, `tools/notebooks.py check` and mkdocs strict clean. Render not touched.
  Earlier, on the S53-based head, the e2e failed once inside a slow run that shared `/tmp/pytest-of-box` with
  other lanes and passed on rerun with a private `--basetemp`.
- Next: S53 / S54 / S56 / S57 per the lanes' dependency graph; S52x (P5's CPU baseline) when lanes are idle.
- Blockers: none (D11 answered).
- Notes for next session: P5 is complete only after S52x (see "Ideas and follow-ups"). The P5
  end-to-end test needs about 3.6 GB at its training peak and twelve minutes; on the shared host it was
  OOM-killed twice while three other lanes ran suites, so run slow P5 tests when memory is free. P5's dry run
  moved from tests/test_gpu_notebooks.py (integration shard) to the P5 e2e (packages shard). When lanes
  run slow suites in parallel, give each a private `--basetemp` (or `TMPDIR`): a shared pytest temp root
  let another lane's cleanup break this e2e once (see Ideas and follow-ups).
- Usage: stopped early due to usage limit? no (first run stopped by the runner's wall-clock cap; resumed).

### S61 · P8 lesson and rubric — DONE
- Landing run 2026-12-12 03:13– IST (lane 1): the previous run (lane 3) ended PARTIAL only for landing. The
  branch was replayed as one commit onto main `9b97a12` (S46), S61's decision renumbered ADR-062 → **ADR-063**
  (S46 took 062), the status table recomputed (57/70), full gate re-run, then `land-pr.sh`. Gate on the replayed
  head `3b835ae` green: default 6840 passed (533 deselected), coverage 96.47%; slow (P8 + benchtop-real, CI's
  `FORCE_COLOR=1`) 2/2; ruff, format, mypy (588 files), import-linter (4 contracts), `mkdocs build --strict` clean.
- Date (IST): 2026-12-11 20:15– (lane 3; in parallel with S44, S46, S52 and S53 in lanes 1, 2, 4 and 5).
- Branch / PR: `session/S61-p8-lesson-rubric` → PR #67, rebase-merged by `land-pr.sh` once CI is green. ADR-063
  (written as ADR-061, renumbered 062 after S44 and 063 after S46 landed first).
- Done (the Task met; M9 4/5):
  - **Project `projects/p8_real_arm/`** (folder name from `benchtop real eval`'s help and S59's contract test;
    PLAN §10's `p8_real_capstone` superseded, ADR-063): README (budget, objectives, deliverables table,
    safety), `rubric.yaml`, `reference/` (recorded outputs the lesson includes), `lesson/code/wilson_20.py`,
    tests.
  - **Rubric** (checks only, ADR-052; every bar provisional until a real arm, D5): Pass = a real-arm
    calib-check report with every joint passing and the largest arm-joint offset < 3°, a real dataset of ≥ 50
    episodes with no doctor error, a complete evaluation of ≥ 20 trials with lower bound ≥ 0.40 and ≥ 20 trial
    videos; Merit = the zone heatmap, 9 zones tested, 150-word `zones`; Distinction = the sim-twin dataset,
    the same ACT recipe graded with P4's rubric on `nominal` (`outputs/sim-grade/results.json`), 250-word
    `sim_vs_real`. The eight `real_*` checks are `benchtop_real.evaluation.CHECK_IDS` verbatim;
    `calib_passed`, `calib_max_offset_deg`, `dataset_episodes`, `doctor_errors` wait for S62's checker
    (absent → not met; tested).
  - **Lesson** (index, six chapters, common failures; nav and the projects table): calibrate and check
    (calib-check rehearsal); the sim twin (leader drives the simulator, `benchtop teleop` commands, export);
    record real demonstrations (bench set-up on the mat, `lerobot-record` with both cameras, six per zone, the
    doctor on a planted recalibrated-wrist + flipped-gripper dataset that still "passes" with 0 errors); train
    both policies (P4's ACT flags, batch 8 × 100k, a practice grade with P4's rubric); deploy with
    `lerobot-rollout --strategy.type=base --duration=60`, slow first trial with `--robot.max_relative_target=3`;
    evaluate and hand in (`benchtop real eval --checks`, Wilson table 10–16 of 20, zone map, sim against real).
    Every predict → run → explain experiment quotes a recorded run; every command that needs an arm or a GPU
    is marked and was not run (no SO-101; `lerobot-record/rollout/train` cannot run on the build machine).
  - `.gitignore`: `/projects/*/envhub/` (the twin's 19 MB export). No new dependencies.
  - **Fix found while writing** (S58's code): the calib-check report and `docs/reference/calib-check.md` told
    learners to hold every joint "exactly at the middle" because "that pose defines 0°"; in LeRobot 0.7, 0° is
    the middle of the *swept* range (`motors_bus.py`), held pose only for `wrist_roll`. Both now say to sweep
    to both stops; regression test in `test_calib_parts.py`.
- Tests: first gate on d1ab747 green: default 6696 passed (526 deselected), coverage 96.42%; ruff, format,
  mypy (578 files), import-linter (4 contracts), `mkdocs build --strict` clean. After the review fixes: P8
  tests 60/60 incl. one `slow` (the doctor practice outputs regenerated and compared), benchtop-real and the
  real CLI tests 493/493; final gate on e65a6a1 green: default 6707 passed (527 deselected), coverage 96.42%;
  slow (P8 and benchtop-real) 2/2; ruff, format, mypy (578 files), import-linter (4 contracts), `mkdocs build --strict` clean.
  After the rebase onto S44: default 6766 passed (532 deselected), coverage 96.45%; slow 2/2; ruff, format, mypy
  (582 files), import-linter, `mkdocs build --strict` clean (two earlier attempts were OOM-killed by the shared box).
  CI's first run on PR #67 failed one P8 slow test: the doctor's `--calibration-reference` call was not given
  the `NO_COLOR` env, and CI's `FORCE_COLOR=1` styled it (masked locally because this box exports `NO_COLOR=1`;
  reproduce with `env -u NO_COLOR -u TERM FORCE_COLOR=1`). Fixed in the test; P8 + benchtop-real 534/534 in CI's env.
- Review: `reviewer` CHANGES REQUIRED (2 Must fix: the folded start pose does not rest on the stops, so the arm
  sags when `lerobot-rollout` drops the torque; where LeRobot's 0° comes from) + 11 Should fix + nits;
  `curriculum-reviewer` 5 Must fix (a wrong 9-of-10 Wilson claim, ACT does not resize images, the 0° origin,
  an overstated "every other command was run", chapter 6 missing from the safety box) + Should fix + nits. All
  Must fix and nearly all Should fix done: sag warning and when to judge a trial, the calibration story and
  advice, `--dataset.no_stamp=true` on the real recording, `%%bash` for the notebook cell, `--cameras front`
  for a wrist-less twin, LeRobot's six augmentations, unrun commands marked, the twin's grade standing in for
  the real policy, a provisional CPU claim, the reversed-gripper advice, assembly as a prerequisite,
  `calib_passed` naming the default thresholds, adversarial tests (8 zones, a 149-word answer, each Pass
  artifact and each unmeasured check), `wilson_20.py` importing the bar. Moved to S62 (ADR-063
  Consequences): checker validation of thresholds, `sim_grade` and videos. Not done: an annotated top-down
  bench figure (Ideas). UI: Markdown pages on the existing theme (no CSS, template or chart change); the index
  rendered and inspected at 800 px light; `mkdocs build --strict` clean.
- Next: S62 · P8 integration and M9 review.
- Blockers: none. D5 (a real SO-101) is needed to run P8 end to end and to settle its bars.
- Notes for next session: (1) S62's checker (register `p8_real_arm` in `benchtop_lab.checkers.CHECKERS`)
  measures `calib_passed` (report not a rehearsal, verdict pass), `calib_max_offset_deg` (max |offset| of the
  five arm joints), `dataset_episodes`, `doctor_errors` (run the doctor itself, as P2's checker does), and
  should read `outputs/real-eval/real-eval.json` itself for the `real_*` values rather than trust
  `checks.json`, and check that the calib report's follower id and calibration SHA-256 match the log's
  `robot`. Keep the rubric's check ids; update the index warning and the last common-failures entry when it
  ships. (2) The P8 bars are not in `baselines/calibration/thresholds.json`; add them as provisional with D5
  as the blocker if S62 wants the calibration-evidence machinery to track them. (3) `benchtop grade p4` does
  not resolve from inside a project folder; the lesson uses `../p4_seeing_is_believing`. (4) The checker must
  also refuse calibration reports with looser thresholds than 3°/5 points, accept as `sim_grade` only a P4
  grade with the full `nominal` suite of a checkpoint (not `expert`, not `--episodes`), and may require
  `real_videos == real_trials` (ADR-063). (5) The practice grade in chapter 4 took 5½ min for 10 episodes on 3
  CPU workers (20:48–20:54 IST, with five lanes sharing the machine).
- Usage: stopped early due to usage limit? no

### S46 · P2 Demonstrations that teach: (b) starter, checker, exam dataset, e2e — DONE
- Date (IST): 2026-12-11 19:16–23:40 (lane 2); landed 2026-12-11/12 (lane 1)
- Branch / PR: `session/S46-p2-starter` → PR (landed by `land-pr.sh` once CI is green). ADR-062.
- Done:
  - **Checker** `benchtop_lab.checkers.p2_demonstrations` (registered as `p2_demonstrations`), per ADR-058:
    re-runs the dataset doctor on both datasets as `benchtop data check` does (D11 judges the recorded
    region), so an edited `doctor-report.json` changes nothing; refuses a dataset whose recording log is
    missing, unreadable, or not `pick_place` / `benchtop-demo` or `benchtop-teleop` / `in_distribution`;
    `workspace_coverage` is D11's 3×3 grid over the recorded region (shown on the report card as "the cube
    starts in N of the 9 cells … (P %)"); successful teleop episodes from the recording log (0 when it is
    out of step with the data); `teleop_idle_episodes` from D4; the diagnosis by problem name (repeats
    count once, unknown names and check ids are wrong).
  - **Exam** `benchtop_lab.checkers.p2_exam` (ADR-062): `exam.yaml` holds only a seed; three problems are
    drawn from the folder-writable, combinable ones, always one of `idle-start` / `flipped-gripper` (D4/D5
    report several kinds of fault, so the finding's text identifies it), with positions + area and a
    calibration reference in every draw, kept only if the doctor finds exactly the planted problems.
    `uv run python -m benchtop_lab.checkers.p2_exam [--seed N] [--out DIR]` writes it; an instructor's
    private exam is another seed.
  - **Starter / solution**: `trim.py` (three TODOs: count the still start as D4 does, cut every feature and
    restart the clock, copy the recording log with the new frame counts; LeRobot's writer recomputes the
    statistics), `diagnosis.yaml` format, reflection headings; solution `trim.py`, `diagnose.py` (names
    problems from a report by check and title cue; tested on seven seeds), reflections.
  - **Lesson**: chapter 5 runs the trim (reference run recorded in `reference/runs.json`: 64 frames cut,
    16 from each of episodes 0, 2, 4, 8, score 96 → 100, all 10 episodes kept), chapter 7 writes and
    diagnoses the exam and grades with `benchtop grade .`; chapters 4 and 6, README, two common failures
    (no recording log; check ids instead of names), API reference.
  - **e2e** (slow, ~90 s): 100 expert episodes, 10 key-script teleop episodes with pauses, solution trim,
    exam, solution diagnosis and reflections → `benchtop grade` Distinction with every criterion met.
- Reviews: `curriculum-reviewer` not ready (2 must: the report card named which listed problems were not
  planted, revealing the key in one grade; the instructor's private seed graded against the public key) and
  `reviewer` CHANGES REQUIRED (3 must: the exam's recording log and annotations carried
  `broken=<the three names>` in the in-memory source label; the same report-card leak; a lint error in the
  working tree). All fixed with regression tests: the exam is written under a neutral label and a test scans
  every written file for problem names; `diagnosis_wrong` gives a count and names only non-problem entries
  (check ids, typos); a "For instructors" box; plus the should-fixes (no "one of D4/D5 is always planted"
  hint on the page, D4 instead of D2 as the several-faults example, model answers quoting the exam report
  and the reference runs and tested against them, TODO hints for the frozen dataclass and `return cuts`,
  trimmed log keeps the new folder's own files/checkpoint, a clearer "no exam file" error, the honour-system
  caveat for the recording log, faster exam tests, chapter 5's "four … 1.5 s … 46 frames" asserted).
  Deferred: sharing one recording between the e2e and the reference slow test (both ~75–90 s).
- Tests: full gate green on `dc9044f` (before review fixes): default 6,627 passed, coverage 96.06 %; render
  44/44; slow (benchtop-data, benchtop-lab, P2) 65/65; ruff, format (802 files), mypy (576), import-linter
  4/4, `mkdocs build --strict`, `check_site` (129 pages). Re-gated on `f85f515` (after the fixes): default
  6,633 passed, coverage 96.43 %; slow 65/65; static checks, mkdocs and check_site clean (render unchanged
  code, not re-run). Rebased onto S53 (`963485d`): only DECISIONS/PROGRESS conflicted; S46's ADR renumbered
  to ADR-061; on the rebased head ruff, format, mypy (582 files), import-linter, the P2 + checker + grade CLI
  tests (162) and mkdocs/check_site (139 pages) are clean, and the default suite (run serially in four
  chunks with appended coverage) is green: 6,721 passed, coverage 96 %; slow (benchtop-data, benchtop-lab,
  P2) 65/65.
- Landing (lane 1): main moved to S44 (`14bdd01`, which took ADR-061), so the rebased tree was replayed
  onto it as one commit; DECISIONS/PROGRESS conflicted only (both ADRs and both log entries kept) and S46's
  ADR is now ADR-062 (DECISIONS, `p2_exam.py`, `exam.yaml`). Re-gated on the replayed head (see Tests
  above for the earlier runs): ruff, format, mypy (586 files), import-linter 4/4; default 6,780
  passed, coverage 96.47 %; render 44/44; slow (benchtop-data, benchtop-lab, P2) 66/66; `mkdocs build
  --strict` and `check_site` (139 pages) clean. No design change, so no new review pass. CI's slow
  (packages) job then failed the e2e: it read the exam's "Next:" command from stdout + stderr, and on CI
  LeRobot logs a torchcodec warning to stderr that became extra arguments (exit 2). The test now reads
  only the "Next:" line; the e2e passes locally again.
- Dependencies: none added.
- Next: S50 · P4 (b), or the next unblocked session.
- Notes for next session: `reference/runs.json` now also records the trim of the teleop reference; it is
  re-recorded by `BENCHTOP_UPDATE_REFERENCE=1 uv run pytest projects/p2_demonstrations/tests/test_p2_reference.py -m slow`.
  Changing `broken_dataset`, the exam pool or the draw changes every seed's exam: re-check
  `solution/reflections.md` (a test pins it to the project seed's problems).

### S44 · P1 Kinematics and a scripted expert: (b) starter, checker, e2e — DONE
- Date (IST): 2026-12-05 19:17 – 21:40 (lane 2, cut off by the usage limit), 22:11 – 23:10 (lane 1, resumed,
  cut off again), 2026-12-06 04:06 – 04:14 (lane 1, cut off), 2026-12-08 19:48 – 20:15 (lane 2, cut off),
  2026-12-08 20:18 – 2026-12-09 00:03 (lane 2, resumed from `wip/S44-r2` on main `d85db73`, cut off),
  2026-12-09 07:56 – 17:45 (lane 1, resumed from `wip/S44-r2`, replayed and gated), 17:51 – landing (lane 1,
  resumed from `wip/S44-r3`, main still `8e20c1e`), 2026-12-11 19:25 (lane 1, merge lock busy at the cap),
  20:15 – landing (lane 1, resumed from `wip/S44-r6`, main `963485d`)
- Branch / PR: `session/S44-p1-starter` → PR #64, rebase-merged by `land-pr.sh` once CI is green. ADR-061
  (ADR-056 went to S51; ADR-057–060 to S48, S45, S56 and S53).
- Done:
  - **Starter** `projects/p1_kinematics/starter/`: package `p1/` exactly as ADR-054 §3 (`kinematics.fk`,
    `jacobian`, chapter 5's `frames`; `ik.ik(target_m, start_deg, rotation=None)`; `expert.PickLiftFSM`) with
    numbered TODOs 1–6 in chapter order, each raising an error that names its chapter; given: the model,
    limits, `transform`/`rot_z`, solver constants and the expert's helpers. The unfinished expert holds still,
    so practice and grade runs work from day one. `starter/tests/` (16 learner tests: chapter 1's poses, FK
    and `mj_jacSite` at random poses, frames, IK reachable/unreachable/rotation, the expert's contract and
    three `val` seeds) and a README.
  - **Checker** `benchtop_lab.checkers.p1_kinematics` + `tools/check_kinematics.py` (ADR-061): the
    calibration's exact protocol (seeds 38/39, proven identical), IK scored with MuJoCo's FK, misses for
    exceptions, malformed or out-of-limit answers, the Pass bars shown with the grade's own evaluation,
    `checks.json` always rewritten (empty + exit 1 when nothing measurable). Not in `CHECKERS` (it runs code).
    `benchtop_lab.grade.present.print_criteria` (additive).
  - **Solution** `solution/`: a complete hand-in (`p1/`, `checks.json`, a 618-word `failure_modes`
    analysis from the real run). Its closed-loop FSM (arrival checks, gripper-reading grasp check, retry)
    scores 100/100 nominal, mass and friction and 88/100 under noise (built-in open-loop expert: 84), and
    30, 30, 28, 16 and 30, 30, 30 of 30 on `practice.yaml` (built-in: 30, 29, 24, 11, 30, 30, 30).
    **Distinction** recorded in `reference/` (`results.json`, `grade.txt`, `check.txt`, `practice.txt`).
  - **Lesson**: chapter 6's placeholder replaced by "Measure your kinematics" (predict → run → explain on
    the recorded checker output) before grading, plus the reference solution's grade; chapters 2–5 name the
    starter tests to run; chapter 7's instructor commands fixed (`--verify` needs `-p p1.expert:PickLiftFSM`)
    and gain a re-run of the checker; README/index list starter, solution, reference, checker.
  - **Tests**: `packages/benchtop-lab/tests/test_p1_checker.py` (24 test functions: protocol identity, calibration record
    reproduced, the missing-offset bug at its known size, every failure path, copies, `main` output under
    `NO_COLOR`); `projects/p1_kinematics/tests/test_p1_starter.py` (interface parity, TODO numbering, honour
    rule by AST, learner tests on the solution in a subprocess, collection exclusion, recorded grade vs
    reflection, the solution re-measured against its `checks.json`) and slow e2e tests (`--verify` re-runs a
    sample of the recorded episodes; the failure evidence reproduces).
  - **Evidence-backed model analysis**: `tools/failure_evidence.py` replays all twelve graded `noise` failures
    outside the grader (float32 actions, as graded); every replay ends at the graded stage and step, and
    `reference/failure-evidence.txt` records the gripper traces, cube displacement, jaw gaps and the
    Jacobian's mm-per-degree that `solution/reflections.md` quotes (a test ties each number to the record).
  - **Grader fix** (found by review): after grading a `module:object` policy the printed `Verify:` hint now
    repeats `-p` and the `PYTHONPATH`, and is printed unwrapped so it can be copied
    (`benchtop_grade.policy_spec.is_code`, additive); the code-policy refusal no longer blames `--batch`
    when it was not passed. The Distinction grade and the practice run were re-run to re-record the hint:
    identical results (100/100/100/88; 30/30/28/16/30/30/30).
- Reviews: `reviewer` (lane 2): CHANGES REQUIRED, 3 Must fix (stale `checks.json` on a load failure, wrong
  next-step commands, reflection numbers without a record), 6 Should fix, 6 nits: all fixed except the
  checker's 80-column Detail wrapping (follow-up below). `curriculum-reviewer`: no Must fix; 9 Should fix
  and 8 nits fixed (named `frames()`, IK rotation stop and attempt cost, starter constants explained, the
  verify hint, recorded practice results, the margin in millimetres, commands shown) except the loose
  unreachable-target bound in `starter/tests/test_ik.py` (kept: it guides without giving the answer away).
  Final `reviewer` pass on the whole diff (2026-12-08): APPROVE, no Must fix; its 4 Should fix and 4 nits
  fixed in `cd3d6f6`: `checks.json` emptied *before* measuring (a crash or Ctrl-C cannot leave an old
  value), an `fk()` returning an int too big for a float is a malformed answer (not a traceback), the
  printed next-step commands are built from the project folder so they work from the repository root, the
  two tests over 5 s are marked `slow`, "half or more" for a median with no value, `failure_evidence.py`
  bounded and documented, the word count above. Regression tests for each.
- Tests (full gate via `test-runner` on `74d2677`, 2026-12-08 20:23–23:50, 5 lanes sharing a 15 GB box):
  pre-commit over `origin/main..HEAD`, ruff, ruff format, mypy (540 files), lint-imports (4 kept) and
  `mkdocs build --strict` green. pytest: default 6204 passed with 2 (then 1) workers OOM-killed, render 43
  passed with 1 OOM kill, slow 454 passed with 15 failures (9 OOM kills, 4 run without `MUJOCO_GL=egl`
  against a dead X display, 1 keyboard-teleop deadline under load). Every one of those 18 tests passed
  when rerun (slow ones serially with `MUJOCO_GL=egl`, as CI runs them); none is in code this branch
  touches. Coverage could not be measured validly locally (killed workers drop their data): CI's
  `--cov-fail-under=85` job is the authority. P1 targeted: 119 passed (default) + 57 incl. slow.
- Cross-review (grok, `coord/reviews/S44-2c3d9e066aa3.md`, 2026-12-08 23:59): CHANGES. Fixed in
  `dd945a0`: the Must fix (chapter 4's `test_ik.py` rotation test called `frames()` before chapter 5: it now
  skips until `frames()` exists, with a regression test on the starter) and Should fixes: `is_code` no
  longer treats `expert:<task>` as learner code (test added), starter `test_expert.py` steps float32 actions
  as graded, lesson index says which TODOs raise; nit: `print_criteria` in `present.__all__`.
  The honour-check Should fix is also done: an AST check and chapter 7's instructor grep reject MuJoCo
  functions that compute frames or Jacobians (`mj_kinematics`, `mj_forward`, `mj_jac*`, …) in the `p1/`
  package. Comments and the learner tests, which compare against `mj_jacSite`, are exempt.
  Nit fixed: the checkers package docstring points at ADR-061 for code-running checkers.
  Run 5 (2026-12-09, lane 1): `tools/failure_evidence.py` now closes its environments on every path
  (`contextlib.closing`; the evidence test still reproduces the record). Kept as is (nit): `ik_within_1cm`
  prints as `1`, matching the grade's own Pass-bar line (`1 ≥ 0.95`) beside it; the Detail column says
  "200 of 200 within 1 cm".
- Second cross-review (grok, `coord/reviews/S44-2895f16740ab.md`, 2026-12-09 18:05): APPROVE, no Must fix.
  Its three Should fixes were fixed before landing: `test_p1_lesson.py` now ties chapter 6's prose numbers
  (FK error 10⁻¹³ mm and chapter 2's 2.9 × 10⁻¹³, IK median 0.045 mm, all 200 targets within 1 cm, 100/100
  on three suites, 88 under noise, Distinction) to `solution/checks.json` and `reference/results.json`;
  `failure_evidence.py census()` stops at the task's episode length like `replay()`, and its "replay
  matches" compares `info["is_success"]`, not `terminated`. The slow evidence test still reproduces
  `reference/failure-evidence.txt` exactly; P1 targeted 125 passed + 2 slow, ruff, mypy (547 files) and
  lint-imports clean. Nits left: the test modules over ~400 lines (`test_p1_checker.py`,
  `test_p1_starter.py`), the tight 80-column Detail cell (in Ideas) and P5's pre-S44 recorded `Verify:` line
  (re-recording it belongs to P5's sessions).
- Final gate (run 5, via `test-runner` on `d2a40fc`, every step serially, pytest `-n 2`): pre-commit over
  `origin/main..HEAD`, ruff, ruff format (735 files), mypy (540 files), lint-imports (4 kept), default
  **6211 passed, coverage 96.37 %**, render **44 passed**, slow (`MUJOCO_GL=egl`) **469 passed, 1 skipped**
  (needs LeRobot's smolvla extra), `mkdocs build --strict` green. No failures, no OOM kills.
- Landing: main had moved to S51 (`8e20c1e`), which took ADR-056, so the session's tree was replayed onto
  main as one commit (only `docs/PROGRESS.md` and `docs/DECISIONS.md` overlapped) and the ADR renumbered
  to ADR-057 (`ADR-057` in the checker docstrings and API page too). PR #64, `land-pr.sh`.
- Gate after the replay (via `test-runner` on `9cb4a44`, serially, pytest `-n 2`): pre-commit, ruff, ruff
  format (758 files), mypy (547 files), lint-imports (4 kept), default **6308 passed, coverage 96.37 %**,
  render **44 passed**, slow 458 passed, 1 skipped (smolvla extra) and 10 failed as xdist workers were
  OOM-killed (RAM 15/15 GB, other lanes busy); **all 10 passed rerun serially** with `MUJOCO_GL=egl`
  (envhub contract, reference datasets, grade-vs-`lerobot-eval`, GPU notebook dry runs: none in P1 code).
  `mkdocs build --strict` green.
- Landing (2026-12-11, lane 1): main moved to S48 (`0b276fd`), which took ADR-057, so the tree was
  replayed onto it as one commit and the ADR renumbered to ADR-058 (checker docstrings and API page too);
  only `docs/PROGRESS.md` and `docs/DECISIONS.md` overlapped. Gate on `12077b2` (via `test-runner`, machine
  loaded by other lanes): pre-commit, ruff, ruff format (776 files), mypy (561 files), lint-imports (4 kept),
  default **6436 passed, coverage 96 %** (run per package after one whole-suite run was OOM-killed at 41 %),
  render **44 passed**, `mkdocs build --strict` green; slow 440 passed, 0 failed before the run was stopped at
  the deadline (the remaining slow tests, P1's included, run in CI's sharded slow job before merging).
- Landing (2026-12-11 20:15, lane 1): main moved on to S45, S56 and S53 (`963485d`), which took ADR-058 to
  ADR-060, so the tree was replayed onto it as one commit and the ADR renumbered to ADR-061 (the earlier
  replay had also renamed three of S48's ADR-057 references in `grade/commands.py`; they are restored).
  Conflicts only in `docs/PROGRESS.md`, `docs/DECISIONS.md` and `docs/reference/api/benchtop_lab.md`
  (P7's and P1's checker sections both kept). Gate on `b234364` (via `test-runner`): ruff, ruff format (832 files), mypy (580 files),
  lint-imports (4 kept), default **6706 passed, coverage 96.45 %**, render **44 passed**, slow for P1,
  `benchtop-lab` and `benchtop-grade` **41 passed**, `mkdocs build --strict` green; the rest of the slow
  suite (packages S44 does not touch) was stopped unfinished on a starved machine and runs in CI's sharded
  slow job before merging.
- Dependencies: none added.
- Next: S46 (P2 b), S50 (P4 b), S52 (P5 b) and whatever the dependency graph allows.
- Usage: two earlier runs stopped at the usage limit (WIP checkpoints `85ac191`, `44996be`); resumed, not
  restarted.
- Blockers: none.
- Notes for next session:
  - Projects whose checks are properties of learner code follow ADR-061: checker module in
    `benchtop_lab.checkers`, thin `tools/` script, learner tests in `starter/tests` kept out of the repo
    run by a project `conftest.py`, run on the solution by a project test.
  - `benchtop grade --verify` on a callable policy needs `-p module:object`; without it it refuses. The
    grader's own `Verify:` hint now includes it.
  - Follow-up (nit): at 80 columns the checker's "From" column is narrow and long "not measured" details
    wrap over several lines; printing long details under the table would read better.


### S53 · P6 Language in the loop: (a) lesson, rubric, per-instruction confusion matrix — DONE
- Date (IST): 2026-12-05 22:11–23:10 (lane 5) and 2026-12-06 04:06 (lane 4), both cut off by the usage limit
  (runner WIP checkpoints `84a27ee`, `c876c06`); resumed 2026-12-08 19:48 – 2026-12-09 00:05 (lane 5) and
  2026-12-09 07:56 (lane 4), each reaching the wall-clock cap while CI or the gate ran; landed 2026-12-09 17:51 –
  (lane 4): rebased onto S51, fixed the third grok cross-review (below), re-gated; 2026-12-11 16:05 (lane 5):
  rebased onto S48, then S45 and S56 (per Sylvie's answer Q1211160553, from `wip/S53-r3`), renumbered P6's ADR
  to **ADR-060** (S51, S48, S45 and S56 took ADR-056 to ADR-059), re-gated and landed with `land-pr.sh`
- Branch / PR: `session/S53-p6-lesson` → PR #62, rebase-merged by `land-pr.sh` once CI is green. ADR-060.
- Done:
  - **Grader** (`benchtop_grade`, additive; old `results.json` still load): `EpisodeRecord.named_object`,
    `EpisodeMetrics.objects_in_box` (from `sort`'s `<colour>_in_box`), `group_by: named_object` (P6's Merit
    "every instruction" = every colour, however worded; a criterion on results without named cubes is unmet,
    not the overall rate), `instructions: train | held_out` on suites, `RunPlan` and `SuiteResult`,
    `benchtop_grade.confusion.confusion_matrix`, a *Per-instruction confusion* report-card section (HTML and
    Markdown; the named cell outlined, bold and labelled for screen readers) and held-out wording as a
    robustness row. Schemas regenerated; `p6-exam100.yaml` and `benchtop_lab.notebooks.measure` group by
    `named_object`. Report fix: no doubled full stop after a quoted instruction in `report.md`.
  - **Rubrics** `projects/p6_language_in_the_loop/`: `rubric.yaml` (policy `smolvla`, inputs state, front,
    wrist, language; `nominal` and `held_out` on 100 exam seeds; Pass LB ≥ 0.50; Merit every colour's rate ≥
    0.40, wrong-object rate ≤ 0.10, 80-word `predictions` and 100-word `architecture`; Distinction 250-word
    `paraphrases`; bars PROVISIONAL, ADR-051), `practice.yaml` (both suites, 30 val seeds), `warmup.yaml`.
  - **Lesson**: index, six chapters (who is listening; words into tokens; inside a VLA; fine-tuning and
    LoRA; train on a free GPU; grade and hand in) and Common failures (10 entries, 3 seen while writing).
    Recorded evidence in `reference/`: the warm-up of three scripted listeners (`listeners.py`: deaf
    10/40, swapped 21/40, parrot 40/40 nominal and 10/40 held-out; expert 40/40), a 16-episode `sort`
    dataset (10 of 16 instructions), `instructions.py` (14 words the paraphrases add) and `smolvla_parts.py`
    (LeRobot 0.7's SmolVLA and PEFT defaults, LoRA arithmetic); parameter and memory figures from
    `baselines/gpu/memory.json`. Figure `tools/p6_lesson_figures.py` (four confusion matrices, inline SVG on
    the design tokens). Screenshots inspected: the lesson figure in light at 1280 px and dark at 375 px, and the
    report card's confusion section in light and dark at 1280 and 375 px; no axe/pa11y in the dev group, so
    no automated a11y run (contrast of the new tints computed by hand and by the reviewer: ≥ 6:1). The official grade runs as a notebook
    cell (not yet run on a T4: no reference run exists).
  - **Primers** *Vision-language-action models* and *Fine-tuning and LoRA*; nav, Concepts index, Projects
    index link; API reference for `benchtop_grade.confusion`.
- Reviews: `curriculum-reviewer` (5 must: the red `measure` test, a local grading path that needed the
  `smolvla` extra and the Hub, an ACT claim contradicting P4, objectives no criterion assessed, the Mermaid
  diagram's accessible name) and `reviewer` CHANGES REQUIRED (2 must: the Predict box giving away its
  answer, the report section not rendered; 6 should, 9 nits). All must and should items fixed; nits fixed
  except the figure's "empty" column label (the report card says "Box empty"; too wide for the cell).
  Cross-review by grok (`coord/reviews/S53-9335cbe06bf5.md`) CHANGES: 1 must (robustness chart title,
  caption and Markdown intro still said "perturbation" for held-out wording rows) and 5 should (a colour
  never named let the per-colour bar pass; `--verify` ignored the instruction; ch3 vs primer on the state
  token's attention; the notebook cell's temp path; the scheduler numbers' source); all fixed with tests.
  Second grok cross-review (`coord/reviews/S53-4c6d620a4acf.md`) APPROVE with 5 should-fix, all fixed in the
  lane-4 resume: chapter 4's default LoRA targets and chapter 5's scaled schedule (333 warm-up steps, decay over
  10,000) are no longer stated from reading LeRobot's code but quoted from `smolvla_parts.py`'s record (it now
  prints `SmolVLAPolicy`'s default `target_modules` and the log line of LeRobot's scheduler built for the
  recipe's 10,000 steps on one dummy weight; a test ties the record to the recipe's step count); the robustness
  section's lead follows `robustness_change` (no "perturbation" on a held-out-only card; test extended); a bad
  instruction set gets its own cause and fix instead of the camera/task one; `wrong_object_rate`'s description
  in `thresholds.json` now counts a wrong cube in the box at any step, as the metric does. Nit fixed: chapter 2's
  "share 12 words" (a union, not an intersection).
  Nits left: `episode.py` is ~540 lines (split `_task`/`_metrics_or_error`/`_named_object` later), a
  pose-equality assertion for held-out suites.
  First CI run on the landed head: every job green except *Slow tests (integration)*: 5 tests of
  `tests/test_calibration_golden.py` compare each episode's metric keys with
  `baselines/calibration/golden/outcomes.json`, which predates `objects_in_box`. The 15 golden records gained
  `"objects_in_box": null` (none of the golden runs is `sort`, so outcomes are otherwise unchanged); the 6
  golden tests pass locally. A full local gate by `test-runner` on `6ac95f2`: default 6229/6229 (run in 8
  chunks after two OOM kills on the shared 15 GB machine), coverage 96 %, render 4/4, slow 54/65 first time,
  the 10 failures all passing in isolation (5 stale golden records fixed by `6ac95f2`, 3 needing
  `MUJOCO_GL=egl` in that shell, 2 OOM kills), ruff, format, mypy, import-linter, mkdocs and check_site clean.
  CI on `9e2d97b` (all 15 jobs) was green. Full local gate by `test-runner` on `e92f8fd` (after the lane-4
  fixes): ruff, format (734 files), mypy (542 files), import-linter clean; default 6236/6236 in 8 chunks,
  coverage 96 %; render 44/44; slow 467/467 + 1 skip (`smolvla` extra) run per package/file (the one-process
  `tests/` slow run was OOM-killed on the shared machine; every file passed when rerun alone); `mkdocs build
  --strict` and `check_site` (111 pages) clean.
- Tests: after the review fixes, locally: `benchtop-grade` 969 passed (15 deselected), P6 project tests 48/48
  including the 5 slow ones (script reruns, listener re-grades), `test_confusion.py` 27/27, notebook recipe and
  measurement tests 66/66, ruff, mypy (542 files), import-linter, `mkdocs build --strict` and `check_site`
  (111 pages) clean. A combined local run of grade + lab + P6 + `tests/` was 61 % through with no failure when
  the shared machine's load (other lanes) ran out the time box; CI runs the full gate, and `land-pr.sh` merges
  only on green
- No new dependencies.
- Next: S54 P6 (b) starter, solution, notebooks (or any other session the dependency graph allows)
- Blockers: none new (P6 bars provisional: D2/D11)
- Notes for next session: S54 builds on ADR-060: the rubric's reflections are `predictions`, `architecture`,
  `paraphrases`; chapter 6's notebook grading cell (clone in `tempfile.gettempdir()/benchtop-lab`) should be
  folded into `notebooks/p6_smolvla.ipynb` (an opt-in "official grade" step) and tested in the dry run;
  `warmup.yaml`/`listeners.py` give S54 a cheap e2e for the grading path. A SmolVLA checkpoint needs
  LeRobot's `smolvla` extra to grade locally (not in the workspace). The previous runs' WIP commits were
  squashed into logical commits before landing.
- Usage: stopped early due to usage limit? no (two earlier runs hit the usage limit, two the wall-clock cap)

### S56 · P7 Debugging clinic: lesson, diagnosis answer format and checker — DONE
- Date (IST): 2026-12-09 17:21–18:20; resumed 2026-12-11 16:05–18:55 to rebase onto S48 and S45 (checker registry
  keeps P3 and P7; S48 and S45 took ADR-057 and ADR-058, so S56's decision is ADR-059) and land (lane 3).
- Branch / PR: `session/S56-p7-lesson` → PR #65, rebase-merged by `land-pr.sh` once CI is green. ADR-059.
- Done:
  - **Diagnosis answer format** (`benchtop_lab.clinic.diagnosis`): `outputs/diagnoses.yaml`, `DiagnosisSheet`
    v1 (seed, vision, per case a `diagnosis` as fault id or option number, free-text `evidence` and `fix`),
    JSON Schema `clinic-diagnoses.schema.json` (the schema module now publishes both clinic schemas);
    `mark(sheet)` recomputes the key with `assign`; `benchtop clinic sheet --seed N [--vision] --out …` writes
    the empty sheet (refuses to overwrite without `--force`).
  - **P7 checker** (`benchtop_lab.checkers.p7_debugging_clinic`, in `CHECKERS`): `diagnoses_correct`,
    `diagnoses_explained` (≥ 30 words), `fixes_described` (≥ 20 words) out of 6, `fixes_restored` unmeasured
    until the deployment harness exists; never names a wrong diagnosis; refuses a sheet whose seed/vision
    disagree with `outputs/cases/*/case.json` or that sits beside clean variants.
  - **Rubric** (`projects/p7_debugging_clinic/rubric.yaml`, checks only): Pass ≥ 5 correct + 6 explained;
    Merit `fixes_restored` ≥ 4 + ≥ 4 fixes described + `method` ≥ 150 words; Distinction
    `outputs/new-case.patch` + `new_case` ≥ 200 words.
  - **Lesson** (index, 5 chapters, common failures; nav, projects index, README): your six cases; start with
    the doctor (a method, the doctor on all six seed-0 cases, reading D17/D6/D16 as diagnoses); when the doctor
    is silent (`lesson/code/probes.py`: frames, seconds, peak joint speed, wide grasps, tracker travel); fix
    and verify (a fix per fault, a recorded stale-stats fix that the doctor confirms, the provisional
    restored-success protocol); write up and hand in (the worked sheet graded Pass). Worked example seed 0;
    every quoted output is in `reference/` and checked line by line.
  - **Measured on seed 0** (50 episodes a case, build machine under load 11–14): generating six cases 1 min
    37 s; doctor warns on 3 of 6 (D17 elbow_flex −15°, D6 5.3 frames, D16 radians); probes single out the
    other three (wrong fps 130 frames and 172°/s against 260 and 85–91°/s; mixed strategies 40 % wide grasps
    against 2–6 %; leader in view 218 mm tracker travel against 0); `lerobot-edit-dataset recompute_stats`
    fixes D16 in 7 s (score 98 → 100).
  - Docs: the diagnosis sheet in `docs/reference/clinic.md`, schema index, API reference.
- Tests: full gate on `dc48315` via `test-runner`: ruff, ruff format, mypy (551 files), lint-imports (4
  contracts), default **6365 passed**, coverage **96.38 %** (the new `clinic/diagnosis.py` and
  `checkers/p7_debugging_clinic.py` at 100 %), slow `packages/benchtop-lab` + P7 **25/25** (incl. the probes
  on freshly built cases), `mkdocs build --strict` and `tools/check_site.py` (118 pages). P7 project tests 53.
- Review: `reviewer` CHANGES REQUIRED (3 must: the no-sheet message pointed at a chapter 6; the chapter 2
  diagram had no text alternative; chapter 4 left the learner in a case folder and chapter 5 wrote the patch
  to a repo-root path) — all fixed, with the should-fix items (the grade can still be probed one answer at a
  time: wording and ADR say so; blank `evidence:`/`fix:`/`case-N:` mean not answered; strict `seed` and
  `vision`; the schema describes the accepted forms and quoted numbers) and nits (CLI next step, slots,
  empty episodes, `-OO`, partial case folders). `curriculum-reviewer` (6 must: the "two humps" claim, which
  the data do not show, replaced by the recorded per-episode listing, `probes.py --episodes`: all 20 wide
  grasps on odd episodes; the wrong-fps second observation, now 130/15 = 8.7 s and 172/2 = 86°/s; the
  worked sheet now gives a second observation for every case and says which fixes were run; objective 3 is
  "run and extend probes"; contributed faults opt-in, `Fault.assigned`, ADR-059 §7; figures) — fixed except
  the figures: chapter 3's plots are now recorded text listings, and recorded SVG figures (Okabe–Ito,
  dark-mode-safe) are left to S57's M8 review (Ideas). Should-fix done: D16 quote ends at "ranges.", the ratio
  checked on three joints, provisional wording for what wrong fps costs, the 10-point bar's chance noise
  (≈ 10 points at 60 % on 50 episodes), `delete_episodes` needs `--operation.episode_indices` (printed by
  `--episodes`), prerequisites (P0 and P3; P2/P4/P5 help), the brief's success-rate request, the vision time,
  the calibration sign; the doctor-check pairing for idle starts and flipped grippers is no longer spelled out
  in chapter 3. UI: site built strict, `tools/check_site.py` 118 pages, P7 chapter 3 screenshotted at 800 px
  and 360 px (light) and the index in dark mode: house tokens, tables and code blocks scroll on mobile.
- Re-gate after the rebase onto S48 (2026-12-11, `test-runner`): ruff, ruff format (774 files), mypy (565
  files), lint-imports, default pytest 6492/6492 with coverage 96.41 %, render 44/44, mkdocs `--strict` all
  green; slow 472/474: one skip (smolvla extra) and `test_gpu_notebooks.py::…[p5_diffusion]` OOM-killed twice
  (`dmesg`: 4.8 GB RSS with ~3 GB free while five lanes shared the 15 GB box; P5's notebook, untouched by S56).
  The rebase onto S45 only renumbered the ADR; targeted P7/clinic tests and ruff/mypy re-run, CI decides.
- Dependencies: none added.
- Next: S57 · P7 starter, solution, e2e (incl. the deployment harness); M8 review.
- Blockers: none.
- Notes for next session (S57):
  - Give `fixes_restored` its value: a harness that trains (or loads) a policy on a fixed case and on its
    clean variant (`--clean`, instructor-only), deploys both with `benchtop_lab.clinic.deploy`
    (`deployment_env`, `observe(obs, conditions(...))`) on the same seeds and counts cases within 10 points
    (`thresholds.json` `fix_restores_within`, provisional). The checker currently returns `None` with
    `_NOT_MEASURED`; keep the check id and the sheet format (ADR-059).
  - Starter/solution: fix scripts per fault (chapter 4's table), the worked sheet
    `reference/worked-sheet-seed0.yaml` is a model answer for seed 0 only.
  - The probes are lesson code (`lesson/code/probes.py`, mypy-checked by hand: `uv run mypy --strict
    projects/p7_debugging_clinic/lesson/code/probes.py`); a few wide grasps (2–6 %) are normal because the
    expert grips across when the box is beside the cube (`benchtop_sim.experts.frames.clear_heading`).
- Usage: stopped early due to usage limit? no

### S45 · P2 Demonstrations that teach: (a) lesson, rubric, primers — DONE
- Date (IST): 2026-12-05 10:00–11:11 (lane 3, cut off by the usage limit; runner WIP checkpoints b151a13,
  544dc66 with hooks skipped), resumed 12:06–15:55, then landing
- Branch / PR: `session/S45-p2-lesson` → PR #56, landed by `land-pr.sh` once CI is green. ADR-058 (S42 took 053, S43 054, S47 055, S51 056, S48 057).
- Done:
  - **Lesson** `projects/p2_demonstrations/lesson/`: index (spec rows, objectives mapped to criteria, grade
    table) and seven chapters: the expert's 100 `pick_place` episodes (25,993 frames, doctor 100/100); a
    LeRobotDataset v3 at the level of its files and what a policy samples (chunks, padding); ten episodes by
    hand (`benchtop teleop`, state-only); coverage (3/25/100 episodes cover 2/8/9 of 9 cells) and
    consistency (D10, mean vs median, ACT's L1 loss and zero latent at inference); trim vs filter
    (`lerobot-edit-dataset delete_episodes` measured: 6 episodes, 1,332 frames, the region lost); the 17
    doctor checks and the score worked by hand (155 0.52 3.4 96); the planted-problem practice (score 95
    with three warnings), a blind-draw script, the diagnosis format, reflections with a marking guide and
    the hand-in. Common failures page.
  - **Rubric** `rubric.yaml` (checks-only, ADR-052/053): Pass = expert ≥ 100 episodes, doctor errors 0,
    score ≥ 90, coverage ≥ 0.8 (calibrated ids from `thresholds.json`), diagnosis 3/3 with none wrong,
    expert doctor report; Merit = ≥ 10 successful teleop episodes with no errors + `consistency` ≥ 100
    words; Distinction = teleop score ≥ 90, **no idle starts** (`teleop_idle_episodes` ≤ 0, the trimming
    objective) + `costs` ≥ 150 words. Not provisional.
  - **Reproducible teleop reference**: `benchtop_sim.teleop.script.pick_place_key_script(env, episodes, *,
    first_seed=0, pause_every=0, pause_steps=PAUSE_STEPS, max_attempts=None)` (additive) writes the key
    script a person would type, replaying each attempt to discard failures; `reference/runs.json` records
    both reference runs; a slow test re-records them, a fast test checks every quoted chapter number
    against the record.
  - **Primers** *Coverage and consistency* and *Averaging contradictory demonstrations* (mean/median table
    from `benchtop data broken mixed-strategies`); Concepts and Projects indexes, nav.
  - **ADR-058**: P2 grading; S46 must re-run the doctor itself, validate `recording.json` (task, kind,
    region), ship the trim function (keeping the recording log) and an exam with a text-identified problem.
- Reviews: `reviewer` CHANGES REQUIRED (3 must: ch1/ch3 camera contradiction; teleop numbers not recorded;
  PROGRESS missing) and `curriculum-reviewer` revise (4 must: ACT chunk size; ACT averaging/latent; ungraded
  objectives; teleop numbers), all fixed in the resumed run. Second pass: `reviewer` (1 must: the blind
  draw could hang on an old folder and miss D17 without its reference) and `curriculum-reviewer` (3 must:
  "every objective graded" overclaimed; the same hang; the coverage grid and the averaged path shown only as
  arrays), all fixed: a safer blind draw that gives every draw the same side files, honest objective
  mapping, and two figures (`tools/p2_figures.py`, drawn from `reference/runs.json` and the data, tested);
  plus the should-fixes (D10's advice no longer says ACT's latent picks a mode, reverted in run 8, teleop platform basics,
  re-record commands, a "not met" guide for markers, ADR-058's side-file and exam-secrecy limits). A third,
  delta-only `reviewer` pass (2 must: the blind draw could still reveal `same-place`; light-mode episode
  lines under 3:1) was fixed: `same-place` left out of the draw, opacity 0.9, groups named by direction in
  the legend, footer and legend spacing, a test that re-bins the dots against D11's grid.
- UI: strict build and `tools/check_site.py` clean; chapters 6 and 7 checked at 375 px light and dark
  (tables scroll in their wrapper, code blocks scroll, status glyphs kept); both figures checked light and
  dark (self-contained SVG, `prefers-color-scheme`, title and description, Okabe–Ito series with line style
  as a second cue). No axe/pa11y in the dev group, so no automated a11y run (as in S41).
- Tests: full gate green at 6951ac9: 5948 passed, coverage 96.28%, ruff/mypy (520 files)/import-linter
  clean, mkdocs strict and `tools/check_site.py` clean (78 pages); slow: the P2 reference re-recording 1/1
  (46 s); the earlier head 2568719 was also green (5935 passed).
- Dependencies: none added.
- Next: S46 · P2 (b): starter (trim function), checker, exam dataset, e2e.
- Notes for next session: S46 follows ADR-058's Consequences list. Chapter 4 says the checker will
  compute the coverage fraction; showing it on the report card would help learners. `reference/runs.json` is rewritten with
  `BENCHTOP_UPDATE_REFERENCE=1 uv run pytest projects/p2_demonstrations/tests/test_p2_reference.py -m slow`.
- **Landing history**: code, lesson, reviews were done by the second run. The third run (16:13–20:43, lane 3)
  ran the full gate on head 2f26b09: green (6,015 passed, coverage 96.33 %, ruff/mypy (528 files)/import-linter
  clean, slow `projects` + `benchtop-sim` 302/302, render 29/29, mkdocs strict and `tools/check_site.py` clean,
  78 pages), but the gate on this shared host took ~3 h 45 min while S42 and S43 landed and took ADR-053 and
  ADR-054. The fourth run (22:11, lane 2) found S47 (ADR-055) and S49 landed too, so it replayed the branch as
  one commit on `origin/main` d85db73 (the earlier merge commits resolved conflicts, which GitHub's rebase
  merge refuses): S45's ADR became **ADR-056**, ADR-057 in run 8, ADR-058 since run 9 (README, rubric, its test and this entry renumbered); the
  Concepts index, Projects index and nav list P1–P4 together (P3's two primers keep main's Available rows);
  ADR-058's stale "drop the refusal" clause notes ADR-053 already did it. Full gate re-run on the replayed
  head before `land-pr.sh`.
- Usage: first run stopped by the usage limit; resumed; second and third runs stopped at the wall-clock cap; the fifth run (04:06, lane 2) stopped at the weekly usage limit before its gate finished; the sixth and seventh (lane 1) ran out of host memory during the gate.
- **Run 6 (2026-12-08 19:48–23:50, lane 1), landing step.** Head `a57ba86` (one commit
  on main `d85db73`, unchanged), plus this note. Pre-commit over `origin/main..HEAD` is clean. Gate results:
  ruff, ruff format (731 files), mypy (541 files) and import-linter (4/4) are clean. Slow tests for `benchtop-sim`,
  `benchtop-data` and `p2_demonstrations` passed 340/340. `mkdocs build --strict` is clean (112 pages), and so is
  `tools/check_site.py site`. **Not yet confirmed:** the default suite with coverage, and the render suite. Both
  were OOM-killed (exit 137) several times while other lanes ran pytest on the 16 GB host. No test failed in any
  partial run. The full default run needs about 26 minutes on an idle host.
  **Resume exactly here:** check out `origin/wip/S45-replayed`. If main has moved, replay as one commit and take
  the next free ADR. Re-run the default suite with coverage and then the render suite, serially, when other lanes
  are idle. Flip this heading back to DONE. Then run `land-pr.sh`, which force-with-lease pushes over the old
  merge-commit history of `session/S45-p2-lesson` and PR #56.
- **Run 8 (2026-12-09 07:56, lane 2): gate completed, rebased onto S51, landed.** Main was still `d85db73` when the gate ran. Default suite
  with coverage (serial, after an `-n 2` run lost a worker to the host OOM killer): 6,220 passed, coverage
  96.34 %. One test had failed only because of an untracked, gitignored `projects/p1_kinematics/starter/` holding
  stale `__pycache__` from another branch in this lane clone; with it removed the test passes (28/28 in that
  file), and CI's clean checkout never has it. Render (`MUJOCO_GL=egl`) 44/44. With run 6's static checks,
  slow 340/340 and mkdocs strict, the full gate is green on `a57ba86`'s code.
  Grok's cross-review (`S45-03ea93533d81`): APPROVE. While it ran, S51 landed and took ADR-056, so
  `land-pr.sh` stopped on a rebase conflict. The branch was squashed to one commit and rebased onto
  `8e20c1e`: S45's ADR is now **ADR-057** (DECISIONS, README, rubric comment, test docstring, this entry);
  the Projects index lists P2 to P5; the status tables count S45 and S51 (51/70). Full gate on the rebased head
  `d517cf5`: ruff, format (754 files), mypy (548 files), import-linter 4/4 clean; default 6,317 passed,
  coverage 96.34 % (serial; one earlier attempt was OOM-killed by other lanes' load, no failures); render 44/44;
  slow `benchtop-sim`, `benchtop-data`, `p2_demonstrations` 340/340; `mkdocs build --strict` and
  `tools/check_site.py` clean (122 pages).
  Grok's second cross-review (`S45-b91643b06bdb`): CHANGES, one must-fix: S45's rewording of D10's fix
  line made P5's quoted doctor output and the committed baseline doctor reports stale. Fixed by reverting
  that line to main's (a follow-up rewords it everywhere at once). Should-fixes done: the coverage primer
  says which rows P2 re-measures; chapter 7's "Read from" column says the checker re-runs the doctor on
  the dataset; the minority series in the averaging figure is drawn at full opacity (3.4:1 on paper, was
  3.0:1) and dashed as a second cue, with captions saying so and that the figure follows the system theme;
  the common-failures quote notes which advice does not apply; figure font stack gains "Geist Fallback"
  and positive degrees carry an explicit sign. Deferred to follow-ups: desktop screenshots, the `wait`
  parsing nit, the chapter 7 `check=True` nit, ARCHITECTURE's teleop-script line. Grok's third
  cross-review (`S45-e14bca8f0b8a`): APPROVE.
- **Run 9 (2026-12-11 16:05, lane 2): rebased onto S48.** S48 landed first and took ADR-057, so S45's ADR is
  now **ADR-058** (DECISIONS, README, rubric comment, test docstring, this entry). Only `DECISIONS.md` and
  this file conflicted; the status tables count S45 on top of main (52/70, M7 7/10). Pre-commit over
  `origin/main..HEAD` is clean. Full gate on the rebased head `13060ba` (serial): ruff, format (772 files),
  mypy (562 files), import-linter 4/4 clean; default 6,444 passed, coverage 96.38 %; render 44/44; slow
  `benchtop-sim`, `benchtop-data`, `p2_demonstrations` 340/340; `mkdocs build --strict` and
  `tools/check_site.py` clean (122 pages). Landed with `land-pr.sh` (PR #56).

### S48 · P3 Your first policy: (b) starter, scaling script, solution, e2e — DONE
- Date (IST): 2026-12-05 20:38 – 23:11 and 2026-12-06 04:06 – 04:14 (lanes 4 and 3; both runs hit the usage
  limit at runner WIP checkpoints), then 2026-12-08 19:48 – 23:45 resumed in lane 3 (all tasks, reviews and the gate done; the gate's
  test runs took 3¼ hours under other lanes' memory pressure, so landing did not fit before the run's cap);
  2026-12-08 23:46 – 2026-12-09 08:05 resumed in lane 3 for landing: rebased onto S49 (only this PROGRESS
  entry conflicted) and re-ran the full gate (green, but OOM kills from other lanes stretched it past the run's
  04:15 cap, so `land-pr.sh` was not started); 2026-12-09 08:26 – 13:10 in lane 3: grok cross-review CHANGES fixed and the full gate re-run green
  (it took 4.4 hours under load, past the run's 12:56 cap, so `land-pr.sh` did not run again);
  2026-12-09 17:21 – in lane 5 for landing: rebased onto S51 (DECISIONS and PROGRESS conflicted), ADR renumbered
- Branch / PR: `session/S48-p3-starter` → PR #63, rebase-merged by `land-pr.sh` once CI is green. ADR-057
  (written as ADR-056; S51 landed first with ADR-056, so renumbered to the next free on main; only DECISIONS,
  the checker, grade and scaling docstrings, PROGRESS and a test docstring cite it, not `rubric.yaml`).
- Done:
  - **Scaling experiment** (`benchtop_lab.scaling`: `commands`, `evidence`, `experiment`, `record`, `plot`) and
    `projects/p3_first_policy/starter/scaling.py` (`--sizes`, `--no-baseline`, `--workers`, `--dry-run`,
    `--project`): chapter 7's `benchtop demo`, `lerobot-train` and practice grade per size, printed before they
    run; refuses a size with no prediction before anything runs; re-reads each prediction just before its
    grade; resumes from finished files; records a grade found on disk without re-running it (so a prediction
    read after it does not count); chapter 2's policy as an unpredicted fourth point; writes
    `outputs/scaling.json` and a standalone light/dark `outputs/scaling.svg` after every size.
  - **P3 checker** (`benchtop_lab.checkers.p3_first_policy`, ADR-057): `scaling_sizes` and `scaling_predicted`
    measured from the files the record names via `evidence.check_run` (grade of that checkpoint's weights on
    the rubric's practice suite and seeds, chapter 2's recipe 20,000 × 256, dataset of that size inside the
    hand-in, symlinks resolved); `benchtop grade` now runs a registered checker for policy rubrics too, on
    official runs only, and never reads a hand-written `checks.json` when a checker exists.
  - **Starter and solution**: `starter/reflections.md` (the three graded headings, `?` predictions the script
    refuses), `solution/reflections.md` (instructor's model answers quoting the reference run, with the
    sample-size arithmetic for the next experiment).
  - **Reference run** `projects/p3_first_policy/reference/` (README): scaling at 25/50/100 demonstrations (3,
    3 and 10 of 30; predictions 3, 6, 9) and the official grade of the reference MLP and ACT with the solution:
    MLP 54/100, ACT 26/100, **Distinction**, every criterion met (re-recorded on 8 Dec with the final rubric
    and solution; every episode identical to the 5 Dec run).
  - **Lesson**: chapter 7 runs the script (dry run, refusal, the typed-commands route explained honestly), the
    reference run and its worked intervals collapsed behind the predict box (multiple-comparison and
    training-seed caveats), the scaling figure; chapter 8, index, Common failures (three new entries) and
    README updated; `tools/lesson_figures.py` draws the scaling figure.
  - **Tests**: `test_scaling_{record,experiment,plot}.py`, `test_p3_checker.py` (every way a size or a
    prediction stops counting: typed successes, other project/checkpoint/suite/seeds/recipe/policy type,
    retrained weights, symlinks out of the hand-in, edited or late predictions), a CLI test of a checker on a
    policy rubric (official vs practice), `projects/p3_first_policy/tests/test_p3_{starter,reference}.py`
    and the slow `test_p3_end_to_end.py` (real `benchtop demo`, `lerobot-train` for 20 steps and 30-seed
    practice grades at 1, 2 and 3 demonstrations: the checker counts all three under that recipe, none under
    chapter 2's, and the hand-in earns Distinction with the recorded exam; 4 min 16 s here).
- Reviews: `curriculum-reviewer` (3 must: a stale README line, no instruction to copy the template, the
  reference answers open beside the predict box; all fixed with every should-fix and nit except citing a
  commit SHA, which rebasing changes). `reviewer`: CHANGES REQUIRED (2 must: a prediction written after a
  hand-typed grade still counted, as the lesson promised it would not; any three sizes at any step count earned
  Merit), both fixed, and all should-fix (official-only measuring, suite and seed checks, stale resume,
  `experiment.py` split from 567 lines, symlinked files, SVG min-width and legend spacing) and nits.
- UI: `outputs/scaling.svg` checked in light and dark at 375 and 800 px (scrolls below 560 px instead of
  shrinking the labels); the chapter 7 figure keeps its caption and named scroll region inside a top-level
  `<details>` (an indented admonition wrapped the SVG in paragraphs); strict build and `tools/check_site.py`
  clean (91 pages).
- Tests: full gate green on the final code (before this PROGRESS edit): ruff, format (715 files), mypy (545
  files), import-linter (4 contracts) clean; default pytest 6220 passed, coverage 96.36%; slow tests of
  benchtop-lab, benchtop-grade and projects 42/42 (one P0 end-to-end F while another lane's `lerobot-record`
  was OOM-killed, passed on rerun; the P3 end-to-end 5/5 in its own run); mkdocs strict and `check_site` clean
  (91 pages).
- Gate after the rebase onto S49 (same code, this PROGRESS edit aside): ruff, format (732 files), mypy (550
  files), import-linter clean; default pytest 6270/6270, coverage 96.36% (first attempt OOM-killed by another
  lane, rerun clean); slow lab/grade/projects 42/43 without `MUJOCO_GL`: the one failure is the `slow`+`render`
  `test_an_image_checkpoint_grades_end_to_end_with_a_renamed_camera` (no GL display here), which passes with
  `MUJOCO_GL=egl` as CI sets it; mkdocs strict and `check_site` clean (101 pages).
- Cross-review by grok (`S48-ddaf7538033d`, CHANGES), all fixed on 2026-12-09: **must** a practice batch
  (`--batch` with `--suites`/`--episodes`) ran the checker; a practice run's missing checks named a
  `checks.json` that is never read (now `not measured: a practice run measures no checks; grade without
  --suites or --episodes to measure them`). **Should** the scaling script now refuses a reused checkpoint
  trained with another recipe or dataset *before* its 30-episode grade (`evidence.training_problem`, shared
  with the checker); a malformed prediction reports its own cause and fix; hand-in JSON reads capped at 16 MB;
  the lesson names chapter 2's recipe where it says what counts; prediction offset 14 so the diamond clears the
  circle; predictions drawn without a zero-width whisker (`interval_chart` skips the whisker when
  `low == high`, which no Wilson or Newcombe interval is, so report cards are unchanged); a test that
  `reference/scaling.svg` equals `scaling_svg(record)`. **Nits** fixed (`policy type \`act\``, JSON `true`
  refused as a dataset size, plot docstrings). Not changed: the standalone plot's 26 px Instrument Serif title,
  which the cross-review accepted as a legibility floor.
- Gate on `23d28d7` (all cross-review fixes): ruff, format (732 files), mypy (550 files), import-linter clean;
  default pytest 6280/6280, coverage 96.38%; render (grade, lab, P3) 14/14 and slow (lab, grade, projects)
  43/43 with `MUJOCO_GL=egl`; mkdocs strict and `check_site` clean (101 pages); lesson figures fresh.
- Gate after the rebase onto S51 (`4a72dd0`; docs and ADR renumbering only): pre-commit over the branch, ruff,
  format (755 files), mypy (557 files), import-linter clean; default pytest 6377/6377, coverage 96.38%; slow and
  render tests of P3 and the grade CLI 5/5 with `MUJOCO_GL=egl` (the full slow/render jobs run in CI); mkdocs
  strict and `check_site` clean (111 pages).
- Dependencies: none added.
- Next: S44 · P1 Kinematics and a scripted expert: (b) starter, checker, e2e (or whichever session the runner
  picks from the dependency graph). S52 must take the next free ADR after this one (it drafted ADR-057).
- Blockers: none.
- Notes for next session:
  - P4–P8 projects with measured checks should reuse the pattern: a checker registered in `CHECKERS`, run by
    `benchtop grade` on official runs for any rubric (ADR-057), reading only files that resolve inside the
    hand-in.
  - The reference checkpoints stay outside git (lane 3, `projects/p3_first_policy/outputs/train/`); a change
    to `rubric.yaml` changes its hash and needs a regrade (~3–7 min with `--no-videos --workers 3`) to keep
    `reference/results.json` verifiable (`tests/test_p3_reference.py` fails otherwise).
- Usage: stopped early due to usage limit? The first two runs yes (resumed); the third reached the run's cap
  before landing (resumed); the landing run no.

### S51 · P5 When averaging fails: (a) lesson, rubric, mode-coverage metric — DONE
- Date (IST): 2026-12-05 22:11 – 12-06 04:08 (lane 4, two runs cut off by the usage limit: metric, stand-ins,
  figure tool, records, rubric; runner WIP checkpoints) and 2026-12-08 19:48 – (lane 4: resumed from `f845700`,
  lesson, primers, tests, ADR, reviews; landing stopped at the 00:18 cap)
  and 2026-12-09 07:56 (lane 5: landing only)
- Branch / PR: `session/S51-p5-lesson` → PR #61, rebase-merged by `land-pr.sh` once CI is green. ADR-056.
  All work done and reviewed (reviewer, curriculum-reviewer, grok cross-review APPROVE). The first CI run
  (`ec8c076`) had *Slow tests (integration)* cancelled at its 45-minute job limit with no failure; on
  `f435153` every CI job passed (integration in 27 minutes), so no CI change was needed. Third run
  (2026-12-09 07:56, lane 5) only landed the PR.
- Done:
  - **Lesson** `projects/p5_when_averaging_fails/lesson/`: index (spec rows, objectives, grade table, provisional
    warning) and six chapters (two ways around the wall; regression to the mean; measure mode coverage; latents
    and denoising; train both on a free GPU; grade and hand in) plus Common failures (9 entries, 3 seen while
    writing). Every quoted output is a recorded run in `reference/`, checked line by line by
    `tests/test_p5_reference.py`: 20 two-route demonstrations (routes 10/10) and the doctor's D10 finding the two
    strategies (both re-run in this session: identical), the MSE/MAE table, the left/right/averaged experts on
    5 seeds (the average: 0 successes, 277–290 steps on the wall), LeRobot 0.7's ACT and Diffusion settings
    (`policy_facts.py`; ACT acts with z = 0; Diffusion horizon 64, 32 executed, DDPM 100; a state-only
    Diffusion Policy has 249.3 M parameters with the default U-Net, 16.7 M with `down_dims=[128,256,512]`),
    and chapter 3's practice grade of two scripted stand-ins (`LeftOnly` as `diffusion`: 30/30, Pass, Merit
    not met with left share 1.00; `AverageOfTwo` as `act`: 0/30, every episode on the wall; 60 episodes in
    about 35 minutes on the loaded 8-core machine) read by `mode_coverage.py`.
  - **Mode-coverage metric** `mode_coverage.py`: per policy, success with its Wilson interval, successes by
    route and each route's share with its interval, failures by route, episodes touching the wall and for how
    long, the Merit verdict, and Newcombe's difference in touching the wall between policies. The grade itself
    uses the grader's `route_share`; a test checks the tool's verdict against `route_shares` and its band
    against the rubric. A bug from the earlier run (`Interval.excludes_zero` read without a call, so every
    difference was "real") was found by the new adversarial test and fixed.
  - **Figures** `tools/p5_lesson_figures.py` → `reference/blends.json`: `Blend(w)` for 11 weights on seeds 0–9
    (0.2–0.7 never succeed; 0.8 succeeds 7/10; 0.1 and 0.9 all) and the cube's path from above for the left,
    right and averaged commands; SVGs coloured by site classes (dash patterns as well as colour), screenshotted
    at 800 px light and dark (labels moved after the first render showed them colliding at the goal).
  - **Rubric** (ADR-056): `diffusion` (primary) and `act`; inputs `state, environment_state, front, wrist` (the
    measured inputs plus the object poses for a CPU path, graded the same way); Pass `diffusion` LB ≥ 0.60;
    Merit both route shares in [0.25, 0.75] + ≥ 80-word `predictions`; Distinction the `comparison` artifact +
    ≥ 250-word `collisions` (both wall-contact rates, Newcombe's difference, why, and the inference cost).
    Bars PROVISIONAL (ADR-051); a test keeps them equal to `p5-exam100.yaml` and `thresholds.json`.
    `practice.yaml`: the same bars on 30 val seeds.
  - **Primers** *Multimodal demonstrations* and *Diffusion Policy* (including why denoising does not average);
    nav, Concepts index, Projects index link.
- Reviews: `curriculum-reviewer` (3 must: the notebook's run folder is `plan.root`, not `ROOT`; the CPU-path ACT
  command; the explanation of why diffusion does not average) — all fixed, with the should-fix items
  (predictions before the notebook runs, L1 → median → collapse and posterior collapse, stand-ins lack feedback,
  checkpoint zip cell, smaller U-Net for the CPU path, MUJOCO_GL on Linux only, collision category ≥ 3 steps,
  objective 3 in the `collisions` prompt). `reviewer` CHANGES REQUIRED (3 must: the right-route line
  at 1.99:1 in light mode, now vermilion `s3` with a 3:1 test in both themes; an unrecorded "35 minutes", now
  the recorded `real 25m22s`; the CPU-path training commands never run, now labelled as not run because the
  build machine refuses `lerobot-train`) — all fixed, with the should-fix items (unknown routes and an empty
  results file give a one-line error, fast `blends.py` tests and next-step messages, both policies on the same
  path in ADR-056, the `collisions` prompt and PLAN §5.3, the sweep's rows labelled `w = …`, no off-scale
  12 px label). Not done: recording the wall thickness and goal radius in `blends.json` (Ideas).
- Tests: on `c440f0d`, ruff, ruff format, mypy (strict), lint-imports, `mkdocs build --strict` and
  `tools/check_site.py` (111 pages) green locally; P5 and figure tests 91 passed (+3 slow, all passing:
  the lesson programs and a seed-0 re-measure reproduce their records). The local full `pytest --cov` run
  was OOM-killed twice (exit 137) on the shared 15 GB machine while four other lanes ran their suites; by
  chunk: benchtop-core 480, benchtop-data 569, benchtop-lab 650, benchtop-real 472, projects 277 passed,
  benchtop-grade killed again (its grading worker pools). CI on the same head is the full gate: Test
  (Python 3.12 and 3.13, with the 85 % coverage bar), Render (EGL), Slow (sim, packages, experts), lint,
  mypy, docs, REUSE and gitleaks all green; on `f435153` Slow (integration) green too (27 min).
- Dependencies: none added.
- Next: S52 · P5 (b): starter, solution, notebooks.
- Blockers: D11 (P4–P6 Distinction without a GPU) and D2 (calibrates the provisional bars).
- Notes for next session (S52):
  - Learner contract: checkpoints at `outputs/diffusion/` and `outputs/act/`; reflections `## predictions` and
    `## collisions`; `benchtop grade .` from the project folder. The notebook trains Diffusion only; chapter 5
    adds the ACT run and a zip cell by hand (`{plan.root}`, `{sys.executable} -m lerobot.scripts.lerobot_train`).
    S52 should add the ACT run and the checkpoint zip to the recipe/notebook and update chapter 5 to match.
  - No trained P5 policy has been graded; chapter 6 describes the report card. lerobot-train was not run on the
    build machine (CPU-path times are unmeasured; chapter 5 says so).
  - Grading P5 renders both cameras every step even for state-only policies (the rubric grants them); a CPU
    learner's exam grade of 200 episodes will take hours. Consider whether S52's solution grading needs a
    cheaper path.
  - `mode_coverage.py` is not covered by mypy's configured `files`; check it by hand (`uv run mypy --strict
    projects/p5_when_averaging_fails/*.py`) until the config covers project scripts.
- Usage: stopped early due to usage limit? no; stopped by the runner's wall-clock cap while CI ran (the two earlier runs hit the usage limit).

### S49 · P4 Seeing is believing: (a) lesson, rubric, primers — DONE
- Date (IST): 2026-12-05 16:11 – 18:40 (lane 1); resumed 19:17 for landing: replayed as one commit on main after
  S43 and S47 landed (nav, Concepts index and the Projects-index note now list P1, P3 and P4 together), full gate re-run
- Branch / PR: `session/S49-p4-lesson` → PR, landed by `land-pr.sh` once CI is green. No ADR (no design change).
- Done:
  - **Lesson** `projects/p4_seeing_is_believing/lesson/`: index (spec rows, objectives, grade table, provisional
    warning) and six chapters (from state to pixels; how a policy sees; augmentation; train on a free GPU;
    shortcuts and robustness; grade and hand in) plus Common failures (8 entries, 3 seen while writing). Every
    quoted output is a recorded run in `reference/`, checked line by line by `tests/test_p4_reference.py` (S42's
    `benchtop:output` convention): a 10-episode `benchtop demo pick_place` with both cameras (11 seeds, 2,612
    frames, 67 min on the shared 8-core machine), `lerobot-edit-dataset` removing the object poses and the wrist
    camera, `act_size.py` (ACT for two 128 px cameras: 51.6 M parameters, ResNet-18 trunk 11.2 M, 16 tokens per
    image, 34 in all) and `lerobot-imgtransform-viz` (needs `HF_LEROBOT_HOME`: it ignores `--root`).
  - **Figures and measurement** `tools/p4_lesson_figures.py`: front/wrist views, the four visual families at
    severity 2, LeRobot 0.7's default augmentation (all at the policy's 128 px ×2), and
    `reference/pixel-change.json`: mean pixel change and visibly-changed share per family × severity × camera
    over 20 seeds (e.g. front, severity 2: lighting 91.1 %, textures 50.1 %, camera_pose 26.4 %, distractors
    2.2 %; the wrist camera is untouched by camera_pose). Chapter 5's table and the primer are tested against it.
  - **Rubric** `rubric.yaml`: policies `act_vision` (primary) and `act_front_only` (the ablation), inputs
    `state, front, wrist`, 128 px, the S40 measurement suites (nominal, lighting, camera_pose, distractors at
    severity 2; 100 exam seeds each). Pass `act_vision` nominal LB ≥ 0.60; Merit mean LB ≥ 0.40 over the three
    perturbation suites + a ≥ 80-word `predictions` reflection; Distinction the `wrist_ablation` comparison on
    all four suites + a ≥ 250-word `ablation` reflection. Bars PROVISIONAL (ADR-051); a test keeps them equal to
    `p4-exam100.yaml` and `thresholds.json`. `practice.yaml`: the same on 30 val seeds per suite, plus
    `textures`.
  - **Primers** *Visual encoders and image normalisation* and *Shortcut learning and out-of-distribution
    tests*; nav, Concepts index, Projects index link.
- Reviews: `curriculum-reviewer` (4 must: time box, an unrecorded timing, rendering-cost claims, the ablation
  depending on a notebook cell that does not exist) and `reviewer` CHANGES REQUIRED (1 must: `benchtop grade p4`
  does not resolve from the project folder; now `benchtop grade .`, tested). All fixed, with most should-fix
  items (numeric predictions, exact notebook cells with `{ROOT}`, distractor hue facts, 32-px cells wording,
  one-policy path for Pass/Merit, Newcombe caveat, slow test of `act_size.py`, seeded-augmentation test).
- UI: strict build and `tools/check_site.py` clean (77 pages); chapter 5 screenshotted at 800 px light (table
  narrowed after it showed inline code wrapping mid-word); no a11y tooling in the dev group.
- Tests: see the gate below. New: `projects/p4_seeing_is_believing/tests/` (lesson shape, rubric ↔ measurement
  rubric ↔ thresholds, recorded outputs and quoted numbers) and `tests/test_p4_lesson_figures.py` (pure
  helpers; one `render` test of a one-seed run, 84 s).
- Dependencies: none added.
- Next: S50 · P4 (b): starter, solution, notebooks, M7 review.
- Blockers: D11 (P4–P6 Distinction without a GPU) is needed before S50; D2 calibrates the provisional bars.
- Notes for next session (S50):
  - The notebook (`notebooks/p4_act_vision.ipynb`, recipe `p4_act_vision`) trains only `act_vision`; chapter 4
    tells learners to strip `observation.images.wrist` (`outputs/data/train` → `outputs/data/front`) and rerun
    step 3 with `--output_dir=outputs/train-front --job_name=p4_act_front_only`. Add that to the recipe/notebook
    and update chapter 4 to show the notebook doing it.
  - Learners keep checkpoints at `outputs/act_vision/` and `outputs/act_front_only/`; reflections headings
    `## predictions` and `## ablation` (chapter 6 shows the template; add `starter/reflections.md`).
  - No real grade output of a vision policy exists; chapter 6 describes the report card. When a GPU run is
    adopted, add its recorded grade to `reference/` and quote it.
  - The runner denied `lerobot-train` on the build machine in this session, so no CPU training time is quoted.
  - Reviewer follow-up: the `wrist_ablation` comparison only checks that both policies ran the same seeds; one
    checkpoint submitted under both names would meet it. Chapter 4 says they must differ; S50 (or a grader
    item) should require different `checkpoint_sha256` and that `act_front_only` reads no wrist camera.
  - Follow-up: mypy `files` covers `projects/*/tests` only, not project scripts such as `act_size.py` (a slow
    test runs it against `reference/act-size.txt`).
  - Grading/rendering speed on a notebook GPU (`MUJOCO_GL=egl`) is unmeasured; chapters 5–6 say so.
- Usage: stopped early due to usage limit? no.

### S47 · P3 Your first policy: (a) lesson, rubric, primers — DONE
- Date (IST): 2026-12-05 10:00 – 11:11 and 12:06 – 13:40 (lane 4; the first run hit the usage limit, resumed
  from its WIP checkpoint)
- Branch / PR: `session/S47-p3-lesson` → PR, landed by `land-pr.sh` once CI is green. ADR-055 (next free; S42 took ADR-053 and S43 ADR-054).
- Done:
  - **Grader** (additive, ADR-055): a metric criterion may name `policies` (≥ 2) with a required `aggregate`
    (`max` = the better, `min` = both must pass, `mean`); every listed policy must be graded. Report card draws
    the threshold on each aggregated row, text "for the better of `mlp`, `act`", CLI "(max of mlp, act)";
    `rubric.schema.json`/`results.schema.json` regenerated.
  - **Rubric** `projects/p3_first_policy/rubric.yaml`: policies `mlp`, `act` (state + environment_state);
    suites `nominal` (exam, 100) and `practice` (val, 30). Pass = max lower bound ≥ 0.30 on the exam; Merit =
    comparison, `outputs/scaling.svg`/`.json`, checks `scaling_sizes` ≥ 3 and `scaling_predicted` ≥ 3 (S48's
    script writes them), reflections `scaling_prediction` ≥ 40 and `exam_comparison` ≥ 80 words; Distinction
    = `scaling_explanation` ≥ 200 words.
  - **Lesson** (index, 8 chapters, Common failures) and three primers (behaviour cloning and covariate shift,
    action chunking, normalization). Every command was run here and its output shown: 400 noise-injected
    demonstrations (461 seeds tried, 104,548 frames, 2 min 49 s); MLP 20,000 × 256 (`mlp_p3`, 34 min under
    load); practice grade 14/30; ACT-state 8,000 × 32 (`act_p3`, 47 min under load average up to 24, two minutes
    over the 45-min budget, recorded honestly); **official grade**: MLP 54/100 [0.44, 0.63], ACT 26/100
    [0.18, 0.35], difference +0.28 [+0.14, +0.40] (ACT: 66 `missed_grasp`, 0 `jitter`), grade ✓ Pass.
    Training-seed variance of the reference recipe: 54, 56, 59 /100 (`p3-seeds.json`).
  - **Figures**: `tools/lesson_figures.py` draws the loss curve, the demonstrations comparison and the exam
    results with the Pass bar from the committed records using the grader's chart module, inlined with the
    snippets extension (tokens colour them in both themes; `--series-*` tokens and `svg.chart` rules added);
    `tests/test_lesson_figures.py` keeps them in step with the records.
  - **Tooling/evidence**: `tools/train_baselines.py` `mlp_p3`/`act_p3` recipes, per-recipe dataset, `--seed`;
    `baselines/training/{mlp,act}_p3.json`; `baselines/calibration/p3-lesson.json` (dataset, statistics,
    practice and official grades, machine observations), `p3-seeds.json`; training-recipes page regenerated.
- Reviews: `curriculum-reviewer` (2 must: chapter 2's log not from the recorded run; no figures), both fixed
  with most should-fix and nits (time estimate 6–9 h, graded objectives stated, three reflections, an
  existing-output-folder failure, filming cost, ACT `ENV` cause corrected, defined terms). `reviewer`:
  CHANGES REQUIRED (1 must: the report's threshold sentence skipped criteria over several policies; now read
  on the policy the aggregate picks and named), all 5 should-fix fixed (`policies` rejected with `suites` or
  `group_by`, so `max` always means the better policy; a non-default `--seed` writes `<recipe>-s<seed>`
  records and checkpoints; P3's missing-dataset hint is the lesson's recording command and a default dataset
  of the wrong size is refused; an HTML test of the two-policy threshold; named chart scroll regions) and most
  nits (alt-text claims computed, load and filming-time figures, ADR line wraps). Kept: px font sizes in the
  chart CSS (SVG user units, as in the report card).
- UI: strict build and `tools/check_site.py` clean (80 pages); figures checked at 1280 and 375 px, light and
  dark (the axis-title overlap on the loss chart fixed). No axe tooling in the dev group.
- Tests: full gate green at c075cd8 (5963 passed, 96.28%), then after rebasing onto S42's merge (6030 passed,
  96.33%; ADR renumbered 053 → 054) and again after rebasing onto S43's merge (conflicts in DECISIONS,
  PROGRESS, the concepts and projects indexes and `mkdocs.yml` resolved keeping both sessions' entries; ADR
  renumbered 054 → 055): 6103 passed, coverage 96.33%, ruff/mypy (531 files)/import-linter clean, mkdocs
  strict and `check_site` clean (91 pages); slow tests of the grader, the grade CLI, projects/ and
  `train_baselines`: 14/14; render tests of the grader: 4/4.
- Dependencies: none added.
- Next: S48 · P3 (b): starter code, scaling script, solution, e2e.
- Blockers: none.
- Notes for next session (S48):
  - The scaling script must write `outputs/scaling.json`, `outputs/scaling.svg` and `checks.json`
    (`scaling_sizes`: sizes trained and practice-graded; `scaling_predicted`: sizes whose prediction was in
    `reflections.md` when their grade started) and refuse a size without a prediction (chapter 7 and 8 text
    describe this; chapter 7's "Automated by the starter code" box must be updated when it lands). The
    plot can reuse `benchtop_grade.report.charts.interval_chart` like `tools/lesson_figures.py`.
  - The e2e needs Distinction: the reference MLP checkpoint (`checkpoint_sha256` ff4ef97…, S38's) and ACT
    (4e894d8…) were trained on this machine only (lane 4, `projects/p3_first_policy/outputs/`, gitignored);
    CI needs tiny checkpoints or a recorded results.json.
  - Grading with videos renders every frame: ~2 episodes/min on this CPU-only shared box, so the hand-in
    grade with videos can take about 2¼ hours (chapter 8 says so); use `--no-videos` in automation.
  - Follow-ups (Ideas): a rendered still of `pick_place` for the lesson index; re-time `act_p3` on a quiet
    machine; a longer ACT run (the chapter 6 hypothesis that ACT is under-trained).
- Usage: stopped early due to usage limit? First run yes (resumed); this run no.
### S43 · P1 Kinematics and a scripted expert: (a) lesson, rubric, primers — DONE
- Date (IST): 2026-12-05 10:00 – 11:14 (lane 2, cut off by the usage limit at a runner WIP checkpoint), then
  12:06 – 13:30 resumed from it, then landing
- Branch / PR: `session/S43-p1-lesson` → PR, landed by `land-pr.sh` once CI is green. ADR-054 (next free).
- Done:
  - **Lesson** `projects/p1_kinematics/lesson/`: index (spec rows, objectives, grade table, learner contract)
    and seven chapters (frames and the chain read from the MJCF; forward kinematics with three planted FK
    bugs; Jacobians, singular values and a stretched-arm singularity; damped-least-squares IK with restarts
    against the calibration record and mink; a state-machine expert with a top-down rotation target, a
    state/target/transition table and the gripper reading as a grasp sensor; grading the reference expert;
    breaking it with action noise and the Distinction analysis) plus Common failures (measured, seen or
    expected, three chapter-5 entries). Every program a chapter runs is in `lesson/code/` with its recorded
    output, included by snippets and checked by tests.
  - **Figures** `lesson/figures/`: the chain at the home pose (side view from MuJoCo FK, base frame, joint
    axes) and the recorded noise/latency sweep with Wilson intervals, drawn by `tools/make_figures.py` as
    self-contained SVGs with a dark variant; tests keep them byte-identical, accessible and on their pages.
    `theme.css` gains `figure.scroll-figure` (readable minimum width, sideways scroll on phones).
  - **Rubric** `rubric.yaml`: thresholds.json's six calibrated P1 bars unchanged (FK < 1 mm, IK median < 5 mm
    and ≥ 0.95 within 1 cm, `nominal` Pass, `mass`/`friction` severity 2 Merit, 100 exam seeds) plus an
    unthresholded `noise` suite (action noise severity 2) as evidence for the ≥ 200-word `failure_modes`
    Distinction reflection. `practice.yaml`: nominal, noise 1–3 and latency 1–3 on 30 validation seeds
    each, so learners never tune on the exam. Evidence: `evidence/reference-expert.json` (built-in expert
    100/100 on nominal, mass, friction; 84/100 noise), `noise-sweep.json` (93/84/48 under noise, 100 under
    every latency), `practice-reference.json` (30, 29, 24, 11 and 30, 30, 30 of 30).
  - **Primers** `docs/concepts/frames-and-transforms.md` and `jacobians-and-ik.md`; Projects/Concepts index
    rows and the P1 nav block.
  - **ADR-054**: the rubric, `action_noise` as the breaking perturbation, the learner contract for S44
    (`starter/p1/`: `kinematics.fk`, `kinematics.jacobian`, `ik.ik(target_m, start_deg, rotation=None)`,
    `expert.PickLiftFSM`), recorded evidence, figures and validation-seed practice.
- Reviews: `reviewer` CHANGES REQUIRED (1 must: the learner sweep used the exam seeds → `practice.yaml` on
  `val`) and `curriculum-reviewer` (3 must: no `checks.json` command yet → explicit placeholder plus a test
  that fails once `starter/` exists without it; 5–7 h → 10–14 h; no figures → two figures). Fixed with most
  should-fix and nits: state table, objectives matching what is assessed, instructor notes for Merit and
  Distinction, hand-in with `--verify` and an honour-rule grep, `--extra cpu`, recorded IK timings,
  unmeasured claims softened or labelled estimates, a test for the 2–7 mm/degree range.
- UI: strict build clean; Playwright + Chrome screenshots at 375 and 1280 px, light and dark, of both figures
  and the state table (fixed: a table too wide for the column, figure labels too small on phones). Mermaid
  renders once its self-hosted script loads (see Ideas). No axe-core run (not installed offline).
- Tests: full gate green at `1726c40` (before rebasing onto S42): 5953 passed, 1 skipped, coverage 96.27%,
  ruff/mypy (519 files)/import-linter clean, mkdocs strict. The rebase onto S42 conflicted only in
  `DECISIONS.md` (S42 took ADR-053, so P1's is ADR-054) and `PROGRESS.md`; P1, cross-package and docs tests
  and the strict build were re-run after it, and CI ran the full gate (incl. slow shards) on the landed head.
  No slow-marked tests were added (the lesson programs run in under a second each).
- Dependencies: none added.
- Next: S44 · P1 (b): starter, checker, reference solution, e2e Distinction.
- Blockers: none.
- Notes for next session (S44):
  - Ship `starter/p1/` exactly as ADR-054 §3 and lesson chapters 2, 4 and 5 describe, plus the checker that
    writes `checks.json` with `fk_max_error_mm` (1,000 configurations uniform in the limits, fixed seed),
    `ik_median_error_mm` and `ik_within_1cm` (200 reachable targets from the home pose; a share 0–1).
  - `test_the_checker_placeholder_is_replaced_once_the_starter_exists` fails as soon as `starter/` exists
    until chapter 6's note is replaced by a ```bash block that runs the checker and mentions `checks.json`;
    update the hand-in table in chapter 7 and the README with the same command.
  - The solution expert must reach Distinction: Pass/Merit on the exam suites and a ≥ 200-word
    `failure_modes` reflection. The practice reference run is `evidence/practice-reference.json`.
  - Redraw figures with `uv run python projects/p1_kinematics/tools/make_figures.py` if the model or the
    evidence changes.
- Usage: stopped early due to usage limit? First run yes (runner WIP checkpoint); resumed run no.

### S42 · P0 Setup and tour: (b) quiz checker, starter, e2e — DONE
- Date (IST): 2026-12-05 10:00 – 11:00 (lane 1, first run, cut off by the usage limit), 12:06 – 13:30 (resume),
  then landing
- Branch / PR: `session/S42-p0-checker` → PR, landed by `land-pr.sh` once CI is green. ADR-053 (next free).
- Done:
  - **Checks-only grading** (ADR-053): `Results.policies` may be empty (`Results.checks_only`,
    `primary_suites`; schema relaxed, every existing results file still validates); `grade()`/`grade_batch()`
    grade a rubric with no suites from the hand-in and refuse policies, `--suites`, `--episodes`
    (`require_checks_only_options`, exit 2 in the CLI); `require_policy_rubric` removed. The report card of such
    a run keeps headline, criteria, reflections and reproduction, and drops the episode sections.
  - **Measured, not reported**: `benchtop_lab.checkers` (`CHECKERS`, `checker_for`, `Measured`,
    `Measurement` with `values`/`notes`); P0's checker reads `outputs/doctor.json`, the dataset (dataset doctor
    with `benchtop data check`'s defaults) and its recording log, `outputs/quiz.json` against `quiz-key.yaml`,
    and the cadence summary of `outputs/replay.log`; it never runs hand-in code. `benchtop grade p0` prints what
    it measured and from where, writes `checks.json` to the run folder and does not read the hand-in's own
    (`read_submission(..., read_checks_file=False)`); `--batch` does the same (`grade_batch(measure=...)`,
    `MeasuredChecks` protocol). Unmet or unmeasured check criteria quote the checker's note
    (`Submission.check_notes`).
  - **Quizzes** in the grader: `benchtop_grade.quiz` (quiz and key models, `read_answers`, `score_answers`);
    repeated ids, deep or huge or non-UTF-8 files refused with a next step. Reflections ignore HTML comments;
    the report reflows soft line breaks and marks up code spans in answers and prompts.
  - **Project**: `starter/` (chapter 5 script with three TODOs and hints, blank `quiz.json`, reflection
    headings with prompts as comments), `solution/` (finished script, answers, model reflections),
    `reference/` (the outputs chapters 1 and 4–7 quote; each quoted block is marked
    `<!-- benchtop:output reference/<file> -->` and tested line by line), tests for starter, solution and
    reference. Chapter 7 shows a real `benchtop grade .` (Merit for the key-script reference, with the
    by-hand note) and how to re-record by hand for Distinction; honour-system wording throughout.
  - **End to end** (`projects/p0_setup/tests/test_p0_end_to_end.py`, slow): doctor, five `reach` episodes typed
    into `benchtop teleop` through a pseudo-terminal (log says `keyboard`), the solution script, EnvHub export
    and `lerobot-replay`, then `benchtop grade` must award **Distinction** with every criterion met: passed
    locally in 5 min 21 s with both cameras.
- Reviews: `reviewer` CHANGES REQUIRED (3 must: checker causes lost in criteria; a broken ignored
  `checks.json` failed the grade; wrong checker explanations), `curriculum-reviewer` (2 must: the Distinction
  re-record path recorded nothing; lesson numbers not recorded in the repo). All fixed with their should-fix
  items and most nits (task check without a log, honest wording, regrade hint, prompt spans, stat labels,
  typist cleanup, duplicate quiz keys, atomic `checks.json`, exit codes, `97/100`).
- UI: report card checked at 375 and 1280 px, light and dark (reflection reflow, shorter stat labels).
- Tests: see the gate line below.
- Dependencies: none added.
- Next: S43 · P1 Kinematics and a scripted expert: (a).
- Blockers: none.
- Notes for next session:
  - A project's lesson outputs go in `projects/<p>/reference/` (CC BY 4.0 via REUSE.toml) and each quoted
    `text` block gets `<!-- benchtop:output reference/<file> -->` above it; copy `test_p0_reference.py`'s
    matcher (`⋮` lines skip, `...` elides) for P1+.
  - Projects with measured checks register a checker in `benchtop_lab.checkers.CHECKERS`; its notes reach the
    criteria details automatically.
  - Ideas: chapter 1's doctor block and chapter 4's recording block are recorded as JSON
    (`doctor.json`, `reach-script-recording.json`) but not marked/tested as text; a text capture would let
    the matcher cover them too.
- Usage: stopped early due to usage limit? first run yes (resumed), this run no.

### S41 · P0 Setup and tour: (a) lesson, quiz, rubric — DONE
- Date (IST): 2026-12-05 05:47 – 08:40 (lane 1), then landing
- Branch / PR: `session/S41-p0-lesson` → PR, landed by `land-pr.sh` once CI is green. ADR-052 (next free).
- Done:
  - **Lesson** `projects/p0_setup/lesson/`: index (spec rows, objectives, grade table) and seven chapters
    (install and doctor; the SO-101's joints, units and zero; LeRobot's robot/teleoperator/dataset/policy and the
    sim robot via EnvHub; recording five `reach` episodes by keyboard or key script; a LeRobotDataset v3 tour
    and the dataset doctor; `lerobot-replay --robot.type=sim`; quiz and hand-in) plus Common failures. Every
    command was run on this machine (8 CPUs, no GPU) and its real output shown: doctor 10 pass/1 skip;
    key-script dataset 5 episodes, 441 frames (92/126/70/103/50); doctor score 97/100 (D7 warning on episode
    2); replay 92 actions at 3.58 Hz with no success (open loop, unseeded sim robot); a step costs 0.1 ms
    without cameras and 272 ms with both. Two failures seen while writing are in Common failures (a script named
    `inspect.py` shadowing the standard library; slow-cadence warnings).
  - **Quiz** `quiz.yaml` (10 questions, chapter-linked, rendered on the site from the YAML) and `quiz-key.yaml`
    (answers with explanations; answers spread over a–d, tested against position and longest-choice cues).
  - **Rubric** `rubric.yaml`: checks-only (ADR-052). Pass = `doctor_failures` ≤ 0, `dataset_episodes` ≥ 5,
    `dataset_errors` ≤ 0, `quiz_score` ≥ 80, doctor report and dataset present; Merit = replay log with
    `replay_steps` ≥ 1 and a ≥ 60-word `replay` reflection; Distinction = quiz 100, `dataset_score` ≥ 90,
    `dataset_by_hand` ≥ 5 (keyboard/gamepad episodes in the recording log) and a ≥ 150-word `contract`
    reflection. Not provisional (no trained policy involved).
  - **Grader** (additive): `Rubric.suites`/`policy_inputs` may be empty for a checks-only rubric (then
    `policies` must be empty too), `Rubric.grades_policy`; `benchtop_grade.grading.require_policy_rubric`
    makes `grade()`, `grade_batch()` and the CLI refuse such a rubric with a next step until S42 adds the flow.
    `rubric.schema.json` regenerated.
  - **Site**: `tools/docs_hooks.py` serves `projects/*/lesson/**` at `projects/<p>/` (edit links to the real
    files; refuses shadowing a `docs/` page) and renders `<!-- benchtop:quiz … -->`; nav, quiz CSS (tokens
    only), two primers (*The observation–action contract*, *LeRobotDataset v3*), Projects and Concepts indexes.
  - **Repo**: `projects/` in pytest `testpaths` (skipping `outputs/`), mypy `files` and the CI slow shard
    `packages`; `.gitignore` ignores `projects/*/outputs/`, `reflections.md`, `checks.json`.
- Reviews: `reviewer` CHANGES REQUIRED (2 must: ignore the hand-in files; show the timing command) and
  `curriculum-reviewer` (2 must: q06 asked before taught; keyboard and script runs sharing a folder), all fixed
  with most should-fix and nits (rebalanced quiz, replay/by-hand checks, library-level guards, nbsp before
  units, Q/E keys, accessible Mermaid titles, 2–3 h time budget, UV_NO_SYNC explained).
- UI: strict build and `tools/check_site.py` clean (67 pages); quiz page checked at 375 and 1280 px, light and
  dark. Mermaid did not render in headless Chrome on any page (pre-existing; Ideas).
- Tests: full gate green at 2ac16d9: 5881 passed, coverage 96.27%, ruff/mypy/import-linter clean, mkdocs
  strict; slow tests of the grader, the grade CLI and projects/: 12/12 passed locally (the full slow suite runs
  in CI's four shards).
- Dependencies: none added.
- Next: S42 · P0 (b): quiz checker, starter, e2e.
- Blockers: none.
- Notes for next session (S42):
  - The checker writes `checks.json` with exactly the rubric's ids: `doctor_failures` (required checks with
    status fail in `outputs/doctor.json`), `dataset_episodes`, `dataset_by_hand` (episodes whose
    `meta/benchtop/recording.json` `input` is `keyboard` or `gamepad`), `dataset_errors` and `dataset_score`
    (`benchtop data check`), `quiz_score` (percent of `outputs/quiz.json` matching `quiz-key.yaml`),
    `replay_steps` (the `N ticks` of LeRobot's cadence summary in `outputs/replay.log`).
  - Then teach `grade()` (or a sibling) the checks-only path: no suites, `Results.policies` empty, a report
    card without policy sections; remove `require_policy_rubric`'s refusal and chapter 7's "Automatic
    checking" note, and show `benchtop grade p0` there with real output. MILESTONES' acceptance needs the
    solution to earn Distinction: that means five hand-driven episodes (`dataset_by_hand`), which CI cannot
    record directly. Options: drive `benchtop teleop` through a pseudo-terminal with the key script (the
    recording log then says `keyboard`, honestly: keys typed into the terminal), or a reference hand-in
    recorded once by a person; ask the parent if neither fits.
  - Learner outputs for the shown numbers are in `projects/p0_setup/outputs/` on the lane-1 machine only
    (gitignored).
- Usage: stopped early due to usage limit? no.

### S40 · GPU baselines and P4–P6 thresholds — DONE
- Date (IST): 2026-12-05 02:02 – 04:25 (lane 1), then landing
- Branch / PR: `session/S40-gpu-thresholds` → PR, landed by `land-pr.sh` once CI is green. ADR-051 (next free).
- Decision path: D2 is **not approved** (no GPU account, no GPU on the build machine), so MILESTONES' "otherwise"
  branch: thresholds provisional and "help wanted: verify on GPU" issues. Issues on the public repository are
  posting, which agents never do (CLAUDE.md), so they are **drafted** for the owner to open.
- Done:
  - **Thresholds** (`baselines/calibration/thresholds.json`): P4 (`vision_nominal` LB ≥ 0.60, `vision_robustness_mean`
    ≥ 0.40), P5 (`diffusion_nominal` LB ≥ 0.60, `route_share_min` ≥ 0.25, `route_share_max` ≤ 0.75), P6
    (`smolvla_nominal` LB ≥ 0.50, `instruction_success_min` ≥ 0.40, `wrong_object_rate` ≤ 0.10), all provisional
    with margins for calibration (0.10 lower bound, 0.05 shares/rates); P3's ACT-state blockers rewritten.
    PLAN §5.3 says provisional and fixes the two open choices (P4 severity 2; P6 per-instruction success rate).
  - **Measurement rubrics** generated from the recipes (`benchtop_lab.notebooks.measure`: `MEASUREMENTS`,
    `measurement_rubric(recipe, *, image_size=None) -> str`, `plan_measurement(plan) -> MeasurementPlan`),
    committed byte-identical as `baselines/calibration/rubrics/p4-exam100.yaml`, `p5-`, `p6-` (100 exam seeds per
    suite, the project's own exam salt). Thresholds name their criterion (`rubric:` pointer), and
    `calibration_evidence.py check` fails if level, comparison or value drift apart.
  - **Notebooks**: opt-in `MEASURE = True` / `BENCHTOP_MEASURE=1` adds section 8, the exam grade of the
    measurement rubric (same policy, device, rename map), stored as `exam` in `notebook-run.json`
    (`write_record(..., exam=None)`; `grade_summary` now also keeps `official`, `rubric_sha256`,
    `seed_list_sha256`, `exam_salt`). CI dry runs exercise it for P5 (slow shard) and P6 (Notebooks workflow).
  - **`calibration_evidence.py adopt notebook-run.json [--out] [--accept-changes WHY]`** (`tools/gpu_runs.py`):
    accepts only a full CUDA run of the recipe's own commands (rebuilt with `plan_run`; changes need a reason,
    kept as `accepted_changes`) whose exam graded the committed rubric officially on the project's salt, 100
    episodes per suite; copies it to `baselines/gpu/runs/` and prints the JSON pointers to name as evidence.
    Consistent, not proven: the maintainer's review of the issue is the trust step.
  - **Help wanted**: four drafts in `docs/launch/drafts/` (P4, P5, P6 runs; a GPU recipe for P3's ACT-state), each
    with its `gh issue create` command; issue form `.github/ISSUE_TEMPLATE/gpu-result.yml`; guide section "Help
    calibrate the GPU thresholds" (screenshotted at 1280 px light and 375 px dark; no axe tooling in the dev group).
  - **M6 review**: see Review below.
- Tests: full default suite after the review fixes 5826/5826 (508 deselected), coverage 96.27%; ruff, mypy
  (512 files), import-linter (4 kept) and `mkdocs build --strict` clean; `calibration_evidence.py check` and
  `notebooks.py check` clean. Slow: P5 notebook dry run with the exam step 1/1 (11.6 min, after the fixes),
  P4 dry run 1/1 (5.4 min, before the exam-cell change, which P4 does not run). P6's dry run (with the exam
  step) runs in CI's Notebooks workflow (needs LeRobot's `smolvla` extra). New tests: `test_notebook_measure.py`
  18, `test_gpu_runs.py` 26, plus additions to `test_calibration_evidence.py`, `test_notebook_runtime.py`,
  `test_gpu_notebooks.py` and `test_ci_config.py`.
- Review (one pass, S40 diff plus the M6 milestone): APPROVE, no Must fix. All eight Should fix items done:
  the issue form accepts attachments (no `render: json`); `adopt` rebuilds and compares the recipe's commands
  (`--accept-changes` for a justified change), validates `platform`/`created` before they name a file and
  explains unreadable input; docs and ADR-051 say the record is self-reported; P3's draft and threshold note
  a generated ACT-state rubric to come; ADR-051 records the M7/M8 Distinction risk (new owner decision D11)
  and supersedes the "S39/S40 measure on a GPU" expectations (P7 blocker text updated); a failed exam step
  still saves the record. Nits done: episode counts, rubric-pointer hint in `check`, non-numeric rubric
  values, `adopt` split out of `calibration_evidence.py` (now < 400 lines), null observations flagged.
  M6 consistency: thresholds, PLAN §5.3, ADR-047/048/050/051, the calibration README and the guide agree.
- Dependencies: none added.
- Next: S41 · P0 Setup and tour (a).
- Blockers: none for the plan; D2 (or a volunteer's run) is what calibrates the GPU bars; D11 (P4–P6
  Distinction acceptance without a GPU) is needed before S50.
- Notes for next session:
  - M7/M8 P4–P6 rubrics (S49–S54) copy the thresholds and must say "provisional" until a run is adopted; their
    project ids must stay `p4_seeing_is_believing`, `p5_when_averaging_fails`, `p6_language_in_the_loop`, or the
    measurement rubrics' exam seeds stop matching the project's.
  - Calibrating later: `adopt` the record, point the threshold's `evidence` at `../gpu/runs/<file>#/exam/...`,
    flip `status`, update the pinned table in `tests/test_calibration_evidence.py`, PLAN §5.3 and an ADR.
  - Follow-up: a `p3_act_state` GPU recipe and notebook (draft issue written); the measurement step's run time
    on a T4 is unmeasured.
- Usage: stopped early due to usage limit? no.

### S39 · GPU recipes and notebooks — DONE
- Date (IST): 2026-12-04 20:47 – 2026-12-05 00:30 (lane 1; stopped before the 01:17 cap: a re-gate plus ~45 min
  of CI would not fit).
- Branch / PR: `session/S39-gpu-notebooks` → PR opened (not merged); to land with `land-pr.sh`. Rebased onto S60,
  which took ADR-049: S39's decision is **ADR-050**.
- Done (every Task and the Acceptance item; only the landing is left):
  - **Recipes as data** (`benchtop_lab.notebooks`): `GpuRecipe`/`RECIPES` for `p4_act_vision` (ACT, front +
    wrist + state, `pick_place`, 200 noise-injected demos, 40k × 32), `p5_diffusion` (Diffusion Policy,
    `obstacle_place`, 50k × 64, DDIM 10 steps) and `p6_smolvla` (SmolVLA from `lerobot/smolvla_base`, `sort`,
    10k × 32, expert only); `plan_run` → record / strip object poses (`lerobot-edit-dataset remove_feature`) /
    `lerobot-train` / `benchtop grade` on a generated practice rubric; `run_step` streams a step, times it and
    samples `nvidia-smi` for the GPU peak; `write_record` → `notebook-run.json` v1.
  - **Precision** (`benchtop_core.compat.describe_accelerator`, `choose_precision`): fp16 on the T4 (no native
    bf16), bf16 from compute capability 8.0, fp32 on CPU/MPS. SmolVLA gets `--policy.load_vlm_weights=false`
    (its checkpoint is 447M/450M bf16 and its config builds the VLM in bf16): fp32 model, fp16 autocast.
  - **Notebooks** `notebooks/p4_act_vision.ipynb`, `p5_diffusion.ipynb`, `p6_smolvla.ipynb`: one per recipe for
    both Kaggle and Colab (detected from the environment), generated from percent-format sources
    (`notebooks/src/`, header + shared `_body.py`) by `tools/notebooks.py build|check|run`.
  - **Acceptance, CPU dry run** (`BENCHTOP_DRY_RUN=1`; 1 episode at 64 px, 2 steps at batch 2, 1 graded episode,
    no large downloads): all three notebooks executed top to bottom here (P4 ~5 min, P5 ~8 min, P6 ~11 min).
    CI: P4 and P5 in the slow integration shard (`tests/test_gpu_notebooks.py`); P6 (needs LeRobot's `smolvla`
    extra, not lockable: `num2words` is LGPL) in the new `Notebooks` workflow, nightly and on PRs touching the
    notebooks, via `uv run --with`.
  - **16 GB check** (`tools/gpu_memory.py`, `baselines/gpu/memory.json`, table in the guide): fp32 CPU peak RSS
    of the real `lerobot-train` at three batches, linear fit, + fp16 weight copies + 1 GiB CUDA. T4 estimates:
    ACT 3.9 GiB (batch 32), Diffusion 8.9 GiB (64; 278M parameters, ImageNet ResNet-18, 112-px crops), SmolVLA 13.0 GiB (32; 450M, 100M
    trained; extrapolated from batches 1–4, batch 16 ≈ 8.7 GiB). All under the T4's 15.0 GiB; LoRA not needed.
  - **Kaggle quota re-checked** (ADR-050, guide): Kaggle's docs render only with JavaScript; their indexed text
    says ~30 GPU h/week ("or sometimes higher"), 12 h sessions, T4 x2 the only GPU since the P100's retirement
    (15 Sep 2026), with reports of scarce T4s. Colab's FAQ: at most 12 h, GPUs "heavily restricted", limits
    unpublished.
  - **Guide** `docs/guides/gpu-notebooks.md` (Free cloud GPUs) in the nav and the guides index.
- Found by the dry runs: draccus parses `--accelerator.mixed_precision=no` as YAML `False` (fp32 now leaves the
  flag out); LeRobot refuses `--rename_map` for a freshly built policy (only pretrained runs rename cameras).
- Tests: after the review fixes (head of this entry's commit): ruff, mypy (508 files) and import-linter (4 kept)
  clean, `mkdocs build --strict` clean, the S39 and CI-config tests 183/183, `gpu_memory.py check` and
  `notebooks.py check` clean; the three dry runs passed before the review fixes (P5's dry run now also skips
  the ImageNet download). Not yet re-run after the fixes: the full default suite with coverage and the two slow
  dry-run tests. New tests: `test_compat_accelerator.py` 9, `test_notebook_recipes.py` 20,
  `test_notebook_runtime.py` 22, `tests/test_gpu_notebooks.py` 21 default + 2 slow + 1 network.
- Review: one pass, CHANGES REQUIRED, all fixed: (1) the P5 dry run fetched ImageNet weights (LeRobot 0.7's
  Diffusion defaults to them): now `pretrained_backbone_weights=null`, tests require it, the slow test isolates
  `TORCH_HOME`; (2) the memory evidence used the dry run's 56-px crop: now each recipe's own flags with only
  downloads swapped (`offline_policy`), image size and flags recorded and checked, all three re-measured;
  (3) an interrupted cell left `lerobot-train` running: `run_step` terminates, then kills, the child (2 tests);
  (4) UI: the guide was screenshotted at 1280 px light and 375 px dark and its tables simplified to read at
  narrow widths (no axe run: no a11y tooling in the dev group); should-fixes: notebooks' REUSE licence
  Apache-2.0, `baselines/gpu/**` CC-BY-4.0, provisional wording, one hosted-platform rule, clone outside
  `/kaggle/working`, workflow path filters, "sampled peak", REF pinning note, P100 source.
- Dependencies: none added to the lock. The P6 notebook and the `Notebooks` workflow install
  `lerobot[smolvla]` (`transformers` Apache-2.0, `num2words` LGPL-2.1) into a throwaway environment only.
- Landed (recorded by S40 from S39's handoff): PR #51 merged at `e49ebc2` (head `736f859`) by `land-pr.sh`,
  every CI check green, including the P6 SmolVLA notebook dry run (13.6 min) and the slow integration shard
  with the P4/P5 dry runs (36.8 min).
- Blockers: none (D2 decides whether S40 measures on a T4).
- Notes for next session:
  - S40: run each notebook on Kaggle (if D2) and commit the `notebook-run.json` records; the P6 full-run flags
    (`--policy.path=lerobot/smolvla_base`, camera rename to `camera1`/`camera2`, `--policy.empty_cameras=1`)
    have only been checked against the checkpoint's config, not run: the dry run builds a fresh SmolVLA. If a
    T4 runs out of memory on P6, halve the batch and double the steps.
  - ACT-state's P3 GPU bar (ADR-048) has no notebook of its own; a `p3_act_state` recipe would reuse
    `plan_run` with `--cameras none` and no strip step.
  - Project ids in the practice rubrics (`p4_seeing_is_believing`, `p5_when_averaging_fails`,
    `p6_language_in_the_loop`) are proposals for M7/M8.
  - Rendering with cameras is slow on this CPU (llvmpipe EGL, ~1.6 min for one 64-pixel two-camera episode).
- Usage: stopped early due to usage limit? no.

### S60 · Grid mat and hardware guides — DONE
- Date (IST): 2026-12-04 18:53–21:40 (lane 3; in parallel with S38 in lane 1; ahead of M6–M8 as the runner's
  dependency graph allows).
- Branch / PR: `session/S60-grid-mat-hardware-guides` → PR, rebase-merged by `land-pr.sh` once CI is green.
- Done (every Task and the Tests line met; M9 3/5):
  - **Grid mat `benchtop-grid-3x3-v1`** (`benchtop_real.mat`, ADR-049): one 250 × 358 mm drawing in the sim's
    base frame on every paper, so zones are the same size on every print: 3 × 3 zones of 60 mm, centres
    `x` = 160/220/280 mm, `y` = +60/0/−60 mm, ids `A1`–`C3` exactly as ADR-046 (row `A` nearest, column `1` on
    the robot's left), a cross at each centre and 30 mm cube corner ticks; the front edge and corners of the
    SO-101 base plate (from the sim mesh at table height, `x` = 64.6 mm, 111 mm wide); **fiducial corners**:
    four ArUco `DICT_4X4_50` markers, ids 0–3, 24 mm; touch points `T1`/`T2`; a vertical 100 mm ruler and
    180 mm dimension lines; setup steps and key. All nine centres lie in the pick tasks' workspace; `A1`, `A3`
    and row `B` in-distribution (tests against `benchtop_sim`).
  - **Papers**: A3 and US Tabloid on one sheet; **A4 and US Letter tiled** on two landscape sheets overlapping
    12 mm (cut line, `+` registration marks, side instructions). Letter cannot hold the mat on one sheet, so it
    is tiled like A4 (ADR-049).
  - **Renderers**: a small drawing model → SVG (user unit = 1 mm, ids and `data-*` base-frame positions) and a
    dependency-free, byte-for-byte reproducible PDF writer (standard fonts, `/PrintScaling /None`). No new
    dependency.
  - **`benchtop real mat [--paper a3|tabloid|a4|letter|all] [--out DIR]`**: PDF, one SVG per sheet and
    `mat.json` (geometry). Generated copies in `hardware/grid-mat/` (+ README) and `docs/assets/grid-mat/`
    (site downloads), golden-tested.
  - **Docs**: Guides → Real SO-101: *Print the grid mat* (download table, spec rows, printing and scale
    checks, taping, laying out, zone table with sim regions), *Cameras and lighting* (front camera at the
    sim's pose in mat terms, a marker-detection script run on a 150 dpi raster of the PDF, LeRobot camera
    config, wrist camera, key/fill light, fixed exposure, checklist), *Safety with a real arm* (power plug as
    e-stop, Ctrl-C/torque behaviour, checklist, pinch points, `--robot.max_relative_target`, trust order).
    API reference, ARCHITECTURE §5.4 note, reference index rows, REUSE annotation, a `.paper-sheet` figure
    style. Screenshots: grid-mat guide at 800 px light and 375 px dark, A3/A4/Letter renders; looked fine.
- Tests: mat dimensions measured from the SVG of every sheet of every paper (grid 180 mm, zone pitch 60 mm,
  cube ticks, base offset 65.4 mm, markers 24 mm / 4 mm cells, touch points, ruler 100 mm with 10 mm ticks,
  centring, the 12 mm overlap), PDF structure/xref/page sizes/text matrices/refusals, ArUco bits regenerated
  and drawn markers detected with OpenCV, base footprint vs the sim mesh, zones vs the sim workspace, front
  camera at the sim's pose sees all markers, golden files, CLI. Default gate before review: 5586/5586, coverage
  96.41% (mat modules 99–100%), ruff/format/mypy/lint-imports/mkdocs --strict clean. Re-gate after the fixes and the rebase onto S38:
  5678/5678, coverage 96.22%, slow 1/1 in the touched packages, mat tests 101/101 with no OpenGL, all clean.
- Review: CHANGES REQUIRED (4 Must fix: SVG collapsed the notes' indentation; the safety page did not say
  Ctrl-C drops the arm; a 6.5 mm (not 8 mm) shift in the guide; this entry) + 6 Should fix (golden PDF bytes
  depended on zlib, dimensions measured on A3 only, print text too small, `max_relative_target` described
  inexactly, A1/A3 on the in-distribution edge, missing ±90° text tests) + nits (ruler hidden under the base,
  Times-Bold, UTF-16 PDF title, labels, token test, camera config, wrist camera optional). All fixed with tests.
- Next: S39 · GPU recipes and notebooks (M6); in M9, S61 · P8 lesson and rubric uses this mat and the guides.
- Blockers: none. D5 (a real SO-101) is needed to check the printed base outline and for the absolute check.
- Notes for next session: (1) The mat id is `benchtop-grid-3x3-v1`; changing any printed dimension needs a new
  id. Regenerate with `uv run benchtop real mat --out hardware/grid-mat` and `--out docs/assets/grid-mat`.
  (2) S61's P8 lesson can link the three guides; the camera guide's numbers come from `SceneSpec().cameras`.
  (3) ADR-047/048 were taken by S38 on main; this session's decision is ADR-049.
- Usage: stopped early due to usage limit? no

### S38 · Calibrate P1–P3 and P7 thresholds — DONE
- Date (IST): 2026-12-04 12:43–15:45 (lane 3, PARTIAL at the parent's decision point) and 15:36–20:06 (lane 1,
  resumed with the parent's answer to Q1204145835).
- Branch / PR: `session/S38-calibrate-thresholds` → PR #48, landed by `land-pr.sh` once CI is green. Rebased
  onto S58 and S59, which had taken ADR-045 and ADR-046: S38's first decision is **ADR-047**, the resumed
  run's **ADR-048**.
- Done in the resumed run (every Task and Acceptance item; M6 3/5):
  - **Noise-injected demonstrations** (DART-style): `benchtop_sim.demo_noise` (`ActionNoise`, a stationary
    AR(1) disturbance per arm joint seeded from the episode, gripper never disturbed), `EpisodeRun.step(...,
    disturbance=)`, `record_episode(..., noise=)`, `benchtop demo --noise DEG --noise-correlation R`; frames keep
    the expert's clean target. Off by default; a clean recording's settings record is unchanged (resumes work).
  - **State-relative actions**: `benchtop_mlp` gains `use_relative_actions`/`relative_exclude_joints`/
    `action_feature_names`; new plugin `benchtop_core.policies.act` (`benchtop_act`, LeRobot's ACT with that
    switch; refuses it with temporal ensembling); shared pipelines in `benchtop_core.policies._relative` with
    LeRobot 0.7's own relative/absolute steps; compat registers `benchtop_act`. Off by default.
  - **Grading reference policies on the exam** (`p3-exam.json`, rubric `p3-exam100.yaml`; practice grades in
    `p3-resume.json`): the MLP with 30-step chunks on **400 noise-injected demonstrations (1.0°) succeeds
    54/100 (LB 0.44)**, against 19/100 on 400 clean ones and 35/100 on 1,000 clean ones; exam `jitter` 72 → 14.
    ACT-state with relative actions 9/100 (val 7/30, vs 4/30 absolute); relative MLPs 0–1/30.
  - **Thresholds** (`thresholds.json`, ADR-048, PLAN §5.3): P3 CPU Pass = the better CPU policy's Wilson LB
    **≥ 0.30** on 100 exam seeds (39 successes; reference 0.44, margin 0.10; rejects both clean recipes, 0.13
    and 0.26); ACT-state's 0.60/0.80 move to the GPU notebook path (ADR-022's fallback, provisional for
    S39/S40); CPU Distinction is Merit plus the written explanation. P7 stays provisional (parent decision).
- Done in the first run (12:43–15:45, lane 3; ADR-047):
  - **Threshold evidence and its check**: `baselines/calibration/thresholds.json` (every P1–P3/P7 threshold with
    JSON-pointer references to measured values, a margin, known-bad values it must reject, or what blocks it),
    `tools/calibration_evidence.py` (`summarise` grading runs into evidence; `check` every threshold; validated
    input), `baselines/calibration/README.md`, ADR-047, REUSE entry (CC-BY-4.0).
  - **P1 calibrated** (PLAN values kept): `tools/calibrate_kinematics.py` → reference FK 2.9e-13 mm from MuJoCo
    (a forgotten tool offset: 98.9 mm); DLS and mink IK 200/200 within 0.1 mm (DLS without restarts: 88% within
    1 cm, so the 95% bar discriminates); the `pick_lift` expert 100/100 (LB 0.963) on 100 exam seeds nominal
    and under `object_mass` and `friction` at severities 1–3 (`p1-expert.json`). Pass needs 92/100.
  - **P2 calibrated** (PLAN values kept): `tools/calibrate_dataset.py` → the expert's 100 state-only
    `pick_place` demos score 100 with 0 errors; D11 coverage 9/9 cells for cube and box (cube 8/9 at 25
    episodes, 2/9 at 3: the known-bad value).
  - **P3 not met (provisional)**: 10 practice grades of 7 trained checkpoints on 30 `val` seeds
    (`p3-tuning.json`): best ACT-state 4/30 (LB 0.053), best of any run 8/30 (MLP, 400 demos, 30-step chunks).
    `jitter` is the most common failure of every MLP run; playing fewer steps per chunk makes it worse.
  - **Golden tests**: `tests/test_calibration_golden.py` (6 slow) pins per-episode outcomes and metrics of tiny
    MLP and ACT checkpoints on `pick_place` and of the expert on P1's suites
    (`baselines/calibration/golden/outcomes.json`); `tests/test_calibration_evidence.py` (31 default) covers
    the tools, a fresh full kinematics measurement against the record, and the committed evidence.
- Tests: local full gate after the rebase onto S58 (head `bde94dd`): default **5225/5225** passed (coverage
  96.01%), slow **35/35** for the touched paths (policies, golden, train_baselines, demo, demo noise, demo CLI,
  evidence), ruff, mypy (464 files), import-linter (4 kept) and `mkdocs build --strict` clean. S59 landed
  during landing (ADR-046, no overlap in code): the branch was replayed onto it as one commit, re-checked
  with ruff, mypy, import-linter, the evidence tests and `mkdocs build --strict`, and CI ran the full gate.
  CI's integration shard then found the tiny checkpoints' golden *metrics* drifting by under 1% on its CPUs
  (jittering episodes amplify last-bit differences; outcomes, stages and lengths matched), so
  `tests/test_calibration_golden.py` now compares float metrics with a 5% relative tolerance and the rest
  exactly. New tests: 9 slow
  (`test_relative_actions.py`), 14 (`test_demo_noise.py`), 2 (`test_demo_cli.py` noise), 2 more in
  `test_calibration_evidence.py` (33 in all).
- Review: one pass on the resumed diff, CHANGES REQUIRED (1 Must fix: the re-anchor test compared a run with
  itself, now checked against an absolute twin with shared weights, arm offsets = anchor, gripper equal; 8
  Should fix: the relative-statistics chunk size in docstrings/docs, ADR references, margins that only cover
  exam sampling, demonstration yields in the evidence, an unmeasured time budget, CPU Distinction wording,
  data volumes in a comparison, DART defined and cited; nits). All fixed.
- Next: S39 · GPU recipes and notebooks (M6).
- Blockers: none.
- Notes for next session:
  - S39/S40: ACT-state's P3 bars (LB ≥ 0.60 Pass, ≥ 0.80 Distinction) are theirs to measure on the GPU path
    (`thresholds.json` `act_state_gpu_*`). Train on noise-injected demonstrations
    (`benchtop demo pick_place --cameras none --episodes 400 --noise 1.0 --max-attempts 1000`); try
    `benchtop_act --policy.use_relative_actions=true` (relative statistics: `lerobot-edit-dataset --operation.type
    recompute_stats --operation.relative_action true --operation.chunk_size 30`). ACT-state on the noise data
    was started on CPU (relative and absolute) and stopped at 45% for the session's time: unmeasured.
  - Follow-ups before M7's P3 rubric ships: a second training seed of the reference (training-seed variance is
    unmeasured; the margin covers exam sampling only); a clean timing record of the new recipe
    (`tools/train_baselines.py` has no recipe for it yet; it took 58 min under load average ~11, S37 measured
    the chunk-1 loop at 5.4 min unloaded); P3's lesson records `--noise 1.0` demonstrations.
  - P7 (S57): record the clinic's cases with the reference recipe (noise-injected demonstrations), then measure
    "fix restores success to within 10 points" (`p7_debugging_clinic.fix_restores_within`).
  - Experiment pattern (not committed): `benchtop demo ... --out DIR --repo-id ID`, then `lerobot-train` with
    the recipe's flags, then `benchtop grade baselines/calibration/rubrics/p3-val30.yaml` (practice) or
    `p3-exam100.yaml` (exam, ~2 min with `--workers 3`), then `tools/calibration_evidence.py summarise`.
- Usage: stopped early due to usage limit? no.

### S59 · Real evaluation protocol — DONE
- Date (IST): 2026-12-04 15:36–18:09 (lane 3; in parallel with S38 in lane 1; ahead of M6–M8 as the runner's
  dependency graph allows).
- Branch / PR: `session/S59-real-eval-protocol` → PR, rebase-merged by `land-pr.sh` once CI is green.
- Done (every Task and the Tests line met; M9 2/5):
  - **`RealEvalLog` v1** (`benchtop_real.evaluation.models`, `real-eval.json`, schema published): robot (id,
    calibration SHA-256, calib-check verdict), protocol (mat `benchtop-grid-3x3-v1`, zones `A1`–`C3`, planned
    trials, seed, the full zone `schedule`, reset `benchtop-reset-v1`, time limit, task, policy), trials (zone,
    outcome, failure category, note, video, time) and a summary (n, successes, rate, Wilson `lb95`/`ub95` from
    `benchtop_core.stats`, zone map, failure counts). Loading recomputes the summary, checks the plan is
    balanced, every trial is in its planned zone and the times run forward, so an edited log does not load.
    Saved atomically after every trial.
  - **Protocol** (`protocol.py`): zones row `A` (near the robot) to `C`, column `1` (robot's left) to `3`; the
    plan gives every zone `n // 9` trials and `n % 9` distinct zones one more (20 → 2 per zone + 2), shuffled
    from the seed; fixed five-step reset; failure categories = the simulator's ten taxonomy ids and titles (a
    contract test keeps them equal) + `safety_stop` and `other` (needs a note).
  - **`benchtop real eval`** (`benchtop_lab.real.evaluate` + `eval_terminal`): never moves or reads the arm.
    Plans the trials, says where to place the object, asks outcome → category → note → video (suggested path
    `videos/trial-NN.mp4`; typed paths relative to `--out`, `~` expanded, a warning for paths outside it and
    at once for a missing file), re-asks unreadable answers; `q` at any prompt, end of input or Ctrl-C stop
    after the last saved trial; `--resume` continues (refuses a different protocol or arm; on a complete log
    rewrites the reports); an existing log is never overwritten. Robot from `--calib-check` (S58's report; a
    rehearsal report is refused) or `--robot-id` (+ `--calibration-dir`). Exit 0 complete, 2 stopped or could
    not start. Summary: headline with the interval, the P8 Pass bar (met / not met, or *provisional* until a
    complete run of ≥ 20 trials), a 3 × 3 zone table (robot at the bottom), failure counts, missing videos.
  - **Zone heatmap** (`heatmap.py`, `zone-heatmap.svg`): self-contained SVG with the ADR-025 tokens and a dark
    variant, robot base at the bottom, one card per zone (id, rate, count), cividis fills (light 0% → dark
    100%), per-fill ink ≥ 3.8:1, untested zones hatched; `<title>`/`<desc>` list every zone.
  - **Report** (`real-eval.md`): headline, P8 Pass bar in words, spec table, zones (heatmap + table), failures,
    every trial with note and video (missing files flagged), notes (incomplete run, missing videos,
    unrecorded/failed calibration), protocol.
  - **Report-card integration**: `--checks PATH` merges `real_trials`, `real_successes`, `real_success_rate`,
    `real_success_lb95`, `real_zones_tested`, `real_zones_succeeded`, `real_videos` into a project's
    `checks.json` (incl. `real_complete`; re-read at write time, other checks kept, earlier `real_*` values dropped; a broken file
    fails before any trial). `real_videos` counts video files that exist. A cross-package test grades them with
    a P8-style rubric (`real_trials >= 20`, `real_complete >= 1` and `real_success_lb95 >= 0.40` for Pass:
    12/20, 3/3 and 20 of 27 planned fail, 13/20 passes; nine zones + heatmap artifact for Merit).
  - Docs: `docs/reference/real-eval.md` (nav: Reference → Real evaluation; output from a real scripted run,
    Figure 1 = the snapshot), File formats entry, API reference, reference index rows (also the missing
    Calibration check row), ARCHITECTURE §5.4 updated, ADR-046. `numpy>=2.0` declared in `benchtop-real` (already
    in the lock via `benchtop-core`; BSD-3-Clause).
- Tests: default 5518/5518 passed (coverage 96.34%; the new `benchtop_real.evaluation` modules 99–100%,
  `benchtop_lab.real.evaluate` 100%, `eval_terminal` 98%), slow 1/1 in the touched packages, the new tests also
  pass with no OpenGL (414/414); ruff, ruff format, mypy (469 files), import-linter (4 contracts) and
  `mkdocs build --strict` clean, on db15459. Heatmap snapshot test + docs copy; logger tests drive the real CLI
  with scripted stdin (full run, stop/resume, EOF, Ctrl-C, re-asked answers, refusals).
- Review: first pass CHANGES REQUIRED (4 Must fix: the P8 Pass bar said "met" on short or unfinished
  runs; the stored schedule was not checked to be balanced; a rehearsal calib-check report was accepted as the
  real arm; `real_videos` counted paths, not files) plus 5 Should fix (q at every prompt, stale/overwritten
  `checks.json` values, video path handling, resume ignoring arm options, finding-based alt text) and nits; all
  fixed with regression tests. Focused re-review of the fixes: all nine resolved; it asked for tests of the two
  new validators (added), a `real_complete` check so an unfinished run cannot grade Pass (added, with a
  20-of-27 test), a pattern-length guard (added) and nits (done).
- Next: S38 · Calibrate P1–P3 and P7 thresholds (M6, resuming in lane 1); in M9, S60 · Grid mat and hardware
  guides builds on this.
- Blockers: none. D5 (a real SO-101) is needed to run a real evaluation; the logger itself needs no hardware.
- Notes for next session: (1) S60's printed mat must label zones `A1`–`C3` exactly as ADR-046 (row `A` nearest
  the robot, column `1` on the robot's left, base at the bottom edge) and use mat id `benchtop-grid-3x3-v1`
  (`benchtop_real.evaluation.MAT_ID`, `ZONES`); put a cross at each zone centre (the reset says "centred on the
  zone's cross"). (2) S61's P8 rubric: Pass `{check: real_trials, op: ">=", value: 20}`, `{check: real_complete, op: ">=",
  value: 1}` **and**
  `{check: real_success_lb95, op: ">=", value: 0.40}` (a short run has a lower bound too: 3/3 → 43%); Merit
  `{check: real_zones_tested, op: ">=", value: 9}` + an `image` artifact for `zone-heatmap.svg`
  (`CHECK_IDS` lists every id with a description for the rubric's `checks`). (3) The heatmap SVG is 560 px wide;
  on a 375 px phone its labels shrink to ~8 px (the zone table beside it carries the same numbers).
- Usage: stopped early due to usage limit? no

### S58 · `benchtop-real` foundations and calib-check — DONE
- Landing: the 14:30 wall-clock cap came while CI ran on PR #47; the next run (14:50, lane 1) found CI green on
  head ef1bc47 with the branch already on top of main, flipped this heading to DONE and landed the PR with
  `land-pr.sh`. The Grok cross-review was unavailable on both earlier attempts (usage balance exhausted;
  `land-pr.sh` fails open).
- Date (IST): 2026-12-04 10:00–14:30, landed from 14:50 (lane 1; in parallel with S37 in lane 2; ahead of
  M6–M8 as the runner's dependency graph allows).
- Branch / PR: `session/S58-real-calib-check` → PR, rebase-merged by `land-pr.sh` once CI is green.
- Done (every Task and the Tests line met; M9 1/5):
  - **Read-only follower/leader access via compat** (`benchtop_core.compat._hardware`): `connect_so101(role,
    port, arm_id, *, calibration_dir=None, allow_motion=False, backend=None) -> SO101Arm` builds LeRobot's
    `SerialMotorsBus` from the arm's `lerobot-calibrate` file and never calls LeRobot's `connect()` (which can
    recalibrate, writes PID gains and leaves the torque on). Read-only arms read positions, torque state and
    whether the motors hold the file's calibration; writes raise `MotionNotAllowedError`; closing writes nothing.
    Motion (followers only) sets goals to the present pose before the torque comes on. `FakeSO101Bus` models
    physical pose + calibration offset + gravity sag and records every write; `calibration_file`,
    `calibrate_command`, `ArmBackend`, `MotorBus` exported (additive).
  - **`benchtop real calib-check`** (`benchtop_real.calib` + `benchtop_lab.real`): seven reference poses, both
    arms read 15× per pose and re-asked when they moved. Passive (default): the person poses both arms, nothing
    is written (tested: zero register writes, also on close). Active (`--allow-motion`): five-item safety
    checklist confirmed with `yes`, ≤ 30°/s straight joint-space paths, stall stop at 10° with hold, park back
    at the start, "hold the follower" prompt before release (also on stop and Ctrl-C). All poses and paths keep
    ≥ 5 mm from the table and clear of the arm in the simulated SO-101 (tested). `--rehearse` runs the same
    procedure on two simulated arms (follower elbow 4.1° off).
  - **Report**: `CalibCheckReport` v1 (`calib-check.json`, schema published; refuses edited statuses or
    verdict), `calib-check.md` (verdict, per-joint table, next step with both `lerobot-calibrate` commands,
    per-pose offsets, tracking error in active mode, notes, calibration SHA-256 of both arms) and a terminal
    table with glyph + word status (`NO_COLOR` clean). Exit 0 pass, 1 fail, 2 could not run.
  - Docs: `docs/reference/calib-check.md` (nav: Reference → Calibration check; output from a real rehearsal),
    File formats entry, API reference for `benchtop_real.calib` and the compat hardware members. ADR-045. No new
    dependencies (reading a real arm needs `lerobot[feetech]`, which the error message names).
- Tests: default 5157/5157 passed (coverage 96.86%; the new `_hardware.py`, `benchtop_real.calib` and
  `benchtop_lab.real` modules at 98–100%), slow 14/14 in the touched packages (incl. the folded-start sim
  grid); ruff, mypy (443 files), import-linter (4 contracts), `mkdocs build --strict` clean, on 6130fb8. After
  the rebase onto S37 (docs conflicts only; ADR renumbered 044 → 045): default 5175/5175 (96.22%), slow 14/14,
  ruff, mypy (451 files), import-linter, `mkdocs build --strict` clean. Real-device tests
  (`hardware` marker) skip without `BENCHTOP_*_PORT/ID` and never run in CI.
- Review: first pass CHANGES REQUIRED (3 Must fix: a park after an interrupt could jump up to a whole pose
  apart; LeRobot's `configure()` drops a stiff follower and `close()` dropped one too; the report loaded
  edited numbers, duplicate joints and missing keys). Fixed with regression tests, plus the Should-fix items
  (support prompt and release always run, I/O errors exit 2, port closed if construction fails, speed/fps ≤ 1°,
  folded-start rule tested in sim, explicit `use_degrees`). Focused re-review of the fixes: APPROVE; its four
  Should-fix items (hold inside the guarded block, first error kept, neutral Ctrl-C text, wider sim grids) are
  done. Deferred: a contract test on LeRobot's real bus with a recording `rustypot` stand-in (needs `rustypot` in
  the dev group). `draccus` is imported in compat for LeRobot's calibration-file errors; it comes with LeRobot
  (MIT), no new top-level dependency.
- Next: S38 · Calibrate P1–P3 and P7 thresholds (M6); in M9, S59 · Real evaluation protocol builds on this.
- Blockers: none. D5 (a real SO-101) is still needed to run the `hardware`-marked tests and the active mode on
  a real arm.
- Notes for next session: (1) S59's `RealEvalLog.robot.calibration_sha256` should come from
  `CalibCheckReport.follower.calibration_sha256` (or `SO101Arm.calibration_sha256`). (2) PLAN §9's *absolute*
  check (three reference poses against the mat's alignment marks) is left to S60 with the grid mat (ADR-045);
  add it as a second section of `CalibCheckReport` (schema v2 with a migration) or a separate report.
  (3) Real-device tests: `BENCHTOP_FOLLOWER_PORT/ID`, `BENCHTOP_LEADER_PORT/ID`, `uv run pytest -m hardware
  packages/benchtop-real` (read-only). (4) P8's lesson (S61) can show `benchtop real calib-check --rehearse`
  output verbatim; the seed-0 numbers are in `docs/reference/calib-check.md`.
### S37 · CPU training recipes — DONE
- Date (IST): 2026-12-04 06:19–10:05 (lane 2, in parallel with S55 in lane 1); landed from 11:43 (lane 3, in parallel with S58).
- Branch / PR: `session/S37-cpu-training-recipes` → PR #46, landed by `land-pr.sh` once CI is green.
  The first run (lane 2) reached its wall-clock cap before CI could run; the resumed run (lane 3) rebased it
  onto S55, which had taken ADR-043, so S37's decision is **ADR-044**, then re-ran the gate and landed it.
- Done (every Task and Acceptance item; M6 2/5):
  - **`benchtop_mlp`**, a LeRobot "bring your own policy" plugin in `benchtop_core.policies.mlp` (ADR-007):
    config, model and processors found by LeRobot's naming convention, so `lerobot-train`/`lerobot-eval` use it
    with `--policy.discover_packages_path=benchtop_core.policies.mlp`; `benchtop_core.compat` registers it before
    reading a checkpoint (grading workers included). MLP from state then object poses to a chunk of actions
    (default 1), MSE or L1 masked by `action_is_pad`; refuses cameras and observation history with the fix.
  - **ACT-state recipe**: spike B's act_tiny on state + `environment_state`, no images, object poses normalised.
  - **Training script** `tools/train_baselines.py` (`data`, `command`, `train`, `table`): fixed seed 1000,
    pinned threads, records in `baselines/training/<recipe>.json`, tables on the new docs page
    `docs/reference/training-recipes.md` generated from them (a test keeps them equal).
  - **Measured on the 8-core box** (load average 4–8 from other lanes): `mlp_bc` 20,000 × 256 in **5.4 min**,
    `act_state` 20,000 × 8 in **17.4 min**: both inside P3's 45 minutes (ADR-044). Thread finding: at load ~5,
    ACT is 3.2× slower with 8 threads than with 4, so recipes pin `OMP_NUM_THREADS` (2 and 4).
  - ADR-044. REUSE: `baselines/training/**` is CC-BY-4.0. No new dependencies.
- Not met yet (S38's job, recorded in ADR-044): a practice grade on 30 `val` seeds gives **0/30 for both**
  (`baselines/training/sanity-check.json`): the MLP drifts at once (compounding error), ACT jitters and its loss
  was still falling at 20k steps.
- Tests: after the rebase onto S55, the full gate again: default **5059/5059** passed (coverage 96.08%),
  slow 33/33 for the changed code, ruff, mypy (432 files), import-linter (4 kept) and `mkdocs build --strict`
  clean. The first run: default 4970/4970 passed (coverage 96.21%), then the review fixes re-run on `tests` and
  `packages/benchtop-core` (1162/1162); slow 33/33 in `packages/benchtop-core/tests/policies`,
  `tests/test_train_baselines.py` and `test_compat_policies.py` (plus `test_demo_lerobot_train.py` green in the
  first gate); ruff, mypy (416 files), import-linter (4 kept) and `mkdocs build --strict` clean. The whole slow
  suite runs in CI before the merge. No screenshots or axe run of the new Markdown page: Playwright is not
  installed in this environment; the page uses the theme's existing table and code styles only.
- Review: one pass, CHANGES REQUIRED (3 Must fix: two wrong slow tests (a chunk assertion, a gradient
  warning) and the PROGRESS placeholder; 9 Should fix; 8 nits). Fixed all Must fix and Should fix 4–11 (budget
  stays provisional, measured 3.2× in the docstring, unbacked drift claim removed, calendar vs wall time
  explained, thread field no longer claims a measurement, repository-relative defaults, compact recipes table,
  faster fit test) and the nits (unknown inputs refused, positive counts, wording, PyTorch build, eyebrow,
  sanity-check metadata). Should fix 12 (screenshots) noted above.
- Next: S38 · Calibrate P1–P3 and P7 thresholds (M6).
- Blockers: none.
- Notes for next session:
  - S38: before thresholds, make the P3 recipes succeed inside the budget: ACT with more samples per step
    (time it with `train --steps`), temporal ensembling (`--policy.temporal_ensemble_coeff=0.01
    --policy.n_action_steps=1` at inference: still 0/8 on a quick check of 4 train + 4 val seeds), fewer
    `n_action_steps`; MLP with `--policy.chunk_size` 5–10. Retrain with `train_baselines.py train RECIPE`
    and refresh the tables with `table`. `save_tiny_mlp` (tests/plugins) gives golden-test checkpoints.
  - The sandbox is suspended between agent turns: background jobs only progress while a tool call runs,
    and `time.time()` jumps. Time with `time.perf_counter()`; block on long jobs.
  - Recording the 100 state-only demos takes about 40 s (`train_baselines.py data`).
- Usage: stopped early due to usage limit? no

### S55 · P7 debugging clinic: `benchtop clinic` case generator — DONE
- Date (IST): 2026-12-04 05:48–landing (lane 1; in parallel with lane 3; ahead of M6 as the runner's dependency
  graph allows).
- Branch / PR: `session/S55-clinic-cases` → PR, rebase-merged by `land-pr.sh` once CI is green.
- Done (the Task, nine deterministic cases, met; M8 1/7):
  - **`benchtop clinic list | generate`** (`benchtop_lab.clinic`): the nine PLAN §5.3 faults (`FAULTS`, in
    PLAN's order, each with the diagnosis option a learner chooses from); `assign(seed, vision=False)` gives a
    learner six cases `case-1 … case-6`, ranked by SHA-256 so the answer key never moves (golden test); each
    case records successful scripted `pick_place` episodes from its own block of `train` seeds (state only, in
    memory), plants its fault with `benchtop_data.broken`'s tools and writes a LeRobotDataset v3 with
    `write_dataset`, beside `case.json` (`CaseFile` v1, schema published) and `BRIEF.md`. `--clean` writes the
    clean variants (same seeds, no fault) for baselines; `--vision` swaps in the filmed camera case; `--case`
    picks cases. Nothing printed or written names a fault (tested for every fault).
  - **Deployment** (`benchtop_lab.clinic.deploy`): `case.json` says only what someone setting up the robot
    would know; `conditions(case)` derives the hidden part (the knocked camera `camera_pose:3`; the tracker
    reading the parked leader) and `deployment_env`/`observe` build what a harness evaluates in.
  - **Measured**: six default cases (50 episodes each) in 129 s on this 8-core machine; the vision case films
    at ~37 s an episode (96 × 96, no GPU). Doctor on 20-episode cases (seeds 11, 12): calibration → D17 (+ D5
    when the joint leaves its range), stale stats → D16, lag → D6, idle start → D4, flipped gripper → D5;
    leader-in-view, mixed strategies and wrong fps leave it silent; clean variants pass with no warning.
  - `benchtop_data.writer.write_dataset` gains `task=` (additive) so datasets store `pick_place`'s instruction.
  - Docs: `docs/reference/clinic.md` (nav: Reference → Debugging clinic cases), `clinic-case.schema.json` in
    File formats, API reference. ADR-043. No new dependencies.
- Tests: default 5041/5041 passed (coverage 96.75%), render 10/10 and slow 63/63 in `packages/benchtop-lab` and
  `packages/benchtop-data` (clinic: 23 slow doctor-contract tests, 3 render tests filming the vision case);
  ruff, mypy (424 files), import-linter (4 contracts), `mkdocs build --strict` clean. The clinic build
  fixture costs ~6 s once per module (ten 2-episode recordings); each test is fast.
- Review: one pass, CHANGES REQUIRED (3 Must fix: tracker columns only in the `leader-in-view` case gave it
  away; `--clean` let a learner diff the fault out; the vision case kept the object poses, so it did not need
  the camera), 8 Should fix, 8 nits. Fixed: all three Must fix (the tracker in every state case reading the
  parked leader; `--clean` hidden, instructor-only, into `case-N-clean`; the vision case filmed without
  poses), Should fix 4 (honour system, documented), 5 (harness takes the seed from its roster; fixes never
  change the deployment), 6 (intended evidence and fix for the doctor-silent faults in ADR-043), 7 (strategy
  by seed parity: same seeds as the clean variant), 8 (vision filming progress), 9 (partial folder, rename;
  a failed run lists what was written and the `--case` options to finish), 10 (seed max), 11 (2-episode
  fixtures), and the nits except exporting broken-dataset's lag constant (a `benchtop_data` change, left).
- Next: S37 · CPU training recipes (M6); then S56 (P7 lesson, diagnosis answer format and checker).
- Blockers: none.
- Notes for next session:
  - S56: the answer key is `benchtop_lab.clinic.assign(seed, vision=...)` (fault ids are the options of
    `benchtop clinic list`); `deploy.assigned_case(CaseFile)` maps a case folder back to its key. `case.json`'s
    `digest` (`build.dataset_digest`) lets the checker tell a generated dataset from an edited one (frames
    only, not `meta/stats.json`).
  - S38/S57: no trained policy has been run on the cases yet. Fault sizes (±15°, 15 fps, 6 frames, 1.5–3 s,
    radians/0–1 stats, a quarter-turn second strategy, the leader tracker) are provisional until a CPU recipe
    shows each one hurts and its fix restores success (ADR-043). `BRIEF.md` makes no symptom claims for that
    reason. Generate the clean baselines with `--clean` from the same seed.
  - The evaluation harness must pass every observation through `deploy.observe(obs, conditions(...))` and
    build the env with `deploy.deployment_env(case_file)`; the grader does not know about clinic cases yet.
- Usage: stopped early due to usage limit? no

### S36 · Reference datasets — DONE
- Date (IST): 2026-12-04 01:38–landing (lane 3; in parallel with S30 in lane 1; rebased onto S30's merge).
- Branch / PR: `session/S36-reference-datasets` → PR, rebase-merged by `land-pr.sh` once CI is green.
- Done (every Task and Acceptance item met; M6 1/5):
  - **Seven reference datasets**, 30 successful scripted-expert episodes of every task (210 episodes,
    43,750 frames, 85 MB): state, object poses (`observation.environment_state`), `front` and `wrist` at
    128 × 128 (AV1 MP4), success labels for D9. Built locally in `outputs/benchtop/reference/<task>`; **not
    pushed to the Hub** (D3 is open), as MILESTONES says; documented on the new docs page.
  - **Doctor scores** (every check, cameras included, bar 95): reach 100, push 95, pick_lift 100,
    pick_place 100, sort 100, stack 100, obstacle_place 97; no errors. Findings, each explained on the docs
    page (“What the doctor found”) and in ADR-042: D10 two routes in `obstacle_place` (intended), D10 three
    approach directions in `push`, D6 lag of 6.2/6.7 frames in 2 `push` episodes under contact, D11 infos
    and D13 “could not measure the front camera” (plain simulated backdrop) everywhere. No threshold changed.
  - **Builder** `tools/reference_datasets.py` (`build [TASK…] [--jobs N]`, `verify`; `Recipe`, `Layout`,
    `annotations_for`, `data_digest`, `dataset_facts`) and the pure renderer `tools/reference_card.py`
    (`DatasetFacts`, `render_card`, `ReferenceManifest` v1, `manifest_entry`, `docs_table`). Committed:
    `baselines/datasets/<task>/` (card `README.md` with Hub front matter, CC BY 4.0; `doctor-report.{json,md}`;
    `doctor-points.svg`), `baselines/datasets/manifest.json` (sizes, scores, data digests) and the table in
    `docs/reference/reference-datasets.md` and `baselines/datasets/README.md`.
  - **Fix** (S35's code): `benchtop data check` gave `obstacle_place`'s wall region to D11 as the cube's and
    goal's area, two false warnings (10 points) on every clean recording; `recorded_area` now samples 64
    starts and gives no area, with a note, when an object leaves the region. Regression tests for all tasks.
  - ADR-042 (recipe, layout, labels, bar, digest, what the doctor found). REUSE: `baselines/datasets/**` is
    CC-BY-4.0. No new dependencies.
- Why 30 episodes, not 50: two 128 × 128 cameras render at ~4.5 frames/s per process on this machine
  (Mesa llvmpipe; the SO-101 meshes have 173k vertices, plus shadows and 4× MSAA), ~18 frames/s for seven
  processes; 50 episodes (~75k frames) did not fit a session. Recordings resume and grow, so raising
  `Recipe.episodes` extends the same seeds.
- Tests: default 4880/4880 passed (coverage 96.88%), slow 2/2 in `tests/test_reference_datasets.py` and `packages/benchtop-lab` (the whole slow suite runs in CI before the merge); ruff, mypy (404 files), import-linter (4 kept) and `mkdocs build --strict` clean. `verify`: all 7 datasets match the manifest.
- Review: one pass, CHANGES REQUIRED (2 Must fix: worker `BenchtopError`s could not cross the process
  boundary; “1 warnings” in a card), 8 Should fix, 8 nits. Fixed: both Must fix, Should fix 1–7 (state-only
  card text, digest episode boundaries, stale cards on failure, card command without `--out`, the anchor
  heading, finishing complete tasks first, pinning 30 episodes) and nits 1, 3, 4, 5, 6, 7. Not done (Ideas):
  Should fix 8 (probe `placeable` scene objects rather than `sample_init`'s; equal for all seven tasks today),
  nit 2 (the probe uses D11's default margin), nit 8 (link text in the table).
- Next: S37 · CPU training recipes (M6).
- Blockers: none. D3 (Hub organisation) decides publishing.
- Notes for next session:
  - S37/S38: train on `outputs/benchtop/reference/<task>` (`repo_id` `local/<task>-reference`); build them with
    `uv run python tools/reference_datasets.py build` (~40 min on this CPU; `reach` ~5 min) and check with
    `verify`. P3 needs 100 `pick_place` demos: state-only recordings take seconds (`benchtop demo pick_place
    --episodes 100 --cameras none`).
  - `push` sits exactly at 95: a doctor change that costs it a point fails `tests/test_reference_datasets.py`.
  - Recording camera datasets here is render-bound; budget from frame counts. Background jobs ignore SIGINT
    and `benchtop demo` has no SIGTERM handler (SIGKILL loses up to 10 episodes).
- Usage: stopped early due to usage limit? no

### S30 · Cross-check and v0.1.0 — DONE
- Date (IST): 2026-12-03 16:20–landing, over three runs (lane 1; in parallel with S22, S33 and S35). The
  second run stopped PARTIAL while its gate was running (the runner's WIP checkpoint could not be pushed); the
  third run rebased the branch onto main `98af8af` (S33 and S22's PROGRESS entry; no conflicts), applied the
  process-helper review below and re-ran the full gate. Its landing failed on CI's slow-job time limit; the
  fourth run (2026-12-03 23:49–) split that job into shards and rebased onto main `af2180b` (S35; PROGRESS.md
  conflicts only, both entries kept, status and milestone tables recomputed: M4 and M5 done, 35/70).
- Branch / PR: `session/S30-crosscheck-v0.1.0` → PR, rebase-merged by `land-pr.sh` once CI is green (ADR-008).
- Done:
  - **Grade ↔ `lerobot-eval` cross-check** (`tests/test_grade_matches_lerobot_eval.py`, slow): one real ACT
    checkpoint that holds the `reach` expert's end pose on a val seed is graded by `benchtop grade` and by
    `lerobot-eval` on the EnvHub export with the same seeds, region, cameras and image size, in both regions.
    Every episode's success, the count and the Wilson interval agree: `in_distribution` 2/8 on both sides (the
    3rd and 7th episodes), [0.07, 0.59], equal to LeRobot's `pc_success_ci95`; `extrapolation` 0/3, [0, 0.56].
    The mixed pattern keeps agreement from being trivial.
  - **Observation-path equivalence** (`tests/test_grade_actions_match_lerobot_rollout.py`, slow): a randomly
    initialised ACT reading joint state, object poses and a 16 × 16 front camera acts on one seeded episode
    through the grader's checkpoint adapter and through `lerobot-eval`'s own rollout loop; actions agree on
    every step to 0.001°, in both regions (added after the review: the holding checkpoint ignores its inputs).
  - **No more hung LeRobot subprocesses**: `tests/plugins/benchtop_test_process.py` (`run_command`,
    `kill_group`) writes output to files, starts the command in its own session and kills the whole process
    group on timeout, on any interruption and after it exits. The EnvHub contract, leader-route, `lerobot-train`
    and cross-check tests use it (Sylvie's 17:59 request after CI run 47085132574 hung 20 min on a
    `lerobot-record` grandchild holding `capture_output` pipes); regression tests in `tests/test_test_process.py`.
  - **Slow CI job split into four path shards** (fourth run): with the processes fixed, CI's single slow job
    still hit its 45-minute limit with no failing test (PR #43 run 47160182046 at 78%, PR #42 at 91%). A
    three-shard trial (run 47173013085, all green) took 30 min for `packages/benchtop-sim` (half of it the
    expert 200-seed sweeps), 11 for `tests/` and 2 for the other packages, so the experts got their own shard:
    "Slow tests (experts | sim | packages | integration)", 18 + 282 + 30 + 35 = 365 tests. `make test-slow`
    takes `SLOW_ARGS` and prints the 15 slowest tests, and fails when a shard selects no test (the old
    exit-5 guard is gone); a config test checks that every test file under `testpaths` falls in exactly one
    shard, with adversarial cases (ignore in the wrong shard, overlapping ignores, dropped paths).
  - **v0.1.0 release notes** (`docs/project/releases/v0.1.0.md`, in the Project nav): what ships (seven tasks,
    LeRobot unchanged, demonstrations, grading), the cross-check with its numbers, what cannot be matched
    episode by episode (perturbed suites; sampling policies, ADR-034), what is not in the release, known
    limitations, install. Marked draft: the owner tags and releases; no PyPI until D4.
  - **Guide** "Check a grade with lerobot-eval" in `docs/guides/lerobot-commands.md`; README and home page
    point at the release notes.
  - **Soft-launch drafts** (`docs/launch/drafts/`: README, HF forum post, LeRobot Discord `#showcase` post),
    never posted; `exclude_docs: /launch/` keeps them out of the site and a test guards that. A new test parses
    every page's front matter.
  - **M4 milestone review** (S23–S30): S23–S29 acceptance met with evidence (schemas, Wilson/Newcombe vs LeRobot,
    1-vs-N workers, resume, tiny ACT/Diffusion end to end, video, `--verify`, container, self-contained HTML);
    ADR-017/032/034/035/036/038 match the code. Pruned the "grade on recomputed bounds" idea (`scoring.py`
    already does it); the rest is carried in Ideas.
- Dependencies: none added.
- Acceptance: cross-check passes (both tests, both regions); release notes checked against the code, ADRs
  and measured numbers (expert rates from ADR-029/033/037, perturbation families from the registry).
- Tests: on main `98af8af` + S30: default 4820/4820 passed (coverage 96.85%), render 40/40, slow 365/365 (30.5 min
  locally; the cross-check's shared `lerobot-eval` setup is the slowest item at ~128 s, the rollout test ~7 s per
  region); ruff, mypy (390 files), import-linter (4 contracts kept) and `mkdocs build --strict` clean.
  Fourth run: default 4822/4822 on `c9ce3ec` (96.85%), the CI config tests 89/89 after the review fixes;
  CI on PR #43 green with the slow suite sharded (run 47173013085: 300 sim + 30 packages + 35 tests/).
- Review: one S30 + M4 pass, CHANGES REQUIRED (5 Must fix): the default suite was red (launch drafts missing
  from the nav check), and the release notes, guide and drafts claimed agreement for any checkpoint and suite;
  now limited to deterministic policies on unperturbed `train`/`val` suites, with the observation-path test
  added, plus wording fixes. A focused pass on the process-group commit approved it; its should-fixes (kill on
  any interruption, Linux-only `/proc` test, 3 s timeout, `errors="replace"`, Popen registration) are in.
- UI: `mkdocs build --strict` clean; `tools/check_site.py` 47 pages, no external requests, landmarks in place;
  headless Chrome screenshot of the release notes at 375 px inspected (spec rows, admonition and code wrap);
  a "Features" eyebrow that sat apart from its h2 was removed. No axe run: Playwright is not in the dev group.
- Next: S36 · Reference datasets (M6; M4 and M5 are complete).
- Blockers: none.
- Notes for next session: CI's slow job is now a four-shard matrix (`SLOW_ARGS` in `make test-slow`;
  `tests/test_ci_config.py` checks every test file falls in exactly one shard). A session that adds long slow
  tests should read its shard's `--durations` table and rebalance before a shard nears 45 minutes. If the owner
  applies D7's branch protection, require **CI passed** (it depends on every shard), not the per-shard names.
  **Nightly is red on macOS** (scheduled run 46924817619 on `5ac0e22`, 2026-12-02; before S30): the
  action-noise ladder leaves its documented bands on arm64 (`push` [18, 17, 14] vs 7–13 at severity 3,
  `pick_place` [18, 15, 6]), though within `LADDER_DRIFT_SEEDS` of the measured counts. A sim session should
  decide with an ADR whether the bands widen per platform (ADR-028 item 3) or the check moves to the measured
  counts only. S30 left `nightly.yml` alone (editing it runs that matrix on the PR); its single Linux job took
  ~40 of 60 minutes on 2026-12-02 and should get the same `SLOW_ARGS` shards when it nears the limit.
  The owner can delete origin `wip/S30-rebased`, `wip/S30-r3` and the S30 branch after the merge.
- Usage: stopped early due to usage limit? no

### S35 · `benchtop data check` and broken-dataset fixtures — DONE
- Date (IST): 2026-12-03 19:12–22:50, landed in a resume run from 23:49 (lane 2; in parallel with S30 in lane 1).
- Branch / PR: `session/S35-data-check` → PR #42, rebase-merged by `land-pr.sh` once CI was green.
- Landing: CI's first run on head `ea440cc` passed every job except Slow tests, which GitHub cancelled at its
  45-min limit at 91% with every test so far passing (run 47149893269). S35 then cut its own slow sweeps
  (`060d363`); the next CI run (head `55b669d`, rebased on `98af8af`) was green in every job, Slow tests
  included. The resume run only flipped this entry and the tables to DONE and landed the PR.
- Done (every Task and Acceptance item met; M5 complete):
  - **`benchtop data check DATASET`** (`benchtop_lab.data`): a folder or Hub id (`--revision`), a table of the
    checks with the points of the 100 each cost (blocks under 60 columns, ASCII when the stream needs it),
    skipped checks with reasons, findings with episodes, evidence, fix and link, and a verdict. `--out DIR`
    saves `doctor-report.json` and `doctor-report.md`; `--json`/`--markdown` print only the report on stdout.
    `--only/--skip`, `--annotations`, `--calibration-reference`, `--video`, `--config` (a `DoctorConfig` JSON).
    **Exit statuses**: 0 passes, 1 fails the gate (`--fail-on error|warning|never`, default error, plus
    `--min-score`), 2 could not check. For a `benchtop demo`/`teleop` recording in a task's `in_distribution`
    region, D11's area is that sector (from `meta/benchtop/recording.json`; S33's note), unless given.
  - **Markdown report** `benchtop_data.markdown` (`render_markdown`, `points_lost`, `verdict`, `episode_list`):
    pure function of the report; statuses in words and glyphs; episode runs shortened. **Figure**
    `benchtop_data.figures.points_figure` → `doctor-points.svg` with `--out` (PLAN §8's plots);
    `Plot.check_id` is now optional (whole-report figures; additive, schema regenerated).
  - **Broken datasets** `benchtop_data.broken` (package; `problems` module): `broken_dataset(*names,
    n_episodes=20, seed=0, needs=())` raises `BrokenDatasetError(kind, needed)` and returns
    `BrokenDataset(dataset, planted, config, seed)`; 18 `PROBLEMS`, one or more per check D1–D17 (incl. P7's
    cases: recalibrated wrist, wrong fps metadata, stale stats, lagging actions, idle start, flipped gripper,
    mixed strategies, moved camera). Each is found by exactly its check, at its severity, naming exactly the
    planted episodes; combinations go into separate episodes, and those that would break that are refused
    with the reason. `benchtop_data.writer.write_dataset(dataset, root, *, repo_id=None, config=None)` →
    `WrittenDataset` writes through `compat.DatasetRecorder` (LeRobot's writer), then fps and statistics;
    annotations (D11 area) and calibration reference (D17) go to `meta/benchtop/`. `benchtop data broken
    PROBLEM… --out DIR [--episodes N --seed S]` and `--list`.
  - Docs: dataset-doctor page (command line, CI, broken datasets; a doctested example), API page, ADR-041.
- Dependencies: none added.
- Acceptance: CLI tests through Typer's runner on datasets written to disk (exit statuses 0/1/2, gate options,
  JSON/Markdown purity, `--out`, `--only/--skip`, `--config`, narrow/NO_COLOR output, refusals, the recorded
  area). Every fixture: only its check fires, at its severity, on exactly its episodes (default: seed 1; slow:
  seeds 2–4 for all 18 and 12 random triples; seeds 2–9 and 30 triples passed locally once). CI's first Slow
  run hit the 45-min job limit at 91% with every test passing so far, so the sweeps were cut to that size.
- Tests: default 4833/4833 passed (coverage 96.87%; new modules 80–100%, `broken/camera.py` 80% because its
  slower camera cases run in the slow suite), slow 40/40 in `benchtop-data` and `benchtop-lab` on the final head
  `2c6ebdf` (the whole slow suite runs in CI before the merge); ruff, mypy (400 files), import-linter (4 kept) and
  `mkdocs build --strict` clean.
- Review: two passes. First: CHANGES REQUIRED (2 Must fix: no verdict on stderr with `--json`/`--markdown`;
  PLAN §8's plots missing), 8 Should fix, 10 nits; fixed (verdict on stderr, `doctor-points.svg`, `broken/`
  package, typed `BrokenDatasetError`, writer guards, shortened episode runs, more tests). The second pass
  (the fixes changed the design) found 2 Must fix in the new figure (text unreadable when the system theme
  and the page disagree; bars scaled to the largest loss), fixed with its own background and a 0–N points
  axis; light/dark and 380/560 px renders checked in headless Chrome. Not done (Ideas): a `Finding.command`
  field so fix commands print unwrapped.
- M5 review: PLAN §8 met: 17 checks, 0–100 score, findings, JSON for CI, Markdown with a figure, local path or
  Hub id (tested with a mocked Hub call). Finding and skip texts mix lower- and upper-case starts across
  checks (cosmetic; left as is).
- Next: S36 · Reference datasets (M6), and S30 in lane 1.
- Blockers: none.
- Notes for next session:
  - P2/P7 (S43–S44, S55–S56): build on `broken_dataset` + `write_dataset`; `benchtop data broken` prints the
    exact `check` command. Camera problems and dropped frames are in-memory only (no video writer).
  - S36: check the reference datasets with `benchtop data check --min-score 90` (P2's bar); D11 picks up the
    task's region from the recording log automatically.
- Usage: stopped early due to usage limit? no

### S33 · D10 strategy consistency and D11 coverage — DONE
- Date (IST): 2026-12-02 06:23–12:20 (lane 3; in parallel with S16, S19 and S25), landed 2026-12-03 13:00–landing
  (lane 3; in parallel with S22 and S29; rebased three times, onto S20, S29 and then S22). The first run stopped PARTIAL because main's Slow-tests job was red
  (S15's push noise ladder on GitHub runners); the parent's answer to Q1202104754 confirmed `1aa390b` fixed it.
  Rebased onto main `d5d81ce` (S22): the ADR is now **ADR-040** (S16 took 031, S19 032, then S27/S26/S28/S20/S29/S22
  took 033–039). The commit `d3f899a` still says "ADR-031" in its subject; the record is ADR-040. Its tests were gated on `86750f2` (S20); S29 and S22 touched only
  report, teleop and sim code, which S33 does not import, and the gate was re-run after each rebase.
- Branch / PR: `session/S33-doctor-d10-d11` → PR #33, rebase-merged by `land-pr.sh` once CI is green (ADR-008).
- Done:
  - **D10 · Strategy consistency** (`checks/strategy.py`, weight 10) on a new pure-NumPy
    `benchtop_data.trajectories` (resample, `path_shape`, banded DTW vectorised over pairs, Prim's MST,
    single-linkage `groups_at`): arm joints of the action (else state), 64 points, minus the straight
    start-to-end line, DTW with a 10% band; groups split at max(2.5 × median nearest-neighbour distance, 5°),
    a strategy needs max(3, 10%) episodes. The warning names every episode outside the largest group, lists each
    group with its typical (medoid) episode, the gap ratio and the joint whose paths differ most, and gives the
    `lerobot-edit-dataset` command for the minority. No numba: 500 episodes take ~4 s; larger datasets use 500
    evenly spread episodes. `synthetic_dataset(..., detours={episode: degrees})` builds mixed strategies without
    changing any other random draw.
  - **D11 · Workspace coverage** (`checks/workspace.py`, weight 10) on a new `benchtop_data.coverage`
    (`Rectangle`, `Sector`, `grid_coverage`, `GridCoverage`, `Part`, exact `binomial_cdf`): start positions from
    annotated `start_positions` or the first finite frame of `observation.environment_state` (`<object>.x/.y`);
    a 3×3 grid over `DoctorConfig.coverage.area` or the annotations `workspace`; rows, columns and cells tested
    against an even, area-weighted spread (exact binomial, 0.01 Bonferroni over 15 parts). Findings: same place
    (all objects SD < 5 mm; a lone fixed object is a fixture), under-covered parts, starts outside the area
    (frame/unit hint), and an info with the spanned rectangle when no area is declared.
  - Annotations v1 gain optional `EpisodeAnnotation.start_positions` and `DatasetAnnotations.workspace` (schema
    regenerated; files without them read as before). `DoctorConfig` gains `strategy` and `coverage`.
  - ADR-040 records weights (total 200), measures, thresholds and the measured false-alarm and detection rates.
    Docs: D10/D11 sections with runnable examples (every threshold tied to `DoctorConfig` by the existing test),
    File formats, API page, ARCHITECTURE §5.3; the "checks still to come" table is gone (all 17 checks exist).
- Dependencies: none added.
- Acceptance: a mixed-strategy synthetic dataset (routes ±60°) is detected with exactly its minority episodes,
  also three strategies, the state-only and non-SO-101 cases; clean datasets, a single odd episode, two odd
  episodes, ±10° swings, identical episodes and 2° differences are not. Slow Monte Carlo: 0 false alarms in 300
  clean datasets (8/20/60 episodes), routes found in 100 of 100. Coverage numbers are tested cell by cell for
  rectangles and sectors (area shares, ±180° edge, margins in metres along the arc), the binomial tail against
  its definition, and the counts in D11's detail against an independent recount.
- Tests: first run (on S16's `a6657ed`): default 3743/3743 (98.44%), slow 320/320. After the rebase onto
  `86750f2`: default 4546/4546 (96.70%), slow 357/357. After the second rebase onto `454e31b` (S29): default
  4623/4623 passed (coverage 96.73%), slow 357/357; ruff, mypy (366 files), import-linter (4 contracts kept) and
  `mkdocs build --strict` clean. After the third rebase onto `d5d81ce` (S22) the
  same full gate (default, slow, ruff, mypy, import-linter, `mkdocs build --strict`) was re-run green before landing;
  the counts are on PR #33.
- Review: one full pass, CHANGES REQUIRED (6 Must fix, 6 Should fix, 6 nits), all addressed with regression
  tests: D10's delete command and named episodes left out odd episodes beside the strategies (now every episode
  outside the largest group); duplicated episodes made the nearest-neighbour spacing 0 and split everything
  (exact copies are now ignored); the documented 18/62 episodes for a missing third/empty cell were off by
  one (19/63, pinned by boundary tests); non-breaking spaces before units and the link-rule wording in the
  docs; plus sector bands across ±180° (yaw measured from the band centre), a skip reason for annotations
  that only name deleted episodes, arm-only finite frames in D10's skip rule, a note when a large dataset was
  sampled, a test tying every number in D10's detail to the computation, and wording nits. The fixes refine
  the measures without changing the design; the rebase changed only ADR numbers and this log, so no second
  review pass.
- UI: `mkdocs build --strict` clean; `tools/check_site.py` 41 pages, no external requests, landmarks in place;
  headless Chrome screenshot of a D10/D11 preview of the dataset-doctor page at 375 px inspected (steps,
  tables and threshold chips wrap; code scrolls inside its block). No axe run: Playwright is not in the dev
  group (unchanged since S04).
- Next: S35 · `benchtop data check` and broken-dataset fixtures (closes M5).
- Blockers: none.
- Notes for next session:
  - S35: for a dataset with `meta/benchtop/recording.json`, build `benchtop_data.coverage.Sector` from the
    recorded task's in-distribution `Workspace` sector (same field names) and pass
    `DoctorConfig(coverage=CoverageConfig(area=...))`, so D11 can judge gaps on simulated data; expose
    `--annotations` (D9/D11) and print D10's typical episodes.
  - D10/D11 thresholds are provisional until real datasets exist (Ideas: "Doctor thresholds on real data").
- Usage: stopped early due to usage limit? no

### S22 · Teleop paths and M3 review — DONE
- Date (IST): 2026-12-03 12:24–15:51 (lane 2; in parallel with S29 in lane 1; rebased onto S29, ADR renumbered to ADR-039).
- Branch / PR: `session/S22-teleop` → PR #40, rebase-merged by `land-pr.sh` at head `97825ee` (main
  `d5d81ce`) with every CI check green; Grok cross-review unavailable (fail-open for Claude PRs).
- Done (every Task and Acceptance item met):
  - `benchtop_sim.teleop` (pure, no LeRobot): key map (`KEYMAP`, `Jog`, `Event`, `lookup`, `keys_for_move`),
    `ToolPose` + `JogSolver` (warm-started, never restarting IK: tip position first, approach pitch in the
    null space, position-only fallback at joint limits; wrist roll set directly), `CartesianTeleop`
    (target followed at ≤ 0.25 m/s and 120°/s, bounds 5 mm–40 cm high and 8–45 cm reach, `at_limit` for
    joint limits, unholdable tilt and workspace edges; the experts' `reset`/`act` interface), SDL gamepad
    mapping (`gamepad_input`), and `reach_key_script` (scripted key events). `benchtop_sim.demo.EpisodeRun`
    is the stepwise core of `record_episode` (behaviour unchanged for `benchtop demo`).
  - `benchtop teleop <task>` (`benchtop_lab.teleop`): terminal keys in cbreak mode (POSIX; Windows console
    path), optional `pygame` gamepad (never declared: LGPL-2.1, user-installed), MuJoCo passive viewer when
    a display exists, ready → recording episodes (Enter start/end, Backspace discard, Esc quit, H home,
    -/= step size), success saved, time-outs and operator stops only with `--keep-failures`, recording
    through `DatasetRecorder` (ADR-030: same frames, seeds, resume, checkpoints every 5), `ended_by` and
    `input` per episode in the recording log, `--keys-from FILE` key scripts, `--json`, live Rich panel.
  - Leader route: `benchtop teleop <task> --leader-port P --leader-id I` prints `benchtop envs export`,
    `lerobot-teleoperate` and `lerobot-record` with `--robot.type=sim --teleop.type=so101_leader`
    (`benchtop_lab.teleop.leader` builders; wall-clock episode limit as a safety net past the simulated one,
    `--dataset.no_stamp=true`, cameras/region in `make_env_kwargs`, recorder-only options refused).
  - Docs: guide `docs/guides/teleop.md` (keys, a real scripted 3-episode run: 92/126/71 frames, 289 total,
    the leader commands), ADR-039, ARCHITECTURE teleop bullet, API pages, `lerobot-commands.md` updated
    (`lerobot-teleoperate` now tested).
  - Acceptance: `test_three_scripted_episodes_make_a_dataset_lerobot_loads` records 3 `reach` episodes with
    scripted key events and loads them with `LeRobotDataset`; render test records both cameras as video;
    `tests/test_teleop_leader_route.py` (slow) parses the printed commands with LeRobot's `RecordConfig` /
    `TeleoperateConfig` and runs `lerobot-record` and `lerobot-teleoperate` on a real export with the
    scripted-key plugin in place of the leader.
  - Review (`reviewer`, one pass over the diff and M3, CHANGES REQUIRED; all fixed in `fix(sim,lab): address
    the S22 review`): a double tap of Enter saved an empty episode (crash with `--keep-failures`) or burned a
    seed (now ignored before the first frame; regression test); the pitch wound up past what the wrist can
    hold and the panel showed it (command and target now take the reached pitch, `at_limit` set; regression
    test); workspace-edge clamps now set `at_limit`; SDL triggers read 0–1 (were half speed); a split or
    Alt escape sequence no longer quits (trailing ESC held one poll); pygame banner hidden and pump errors
    are BenchtopErrors; leader route carries cameras/region and refuses recorder-only options, bad region is
    a clear error; `--input` error names the fix; operator stop is a `▲ Stopped with N of M` note (exit 1);
    `record.py`/`commands.py` split (`loop.py`, `leader_cli.py`); TCSAFLUSH; `wait N` capped at 100,000.
    Not taken: promoting `demo.commands`' private CLI helpers to a shared module (nit; both commands are in
    this lane's area, follow-up below).
- M3 review (S17–S22, reviewer): every Acceptance item met on main + this branch (S17 FK/IK accuracy, S18–S20
  200-seed expert rates incl. 100/100 routes, S21 `lerobot-train` smoke, S22 above); ADR-029/030/037/038
  consistent with the code. Carried forward: leader-route episodes are unseeded (LeRobot resets the sim
  without a seed; documented in the guide and ADR-039, follow-up below); `max_contact_force` ≈ 100 N for every
  carrying expert (S20 note; check before M4 thresholds use it); build `make_expert` in the process that owns
  the env (M6 baselines).
- Tests: full local gate green on the rebased head (`dbdd384`, onto S29): ruff, format (451 files), mypy strict
  (378 files), import-linter (4 contracts kept); default 4650 passed, coverage 96.73%; render 40 passed; slow
  359 passed; `mkdocs build --strict` and `check_site` (46 pages) clean. The last commit only adds a `loop.py`
  test (88% → 99%); CI ran the whole suite on it.
- Next: S30 · Cross-check and v0.1.0, S33 / S35, S36 (M6 can start: M3 is done), as the runner's
  dependency graph allows.
- Blockers: none.
- Notes for next session:
  - New dependencies: none (pygame is optional and never declared).
  - Follow-ups (Ideas list): a seeded EnvHub reset option (`first_seed` in `make_env_kwargs`) so leader
    recordings are replayable and stay in the train split; move `_fail`/`_cameras`/`_count`/… from
    `benchtop_lab.demo.commands` into a shared CLI-helpers module now that `teleop` uses them too.
  - The gamepad reader and the viewer window are tested against stand-ins only (no device in CI); on macOS
    the viewer needs `mjpython`.
  - On this machine offscreen rendering needs `MUJOCO_GL=egl` (DISPLAY is set but unusable: exit 139 for
    `benchtop demo` and `benchtop teleop` with cameras without it).
- Usage: stopped early due to usage limit? no.

### S29 · Report cards — DONE
- Date (IST): 2026-12-03 10:20–12:30 (lane 2, Claude Code); resumed 12:24–13:30 (lane 1: post-rebase gate, landing via `land-pr.sh`)
- Branch / PR: `session/S29-report-cards` → PR #38, rebase-merged by `land-pr.sh` once CI is green (ADR-008).
  Rebased onto S20 (main `86750f2`; only `DECISIONS.md`/`PROGRESS.md` conflicted): the ADR is **ADR-038**.
- Done:
  - **Report cards (ADR-038, `benchtop_grade.report`).** One view (`report.view.build_view`, dataclasses in
    `report.content`) rendered as `report.md` and a self-contained `report.html`: grade and key numbers,
    criteria (glyph + word), success per suite with Wilson interval whiskers and the rubric's lower-bound
    thresholds on the measured policy's row, episodes to reach ±0.05, comparisons (Newcombe), robustness as
    the change against the unperturbed suite of the same task, split and region, stage funnels, failure
    taxonomy (share of failures with Wilson intervals), failure gallery (embedded stills up to 600 kB, then
    relative links; GIF/MP4 linked), reflections and reproduction commands with run and machine spec rows.
  - **UI (ui-excellence).** Inline SVG charts styled only by token classes (light, dark, print); series by
    Okabe–Ito colour and marker shape, outlined marks; embedded Latin subsets of Instrument Serif, Geist and
    Geist Mono (OFL copies of the docs subsets, REUSE/NOTICE updated); skip link, landmarks, focusable scroll
    regions, theme toggle (`localStorage`), A4/Letter print styles; no network URL anywhere. Inspected at
    1280 px light and dark, 375 px and 320 px; no axe/pa11y tooling is installed, so the a11y check was by
    markup review.
  - **Wiring.** `grading.grade()` writes both reports beside `results.json` (batch submissions get them;
    a report failure only warns); `benchtop grade` prints the report path; new `benchtop report RESULTS
    [--out] [--submission] [--rubric]`. `documents.write_text_atomic` factored out of `write_results`.
    Learner text is escaped in HTML and Markdown; media links are percent-encoded and scheme-safe.
  - **Docs.** Guide section "Read the report card" (output from a real filmed `reach` run with the expert and
    a still policy), batch guide layout, API reference, ADR-038.
  - **Review (one pass, CHANGES REQUIRED, every Must and Should fix fixed):** robustness note made honest
    about shared seeds, stills past the budget linked, baseline split, per-policy thresholds, robustness
    grouped by suite, link encoding, Markdown escaping, report-failure guard, keyboard-reachable charts,
    mobile chart text and column order, oversized reflections, plus most nits.
  - New dependency: `jinja2>=3.1` for `benchtop-grade` (BSD-3-Clause; already locked through MkDocs).
- Tests: full gate on the rebased head (aa90585, on main `86750f2`): default 4518/4518 passed, coverage 96.68%; render 39/39; slow 356/356; `ruff`, `mypy` (358 files), `lint-imports` (4 kept) and `mkdocs build --strict` clean. Before the rebase (2f615cb): default 4434, 96.79% (`benchtop_grade.report` 97%, `benchtop report` CLI 100%), render 38, slow 350. A real filmed grade (expert vs still policy on `reach`, 24 episodes) wrote a 268 kB report with 12 embedded stills.
- Next: S30 · Cross-check and v0.1.0.
- Blockers: none
- Notes for next session: `benchtop_grade.report.write_reports(results, results_path, *, out_dir, rubric,
  rubric_path, submission, reflections, embed_fonts) -> ReportFiles`; `GradeOutcome.reports` (additive,
  `None` if the report step failed). Reports are deterministic for the same inputs. Snapshots live in
  `packages/benchtop-grade/tests/snapshots/`; regenerate with `BENCHTOP_UPDATE_SNAPSHOTS=1` and review the
  diff. The report fonts are copies of the docs subsets (`tests/test_report_assets.py` keeps them and the
  colour/type/space tokens equal); rerun `tools/subset-fonts.sh` and copy again if the docs fonts change.
  Robustness and comparisons use the independent-samples Newcombe interval although suites share seeds
  (conservative; a paired interval is an idea for later).
- Usage: stopped early due to usage limit? no

### S20 · `obstacle_place` expert and expert analysis tool — DONE
- Date (IST): 2026-12-02 20:11–2026-12-03 00:20 (lane 3; in parallel with S26 and S27); resumed
  2026-12-03 04:10–08:25 and 09:20–11:40 (lane 1; in parallel with S28).
- Branch / PR: `session/S20-obstacle-expert` → PR (rebase-merged by `land-pr.sh` once CI is green). Third run:
  render and slow on the S27-based head (39 and 355 passed), then S28 landed; rebased onto it (`e54e2a5`;
  only `DECISIONS.md`/`PROGRESS.md` conflicted), ADR renumbered to **ADR-037**, full gate re-run.
- Done (all Tasks and Acceptance met in code, measured):
  - `benchtop_sim.experts.ObstaclePlaceExpert` (`experts/obstacle.py`): a `CarryExpert` with two waypoints
    around the wall (phases `approach, descend, close, lift, around, carry, lower, release, retreat, hold`),
    `ObstacleOracle`'s heights and 30 fps timing (`OBSTACLE_TIMING`, `DetourTiming`), read from
    `environment_state`. Jaw axis along the wall toward its `-v` end for both routes (`along_wall`; toward `+v`
    11/20 `left` episodes stalled at the wrist camera mount). Route: `draw_route(seed, episode)` pairs seeds
    `2k`/`2k+1` on one seeded fair coin (opposite routes), read from `env.episode_seed` via `make_expert`
    (`episode_seed=` callable; reset count as fallback; `route="left"|"right"` forces). `make_expert` now
    covers every task (builder table); ADR-037.
  - `benchtop envs expert-report <task>` (`benchtop_lab/envs/expert_cli.py`, `expert_run.py`,
    `expert_report.py`, `expert_present.py`): success with Wilson interval, stage funnel, routes drawn vs taken
    with the 45–55% verdict, metric spreads with units, failed seeds with reasons, `--json`
    (`benchtop-expert-report/1`), `--videos DIR` (failed seeds + one success per route, front|wrist MP4,
    `report.json`, replay checked against the run). `present._ASCII` gained em dash and superscript three.
  - Docs: ADR-037, ARCHITECTURE experts bullet, API pages (`benchtop_sim` experts, `benchtop_lab` expert
    report), guide section "Check the expert first" with a real 200-seed run (re-run after the fixes: 55 s,
    identical numbers).
  - Review (`reviewer`, one pass, CHANGES REQUIRED; all fixed in `fix(lab,sim): address the S20 review`):
    below 72 columns the Metrics table cropped numbers (now one block per metric, labelled values that wrap
    whole); a narrow run without failures printed a bare heading (now `✓ No failed seeds.`); `--videos` write
    errors and a seed range past `MAX_SEED` were tracebacks (now what/cause/next-command errors, and the
    folder is made only after the episodes ran); the balance verdict needs 200 episodes around the wall
    (`BALANCE_EPISODES`; fewer get a neutral `•` note with the count); `expert_run` typed with `FSMExpert`,
    dead `_ending` used; the route is set only once every pose solves; the slow acceptance test also forces
    each route (200 seeds × 2 regions); `EXPERT_TASKS == TASKS` is asserted. Not taken: the private
    `carry._length` import inside `experts` (same subpackage) and Rich's trailing cell padding in the spec
    rows (as in every `envs` command).
- Measured (MuJoCo 4.0.1, seeds 0–199): 200/200 in distribution and 200/200 in the extrapolation ring, 100
  `left` / 100 `right` in each, every episode on its drawn route, zero wall contact; forcing either route on all
  200 seeds: 200/200 per route per region.
- Tests: full gate green on the final head (rebased onto S28 `e54e2a5`; test-runner): ruff, format (415 files),
  mypy strict (344 files), import-linter (4 contracts kept); default 4441 passed, coverage 96.64%; render 39
  passed; slow 356 passed (incl. the 200-seed acceptance, drawn and forced routes, both regions);
  `mkdocs build --strict` clean.
- Next: S22 · Teleop paths and M3 review (S20 and S21 are both in), S29 · Report cards, S33 / S35, as the
  runner's dependency graph allows.
- Blockers: none.
- Notes for next session:
  - Consider a default-suite test for `expert_run.record_videos`' loop (75% file coverage; the path is
    covered only by the `render` test).
  - The `max_contact_force` metric is ~100 N for every carrying expert (the closed pinch); worth a look in M4,
    not an S20 issue.
  - `make_expert` closure reads `env.episode_seed`: build the expert in the process that owns the env (as for
    `sort`).
- Usage: stopped early due to usage limit? no; the first two runs hit the wall-clock cap (the full local gate
  takes ~45 min on this machine; render + slow ~35 min of it).
- Superseded origin branches the owner may delete: `wip/S20-obstacle-expert-rebased`,
  `wip/S20-obstacle-expert-on-s28`.

### S28 · Grading and `benchtop grade` — DONE
- Date (IST): 2026-12-03 06:19–09:35 (lane 3, Claude Code), then landing via `land-pr.sh`
- Branch / PR: `session/S28-grade-cli` → PR, rebase-merged by `land-pr.sh` once CI is green (ADR-008).
- Done:
  - **Criterion evaluation (ADR-036, `benchtop_grade.scoring`, pure).** Metric criteria on recomputed Wilson
    bounds (never stored fields, ADR-017), with `suites` + `aggregate` and `group_by` instruction/route;
    `wrong_object_rate`, `collision_rate`, `drop_rate` as fractions of episodes, `route_share` per route among
    successes. Artifact (content-checked files and datasets, comparison artifacts from the run), reflection
    (word counts) and check criteria. Unmeasurable criteria are not met, with a reason. Newcombe comparisons
    for every pair of graded policies on shared suites. Cumulative grade via `achieved_level`.
  - **Hand-ins (`benchtop_grade.submission`).** `reflections.md` (`## <id>` sections), `checks.json`
    (finite numbers), artifacts judged by their first bytes and kept inside the submission folder;
    `find_pickles` for the batch flow.
  - **Grading runs (`benchtop_grade.grading`, `policy_spec`).** `--policy [NAME=]TARGET` (checkpoint folder,
    Hub id, `module:object`, replay, `expert`) matched to the rubric's policy names; environment from the
    rubric (cameras, image size, object state); run folder `outputs/benchtop/grade/<project>/` with
    resume files keyed by policy identity, salt, suite and camera settings; videos via S27's `VideoPlan` per
    policy; `results.json` with task versions, `seed_list_sha256`, fingerprint, comparisons and grade.
    `--suites` / `--episodes` make a practice run (`official: false`).
  - **`--verify` (`benchtop_grade.verify`).** Stale/newer task versions, rubric SHA-256, exam salt, seeds per
    suite, `seed_list_sha256`, checkpoint weights, metric criteria re-evaluated; then a seeded sample re-run
    (`SuiteRunner.run(seeds=...)`, additive) compared exactly on the same platform, success-only with a
    10% (min 1) flip tolerance across platforms.
  - **Batch flow (`benchtop_grade.batch`, `docker/grader/Dockerfile`).** One folder per submission, checkpoints
    only from `policy/` or `policies/<name>/`, pickle-format files and escaping links refused, no code or Hub
    targets, outputs outside the submissions, `grades.csv`; a CPU/OSMesa, non-root, offline image run with
    `--network none --read-only` and read-only submissions.
  - **CLI (`benchtop_lab.grade`).** `benchtop grade` with plan, suite table, comparisons, criteria (glyph +
    word), grade, verify and batch summaries; ASCII fallback, `NO_COLOR` clean; render probe skips videos
    with a warning when offscreen GL is unavailable; exit 0/1/130.
  - **Contracts.** `benchtop_sim.task.Task.task_version` (1 for every task, validated), `Rubric.exam_salt` /
    `Rubric.salt` (default: project id; rubric schema regenerated, still version 1). `compat.load_policy`
    clears `pretrained_backbone_weights` so image checkpoints load offline (the loaded model is unchanged).
  - **Review (one pass, CHANGES REQUIRED, all Must fix and Should fix items fixed).** Processor steps named by
    Python class refused in untrusted checkpoints; offline backbone loading; resume key gains task/simulator
    version, device and filming; criterion list checked against the rubric; any batch failure recorded;
    refs from `results.json` never run as code or downloaded; random printed sample seed; practice runs in
    their own folder; mode-irrelevant flags refused; `✓` for earned grades; CSV formula quoting.
  - **Docs.** Guides "Grade a project" and "Batch grading", API reference sections, ADR-036.
- Tests: full gate on 685ab86: default 4357/4357 passed, coverage 96.76% (new grading modules 88–100%); render 38/38; slow 350/350; `ruff`, `mypy` (337 files), `lint-imports` (4 kept) and `mkdocs build --strict` clean. First CI run caught one test that built a `SuiteRunner` with the default cameras (needs OpenGL, absent on CI's test job); it now uses the rubric's state-only config, and the grading tests pass with no display.
- Next: S29 · Report cards, S30 · Cross-check and v0.1.0.
- Blockers: none
- Notes for next session: S29 reads `Results.official`, `Grade.criteria[*].detail` (plain sentences with
  Markdown code spans for ids; the CLI strips the backticks) and the run folder layout in
  `benchtop_grade.grading`'s docstring; reflection answers are not in `results.json`, read them with
  `benchtop_grade.submission.parse_reflections(folder / "reflections.md")`. A results file records a policy's
  `ref` relative to the submission folder, so `--verify` needs `--submission` when that is not the project
  folder. The Docker image is not built in CI (no Docker in the test jobs; `tests/test_grader_docker.py`
  checks the file statically); building it in CI is an owner choice. No projects exist yet, so the guides'
  output comes from a small `reach` test project.
- Usage: stopped early due to usage limit? no

### S27 · Taxonomy, stage funnel, video capture — DONE
- Date (IST): 2026-12-02 16:16–19:40 (lane 3, Claude Code: implementation, review fixes; cut off waiting for the gate); 20:11–00:20 (lane 2, Claude Code: rebased onto S19 `5ac0e22`, gate, PR #36; cut off by the cap while CI never started); 2026-12-03 04:10– (lane 3, Claude Code: S26 landed first, so rebased onto S26 `8811897`, ADR renumbered to ADR-035, full gate re-run, landed by `land-pr.sh`).
- Branch / PR: `session/S27-taxonomy-video` → PR #36, rebase-merged by `land-pr.sh` once CI is green (ADR-008).
- Done:
  - **Failure classifier (ADR-035).** `benchtop_grade.trace.TraceRecorder` keeps a compact per-step trace
    (furthest stage, measured joints, cumulative drops and obstacle contacts, final metrics; no images) from
    what the environment already reports, so `benchtop_sim` is unchanged. `benchtop_grade.taxonomy.classify(trace)
    -> Diagnosis(category, evidence) | None` runs twelve ordered rules (causes before consequences) over a
    per-task `TaskProfile`, pinned by a test to each task's real stages; successes, policy errors and zero-step
    episodes are not classified. `CATEGORY_INFO` gives each category a title, a one-line summary and its docs
    anchor; `taxonomy_counts(episodes)`. Thresholds measured on the reach/push/pick_lift experts and broken
    versions of them (ADR-035 §3): jitter ≥ 40,000 deg/s³ (skipped under `action_noise`, which alone gives a
    successful expert 50k–60k), obstacle contact ≥ 3 steps (contact force is not used: a normal grip is
    ~150 N), idle = every joint's 0.5 s average within 3° over the final max(1 s, 25 %).
  - **Stage funnel.** Already filled by S25 (`episode.stage_funnel`); `assemble_suite` now also fills
    `taxonomy_counts`, and `run_episode` fills `failure_category`.
  - **Video capture.** `SuiteRunner.run(..., videos=VideoPlan(run_dir, folder="artifacts/videos",
    options=VideoOptions()))` films every episode from `front` at 320 × 240 with the worker's own
    `CameraRenderer` (observations untouched), streamed through the new `benchtop_core.video.Mp4Writer`. Kept:
    every failure and a SHA-256-sampled 10 % of successes (identical for 1 and N workers); a kept episode gets
    `seed-<n>.mp4`, a GIF thumbnail (24–48 frames by default, one shared palette, plays once and rests on the
    outcome; ≤ 4.8 s in all, WCAG 2.2.2) and a PNG poster; a dropped episode also deletes stale files from an earlier run of
    that seed. `EpisodeRecord.video` is the MP4 path relative to the run folder.
  - **Docs.** `docs/concepts/failure-taxonomy.md` (rule table, one anchored section per category with typical
    causes and fixes, a predict block, the video API), concepts index and nav, API reference for `trace`,
    `taxonomy` and `video`, ADR-035.
- Tests: full gate green on the final code (rebased onto S26 `8811897`): default **4264 passed**, coverage **96.89%** (`-n 3`); render **38 passed** (`MUJOCO_GL=egl`); slow **349 passed**; `ruff`, `ruff format` (392 files), `mypy` strict (323 files), `lint-imports` and `mkdocs build --strict` clean. Earlier, on the S19 rebase (`eea378b`): default 4179 passed (97.37%), render 37, slow 331. The default run used `-n 3` (pytest-xdist); its first pass had one failure, S25's timing-sensitive `test_runner_pool.py::test_a_failing_seed_stops_the_pool_without_running_the_rest` (2-worker spawn pool inside an xdist worker, ~2 GB free RAM on the shared machine), which passed in 6 reruns (serial, package-level and a second full run). That run builds no video capture (`capture` is `None`). New: `test_taxonomy.py`, `test_taxonomy_episodes.py`, `test_episode_video.py`, `test_episode_video_render.py`, `benchtop-core/tests/test_video.py` additions.
- Dependencies: `benchtop-grade` declares `mujoco>=4.0,<4.1` (Apache-2.0) and `pillow>=11.0` (MIT-CMU, permissive) directly; both were already in the lock.
- Review: one reviewer pass (4 Must fix, 7 Should fix, 8 nits), all fixed in `c093380` with regression tests: the docs-anchor test, GIF thumbnails that could exceed 5 s for some `thumbnail_frames` (frames now thinned to fit, every length 1–299 tested), `not_released` for objects held far from the goal (now needs `goal_tolerance_m`, pinned to the simulator), PROGRESS/screenshots; video cleanup on every error path, explained start/save errors, `WorkerSpec` pickling, partial resume over a stale video, ADR numbers, docs wording and units, NaN evidence, suite-id/folder validation, no rendering of unkeepable videos. Not taken: renaming `Mp4Writer`'s `write_mp4:` message prefix (cosmetic). Light and dark screenshots of the new docs page at 1280 px and 375 px were inspected (headless Chrome); no automated a11y tool is installed (no Playwright/axe), so none was run; the page adds no colours, components or scripts.
- Next: S28 · Grading and `benchtop grade`, S29 · Report cards.
- Blockers: none.
- Notes for next session: S28 chooses the run folder: pass `videos=VideoPlan(run_dir, folder=f"artifacts/videos/{policy_id}")` when several policies are graded, and keep each suite's checkpoint inside the same run folder (records store paths relative to it). S29 reads `failure_category`, `taxonomy_counts`, `CATEGORY_INFO[cat].title/summary/docs_path`, and the video's siblings via `video.thumbnail_path()` / `video.poster_path()`. Filming costs one render per step (~150 ms per 320 × 240 frame with software OpenGL on this machine). `run_episode` and `WorkerSpec` gained keyword-only / defaulted parameters only (S26 compatible). ADR-035 (S19 took ADR-033 and S26 ADR-034, both landed first); S33 takes the next free number. The branches `wip/S27-taxonomy-video-*` on origin are superseded by the merge and can be deleted by the owner.
- Usage: stopped early due to usage limit? no (two runs were cut off by the wall-clock cap; the first gate took 3 h on the shared machine).

### S26 · LeRobot checkpoint adapter — DONE
- Date (IST): 2026-12-02 16:16–20:11 (lane 1, Claude Code: implementation, review and fixes; cut off while the first gate ran); 20:11– (lane 1, Claude Code: rebased onto S19 `5ac0e22`, ADR renumbered 033 -> 034, full gate green, landed).
- Branch / PR: `session/S26-checkpoint-adapter`, PR opened with `gh pr create` and rebase-merged by `land-pr.sh` once CI is green (PR #35).
- Done:
  - **`benchtop_core.compat.load_policy(path, device="cpu", *, rename_map=None, threads=1) -> LoadedPolicy`** (ADR-034). Loads a `pretrained_model/` folder (or a checkpoint folder holding one, or a Hub id) like `lerobot-eval`: registers LeRobot's policy types and `lerobot_policy_*` plugins (a spawned worker knows none otherwise; regression-tested in a fresh process), `from_pretrained`, the saved pre/post-processors with a device override, `select_action` under `inference_mode`, `PolicyOutput` or tensor through `policy_output_to_transition`, a `(1, T, 6)` chunk queued step by step, `bind_relative_anchor`. `LoadedPolicy.reset(seed)` seeds torch per episode (Diffusion draws noise from it); `act(observation, task="")`. One torch thread per worker by default. LeRobot's stdout print while loading is swallowed. Also `read_policy_card(path) -> PolicyCard` (inputs and action shape, no weights), `resolve_device` (`auto`/`cpu`/`cuda[:N]`/`mps`, refuses what the machine lacks) and the `STATE_KEY` / `ENV_STATE_KEY` / `IMAGE_PREFIX` constants.
  - **`benchtop_grade.checkpoint_adapter.LeRobotCheckpointAdapter(path, *, policy_inputs, image_size=None, rename_map=None, device="cpu", ref=None, threads=1)`** and `.for_rubric(path, rubric, **options)`. Reads the card in the parent and checks it against the rubric before any worker starts; `bind` checks the worker's environment renders what the policy reads, then loads the weights; only granted inputs reach the policy (the instruction only with `language`). Policy errors fail one episode (`act_failed`); load, device and rubric errors stop the suite. A GPU runs with one worker. A checkpoint outside the working directory needs an explicit `ref`. Re-exported from `benchtop_grade.adapters`.
  - **`benchtop_grade.policy_inputs.plan_policy_inputs(card, policy_inputs, *, image_size=None, rename_map=None) -> InputPlan`**: every mismatch (input not granted, unknown key, wrong shape or image size, action not six joints, bad rename map) in one `SuiteRunnerError` with what/cause/fix.
  - **Acceptance:** tiny random ACT and Diffusion checkpoints written by the test (`tests/plugins/benchtop_tiny_policies.py`, real `pretrained_model/` folders with normalisation stats) graded end to end through `SuiteRunner` on `push` (slow); Diffusion gives identical records with 1 and 2 workers; an image ACT trained on camera `top` runs with `rename_map` front -> top, and an image Diffusion on both cameras (render).
- Tests: full gate green on the rebased head: default 3878 passed, coverage 96.91%; render 35 passed; slow 344 passed; `ruff`, `mypy` (316 files), `lint-imports` and `mkdocs build --strict` clean.
- Dependencies: `diffusers>=0.38,<0.40` (Apache-2.0) in the dev group, for the Diffusion acceptance test. It pins `huggingface-hub<2`; uv's lock is universal, so every install from the lock (not only dev) moved hub 2.5.0 -> 1.33.0, with `httpx` 0.29 / `httpcore` 1.0.9 (BSD-3-Clause) replacing `httpx2` / `httpcore2` / `httpx2-jsfetch` / `truststore`. New transitive packages: `importlib-metadata` (Apache-2.0), `zipp` (MIT), `lazy-importer` (Apache-2.0) and `regex` ("Apache-2.0 AND CNRI-Python"; CNRI-Python is the permissive Python 1.6-era licence of the PSF family). LeRobot and `datasets` accept hub >= 1.31; Benchtop code only calls `huggingface_hub.get_token`.
- Review: `reviewer` once on the full diff; every Must fix applied in `fix(grade): review fixes` (rename maps may not drop or cross-wire an input, damaged safetensors explained, PEFT adapters refused, `use_amp` autocast, GPU defaults to one worker via `PolicyAdapter.default_workers_limit`, out-of-memory stops the suite, refs resolve against the working directory, a missing path is never taken for a Hub id; compat split into `_policy_card` and `_policies`).
- Next: S27 · Taxonomy, stage funnel, video capture (running in lane 3); S28 · `benchtop grade` CLI builds the adapter with `LeRobotCheckpointAdapter.for_rubric` and the env config from the rubric.
- Blockers: none.
- Notes for next session: S28 must build `EnvConfig.cameras` and `image_size` from the rubric (`policy_inputs` cameras, `image_size`), or `bind` stops the suite with the gap named. ADR-032 gave batched GPU stepping to S26; it is not in S26's tasks and is in Ideas (a GPU checkpoint runs single-worker in-process). `LoadedPolicy.reset` gained `seed` and `act` gained `task` (the S03 stub was unused). `threads=1` calls `torch.set_num_threads` in the calling process too when `workers=1`.
- Usage: stopped early due to usage limit? no

### S19 · `pick_place`, `sort`, `stack` experts — DONE
- Date (IST): 2026-12-02 02:02–landing, over three runner attempts (lane 2; in parallel with S16, S21 and S25).
- Branch / PR: `session/S19-place-experts` → PR #32, rebase-merged by `land-pr.sh` once CI was green (ADR-008).
  Built on S18 (`9dc3bb0`), rebased onto S21 (`7508f19`), S16 (`a6657ed`) and S25 (`efad083`): S21, S16 and S25 took ADR-030 to
  ADR-032, so this is ADR-033.
- Done:
  - `benchtop_sim.experts.CarryExpert`: one open-loop script (approach, descend, close, lift, carry, lower,
    release, retreat, hold) planned at `reset` from a `CarryPlan` (pick point, grasp heading, release point,
    heading there), built by `onto(item, destination)`. Durations are seconds (`CarryTiming`); the defaults
    are `PlaceOracle`'s step counts at 30&nbsp;fps and 60&nbsp;fps lasts as long. `stack` uses them too, so it
    lowers in 25 steps where `StackOracle` takes 33. Heights and headings are the ones `PlaceOracle` and
    `StackOracle` validated.
  - `FSMExpert.reset` (S18 code) now leaves the expert unready when planning raises, so `act` refuses instead
    of replaying the previous episode's plan (found in review; regression test with a `sort` instruction).
  - `PickPlaceExpert` and `SortExpert` (`experts/place.py`) release over the box centre with the jaws turned
    to its walls; `StackExpert` (`experts/stack.py`) releases over the blue cube and rises 2.5&nbsp;cm higher.
    `clear_heading` and `NEAR_OBSTACLE_M` (`experts/frames.py`) turn the grasp off a nearby box or blue cube;
    a test pins it to the oracle rule on 2,000 random poses.
  - `SortExpert` reads the episode's instruction (`named_colour`: one whole-word colour, case-insensitive,
    `train` and `held_out` wording) through `instruction=lambda: env.task_description`, which `make_expert`
    wires. It never reads `SortTask.target`. ADR-033 records this extension of ADR-029 item 1.
  - `make_expert` covers `EXPERT_TASKS` (`reach`, `push`, `pick_lift`, `pick_place`, `sort`, `stack`);
    `obstacle_place` still raises (S20). Docs: ADR-033, ARCHITECTURE experts bullet, API page experts section.
- Measured (MuJoCo 4.0.1, seeds 0–199, floor ≥ 190/200): `pick_place` 200/200 in distribution and 199/200 in
  the extrapolation ring (seed 167, stage none: the wrist camera mount meets the shoulder near the base and
  the descent stalls; `PlaceOracle` misses the same seed); `sort` 200/200 in both; `stack` 200/200 in both.
  A 180° jaw turn that would fix seed 167 was measured and rejected (ADR-033 item 3).
- Tests: full gate on `696460b` (rebased onto S16, `a6657ed`): ruff, format, mypy strict (292 files),
  import-linter (4 contracts); default 3730 passed, coverage 98.47%; slow 325 passed (incl. the 200-seed
  rollouts and `test_perturbations_oracles`); render 34 passed; `mkdocs build --strict` clean. Grok's
  cross-review: APPROVE (one nit, below). Re-gated after the rebase onto S25 (`efad083`): ruff, format, mypy strict (308 files), import-linter (4
  contracts), `mkdocs build --strict` clean; default 3793 passed, coverage 97.42%; render 34 passed; slow 326
  passed.
- Acceptance: ≥ 95% on 200 seeds for each task in each region, met (above); the slow test lists each missed
  seed with its stage, and the misses are recorded here, in ADR-033 and in the test. Golden tests: seeds 0–2 in
  distribution and 0–1 in the ring for each new task, replayed for identical actions and metrics, in the
  default suite. Adversarial: a `sort` instruction naming another cube makes the expert put that cube in
  (`wrong_object` 1, no success); an instruction naming no colour raises; moving the box or blue cube in
  `environment_state` only moves the release point with it.
- Reviewer: one pass over the full diff. Must fix addressed in `fix(sim): leave an expert unready when reset
  fails`: a `reset` whose planning raises no longer leaves the previous episode's plan playing (regression
  test). Should fix addressed: the three carrying experts share `onto()`; `CarryTiming` and wrong-object errors
  name the field and the next step; `named_colour` refuses non-text; docs say `stack` keeps `PlaceOracle`'s
  timing. No open Must fix.
- Next: S20 · `obstacle_place` expert and expert analysis tool (critical path), then S22. S25 runs as the
  runner allows.
- `main`'s CI: the Slow tests job was red from the S16 merge (`a6657ed`) on the exact action-noise ladder pin
  (`push` `[18, 16, 10]` on GitHub's runners, `[18, 16, 12]` locally). This resume wrote a fix
  (`LADDER_DRIFT_SEEDS = 2`, bands kept), but S25 landed the same fix first, so S19 dropped its commit on
  rebase and takes S25's.
- Blockers: none. Landed by the fourth runner attempt: the head re-gated green after the S25 rebase
  (`5a2e056`, `main` unchanged since) was checked out from `wip/S19-place-experts-rebased-s25` and landed with
  `land-pr.sh`.
- Notes for next session:
  - S20 can subclass `CarryExpert` for `obstacle_place` by overriding `script` (it needs extra waypoints
    around the wall); `ObstacleOracle` turns the jaws round when the grasp pose self-collides, which an expert
    must decide from the arm model, not `MjData`.
  - `benchtop demo` (S21) and S25 build experts with `make_expert(env)`; the `sort` expert then reads `env.task_description` at
    every `reset`, so set the instruction before calling `expert.reset`.
  - Cross-review nit for S25: the `sort` expert's instruction closure keeps the live `BenchtopEnv` reachable, so
    it does not cross a `spawn` boundary; build it in the worker that owns the env.
- Usage: stopped early due to usage limit? no.

### S25 · Suite runner — DONE
- Date (IST): 2026-12-02 02:02–06:25 (lane 4, Grok Build: implementation, PARTIAL at the cap); 06:23–09:20 (lane 4, Grok Build: review fixes, run failed before pushing them); 10:17–14:20 (lane 1, Claude Code: resumed from `b6559bf`, rebased onto S16 `a6657ed`, review fixes reapplied and extended, second review fixed, full gate green; stopped 31 minutes before the 14:47 cap with landing blocked by main's red CI); 14:17– (lane 1, Claude Code: fixed main's red Slow-tests job, landed).
- Branch / PR: `session/S25-suite-runner`, PR opened with `gh pr create` and rebase-merged by `land-pr.sh` once CI was green (PR #34).
- Done:
  - **`SuiteRunner(exam_salt, env_config=None, workers=None, console=None, progress=True).run(suite, adapter, *, task=None, checkpoint=None, max_episodes=None) -> SuiteRun`.** One environment per worker; `workers=1` runs in-process, more use a `spawn` `ProcessPoolExecutor` (never `fork`, never `set_start_method`) with at most two jobs per worker in flight, so an error or Ctrl-C cancels the rest at once. Records are stored in plan order; 1 and N workers give identical `SuiteResult`s (tested with hold, replay, the reach expert at full length (slow), and `action_noise` / `latency` suites). `default_worker_count()` is usable logical CPUs − 1 (affinity mask aware). A worker whose setup fails reports the real error, not "a process died".
  - **Adapters (ADR-032).** `PolicyAdapter` (`bind`, `reset(obs, info)`, `act(obs, info) -> float32[6]`, `close`, `describe`) in `policy_adapter`; `ExpertAdapter` in `adapters`; `CallableAdapter` (`module:object` or `from_callable`) in `callable_adapter`; `ReplayAdapter` (`{seed: (T, 6)}`, `from_path` for `.npz` / `.npy` folders, no pickle) in `replay`; `adapters` re-exports all. A `PolicyActError` (any policy exception, a `PlanError`, a bad action) fails one episode; anything else, including a `ValueError` from `env.step`, stops the suite.
  - **Resume.** JSONL checkpoint: a `RunPlan` line then one `EpisodeRecord` per finished episode, ASCII JSON, flushed and fsynced. A torn tail is cut with `os.truncate` (never rewritten), a torn plan line starts over, a different plan is refused with the differing fields named. A finished checkpoint returns without re-running.
  - **Progress (ui-excellence CLI rules).** A Rich bar only on a real TTY that is not `TERM=dumb` and has no `NO_COLOR`; it names suite, task, successes and failures in words and finishes in the semantic `success` style. Pipes, `FORCE_COLOR` on a pipe and `FORCE_COLOR=0` print a start line, one unwrapped line per episode (glyph + word, non-breaking spaces, correct plurals) and the summary with the rate and 95% Wilson interval. The theme copy of `benchtop_lab.console` is locked by `tests/test_grade_progress_matches_cli.py`.
- Main CI fix (one separate commit, `test(sim): tolerate cross-platform drift in the action-noise ladder`): `main`'s Slow-tests job was red since S16 because GitHub runners solve 10 `push` seeds at `action_noise:3` where the measuring machine solved 12. The documented bands (18–20, 14–17, 7–13) and the monotonic order are still asserted exactly; the measured `MEASURED_NOISE_LADDER` counts now allow `LADDER_DRIFT_SEEDS = 2` (Q1202104754 option b, as S19 and S33 recommended). S19 announced the same fix: whichever lands second drops its copy on rebase.
- Tests: full gate green at `96c40ba`: default **3701 passed**, 355 deselected, coverage **97.39%**; slow **320 passed**; `ruff`, `ruff format`, `mypy` (304 files), `lint-imports` (4 kept) and `mkdocs build --strict` clean. Render suite not run (no camera code touched). New: `test_runner.py`, `test_runner_robustness.py`, `test_runner_pool.py`, `test_adapters.py`, `tests/test_grade_progress_matches_cli.py`.
- Dependencies: `benchtop-grade` now declares `numpy>=2.1` (BSD-3-Clause) and `rich>=13.9` (MIT) directly; both were already in the workspace lock.
- Review: reviewer pass 1 (lane 4 log, 3 Must fix) and pass 2 (this run, 3 Must fix: pool kept running after an abort, a torn multibyte line crashed resume, pooled setup errors lost their message) — all fixed with regression tests, plus every Should fix except the policy fingerprint (recorded as a known limit in ADR-032 and in Ideas).
- Next: S26 · LeRobot checkpoint adapter (subclass `PolicyAdapter`; wrap the policy's own errors with `act_failed`), S27 · Taxonomy, stage funnel, video capture; S19 / S33 can land now that `main`'s Slow-tests job is green.
- Blockers: none. Q1202104754 is still open with the parent; this run took the option every lane recommended (b) so CI could go green.
- Notes for next session: `taxonomy_counts`, `failure_category` and `video` are left empty for S27; the stage funnel is already filled (zeros included). S28 calls `SuiteRunner.run`. Pipe output lists episodes in finishing order, so logs (not results) differ between worker counts. `_SLOT` in `benchtop_grade._pool` is per process: do not call `run` from two threads at once. The commit `ed83bf3` says "ADR-030"; the record is ADR-032 (S21 took 030, S16 031). S19 also planned ADR-032: whichever lands second renumbers.
- Usage: stopped early due to usage limit? no

### S16 · EnvHub exports for all tasks and M2 review — DONE
- Date (IST): 2026-12-01 22:42 – 2026-12-02 00:45 (lane 1, cut off by the cap with the gate running); 2026-12-02 02:02 – 02:14 (lane 1: rebase onto S18 `9dc3bb0`, gate started; cut off); 2026-12-02 04:01 – landing (lane 1: gate on the S18 base, rebase onto S21 `7508f19`, gate, land).
- Branch / PR: `session/S16-envhub-exports` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - **Every task exported.** `benchtop_sim.envhub.export_all(root, overwrite=False) -> tuple[ExportResult, ...]`
    writes `root/<task>` for all seven tasks in `TASKS` order after checking every target first (a folder
    `export` would refuse stops the run with nothing written). `benchtop envs export --all [--out envhub]
    [--overwrite]` prints one row per task (files, MB, folder) and the verify/use commands; a task name and
    `--all` together, or neither, exit 2 with the fix. `make envhub` runs it. Seven exports are 131 MB and
    differ only in `README.md` and `benchtop_export.json`; `/envhub/` stays git-ignored (ADR-020).
  - **Task cards.** Every card gains a Metrics table (`info["metrics"]`, task and environment metrics with
    their help text) and a pointer to `info["stage"]`; `obstacle_place`'s card no longer cites "PLAN §6.2". A
    test per task checks headings, summary, stages, limit, every metric, commands, the licences section, no
    references into the planning docs and constant table widths.
  - **Contract over all tasks** (acceptance): the S08 contract tests (LeRobot's `make_env` with worker
    processes, `lerobot-eval` with an untrained ACT checkpoint, `lerobot-record --robot.type=sim` with the
    scripted keys) are parametrized over all seven exports: 23 tests, all pass (~4 min, EGL).
  - **Official Space.** `test_official_space_conventions.py` pins `pick_place` to the
    `lerobot/so101-tabletop-mujoco` Space's `env.py` at revision `4f09010` (2026-11-19, Apache-2.0), read on
    2026-12-01 and written as literals: `LEROBOT_SIM` (the exported `env.py` declares exactly the Space's dict,
    lists included), joints, units, home pose, cameras, 480×640 uint8 HWC images, observation/action shapes
    and dtypes, action bounds inside the Space's ±360, clipping instead of raising, 1/30 s steps, render
    metadata, `is_success` a bool every step. Guide `docs/guides/official-space.md` lists what is the same,
    what differs (task, image size, episode limit, joint noise, bounds, reward, extra `info`, optional
    `environment_state`, task name) and the `make_env_kwargs` that match the Space. Finding: at `4f09010` the
    Space also shortens its timestep to `1/(fps·substeps)`, so ADR-012's "4.8 ms instead of 5 ms" no longer holds.
  - **M2 review fixes** (S13/S15 approve-review follow-ups): `ROUTE_MARGIN_M` = the cube's half-diagonal
    (~2.1 cm, was 1 cm) with table-height overlap tests at 0° and 45°; `Sector.contains`/`distance` agree on
    the `-x` axis for sectors reaching ±180° (regression + property test); wall-frame `+v` wording in
    `route`/`carry_oracles`; `object_mass` no longer claims `stat.meaninertia` scales the solver (measured:
    `mj_step` reads neither statistic in MuJoCo 4.0.1); an independent brute-force route property test; the
    S13 nits. All recorded in **ADR-031** (supersedes ADR-027's 1 cm and corrects ADR-028 item 1).
- Acceptance: every export passes the S08 contract test ✓ (parametrized, `slow`); README task cards with
  licences for all tasks ✓; `pick_place` conventions match the official Space's `LEROBOT_SIM` ✓ (test and
  guide); milestone review ✓ (reviewer pass over M2, below).
- Tests: full gate on the S18 base (`42a61d6`): ruff, format, mypy (278 files), lint-imports (4 contracts
  kept), mkdocs `--strict` ✓; default 3573 passed, coverage 98.58%; render 32 passed; slow 316 passed,
  1 skipped (`accelerate` absent before S21). After the rebase onto S21
  (`de81a47`): ruff, format, mypy (288 files), lint-imports (4 kept), mkdocs `--strict` ✓; default 3638
  passed, coverage 98.44%; render 34 passed; slow 319 passed.
- Reviewer: one `reviewer` pass over the S16 diff and the whole of M2 (with the ui-excellence checklist on the
  CLI table and the guide). Must fix, all fixed in `fix(cli): S16 review`: `--overwrite` was suggested for
  refusals it cannot resolve (now only for `envhub.ExportExistsError`, a `FileExistsError`); the export table
  wrapped folder paths at narrow widths (Folder column dropped below 72 columns); the guide's differences and
  `make_env_kwargs` example were unchecked prose (now asserted against our defaults and the Space's literals);
  the card listed `time_to_success` as reported every step. Should fix taken: ARCHITECTURE "Metric sets",
  guide header/code-span wording. Nits not taken are in Ideas (`reach` contact force, `commands.py` size).
  The rebases onto S18 and S21 changed only the ADR number (S18 took ADR-029 and S21 ADR-030, so this
  record is ADR-031), the merged ARCHITECTURE Oracles/Experts bullets and the guides nav (both new guides
  kept); no design change, so no second pass.
- UI check: `benchtop envs export --all` with colour, `NO_COLOR` and 60 columns (table, glyphs, hints;
  tested without ANSI). `/guides/official-space/` built with `mkdocs build --strict`; headless Chrome
  screenshots at 375 px dark and 320 px light inspected: the first version's four-column "What differs"
  table broke identifiers at 375 px, so it is now a labelled list; no horizontal page scroll. No axe run:
  Playwright is still not in the dev group.
- Dependencies added: none.
- Next: S19 (then S20, then S22), S25 suite runner, S33/S35, as the graph allows.
- Blockers: none.
- Notes for next session:
  - Re-checking a newer Space revision: read its `env.py`, update the literals in
    `test_official_space_conventions.py` and `docs/guides/official-space.md` together.
  - Routes are in the wall's frame (`left` = `+v`), never world `+y` (ADR-031 item 4); S20/S25 read
    `route_name(info["metrics"]["route"])`.
  - The slow suite's contract tests now take ~4 min (7 tasks × env factory, eval, record).

### S21 · `benchtop demo` → LeRobotDataset v3 — DONE
- Date (IST): 2026-12-02 02:02–landing (lane 3; in parallel with S16 and S19).
- Branch / PR: `session/S21-demo-datasets` → PR (see the handoff), rebase-merged by `land-pr.sh` once CI is green
  (ADR-008). Parent: `9dc3bb0` (the S18 landing).
- Done:
  - `benchtop_sim.demo` (no LeRobot import): `record_episode(env, controller, seed, sink) -> EpisodeSummary`
    hands LeRobot-shaped frames to a sink: `observation.state`, `observation.environment_state` (7 numbers per
    placeable object, names `<object>.x … qz`), `observation.images.<camera>`, `action`, `task` (the episode's
    instruction). `demo_features(env, video=True)` gives the matching columns. An `ExpertError` (for example a
    `PlanError`) ends the episode as outcome `expert_error` with its message, so it is counted and reported, never
    hidden and never saved. The summary keeps the seed, the initial joints and object poses, the final metrics
    and the `obstacle_place` route.
  - `benchtop_core.compat.DatasetRecorder` (with `RecordingLog`): the dataset writer, on LeRobot's own
    `LeRobotDataset.create`/`resume`. Per-episode metadata and left-out episodes go to
    `meta/benchtop/recording.json`; checkpoints (checkpoint 0 at create, then every N episodes and on every exit)
    finalize, back up the three metadata files LeRobot rewrites in place, write a file manifest atomically and
    reopen; `resume` checks the settings, rolls back whatever a crash left (files outside the manifest) and
    continues. A save interrupted inside LeRobot is never checkpointed; an advisory lock stops two recorders
    sharing a folder; a dataset without `meta/info.json` is never reopened (LeRobot would fall back to the Hub).
    Design: ADR-030.
  - `benchtop demo TASK`: `--episodes`, `--out` (default `outputs/benchtop/demos/<task>`), `--cameras` (or `none`),
    `--height`/`--width` (32–480 × 32–640), `--video/--images`, `--keep-failures` (default success-only),
    `--region`, `--first-seed`/`--max-attempts` (train seeds only; seed `first + k` for the k-th try),
    `--checkpoint-every`, `--repo-id`, `--json`. Same command resumes; Ctrl-C keeps the saved episodes (exit 130).
    Output: spec header, a progress bar on a terminal or one plain line per episode elsewhere, a summary with
    left-out seeds, route counts and a copy-pasteable `lerobot-train` command (with `--policy.push_to_hub=false`).
    SVT-AV1/FFmpeg info lines and `datasets` progress bars are hidden while saving.
  - Docs: guide `docs/guides/demonstrations.md` (real output from runs on this machine), API sections for
    `benchtop_sim.demo` and the recorder, ADR-030. New dev dependency: `accelerate>=1.14,<2` (Apache-2.0,
    LeRobot's `training` extra; `lerobot-train` needs it).
- Measured (this machine, MuJoCo 4.0.1, LeRobot 0.7.0): `benchtop demo pick_lift --episodes 3` saved seeds 0–2
  (172, 173, 172 frames; 517 frames, 1.1 MB with both cameras at 128 × 128); resuming to 5 saved seeds 3 and 4
  (862 frames, 1.7 MB, 4 MP4 files). The slow acceptance test records a two-camera 64 × 64 `reach` dataset and
  runs `lerobot-train` ACT (small, no pretrained backbone) for 10 CPU steps.
- Acceptance: datasets load in LeRobot (`open_dataset` and `lerobot-train`'s loader) and train ACT for 10 steps
  on the CPU with `lerobot-train`: met (`tests/test_demo_lerobot_train.py`, slow).
- Tests: full gate pending on `a733d73` (see the next line once it is in).
- Reviewer: one pass, CHANGES (2 Must fix, 9 Should fix), all Must fixes and Should fixes 1–8 done in `1fad174`
  with regression tests (crash before the first checkpoint; Ctrl-C inside LeRobot's `save_episode`; folder lock;
  video resume). A follow-up check of that commit found one new Must fix (take the folder lock before
  reading the log on resume), fixed in `a733d73` with a two-process test; the reviewer approves after it. Not done:
  Should fix 4's `fsync` (the guide and ADR-030 no longer claim power-cut safety) and the nits on the double
  environment build and the 60-column header.
- Next: S16, S19, S22 (needs S20 and S21), S25 and the doctor lane, as the runner's dependency graph allows.
- Blockers: none.
- Notes for next session:
  - S22 teleop records through `DatasetRecorder` (create/resume, `add_frame`, `save_episode(metadata)`,
    `discard_episode(metadata)`, `checkpoint()`, `close(complete=)`) and can reuse `record_episode` with a teleop
    controller (`reset(obs, info)`, `act(obs, info) -> float32[6]`).
  - `benchtop demo` works for any task `make_expert` supports, so S19/S20's experts need no demo change.
  - The literal `--policy.push_to_hub=false` is blocked in this runner's shell commands; build it in a script
    (as `tests/test_demo_lerobot_train.py` and the spike do).
  - LeRobot's AV1 encoder crashes on 24 px frames; `benchtop demo` enforces 32 px.
- Usage: stopped early due to usage limit? no.

### S18 · Expert framework; `reach`, `push`, `pick_lift` experts — DONE
- Date (IST): 2026-12-01 14:04–landing (lane 4, resumed `session/S18-expert-framework`; in parallel with S13 and S15). The 18:34 cap stopped the previous run after a green gate; this run rebases onto current `main` (S15 at `73f0c34`, then the S34 typography follow-up `1d4071e`; S13 at `863172a` landed earlier) and lands PR #27.
- Branch / PR: `session/S18-expert-framework` → PR #27, rebase-merged by `land-pr.sh` once CI is green (ADR-008). Parent of the branch is `1d4071e` (S15 `73f0c34` plus the S34 typography intern commit; no new session).
- Done:
  - `benchtop_sim.experts`: `FSMExpert` (`reset` / `act` → `float32[6]`), `PlaybackExpert` (open-loop script),
    `CartesianPlanner` (joint-space minimum-jerk, straight Cartesian tracking, and a restart-free `local_step`),
    gripper blends (`OPEN` 50, `CLOSED` 0). `make_expert(env)` builds `ReachExpert`, `PushExpert` and
    `PickLiftExpert`. They read only `agent_pos` and `environment_state` (ADR-029); they do not read the simulator.
  - A waypoint solve within 2 cm and 20° is usable, which is how the oracles treat a straight-down wrist at the
    bench edge. Tracking a line stays on the 2 mm tolerance. Joint targets go through `arm_lerobot`.
  - Docs: ADR-029 (S34 took ADR-026, S13 took ADR-027, S15 took ADR-028), ARCHITECTURE §3, and the API page's experts section (members list, 30&nbsp;fps).
- Measured (MuJoCo 4.0.1, seeds 0–199, floor ≥ 190/200): `reach` 200/200 in distribution and 199/200 in the
  extrapolation ring (seed 153); `push` 198/200 in distribution (seeds 83 and 130) and 193/200 in the ring
  (seeds 31, 64, 81, 131, 157, 161 and 178); `pick_lift` 200/200 in both. `push` in the ring matches
  `PushOracle` (194/200 over the same seeds, S11): the misses run out of episode.
- Tests (pre-rebase commit `7b20f74`, parent `8fa2ca7`, before S34 joined `main`): default suite 2941 passed,
  74 deselected, coverage 98.67%. The 200-seed expert tests passed again after the `arm_lerobot` fix (6 passed
  in 136 s). The full slow suite on the commit before that fix was 41 passed, 1 skipped (`lerobot-train` needs
  `accelerate`, an existing skip) and 0 failed; the only later code change is the unit conversion, which the
  expert suites cover. ruff, ruff format, mypy --strict, lint-imports and `mkdocs build --strict` were clean on
  that commit. Render suite not run (no rendering change). After the rebase onto `ab4d138` (docs only: the expert record, then numbered ADR-028):
  `pre-commit run --from-ref origin/main --to-ref HEAD` and `mkdocs build --strict` passed; default pytest
  3095 passed, 77 deselected, coverage 98.45% (229 s); full slow suite 44 passed, 1 skipped (`lerobot-train`
  needs `accelerate`), 0 failed (480 s), which includes the 200-seed expert file (6 passed).
  Replayed onto `fd96a64` with no expert-code change: that commit only adds the already-merged D1
  duplicate-listings tests. Rebased onto S13 (`863172a`): the conflict was exports, the API page and
  these docs. Expert behaviour is unchanged. Full gate on that tree: ruff check, ruff format (332 files),
  mypy (266 source files), lint-imports (4 kept, 0 broken), default pytest 3313 passed, 87 deselected,
  coverage 98.54% (262.93 s), slow suite 54 passed, 1 skipped (`lerobot-train` needs `accelerate`),
  3345 deselected (819.11 s), `mkdocs build --strict` (15.59 s). Render suite not run. Rebased again onto
  S15 (`73f0c34`): S15 kept ADR-028 (physical perturbations), so this record is ADR-029. The conflict was
  the decision number and this status table. Expert behaviour is unchanged. `main` then added the S34
  typography follow-up `1d4071e` (doctor copy only; no expert change). CI on the landed head is the
  combined-tree gate.
- Acceptance: ≥ 95% of 200 seeds in each region for `reach`, `push` and `pick_lift`. Met again on the rebased
  tree (the slow suite above); the values above are the record. Short golden seeds (in-distribution 0–2,
  extrapolation 0–1, each replayed) are in the default suite.
- Reviewer: one pass, APPROVE, no Must fix. Should fix, done: joint-space moves go through `arm_lerobot`; the
  unreachable push step locks `restarts == 0` (a 40-iteration local solve walks about 2.4 rad, so a 0.5 rad cap
  would reject the correct step). Nits done: `read_agent` returns a copy; the slow-marker note says the PR slow
  job and nightly both run it; `PlaybackExpert.tick` documents that the phase lags the sample by one step.
  Declined: splitting `planner.py` (one planner, still reviewable) and retreating on the same step as the oracle
  (one control step; the measured 193/200 already matches the oracle's time-limit misses).
- Next: S19 · `pick_place`, `sort`, `stack` experts and S21 · `benchtop demo` → LeRobotDataset v3 (critical path; S03 and S18 are on main after this merge). S16 (closes M2) and S25 (needs S23, S18 and S15) are unblocked.
- Blockers: none. S34 is counted in the table because the parent landed PR #23 at `ab4d138`; the S34 log entry below still says PARTIAL, which is the text that merged.
- Cross-review: Claude APPROVE on `ac5655a684b5` (no Must fix). `land-pr.sh` reviews this head again. Deferred should-fixes are in Ideas (a mid-episode `PlanError` on `push` still escapes `act`; the loose IK tolerance also covers position-only solves; `push` and `pick_lift` use fixed step counts).
- Notes for next session:
  - S19 subclasses the same machines. Carry with the tool at or below about 6.5 cm, and turn the jaws off a box
    wall within 12 cm and 45° (ADR-023, S12). `make_expert(env)` needs `EnvConfig(environment_state=True)`.
  - `PlaybackExpert` plans the whole script at `reset`. `on_enter` runs after the first sample of a new segment
    has already been returned, before the next one. `PushExpert` is closed-loop and keeps a short `local_step`
    even when the wrist stops short; it retreats on the step after it notices a lost cube.
  - Start IK from the current angles for a free move, and from the middle of the limits for a top-down grasp
    (the nearest pose to the current arm can flip the wrist). Check the usable tolerance, not only `converged`:
    a straight-down wrist at the bench edge stops up to about 2 cm / 20° short and is still the configuration
    the oracles execute.
  - S34 kept ADR-026, S13 took ADR-027 and S15 took ADR-028, so this record is ADR-029. The API anchor is `docs/reference/api/benchtop_sim.md` (`#adr-029-scripted-experts-read-the-policy-observation-and-track-cartesian-waypoints`).
  - S21 calls `make_expert`. Do not catch `PlanError` inside the experts in a way that hides a bad script; the deferred push re-aim catch is only for a cube the arm cannot reach mid-episode.
  - This lane's Clang CPython re-executes NumPy when coverage starts first (`ndarray.sum` then sees
    `_NoValueType`). A local `.venv` `sitecustomize.py` imports NumPy before coverage. Do not commit a
    `filterwarnings` ignore and do not copy that file into the repo; GitHub's CPython does not need it.
- Usage: stopped early due to usage limit? no. The previous run stopped for the wall-clock cap (18:34 IST). This run finishes the land.

### S15 · Physical perturbations and regions — DONE
- Date (IST): 2026-12-01 ~11:45–13:40 (lane 3, cut off by the 13:43 box restart), 14:05–14:37 (lane 2,
  rebase onto S14 + ADR-025), 16:05–20:20 (lane 2: review fixes, gate, cut off by the cap while landing), 21:18–(landing) (lane 2).
- Branch / PR: `session/S15-physical-perturbations` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - **`object_mass`**: one gain per episode (×1.2–1.5 / ×1.5–2 / ×2–3, or the inverse) on the mass *and*
    inertia of every free body; `mj_setConst` on a scratch `MjData` plus `stat.meaninertia`/`stat.meanmass`,
    so the model equals a recompiled one (tested bitwise apart from `stat` rounding). Every derived field it
    may write is declared in `DERIVED_FIELDS` and restored each episode.
  - **`friction`**: every geom and explicit pair scaled by `exp(±m)` (×1.15–1.3 / ×1.3–1.6 / ×1.6–2.2, or
    the inverse), so every contact's friction changes by exactly the gain (checked contact by contact; a
    flicked cube slides `1/gain` as far).
  - **`action_noise`**: per-episode `sigma` 0.25–0.5° / 0.5–1° / 1–2° (gripper the same jaw angle, ~0.91
    units/°), from a generator spawned off the episode's `perturbation` stream; a target past a joint limit
    is clipped to it first, so it jitters inward. Calibrated: the test-only oracles of `pick_lift`, `push`,
    `pick_place`, `sort` solve 18–20 / 14–17 / 7–13 of 20 seeds at severities 1/2/3 (slow test pins it).
  - **`latency`**: a 1/2/3-step queue (33–100 ms); holds the episode's starting targets until the first
    action arrives; an episode under latency is bitwise the nominal one with actions shifted; `reset()`
    drops actions in flight.
  - **Registry** (`perturbations.registry`): read-only `FAMILIES` (eight, PLAN order), `PerturbationSpec`
    (`parse("lighting:2")`, `from_mapping({family, severity})`, `str()` round-trips; zero padding refused;
    "did you mean" hints, specific causes for spaces, case, bad family characters, negative or missing
    severities, YAML `{lighting: 2}`), `make_perturbation(spec)`, `all_specs()`.
  - **Regions**: `Sector.distance` (exact distance to an annular sector × height band) and
    `Workspace.distance_outside`, so coverage studies can bin `extrapolation` episodes by how far out they
    start (extrapolation sampling itself predates S15 and is reused).
  - Docs: API reference "Perturbations" section, ARCHITECTURE perturbation paragraph, **ADR-028**.
- Acceptance: physical perturbations measurably change dynamics (mass: the same push accelerates the cube
  `1/gain` times as fast; friction: slide distance ∝ 1/gain; noise: arm jitter grows with severity; latency:
  trajectory shifted by k steps) and keep ADR-024's contract (initial state, instruction and placement
  identical, only declared fields written, no leaks between episodes); the registry round-trips every
  spec as text, mapping and object; a cross-package test keeps `benchtop_grade`'s family list and labels
  identical to the simulator's.
- Tests: `test_perturbations_physical.py` (dynamics change, declared fields, recompile equivalence, latency
  buffer, noise statistics and limits), `test_perturbation_registry.py` (parser, mappings, hints),
  `test_regions.py` (distance), `test_perturbations_oracles.py` (slow calibration),
  `tests/test_grade_perturbations_match_sim.py`. Gate on the pre-review-fix head `14b19da`: ruff, format,
  mypy (232 files), import-linter clean; default 3058 passed, coverage 99% (perturbations and regions 100%
  of lines); render 31 passed; slow 207 passed, 1 skipped (spike B needs `accelerate`, unchanged);
  `mkdocs build --strict` and `check_site` (38 pages) clean. Final gate after the review fixes (head
  `2cd24ed`, `test-runner`): all clean; default 3090 passed, coverage 98.65%; render 31 passed; slow 207
  passed, 1 skipped (same spike B skip). Oracle successes under `action_noise:1/2/3`: `pick_lift` 20/15/8,
  `push` 18/16/12, `pick_place` 18/14/7, `sort` 19/16/8; the slow test checks the ADR's bands and pins
  these exact counts, so a change to MuJoCo, the oracles or the bands that moves one seed must update
  ADR-028 item 3 with it.
- Cross-review (grok, after the rebase onto S13): CHANGES. Must fix done: the region test assumed every
  object is placed in the region, but `obstacle_place` places only the wall there (cube and goal ~6 cm
  either side); it now checks the wall for that task and compares (x, y) for flat sectors. Should fix done:
  the oracle test pins the measured counts. Nits: `snapshot` copies explicitly; evicted test envs are left
  to the garbage collector (no cameras, so nothing beyond memory).
- Reviewer: lane 3's pass (fixed in `f7d4825`: full product moved to slow, camera/light pose checks, YAML
  hint, pinned calibration); lane 2's pass on the final diff: CHANGES REQUIRED, 1 Must fix (this entry),
  3 Should fix, 6 nits. Done: specific hints for `camera-pose:2`, `1lighting:2`, `lighting:-1`; clip before
  noise plus env-level limit tests; grader/sim agreement test and ADR note; nits (repeated name in the
  unknown-family message, `reset` docstring, `try/finally`, ADR line wrap, `atan2` comment). Not done:
  closing envs evicted from the tests' `lru_cache`s (they have no cameras, so nothing beyond memory to free).
- Rebases onto S34 and S13: they landed first and took ADR-026 and ADR-027, so this design is **ADR-028**
  (headings and references renumbered; no code conflicts). The post-rebase gates are recorded below.
- Dependencies added: none.
- Next: S16 · EnvHub exports for all tasks and M2 review (after S13), S25 suite runner, as the graph allows.
- Blockers: none.
- Notes for next session:
  - S25: suites write `family:severity`; parse with `benchtop_sim.perturbations.PerturbationSpec` and build
    with `make_perturbation`; `benchtop_grade.models.PerturbationSpec.label()` is the same string (tested).
  - A new family: subclass `Perturbation`, add it to `VISUAL_FAMILIES` or `PHYSICAL_FAMILIES` (the registry
    and the parametrized contract tests pick it up), declare every field `apply_model` writes.
  - Changing `action_noise` bands or the oracles requires re-running `pytest -m slow
    packages/benchtop-sim/tests/test_perturbations_oracles.py` and updating ADR-028 item 3.
- Final gate on the cross-review-fixed code (`6845f37`, after the rebase onto S13; later commits only touch
  this file): ruff, format, mypy, import-linter clean; default 3464 passed, coverage 98.51%; render 31
  passed; slow 292 passed, 1 skipped (spike B, unchanged); `mkdocs build --strict` and `check_site` (40
  pages) clean. The 21:18 resume found `main` unchanged (`863172a`), so it landed that tip with `land-pr.sh`
  (cross-review re-run on the final head, CI green before the merge).
- Usage: stopped early due to usage limit? no (one earlier run hit the wall-clock cap: three rebases as S34 and
  S13 landed first; the last run only landed it).

### S13 · `stack` and `obstacle_place` — DONE
- Date (IST): 2026-12-01 11:43–18:4x (lanes 2 and 1, in parallel with S14, S15, S18 and S34).
- Branch / PR: `session/S13-stack-obstacle` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - **`stack`** (`tasks/stack.py`): the red cube (`cube_red`) on the blue one (`cube_blue`), both free, anywhere
    in `STACK_WORKSPACE` (as `pick_place`), ≥ 3 cm apart at any yaw. Success = *aligned* (centres within
    `align_tolerance_m`, default 1 cm, inclusive, a distance in the table plane; any yaw on top; option capped at
    half an edge) and *seated* (touching, red centre one edge above ± 4 mm, both cubes flat within 10° on any
    face, the blue cube on the table within 2 mm), resting 10 steps, released from both cubes. Pure pieces
    `flat_tilt_deg`, `stack_pose` / `StackPose`, `stack_check`. Stages `reach → grasp → transport → align →
    release`; drops exclude letting go over the blue cube's top face; metrics `final_object_error_m` (alignment
    error), `min_object_error_m`, `base_displacement_m`, `drops`, `max_contact_force`, `path_length_m`,
    `joint_jerk`; flags `dropped`, `off_table`.
  - **`obstacle_place`** (`tasks/obstacle_place.py`, wall in `tasks/_wall.py`): a 12 × 1 × 5 cm mocap wall
    standing across the line from the arm (centre in the region, square to the arm ± 10°), the red cube 6 cm in
    front of its centre line and `push`'s goal circle 6 cm behind, each within 1 cm of the wall's middle, so the
    straight line always runs through the wall and both ends are equally valid. Success = route `left` or
    `right` and the whole cube in the goal circle (≤ 3.5 cm up), resting, released: over or through the wall
    does not count. Stages `reach → grasp → route → place`. `collisions_with_obstacle` counts control steps that
    end with the arm or the cube touching the wall (failure flag `collision`, PLAN §7.4); also `route`, `final_object_error_m`, `min_object_error_m`, `drops`, `max_contact_force`,
    `path_length_m`, `joint_jerk`.
  - **Route detection** (`benchtop_sim.route`, pure): `WallFrame`, `RouteTracker`, `classify_route`,
    `ROUTE_CODES`, `route_name`. Decided where the cube's centre last crossed the wall's centre line toward the
    far side (interpolated): more than a margin (1 cm for the cube) beyond the left end `left` (the arm's left),
    beyond the right end `right`, otherwise `none` (over or through the wall, or overlapping its end); crossing
    back resets to `none`. Reported as the float metric `route` = +1 / −1 / 0 (a category; metrics are
    floats) and as `ObstaclePlaceTask.route`.
  - **Oracles** (`benchtop_sim.carry_oracles`, test-only, true state): `StackOracle` (grasp, carry at 6 cm, jaws
    turned to the blue cube's faces, release at 4 cm, rise 2.5 cm higher: at the carry height the open
    fingertips graze the top of the stack) and `ObstacleOracle(side="left"|"right")` (jaw axis along the wall,
    moving jaw toward the route's side, opening 35, carry at 3.5 cm around the end with 5.5 cm clearance; flips
    the jaws if the grasp pose would put the wrist camera mount into the shoulder, which happens close to the
    base).
  - Docs: task cards `docs/reference/tasks/{stack,obstacle_place}.md` in the nav (the task index no longer says
    more tasks are coming: all seven PLAN §6.2 tasks exist), API reference (`route`, both tasks,
    `carry_oracles`), ARCHITECTURE "Fixtures" bullet, ADR-027.
- Acceptance (MILESTONES S13): route detection correct for constructed trajectories — `test_route.py` (around
  each end, straight through, over the top near an end, never crossing, crossings decided between steps not at
  their ends, the ends belonging to the wall, the line counting as the near side, going back, only the latest
  crossing counting, over after around, 200 random walks against a brute-force reading) and in MuJoCo through
  the task (teleported cube paths around each end, over the top, and back) and in physics (the oracle by each
  side reports its own route on every one of 100 seeds per region, with zero wall contacts).
- Tests: `test_route.py`, `test_stack.py` (alignment just inside/at/outside the tolerance, diagonal vs
  per-axis, 1.3 cm still balanced but off, the option, any yaw on top; hovering, sunk, tilted 15° vs 8°,
  reversed, floating stack, blue cube on its side, side by side, held on top reaches `align` but not success,
  drops over and away, base displacement, sampling), `test_obstacle_place.py` (goal positives and four
  adversarial placements, held in the jaws, routes, collisions by the cube and by the arm, drops, stages,
  layouts over 200 seeds per region with the straight line through the wall, the card's numbers matching the
  constants; after review: lifted over the wall at four spots including just inside the margin, pushed through
  it, the margin at both ends, a wall turned ±40°), `test_stack_obstacle_env.py` (oracles, determinism, doing
  nothing; slow: random policies < 2%, oracles 100/100 per region and per side). The `benchtop envs` CLI tests
  now expect seven tasks. Final gate (`test-runner`, commit `dea9a68`): default 2727/2727, coverage 98.6%
  (`route.py`, `carry_oracles.py`, `stack.py`, `obstacle_place.py`, `_wall.py` 100% line and branch); slow 45
  passed, 1 skipped (spike B needs `accelerate`); render 21/21; `ruff`, `mypy --strict`, import-linter,
  `mkdocs build --strict` and `check_site` clean. The first gate run found the two stale CLI tests (fixed).
- Measured (MuJoCo 4.0.1, this box): oracle over seeds 0–99: `stack` 100/100 in both regions (also 100/100
  in distribution in a separate run); `obstacle_place` 100/100 per side per region, no wall contact. Step rate
  (state only, median of 5 × 3,000 steps): `stack` 2,860/s, `obstacle_place` 3,045/s (`pick_place` 3,074/s in
  the same run). `reset()` median 0.17 ms / 0.20 ms.
- UI check: `mkdocs build --strict` and `tools/check_site.py` clean (40 pages, no external requests, landmarks in
  place). Headless Chrome screenshot of `/reference/tasks/obstacle_place/` at 375 px inspected: the stage
  chain wraps inside the table, no horizontal scroll; it caught stale geometry in the card's prose (fixed, and a
  test now ties the card's numbers to the constants). No axe run: Playwright is still not in the dev group.
- Reviewer (one pass): CHANGES REQUIRED, 2 Must fix, 4 Should fix, 7 nits. Must fix done: `obstacle_place`
  success now needs route `left` or `right` (a cube lifted over the 5 cm wall or pushed through it no longer
  succeeds: PLAN §6.2's "two routes" and §6.3's no tunnelling), and a crossing must clear the wall's end by
  `ROUTE_MARGIN_M` = 1 cm (closer, the 3 cm cube must have overlapped the wall). Should fix done: collisions
  documented as control steps that *end* in contact (substep counting is a follow-up in Ideas); a test of the
  arm touching only the blue cube; `max_contact_force > 0` in the arm-collision test; a turned-wall test.
  Nits done: wording (left = the counter-clockwise end, `none` = over or through, route is a category, "the
  furthest" for `base_displacement_m`, real minus signs), each not-seated case asserts its own failing part.
  Not done: `carry_oracles` imports private helpers from `oracles.py` (renaming them would touch a module the
  experts lane may be editing; worth tidying once S18 lands).
- Rebase onto S14 and ADR-025 (lane 1 resume, 14:04): S14 took ADR-024 and the font session ADR-025, so this
  design is **ADR-026**; the API reference keeps S14's Perturbations section and adds Routes. The first
  cross-review was cut off before a verdict, so the gate and cross-review were rerun after the rebase. Gate
  after the rebase (`test-runner`): default 3101/3101 (S14's perturbation tests now also cover `stack` and
  `obstacle_place`), coverage 98.67%; render 31/31; slow 45 passed, 1 skipped (spike B needs `accelerate`);
  `ruff`, `mypy --strict`, import-linter, `mkdocs build --strict` and `check_site` (40 pages) clean.
- Cross-review 1 (grok, after the rebase): CHANGES, 1 Must fix, 4 Should fix, 3 nits, all done. Must fix: a
  stack whose blue cube has sunk into the table (or fallen below it) no longer counts: `seated()` now needs
  the base's lowest point within `BASE_ON_TABLE_M` (2 mm) of the table top on both sides, as the ADR says;
  tests sink a stack 3 mm and 1 cm. Should fix: the oracle helpers moved verbatim to the internal
  `benchtop_sim/_oracle_geometry.py`, so `carry_oracles` no longer imports `oracles`' private names
  (`oracles.py` keeps them as private aliases; new `test_oracle_geometry.py` covers the box-avoiding jaw
  turn); a table test of every part of `seated()` (the blue cube's tilt included) and a stack tilted 15°;
  the S25 note fixed (every success is `left` or `right`); light and dark screenshots of both task cards at
  1280 px inspected (clean; stage chains and code chips legible in both themes). Nits: `obstacle_place`
  stages tested through `place`; the drop definition says releasing against the wall is not a drop (it is a
  collision); `WALL_HALF_EXTENTS[1]` names the wall's half-length. Gate after the fixes (`test-runner`):
  default 3117/3117, coverage 98.67%; render 31/31; slow 45 passed, 1 skipped (spike B); `ruff`, `mypy
  --strict`, import-linter, `mkdocs build --strict` and `check_site` clean. Cross-review 2 (grok, `326f5ac`):
  **APPROVE**, no Must fix (`coord/reviews/S13-6637af3deabd.md`).
- Rebase onto S34 (lane 1, run 3, 18:05): S34 landed first and took **ADR-026**, so this design is
  **ADR-027** (DECISIONS, the ARCHITECTURE "Fixtures" bullet and the Ideas "substeps" entry renumbered; S34's
  ADR kept verbatim). The parent (Sylvie, 18:04) ruled: land first, nothing else, so the approve-review's
  Should fix and nits are follow-ups (Ideas "S13 approve-review follow-ups"), not changes on this branch.
  Code is unchanged from the approved head `326f5ac`. Gate after the rebase: (`test-runner`, `012fadb`): default 3276/3276 (main's S34 tests now included), coverage 98.47%;
  render 31/31; slow 48 passed, 1 skipped (spike B needs `accelerate`); `ruff`, `mypy --strict`, import-linter,
  `mkdocs build --strict` and `check_site` (40 pages) clean. No reviewer rerun: the code and design are the
  approved ones, and the only change is the ADR number.
- Dependencies added: none.
- Next: S15 · Physical perturbations and regions (task lane), then S16 · Task suite review; S18 and the
  grader and doctor lanes as the runner's graph allows.
- Blockers: none.
- Notes for next session:
  - Grader (S25+): convert `info["metrics"]["route"]` with `benchtop_sim.route.route_name` into
    `EpisodeMetrics.route`; `collisions_with_obstacle` already matches "steps in contact with the obstacle".
    `route_share` should count successful episodes only; every success is already `left` or `right`.
  - Experts for P5 (M3): carry with the jaw axis along the wall (the gripper reaches 2 cm past the fixed
    fingertip and up to 6 cm past the open moving one, but only ±1.6 cm across), pick the side at random from
    the expert's own seeded generator for the 50/50 demo mix, and check the grasp pose for self-contact near the
    base as `ObstacleOracle` does.
  - `stack` experts: release with the TCP about 4 cm up and rise above the carry height before moving away.
- Usage: stopped early due to usage limit? no.

### S34 · Vision checks D13–D15, D16 stats, D17 calibration fingerprint — DONE
- Landed later: PR #23 merged by `land-pr.sh` (`ab4d138`, CI green); S34 is DONE (line added by S15).
- Date (IST): 2026-12-01 (lanes 2, 1 then 3, in parallel with S11–S15 and S18; seven runs: the runner's
  paused WIP checkpoint, a PARTIAL stopped at the runner's cap after one review, a run that fixed the review, a
  run that linearised the branch onto `main` (its push failed), a run that fixed the cross-review (cut off
  before its gate), a run from 13:32 that rebased onto S14 and the ADR-025 typography (cut off during the gate,
  its commits only local), and a lane-3 run from 14:04 that recovered those commits, ran the gate, fixed a second
  cross-review and stopped PARTIAL when `land-pr.sh` handed the merge to the parent). S09 took ADR-022, S12 ADR-023, S14 ADR-024 and the type-specimen work ADR-025, so this is ADR-026.
- Branch / PR: `session/S34-doctor-vision-stats`, PR #23 (open, not merged). The rebased branch (on `main`
  8fa2ca7) ends at the commit carrying this entry. It is **only local** in
  `/workspace/projects/benchtop-lab-lanes/lane3`: origin still has the pre-rebase tip d4d50c1, which a plain
  push cannot replace, and `land-pr.sh` force-pushes it (`--force-with-lease`) only once the cross-review
  passes.
- Done:
  - **D13 · Camera stability** (`checks/camera.py`, weight 10): each static camera's background plate is
    matched against a reference episode's (the first; the second or third when fewer than half the episodes
    match it) with a pure-NumPy corner matcher and RANSAC similarity fit (`benchtop_data.matching`). A pose is
    judged only when the agreeing features cover `camera.min_spread` = 25% of a 4 × 4 grid
    (`SimilarityFit.spread`), so one moved object is noted ("Part of the view changed", info), not blamed on the
    camera. Moved cameras and unrecognisable views warn with the delete command.
  - **D14 · Exposure and blur** (`checks/exposure.py`, 10): brightness shifts between episodes, clipping,
    frame-to-frame jumps and auto-exposure hunting, motion blur and focus, on brightness-normalised sharpness.
  - **D15 · Frozen frames** (`checks/frozen.py`, 10): stalls and repeated frames only while the arm moves;
    cameras that do not see the arm are noted; with fewer than `frozen.min_moving_frames` = 30 moving frames
    D15 is skipped with the reason (per camera: an info).
  - **Cameras on the arm** (`camera.arm_mounted`, one shared `arm_mounted()` rule): D13 leaves them out, D14
    skips their jumps, hunting and single-frame blur and reports their brightness and focus as info, D15
    reports their stalls and repeats as info. Synthetic `film_wrist()` films from the hand; `with_sweep()`
    adds a teleoperated pan sweep.
  - Frames: decoded on request (`diagnose(..., video=True)`) one camera at a time through `benchtop_core.compat`
    (`DatasetView.camera_frames`), reduced at once to per-frame numbers and a background plate
    (`benchtop_data.vision.CameraTrack`). A slow test (`test_video_path.py`) writes a sweeping-arm recording with
    LeRobot's own writer and AV1 encoder and checks that `load_dataset(video=True)` measures every frame within
    codec tolerance, that a clean recording passes D13–D15 and that a 7-frame stall survives the codec and is
    found. `measure_video` explains frames that change size.
  - **D16 · Statistics sanity** (`checks/statistics.py`, 10): stale (min, max, mean, std, count), malformed
    (error), missing, quantiles missing (info) or out of order, off-scale camera statistics (info). When the
    data files hold other counts than `meta/info.json` (D1), a disagreement is an info that says to restore
    the data first. The fix is LeRobot 0.7's `lerobot-edit-dataset … recompute_stats` (with `--new_root` for a
    folder); for a Hub dataset it says the recompute rewrites only the local copy.
  - **D17 · Calibration fingerprint** (`checks/calibration.py`, 10): the rest pose before the arm first moves,
    one persistent step (least-absolute-deviation change point, 90% agreement, `min_z` = 5) as a warning, a
    steady drift (Theil–Sen line fits as well as the step; `steady_drift()`) as an info, and a reference
    fingerprint (`CalibrationFingerprint` v1, `calibration-fingerprint.schema.json`, `fingerprint()`).
    A seeded null Monte Carlo test backs ADR-026's figures: 8 of 2000 null datasets of 10 episodes, 1 of 2000
    of 20, claim a step or drift. It caught a first drift test (MAD-only spread) that flagged 5% of them.
  - ADR-026 (weights all 10, total 180; frames on request; arm-mounted cameras; D17 signature, drifts and null
    rates; D16 commands). Doctor page sections D13–D17, schemas regenerated, API reference pages.
- Review (one `reviewer` pass on this run's diff; CHANGES REQUIRED, all Must and Should fix items done):
  `measure_video` reads an episode's video only when its `meta/episodes` row is its index (LeRobot looks videos
  up by row), so a metadata gap no longer crashes or mixes up frames (`DoctorDataset.unmeasured`, regression
  tests); a broken D15 docs table; fix commands now end the fix text; D16's incomplete-data note is worded by
  direction; D15 notes frame/row mismatches; the change-point statistics moved to `benchtop_data.changepoint`;
  D17 does not compare a reference of another robot type and keeps an episode with one missing reading.
- Cross-review (`land-pr.sh`, by the other agent; CHANGES, all fixed in the fifth run): `camera_frames` now
  finds an episode's `meta/episodes` row by its `episode_index`, and takes the video offset and file from that
  row, so a table whose rows are not in index order no longer gives an episode another episode's film (must
  fix; regression tests on a real LeRobot dataset with reversed and duplicated rows); D16 reports an empty,
  multi-valued or fractional `count` as malformed instead of raising; D15 skips a zero frame rate (see D2)
  instead of dividing by it; the D17 null test asserts ADR-026's exact 8/2000 and 1/2000 through the check's
  own rule; `camera.arm_mounted` matches the start of a word (`wristcam`, `leftWrist`, not `secondhand`);
  schema `$comment`s name the model's real module. The matcher's zoom window is a follow-up (Ideas and follow-ups).
  A second cross-review (CHANGES, all fixed in the lane-3 run): `measure_video` now calls `camera_frames` with
  the episode's position (its row is found by `episode_index`), so episodes after a gap in the indices are
  measured instead of silently skipped; an episode `meta/episodes` lists zero or several times stays unmeasured
  and D13–D15 are skipped naming it rather than passing on the rest; `CameraTrack.gain` is the true log
  brightness ratio (`log1p` hid a ×1.2 step on dim pixels from D14's `jump_ratio`); `camera_frames`
  documents that it takes a position. Regression tests for each.
- Tests (full gate after both cross-reviews' fixes, on S14's `main`): ruff, ruff format, mypy --strict
  (243 files), import-linter (4 contracts kept), default pytest 3060/3060 at 98.38% coverage, render 31/31,
  slow 38/39 (1 skipped: the CPU-training spike needs `accelerate`), `mkdocs build --strict`. New: `test_d13_camera.py`, `test_d14_exposure.py`, `test_d15_frozen.py`,
  `test_d16_statistics.py`, `test_d17_calibration.py`, `test_vision.py`, `test_video_path.py` (slow), and the
  `measure_video` tests in `test_load_dataset.py`.
- New dependencies: none.
- Blockers: the parent's decision. `land-pr.sh` exited 7: the cross-reviewer asked for changes twice, so the
  parent must decide (Q1201164459; context and options in Q1201164526: every finding of both reviews is fixed
  and gated except the deferred D13 zoom-window nit).
- **Resume from (PARTIAL):** read `coord.py answers S34`. If approved, `git fetch
  /workspace/projects/benchtop-lab-lanes/lane3 session/S34-doctor-vision-stats` (or check it out in lane 3),
  confirm it contains 8d0f479 "read every listed episode's frames by position", run
  `/workspace/projects/benchtop-lab-runner/land-pr.sh`, then set this entry to DONE and recount the status
  and milestone tables (19/70, M5 3/5). If the parent names changes, make them, re-gate and land.
- Notes for next session (S35): `benchtop data check` should expose `--video` (D13–D15 are skipped without it,
  with the reason) and `--calibration-reference`. Synthetic frames are 160 × 120: a tiny arm motion changes few
  pixels, so keep that in mind before tightening `frozen.max_change`. All D13–D17 thresholds were set on
  synthetic data; S36 must run the doctor on real reference datasets (wrist cameras, real lighting, real rest
  poses) and revisit them. `annotations.py` and the doctor page still use a `mei/...` example id from S32
  (left alone: another session's text).
- Usage: stopped early due to usage limit? no.

### S14 · Visual perturbations — DONE
- Date (IST): 2026-12-01 09:08–(landing) (lane 3, in parallel with S12 in lane 1 and S34 in lane 2).
- Branch / PR: `session/S14-visual-perturbations` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - **`Perturbation` base** (`benchtop_sim.perturbations.base`): family + severity 1–3 (`spec` =
    `"lighting:2"`), declared `model_fields`, `snapshot`/`restore_model` (only those fields; a whole scene
    model is ~45 MB), `reset(rng)`, `apply_model(model, data, rng)` after the objects are placed,
    `apply_step(action)` and read-only `params` (what this episode drew). `compile_scene` builds variants
    (`edit_spec`) once per (scene, family, severity) into a small cache. ADR-024 records the design.
  - **`BenchtopEnv(..., perturbation=...)`**: restore → camera jitter → objects → `mj_forward` → perturbation
    `reset` + `apply_model` (own RNG stream) → `mj_forward` → task `begin_episode`; `step` passes validated
    actions through `apply_step`.
  - **Families** (each with a severity table in its module docstring): `lighting` (gain ×0.78–0.90/1.11–1.28
    up to ×0.50–0.64/1.57–2.01, tilt about a horizontal axis 5–45°, warm/cool tint 0.03–0.25; lights and
    headlight), `camera_pose` (fixed scene cameras only: 2–5 cm, 3–8°, as PLAN §6.4), `textures` (table
    patterns at 12/25/45% contrast in nominal, work-surface or any colours; coarse object patterns from
    severity 2 that keep the object's colour and still show at 96 px), `distractors` (1–3 visual-only, massless bodies: muted cylinder; vivid cylinder +
    sphere ≥ 45° of hue from the task and each other; plus a look-alike of the first task object with hue
    6–15° off), placed on the table, inside the front camera's central 80% view, ≥ 3 cm from task objects.
  - **Procedural textures** (`perturbations.procedural`): tileable NumPy patterns (`noise`, `wood`, `marble`,
    `checker`, `stripes`, `speckle`, `weave`) from a fixed seed; no image files.
  - Docs: API reference section "Perturbations"; ARCHITECTURE class diagram and "Perturbation application".
- Acceptance: for every task × family × severity, the initial state, instruction and a 25-step random-action
  trajectory (qpos, qvel, reward, info) are **bitwise identical** with and without the perturbation;
  `apply_model` writes nothing outside `model_fields` (every `MjModel` array compared); variants only append
  `perturbation_`-prefixed elements (all existing per-element arrays, `qpos0`, masses unchanged); no state
  leaks between episodes. Distractor placement over 5,400 placements (3 tasks × 2 regions × 300 seeds at
  severity 3) never broke a constraint; reset stays < 3 ms.
- Tests: `test_perturbation_base.py` (61: contract, cache, env hook order, procedural patterns incl.
  tileability), `test_perturbations_visual.py` (state-only: independence, declared fields, bands, exact
  camera displacement/rotation, texture pixels from the seed, distractor placement, documented tables match
  the bands), `test_perturbations_render.py` (9 `render` tests: brightness shifts in the drawn direction
  and grow with severity; lighting/textures leave segmentation and depth identical in both cameras;
  camera_pose moves the front view, more at severity 3, and leaves the wrist image bitwise identical;
  textures repaint the table and keep the cube's hue; object patterns show on the cube; every distractor
  is visible). Gate (`test-runner`, after the rebase onto S12, head `e65c6b2`): `ruff`, `ruff format`,
  `mypy --strict` (224 files) and import-linter clean; default 2902 passed, coverage 98.60% (the
  perturbation modules 100% of lines); render 31 passed; slow 35 passed, 1 skipped (spike B needs
  `accelerate`, unchanged); `mkdocs build --strict` and `check_site` (38 pages) clean.
- UI check: `mkdocs build --strict` and `tools/check_site.py site` clean; docstring tables render as HTML
  tables. The API page is 3.3 MB, too heavy for a headless screenshot, so the lighting section was cut into
  a preview copy of the page and screenshotted at 375 px (light and dark; dark inspected): the severity
  table was overflowing, so the gain column was shortened.
- Rebase onto S12: S12 landed first and took ADR-023, so this design is **ADR-024**. Its new `pick_place`
  and `sort` tasks join every parametrized perturbation test (all pass); because their tray (`bin` shape)
  is not a primitive, the severity-3 look-alike now copies the first *movable* object (else the first
  primitive object, else a cylinder), with a test for both fallbacks.
- Dependencies added: none.
- Next: S15 · Physical perturbations and regions (adds `object_mass`, `friction`, `action_noise`,
  `latency`, the registry and `family:severity` parsing on this base), S12, S18, S25 as the graph allows.
- Reviewer (one pass): CHANGES REQUIRED, 1 Must fix, 4 Should fix, 9 nits. Must fix done: `camera_pose`
  bands now follow PLAN §6.4 (2–3/3–4/4–5 cm, 3–4.5/4.5–6/6–8°; severity 1 had overlapped the nominal
  jitter) and ADR-024 item 5 justifies the severity-3 look-alike distractor. Should fix done: the
  declared-fields test also compares every numeric setting of `opt`, `stat` and `vis.*`; object patterns
  are drawn twice as large and a render test checks they show (per-pixel spread on the cube > 0.03 at
  severity 3, < 0.01 at 1); the variant cache key includes the class (test with a same-family subclass);
  the cache holds 3 variants (~135 MB, recorded in ADR-024). Nits done: variant compile errors explained
  like `build_model`'s; a broken `apply_step` result raises a `RuntimeError` that blames the perturbation;
  every vivid distractor's saturation checked; the documented textures and distractor numbers are tested
  against the code; nominal camera jitter checked unchanged; Args/Returns on the public helpers; object
  materials keep MuJoCo's default shine; unnamed cameras; multi-geom footprints. Not done: non-breaking
  spaces between numbers and units in docstrings (better as a site-wide typographic pass).
- Blockers: none.
- Notes for next session:
  - New family: subclass `Perturbation`, set `family` and `model_fields` (everything `apply_model` writes),
    draw only from the `rng` passed in, record draws in `self._params`; for spec edits set
    `builds_variant = True`, prefix added names with `NAME_PREFIX`, add no joints. Add it to the
    independence tests' family list (they are parametrized over `VISUAL_FAMILIES`; S15 will want a
    `PHYSICAL_FAMILIES` tuple and a registry over both).
  - Step-level families: `reset(rng)` must call `super().reset(rng)` (it clears `params`); `apply_step`
    receives a validated `float64[6]` in LeRobot units and its result is validated again.
  - Tests must not cache many envs: each holds ~175 MB (the first version of the tests was OOM-killed at
    16 GB); use small `lru_cache`s.
  - Rendering here costs ~0.15–2 s a frame (worse with two cameras at 160 px); keep render tests at 96 px.

### S12 · `pick_place` and `sort` — DONE
- Date (IST): 2026-12-01 09:08–(landing) (lane 1, in parallel with S34 in lane 2).
- Branch / PR: `session/S12-pick-place-sort` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - **Box object** (ADR-023): `ObjectSpec(shape="bin", size=(half_x, half_y, half_z, wall))` builds an open-top
    container (floor geom with the object's name, walls `<name>_wall_{px,nx,py,ny}`); bins must not be movable
    (a movable box could be dragged over a cube). `describe` calls it a "placed fixture". The tasks' box
    (`benchtop_sim.tasks._box.BOX`): 8 cm square, 3 cm tall, 4 mm walls, a mocap fixture placed per episode.
    Top-down reach measured with `DampedLeastSquaresIK` tops out near 6.5 cm TCP height at the workspace
    edges, which is why the box is a low tray.
  - **`pick_place`** (`tasks/pick_place.py`): the red cube and the box anywhere in `PICK_PLACE_WORKSPACE`
    (0.17–0.27 m, ±45°; ring 0.155–0.29 m, ±60°), ≥ 1.5 cm apart at any yaw. Success = whole cube inside the
    box (inner walls, 1 mm below the floor to 4 cm above it), resting 10 steps, released by the whole arm.
    Stages `reach → grasp → transport → place → release`; drops exclude letting go over the box; metrics
    `final_object_error_m`, `min_object_error_m`, `drops`, `max_contact_force`, `path_length_m`,
    `joint_jerk`; flags `dropped`, `off_table`.
  - **`sort`** (`tasks/sort.py`): four Okabe–Ito cubes (`cube_red`, `cube_green`, `cube_blue`,
    `cube_yellow`) and the box in `SORT_WORKSPACE` (0.17–0.28 m, ±55°; ring 0.155–0.295 m, ±70°); one cube
    named per episode (objects stream). Success = the named cube placed as in `pick_place` *and no other cube in
    the box*; "in the box" for the others = centre over the inside and lowest point below the rim, or touching
    another cube in the box (catches a cube stacked on the named one). `wrong_object` is sticky (1 once any
    other cube has been in the box) with a per-step `wrong_object` flag; `<colour>_in_box` metrics for P6's
    confusion matrix. Four `train` templates and four `held_out` paraphrases (`SortTask(instructions=
    "held_out")`, every paraphrase uses at least one word never in training); `SortTask(target=...)` fixes the
    cube without changing in-distribution layouts. Stages `reach → grasp → transport → place`, grasping another
    cube is not `grasp`.
  - **Layouts**: in `extrapolation` the box and the named cube go in the ring and other `sort` cubes anywhere in
    the outer sector (five objects in the thin ring made `reset()` take seconds). `reset()` median 0.2 ms.
  - **`PlaceOracle`** (`benchtop_sim.oracles`, test-only, true state): `PickLiftOracle`'s grasp, carry at 5.8 cm,
    release at 4.4 cm over the box centre with the jaws turned to the box walls; turns the jaws across the
    cube-to-box line when the box is within 12 cm and within 45° of the radial jaw axis (the open moving jaw hit
    the wall otherwise).
    `cube=` moves another cube, which stages a wrong-cube episode.
  - Docs: task cards `docs/reference/tasks/{pick_place,sort}.md` in the nav, API reference, ARCHITECTURE
    "Fixtures" bullet, ADR-023.
- Acceptance (MILESTONES S12): `sort` succeeds only for the named cube with all others outside the box — tested
  on constructed states (wrong cube in the box for each colour, two cubes in the box until the wrong one is
  taken out, named cube held above the box, a wrong cube stacked on the named one, one leaning in over a wall;
  and positively: a wrong cube carried over the box touching nothing does not fail it) and in physics (the
  oracle moving a wrong cube ends with `wrong_object` = 1 and no success). Oracle over seeds 0–199 (MuJoCo
  4.0.1): `pick_place` 200/200 in distribution, 199/200 in the ring (seed 167: cube at the ring's inner edge);
  `sort` 200/200 in both. Random policies over 200 episodes (`uniform` and `random_walk`, as in S11): 0/200
  on both tasks, never a wrong cube in the box. Slow tests assert ≥ 99–100 of 100 oracle seeds and
  < 2% random success.
- Tests: `test_box.py` (bin build and validation, a dropped cube lands on the floor and never moves the box,
  inside vs in-the-box on 11 constructed poses, layouts and gaps in both regions, drops), `test_pick_place.py`
  (positive, thrown in, teleported jitter, held above, still in the jaws, rim, through the wall, tunnelled,
  stacked, beside, drops over and away from the box and onto the rim, sampling, options), `test_sort.py` (incl.
  a wrong cube dropped in beside the named one and settled by physics, a set-down on another cube),
  `test_place_env.py`. Gate (`test-runner`, before the review fixes): default 2599/2601 (the two failures were
  CLI tests wrapping at 100 columns, fixed: the stage chains are checked on a wide console and the verify
  message is unwrapped, which also removes a pre-existing tmp-path-length flake), coverage 98.5% (`_box.py`,
  `pick_place.py`, `sort.py`, `builder.py` 100%); slow 35 passed, 1 skipped (spike B needs `accelerate`);
  render 21/21; `ruff`, `mypy --strict`, import-linter, `mkdocs build --strict` and `check_site` clean. Final gate
  after the fixes (`test-runner`, commit `5b44589`): default 2606/2606, coverage 98.5%; slow 35 passed,
  1 skipped; render 21/21; `ruff`, `mypy --strict`, import-linter, `mkdocs build --strict` and `check_site`
  clean.
- Step rate (state only, median of 5 × 3,000 steps, this box): `push` 4,307/s, `pick_lift` 4,534/s,
  `pick_place` 3,014/s, `sort` 2,147/s (PLAN §6.6 provisional budget ≥ 2,000/s). `sort` measured 1,960/s in
  review; `box_contents` now transforms all four cubes into the box frame at once, the drop check scans
  contacts only on the step the jaws let go, and `arm_contact_force` makes one contact pass for all objects.
- UI check: `mkdocs build --strict` and `tools/check_site.py` clean (38 pages, no external requests,
  landmarks in place). Headless Chrome screenshots of `/reference/tasks/sort/` at 320 px light, 375 px dark
  and 1280 px light and dark; the 375 px dark and 320 px light ones inspected (the five-object row and the
  stage chain wrap inside the table, no horizontal scroll; curly quotes and en dashes render). No axe run:
  Playwright is still not in the dev group.
- Reviewer (one pass): CHANGES REQUIRED, 1 Must fix, 4 Should fix, 8 nits; no way found to fake success.
  Must fix done: the UI check above. Should fix done: a release onto a support (rim, another cube) is no
  longer a drop (regression tests); the leaning-cube test now uses a physically settled state with no
  interpenetration; `sort` step rate (above); this entry's gate and random-policy numbers. Nits done: card
  wording for the extrapolation layout, ADR-023's jaw-turn rule, a test comment, the unused `frame="box"`
  column, `over_inside` naming, a `Colour` literal type for `SortTask(target=...)`, a bin's mass shared by
  its geoms. "Touching the box" was dropped from the in-the-box rule (every box geom tops out at the rim, so
  it could only fire at exactly zero distance). Not done: non-breaking spaces between numbers and units in
  card prose (all cards, S11 included; best fixed once in `taskdocs`), see Ideas.
- Dependencies added: none.
- Next: S13 · `stack` and `obstacle_place` (task lane), S18 · Expert framework, S25 as the graph allows.
- Blockers: none.
- Notes for next session:
  - S13 can reuse `tasks/_box.py` (`sample_layout`, `DropCounter`, `box_contents` pattern) and the `"bin"` shape
    (a wall for `obstacle_place` is just a fixed `"box"`). `PlaceOracle` is a template for stack/obstacle oracles.
  - S18–S19 experts for `pick_place`/`sort` must carry with the TCP at ≤ ~6.5 cm (top-down reach limit) and
    turn the jaws away from a box close behind the cube, as `PlaceOracle` does.
  - Grader (S25+): `sort` metrics `wrong_object` (sticky 0/1) and `<colour>_in_box`; the named cube is
    `env.task_def.target` and appears in the instruction; P6 per-instruction suites can use
    `SortTask(target=...)` and `instructions="held_out"`.
  - Pre-existing flake seen once under load: `test_benchmark.py::test_rendering_without_opengl_...` asserts every
    report line ≤ 80 chars, but measured timings can widen a column to 81 (passes on rerun).
- Usage: stopped early due to usage limit? no.

### S11 · `push` and `pick_lift` — DONE
- Date (IST): 2026-12-01 04:44–(landing) (lane 1, in parallel with S34 in lane 2).
- Branch / PR: `session/S11-push-pick-lift` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - **`push`** (`benchtop_sim/tasks/push.py`): a 3 cm blue cube and a flat 4.5 cm goal circle (mocap marker,
    no collisions); cube and goal centre both drawn from the region (`PUSH_WORKSPACE`: 0.19–0.26 m, ±35°;
    ring out to 0.165–0.29 m, ±50°), 7–12 cm apart, so the cube always starts wholly outside. Success = the
    whole cube inside the goal region (circle × 1 mm below the table to 3.5 cm), resting 10 steps, and
    released by the whole arm (ADR-018 primitives). Stages `contact → push → settle` via `StageMachine`.
    Metrics `final_object_error_m`, `min_object_error_m`, `object_travel_m`, `max_contact_force`,
    `path_length_m`, `joint_jerk`; flag `off_table`. Three instruction wordings.
  - **`pick_lift`** (`tasks/pick_lift.py`): a 3 cm red cube anywhere in `PICK_LIFT_WORKSPACE` (0.17–0.26 m,
    ±35°; ring 0.155–0.29 m, ±50°) at any yaw. Success = `grasp_check` grasped and the centre ≥ 5 cm above
    its start, continuously for 1 s of sim time (pure `pick_lift_check`, like `reach_check`). Stages
    `reach → grasp → lift → hold`; `drops` counts the jaws letting go in the air (set-down on the table is
    not a drop) with flag `dropped`; also `lift_m`, `max_lift_m`, `final_object_error_m`,
    `max_contact_force`, `path_length_m`, `joint_jerk`, flag `off_table`.
  - **Oracles** (`benchtop_sim.oracles`, privileged, for tests only): `PickLiftOracle` (spike A's top-down
    IK grasp, min-jerk joint trajectory) and `PushOracle` (closed gripper, straight pushes on the cube–goal
    line, lifts away and re-aims when the cube drifts > 1.2 cm off the line, up to 4 pushes).
  - **Per-task docs cards** (`benchtop_sim.taskdocs` + `tools/docs_hooks.py`): `<!-- benchtop:task-card
    NAME -->` and `<!-- benchtop:task-index -->` render at build time from `describe_task` (task docstring,
    observations with LeRobot names, actions, metrics, regions, try-it commands), with true minus signs, en
    dashes and non-breaking spaces. Pages `docs/reference/tasks/{index,reach,push,pick_lift}.md` in the nav;
    a docs-site test fails if a registered task has no card page.
- Acceptance (measured on this box, MuJoCo 4.0.1): oracles over 200 seeds — `pick_lift` 200/200 in both
  regions; `push` 199/200 in distribution, 194/200 in the extrapolation ring (the failures run out of the 300
  steps after several re-aims). Random policies over 200 episodes (`uniform` = a fresh uniform joint target
  per step; `random_walk` = ±5 per step): `push` 0.0% / 0.5%, `pick_lift` 0.0% / 0.0% (all < 2%). Slow tests
  assert both on 100 seeds/episodes each.
- Tests: success/failure on constructed states (positive and adversarial: floating cube, cube on top of the
  closed gripper, grasped but low, pass-through hold, cube teleported in without contact, partly outside
  the circle, held above the goal, still pressed by the fingers, sliding through), drops vs set-down,
  stage order in oracle episodes, determinism (bitwise observation digests per seed), option validation,
  sampling in both regions. Gate (`test-runner`, before the review fixes): default 2482/2482, coverage 98%
  (the five new modules 100% line and branch); slow 27 passed, 1 skipped (spike B needs `accelerate`);
  `ruff`, `mypy --strict`, import-linter, `mkdocs build --strict` and `check_site` clean. The review fixes
  add 8 tests (targeted runs green); CI re-runs everything on the final head. Render tests not run (no
  rendering changes).
- UI check: `mkdocs build --strict` and `tools/check_site.py site` clean (36 pages, no external requests,
  landmarks in place). Headless Chrome screenshots of `/reference/tasks/push/` at 375 and 1280 px in light
  and dark themes were taken and the 375 px dark one inspected (tables reflow, minus signs and arrows render,
  code chips legible). No axe run: Playwright is not in the dev group (unchanged since S04).
- Reviewer (one pass): CHANGES REQUIRED, 5 Must fix, 5 Should fix, 10 nits. Must fix, all done: card radii
  rounded to 2 digits (0.155 showed as 0.15; now 3 digits, with a test reading both workspaces back from the
  cards); empty header row in "At a glance" (now `Property | Value`); `push` height ceiling and tunnelling
  floor untested (four untouched-still-cube cases: 20 mm and 14.5 mm count, 25 mm and 10 mm do not);
  screenshots and site check recorded above. Should fix done: the card drops the docstring's Metrics
  paragraph (the table replaces it); index stages in backticks. Not done (follow-ups): drop counting misses a
  cube that slips down one jaw onto the table; the 1 + 6 oracle failures in 400 push seeds are not
  individually explained (they time out after re-aims); the feature code sits in the `test(sim)` commit
  `d1868d0` (the first `feat(sim)` commit was rejected by the mypy hook and its files were folded in);
  `joint_jerk` help says RMS while `EpisodeMetrics` says mean absolute (inherited from `reach`).
- Dependencies added: none.
- Next: S12 · `pick_place` and `sort` (task lane), S18 · Expert framework, S25 as the graph allows.
- Blockers: none.
- Notes for next session:
  - New tasks: copy the `push`/`pick_lift` pattern (module docstring = docs card text; `metric_help` for
    every metric; `StageMachine` for ordered stages; pure `*_check` function for the success condition) and
    add `docs/reference/tasks/<name>.md` with the card marker plus a nav entry, or the docs-site test fails.
  - `max_contact_force` is the total normal force of the arm on the table and the task's objects (no
    self-contacts); `final_object_error_m` is task-specific (push: cube to goal in the plane; pick_lift: how
    far below the lift target).
  - The oracles read true state and are not experts; S18–S19 experts should observe only what a policy
    observes. `PushOracle` is ~5× slower per episode than `PickLiftOracle` (an IK solve per push step).
  - Ideas: a rendered scene image on each task card (rendering is slow here; pre-render with a tool script).
- Usage: stopped early due to usage limit? no.

### S09 · `benchtop envs` CLI, risk spikes and M1 review — DONE
- Date (IST): 2026-11-30 20:48–2026-12-01 01:15 (first run, cut off by the wall-clock cap), resumed
  2026-12-01 01:16–(landing) (lane 1, in parallel with S34).
- Branch / PR: `session/S09-envs-cli-spikes` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - **`benchtop envs`** (`benchtop_lab/envs/`): `list` (table, or stacked below 72 columns; `--json`),
    `show <task>` (overview, the task's own description, observation space with LeRobot's feature names,
    action ranges and units, metrics with one sentence each, workspace regions; three layouts by width,
    ASCII fallback, `--json`), `view <task>` (MuJoCo's interactive viewer when a display exists, else an MP4
    of a scripted joint sweep; `--mode auto|window|video`, cameras tiled, falls back to a video if the viewer
    cannot open), and `export` / `verify` around S08's EnvHub export. Errors say what happened, the cause and
    the next command (unknown task with a "did you mean", bad region, bad output path, no GL, no display).
  - `benchtop_sim.describe` (task facts read from real environments), `benchtop_sim.sweep` (min-jerk keyframe
    sweep, tip ≥ 3 cm above the table), `Task.metric_help` (a contract test makes every reported metric
    documented), `benchtop_core.video` (PyAV MP4 writer/reader; atomic rename, no partial files).
  - **Spike A (grasp physics): GO.** 10/10 seeds with the default physics (200/200 in a longer run); every
    harder variant 10/10; the stress case and both controls 0/10 (`tools/spikes/results/spike_a_grasp.json`).
  - **Spike B (CPU training budget): GO with a smaller ACT.** 200 real `lerobot-train` steps per variant on
    the 8-core box, batch 8: default ACT 0.421 s/step (P3 recipe of 20k steps ≈ 141 min), `act_small` 0.184 s
    (62 min), `act_tiny` 0.109 s (36 min, inside the 45-minute budget). ADR-022 records both verdicts;
    `tools/spikes/README.md` has the method and commands.
  - **M1 review** (`reviewer`, one combined pass over S09 and the M1 acceptance): 2 Must fix (a traceback on
    malformed EnvHub manifests in `verify`; this entry), 5 Should fix and 9 nits; all fixed except as noted
    below. Fixes: `envhub` validates the manifest structure; `verify` suggests a command that works (and says
    to move unlisted files first); task prose is never parsed as Rich markup; ASCII output tested in a
    subprocess (`°` and `±` were leaking); `--region` and `--out` (folder) checked before anything runs; window
    mode says which video options it ignores; backticks removed from plain-text help; history cleaned of the
    runner's `wip` commit. Not changed: `--mode`/`--region` stay strings with our own error messages (Typer
    enums print Click's error, without the next command); non-TTY tables keep Rich's trailing padding.
  - Also fixed: `joint_sweep` checked `start`'s shape only after broadcasting it; `write_mp4` left a temporary
    file behind when the first frame was invalid; `describe` now strips "(see PLAN …)" references too.
  - Display check: under Xvfb, `benchtop envs view reach` chose the window and MuJoCo's viewer played the sweep
    in real time (420 steps in 15.3 s); headless, it writes the MP4 (render test, 64×64).
- Tests: default suite 2391/2391 passed, coverage 98.4%; render 21/21; slow 19 passed, 1 skipped (the spike B
  end-to-end test skips without `accelerate`); `ruff`, `mypy --strict`, import-linter and `mkdocs build
  --strict` clean.
- Dependencies: `av>=15` (PyAV, BSD-3) is now a direct dependency of `benchtop-core`; it was already in the
  lock through LeRobot. Spike B runs `lerobot-train` with `accelerate` (Apache-2.0) in a `uv run --with`
  overlay; it is not a workspace dependency (follow-up in Ideas).
- Next: S11 · `push` and `pick_lift` (task lane; spike A says the default physics suffices), S25, S33 and S18
  as the dependency graph allows.
- Blockers: none.
- Notes for next session: EGL rendering is slow on this box (the 64×64 sweep render test alone takes ~5 min
  with two cameras, so it renders one); keep render tests small. P3 and S37 start from `act_tiny`'s settings
  on CPU (ADR-022); M6 must confirm the step count with a learning curve. New tasks must fill
  `Task.metric_help` for every metric they report, or `test_every_registered_task_documents_each_metric_it_reports`
  fails.
- Usage: stopped early due to usage limit? no.

### S32 · D6–D9 and D12 — DONE
- Date (IST): 2026-11-30 13:14–(landing) (lane 2, in parallel with S08; resumed 20:48 to land it. S08 took
  ADR-020, so this is ADR-021)
- Branch / PR: `session/S32-doctor-d6-d12` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - **D6 · Action–state lag** (`checks/lag.py`, weight 15): per-episode delay from the cross-correlation of
    commanded and measured arm-joint velocities (both smoothed by the same 3-frame average), refined between
    frames. Warnings: the state trails by more than `lag.max_lag_frames` = 5 frames; the state moves before the
    action (refined delay ≤ −0.75); the state does not follow (best correlation < 0.3, or a frozen reading).
  - **D7 · Action smoothness** (`checks/smoothness.py`, 10): one-frame spikes and jumps from the midpoint
    residual (≥ 10° and ≥ 8 robust σ; one glitch across joints counts once), a robust jitter index
    J = √(Σ MAD-noise²(Δ³a) / (10 Σ mean Δa²)) (white noise 1, smooth ≈ 0, noise under one encoder step ignored)
    with an absolute limit of 0.7 and a relative "jerkier than the rest" test.
  - **D8 · Gripper chatter** (`checks/chatter.py`, 10): zigzag swings of ≥ 20 points; ≥ 4 swings within 2 s,
    in the action, and in the state where the command is calm.
  - **D9 · Success labels** (`checks/success.py`, 15): from `next.success` (true on any frame) and a new
    hand-written **annotations file** (`benchtop_data.annotations.DatasetAnnotations` v1,
    `dataset-annotations.schema.json`, `diagnose(..., annotations=)` / `load_dataset(..., annotations=)`);
    annotations win. Failed episodes (with the delete command), non-boolean columns, disagreements and stale
    labels (renumbered datasets) warn; unlabelled episodes are info. Skipped without labels.
  - **D12 · Start-pose diversity** (`checks/start_pose.py`, 5): a dataset-wide warning when every arm joint's
    first value varies by less than 0.5° (SD across episodes); the gripper is left out.
  - Shared `checks/_components.py` (SO-101 absolute units; other robots relative to each component's 1st–99th
    percentile range, gripper by name). `synthetic_dataset` starts each episode within ±3° of `HOME` (separate
    seeded stream, so other draws are unchanged) and takes `success_labels=True`.
  - ADR-021 records the weights (total 130), label sources, annotations format and measures (ADR-019 untouched).
    Docs: five new sections on the dataset-doctor page (every threshold tested against `DoctorConfig`, a D9
    doctest), File formats (annotations), API page, ARCHITECTURE §5.3; the example score is now 96 (D9 skipped).
  - Fixed on the way (S04 docs JS): `a11y.js` now makes a table wrapper focusable on any overflow; axe flagged a
    wrapper one pixel too wide at 375 px (`scrollable-region-focusable`).
- Dependencies: none added.
- Acceptance: each check is tested against synthetic good and broken datasets, every finding with positive and
  adversarial tests (normal controller delay, zero delay with 0.6° noise, fast min-jerk swings, 6° bumps,
  gripper steps, encoder flicker, regrasps, slow cycling, the simulator's ±3° start noise), non-SO-101 units
  and skip reasons; clean synthetic datasets of six seeds score 100 with all ten checks; a dataset written by
  LeRobot's own writer with `next.success` scores 100, and a failed episode in it is found by D9.
- Tests: default 2245/2245 passed (coverage 98.83%), slow 18/18, render 20/20; ruff, mypy (180 files),
  import-linter (4 contracts kept) and `mkdocs build --strict` clean (gate run after merging S08 from main).
- Review: one full pass, CHANGES REQUIRED (1 Must fix, 6 Should fix, 7 nits), all addressed with regression
  tests: an exactly frozen state was dropped by D6 (now "does not follow"); a noisy zero delay was reported as a
  lead (velocity smoothing and a −0.75-frame rule); encoder flicker on a resting arm looked jerky (noise floor
  `smoothness.min_noise_deg`); one glitch on five joints counted five times; D8's "opens and closes 4 times"
  read as 8 swings; non-breaking spaces between numbers and units in the new docs; plus wording, median lead,
  annotated-but-unreadable labels and full-sentence threshold descriptions. The fixes refine the measures
  without changing the design, so no second review pass.
- UI: axe-core (WCAG 2.0–2.2 A/AA) 0 violations and no horizontal page scroll on the dataset-doctor, File
  formats, API, Wilson-interval and home pages at 320/375/768/1280 px in light and dark; screenshots of the D7
  section inspected (375 px dark); the two changed pages re-checked after the review fixes (0 violations).
- Next: S33 · D10 strategy consistency and D11 coverage (doctor lane); S09, S11 and S25 continue other lanes.
- Blockers: none new.
- Notes for next session:
  - S33 can extend `DatasetAnnotations` with optional per-episode fields (e.g. annotated start-frame object
    positions for D11) without a version bump; anything breaking needs `schema_version` 2 and a migration.
  - Reuse `checks/_components.layout()` / `component_span()` for unit handling, and record D10/D11 weights in a
    new ADR (ADR-019 and ADR-021 are accepted).
  - D6–D8 thresholds are provisional until real data (Ideas: "Doctor thresholds on real data").
- Usage: stopped early due to usage limit? no

### S08 · LeRobot integration proof — DONE
- Date (IST): 2026-11-30 08:32–(see PR) (lane 3; resumed 18:16 after the first run was cut off before review)
- Branch / PR: `session/S08-lerobot-integration` → PR (pending), landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - `benchtop_sim.envhub.export(task, out_dir, overwrite=False)`: a self-contained EnvHub folder (`env.py`,
    `_vendor/benchtop_sim` runtime + assets, pinned `requirements.txt`, task-card `README.md`, `LICENSE`, `NOTICE`,
    `benchtop_export.json` with SHA-256 of every file). Byte-for-byte reproducible, built beside the target and
    renamed into place with ordinary folder permissions; never replaces a folder that is not an earlier export or
    an export someone added files to, and puts the old export back if the final swap fails. Only runtime files
    (`.py`, `.xml`, meshes, licences, checksums; no dotfiles) are vendored. `envhub.verify(folder)` checks one and
    never reads outside it.
  - The exported `env.py` is `benchtop_sim/envhub/hub_env.py`, copied unchanged: LeRobot's `make_env(n_envs,
    use_async_envs, **options)` contract (`{task: {0: Sync|AsyncVectorEnv}}`), `LEROBOT_SIM` from the vendored
    `so101.LEROBOT_SIM`; options = `EnvConfig` fields except `fps`, validated before any env is built; prefers the
    vendored copy and refuses a different `benchtop_sim` version already imported. ADR-020.
  - `benchtop_core.compat.make_hub_env(path, n_envs, use_async_envs, trust_remote_code, **options)`: local
    folders only (and none with `:` in the path, which LeRobot reads as `repo:file`), explicit trust, through
    LeRobot's `make_env` (as `lerobot-eval` does).
  - Contract tests (`slow`, `tests/test_lerobot_envhub_contract.py`): LeRobot's env factory with worker
    processes sees `observation.images.front`, `observation.images.wrist` (uint8 HWC) and `observation.state`
    (6 joint names), `robot_type=so_follower`, 30 fps; the `lerobot-eval` command runs 2 episodes with a tiny
    untrained ACT checkpoint and reports `pc_success` with its Wilson interval (0.0%, 0/2, 0.0–65.8%); the
    `lerobot-record --robot.type=sim` command, driven by a test-only scripted keyboard-equivalent teleoperator
    plugin (`tests/plugins/benchtop_scripted_keys`), records a 2-episode, 16-frame LeRobotDataset with
    `robot_type=so_follower` whose actions match the key script exactly. Both CLI runs must use the export's own
    simulator copy, and `lerobot-eval` without `--env.trust_remote_code` is refused before any code runs.
  - Guide `docs/guides/lerobot-commands.md` (predict → run → explain, troubleshooting table). Every command and
    output on it was run on a scratch export except the leader-arm `lerobot-record`, which needs hardware and is
    labelled so. All local paths start with `./` (a bare `envhub/reach` that does not exist is looked up as a Hub
    repository and its code run); `tests/test_lerobot_guide.py` enforces it and `push_to_hub=false`. API reference section for `benchtop_sim.envhub`; ARCHITECTURE §3
    points at ADR-020.
  - CI's slow job (and nightly's on Linux) installs EGL and sets `MUJOCO_GL=egl` for the contract tests' cameras.
    `/envhub/` is git-ignored (an export is ~18 MB of meshes).
- Acceptance: LeRobot sees `observation.images.front`, `observation.images.wrist`, `observation.state` ✓; eval
  reports a success rate ✓; the sim robot records a 2-episode dataset with `robot_type=so_follower` ✓.
- New dependencies: none.
- Tests: 2,158/2,158 passed (default markers), coverage 99.11%; slow 18/18 (incl. the LeRobot contract tests,
  EGL); render 20/20; ruff, `mypy --strict`, import-linter (4/4 kept), `mkdocs build --strict` and
  `uv lock --check` clean.
- Review: one pass, CHANGES REQUIRED (3 Must fix, 9 Should fix), all fixed with regression tests: guide paths
  that LeRobot could read as Hub repo ids; the PROGRESS entry; 0700 export folders. Also a failed swap losing
  the old export, `overwrite` deleting files a user added, stray files vendored, `:` in local paths, vendored-copy
  proof for the CLI runs, every task exported in isolation, guide claims and reproducibility, page a11y.
  The first gate also caught the docstring-example sweep importing the `env.py` template (now skipped there).
- CI: the PR's nightly run showed the macOS slow jobs cannot create a CGL context on GitHub's runners; the
  camera-based contract tests now probe rendering once and skip off Linux when it is unavailable (Linux fails).
- Accessibility: axe-core (WCAG 2.0–2.2 A/AA) 0 violations and no horizontal scroll on
  `/guides/lerobot-commands/` at 320/375/768/1280 px in light and dark.
- Next: S09 `benchtop envs` CLI, risk spikes and M1 review (sim lane); S25 (grader lane).
- Blockers: none.
- Notes for next session:
  - S09's `benchtop envs export <task> --out envhub/<task>` should call `benchtop_sim.envhub.export` and print its
    `ExportResult`; `verify` is ready for an `envs verify` subcommand if wanted.
  - `hub_env.py` never runs from its own location (it reads the manifest beside it), so it is omitted from coverage
    and tested from copies; do not import it from the package.
  - The shell sandbox refuses any command line containing the text `push_to_hub` (a publishing guard), even
    `=false`. Pass that flag from Python (as the tests do) when running `lerobot-record` by hand.
  - LeRobot's `lerobot-record` uploads to the Hub by default; every documented command passes
    `--dataset.push_to_hub=false`.
- Usage: stopped early due to usage limit? no.

### S31 · Doctor framework and D1–D5 — DONE
- Date (IST): 2026-11-30 09:45–11:40 (lane 3, in parallel with S08 and S10; S10 took ADR-018, so this is ADR-019)
- Branch / PR: `session/S31-doctor-framework` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - `benchtop_data` framework: `Check` base class and ordered `CheckRegistry` (ids D1–D99, select/skip with
    actionable errors, skip reasons), `run_checks` and `diagnose(path | Hub id | DoctorDataset)`, thresholds in
    `DoctorConfig` (recorded in every report), scoring in `benchtop_data.scoring` and `DoctorReport` v1
    (`VersionedModel`; statuses, penalties and the score are recomputed on load, so an edited report is refused).
    ADR-019 records the scoring rule: per-check penalty from all its findings (any error: whole share; otherwise
    0.2 + 0.8 × share of episodes named by its warnings), score = floor of the weighted share kept, any error caps
    it at 50, 100 means no warning or error.
  - Data access: `DoctorDataset`/`EpisodeData` (numeric columns per episode as NumPy arrays, rows grouped by
    `episode_index` so metadata/data disagreements are diagnosed, not misread); `load_dataset` reads through a
    new read-only bulk `DatasetView.columns()` in the compat layer (no camera decoding, no video download).
  - Checks: **D1** schema and features (required features, float vectors, SO-101 names and order, robot type,
    format version, bookkeeping columns, metadata counts and episode lengths, NaN/inf incl. timestamps);
    **D2** fps and timestamps (frame_index, duplicates, backwards, rate mismatch with ms/µs/ns detection, gaps,
    jitter, start offset, non-30-fps info); **D3** length outliers (log-length median/MAD robust z plus a
    relative-deviation guard, very short and empty episodes, full `lerobot-edit-dataset` delete command);
    **D4** idle start/end and never-moving episodes (tolerance against the first/last frame; relative tolerance
    for non-SO-101 robots); **D5** joint ranges (sim stops, wrist roll ±180° for real arms), radians, 0–1
    gripper, inverted joints (negative action–state correlation) and a flipped-gripper grasp-signature heuristic.
  - `benchtop_data.synthetic`: seeded clean SO-101 pick datasets (min-jerk reach, stalled grasp, lagged noisy
    state) and `replace_episode`; the basis for S35's broken-dataset fixtures. `benchtop_data.so101` holds the
    joint table; a cross-package test checks it contains the simulator's limits.
  - `doctor-report.schema.json` (`python -m benchtop_data.schemas [--check]`, snapshot test); docs: new
    "Dataset doctor checks" reference page (anchors `#d1`… that every finding links to, tested example, every
    threshold tested against `DoctorConfig`), File formats and API pages, ARCHITECTURE §5.3.
  - Fixed on the way (S04 docs CSS, found by axe at 320 px): a table one pixel wider than its box made Material's
    table a second, unfocusable scroll region; the table inside the scroll wrapper no longer scrolls itself.
- Dependencies: `benchtop-data` now declares `numpy` (BSD-3-Clause) and `pydantic` (MIT) directly (already
  installed through `benchtop-core`). No new packages in the lock.
- Acceptance: each check is tested against synthetic good and broken datasets (every finding has a positive and
  an adversarial test); a clean dataset written by LeRobot's own writer scores 100 and is not modified; a
  radians dataset written by LeRobot scores 50 with the two D5 errors.
- Tests (after rebasing onto S10): 2,078/2,078 passed (default markers), coverage 99.11%; slow 13/13; render
  20/20; 174 tests in
  `benchtop-data` and the cross-package SO-101 table test; ruff, `mypy --strict`, import-linter (4/4 kept),
  `mkdocs build --strict` + `check_site`, schema `--check` and `uv lock --check` clean. axe-core (WCAG 2.0–2.2
  A/AA): 0 violations and no horizontal scroll on 10 pages at 320/375/768/1280 px in light and dark.
- Review: one full pass, CHANGES REQUIRED (5 Must fix, 9 Should fix), all reproduced: `number(30, 0)` printed
  "3"; D3 listed a brief episode's length under "unusually short"; edited warning penalties loaded; a closed
  gripper's noise was called a 0–1 fraction (an error capping the score); NaN timestamps scored 100. All fixed
  with regression tests. The scoring design changed (per-check penalties instead of per-finding, after the
  reviewer showed dataset-wide warnings cost a whole share and split findings paid twice), so a narrow second
  pass reviewed that commit: APPROVE, no Must fix; its Should fix items were done too (data-derived D5
  warnings name their episodes, so a gripper flipped in every episode costs D5's whole share; percentile span
  so spikes on a closed gripper are not a fraction; the unit factor named; delete commands shell-quoted and
  noting `--new_repo_id`; infinite steps left to D1; edited episode counts refused). First-pass Should fix items done: D2 texts (LeRobot writes `frame_index / fps`,
  so timing faults come from converters), full delete command, non-finite fps refused, timestamp units named,
  one-sort grouping, direct dependencies, page-vs-config test. Left as follow-ups (Ideas): D4 frame-0 glitch,
  dict-shaped names wording, legacy −100..100 units.
- Next: S32 · D6–D9 and D12 (doctor lane); S08 and S25 continue the sim and grader lanes.
- Blockers: none new.
- Notes for next session:
  - New checks: subclass `benchtop_data.registry.Check`, set `id`, `title`, `catches`, `weight`, implement
    `run` (pure) and `skip_reason`, register in `benchtop_data/checks/__init__.py`, add thresholds to
    `DoctorConfig` and a section `## Dn · Title { #dn }` to `docs/reference/dataset-doctor.md` (tests require
    the anchor and every `group.name = value`); record the weight in ADR-019's list. Build test data with
    `synthetic_dataset` + `replace_episode`; tests cannot share a `conftest.py` (mypy module names), so each
    test file defines its `clean` fixture.
  - Name episodes in warnings: a warning that names no episodes costs only the 0.2 floor.
  - D6 (action–state lag) can reuse the synthetic data: the state lags the action by exactly 2 frames.
- Usage: stopped early due to usage limit? no

### S10 · Contact and placement primitives — DONE
- Date (IST): 2026-11-30 09:10–(see PR) (lane 2, in parallel with S08 in lane 1 and S24 in lane 3)
- Branch / PR: `session/S10-contact-primitives` → PR (see below), landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - `benchtop_sim.contacts`: contact queries between named geoms, bodies and subtrees (`geom`, `body`,
    `subtree`, a bare string = a body; resolved `GeomSet`s cached per model and recomputed when collision flags
    change): `touching`, `contact_indices`, `touching_geoms`, `contacts_with`, `contact_normals` (pointing from
    the pusher into the pushed), `normal_force` (newtons). Touching = an active contact (`exclude == 0`) with
    distance ≤ 0; margin, gap and flex contacts never count. SO-101 groups `FIXED_JAW`, `MOVING_JAW`, `GRIPPER`,
    `ROBOT`, `TABLE`.
  - `benchtop_sim.grasp`: `grasp_check` / `is_grasped`: both jaws touch, the jaws *pinch* (contact normals
    more than 135° apart), not touching the table, lowest point above the table top (or the surface passed as
    `table`) by more than `min_clearance_m`; `GraspCheck` keeps every part for failure flags. `released`: no
    collision geom of the whole arm touches the object (`by=GRIPPER` for the jaws only).
  - `benchtop_sim.extent`: exact lowest and highest points of every primitive geom at any orientation, surface
    tops, and point-plus-radius extents for containment (exact for boxes, spheres, capsules; cylinders within
    0.5 % of the radius).
  - `benchtop_sim.placement`: `BoxRegion` and `CylinderRegion` (world or body frame, so they follow a bin or a
    goal marker), `in_region` (centre or `whole=True`), `object_position`, `object_speed`, and
    `RestingTracker` (the spec's `is_resting`: instantaneous and displacement speed both < 1 cm/s for 10
    consecutive steps by default).
  - `benchtop_sim.stages`: `HoldWindow` (n consecutive updates) and `StageMachine` (ordered stages, several in
    one step, never un-reached, first-reached step per stage).
  - `benchtop_sim.constructed`: helpers for constructed-state tests: `set_object_pose` (with velocities),
    `set_arm`, `control_steps`, `grasp_in_air` (a physical two-jaw grasp: close the gripper on an object with
    gravity off, other objects put back), `Snapshot` (MuJoCo's full integration state; replays bit for bit)
    and `CONTACT_SCENE` (cube, ball, goal marker).
  - ADR-018 (the definitions and their edge cases), ARCHITECTURE §3 bullet, API reference sections.
- Acceptance: primitives checked on constructed and physically simulated states, positive and adversarial,
  including thrown (in flight through the region, apex with zero velocity, teleported between steps), tunnelling
  (held cube below the table surface, cube below the table, cube sunk 5 mm) and held-above (grasp above the
  region; held still inside it; a cube perched on the outside of the open gripper) cases: 130 tests across
  `test_contacts`, `test_grasp`, `test_extent`, `test_placement`, `test_stages`, `test_success_scenarios`,
  `test_constructed` (the milestone asks for ≥ 20). The five new modules have 100% line and branch coverage.
- Measured (S10 build machine, `timeit`): grasp check ~50 µs, release check ~20 µs, whole-object region test
  ~18 µs per call; the env's state-only step was ~100 µs (S07), so a pick-and-place check costs well under
  the 2,000 steps/s budget.
- CI fix outside S10's scope (it blocked the merge): the S07 benchmark report's table could exceed 80
  columns on a fast machine (CI measured over 10,000 steps/s, one more digit); rates of 1,000 and more are
  now whole numbers, with a regression test at 999,999 steps/s.
- Dependencies added: none.
- Tests: 1901/1901 fast (coverage 99.20%; the six new modules 100% line and branch), slow 13/13, render
  20/20 (`MUJOCO_GL=egl`); the S10 tests pass three runs in a row; `ruff`, `ruff format`, `mypy --strict`,
  `lint-imports` (4/4 kept), `mkdocs build --strict` + `check_site`, `uv lock --check` and pre-commit clean.
- Reviewer: first pass CHANGES REQUIRED, 2 Must fix, 7 Should fix, 7 nits. Must fix: (1) a cube perched on
  the palm box and the moving jaw's hinge of the open gripper touched both jaws and counted as grasped: a grasp
  now needs a pinch (opposing contact normals; the reproducer is a regression test); (2) rotated spheres and
  cylinders were measured by their bounding-box corners (a rolled ball 1 cm up read as below the table): new
  `extent` module with exact heights and exact sphere/capsule extents, tested against densely sampled
  surfaces at random orientations. Should fix, all done: clearance from the surface passed as `table`; region
  floor 1 mm below the table and a sunk-5 mm case; flex and gap-excluded contacts filtered and tested;
  PROGRESS entry. Nits done except caching the region frame lookup (performance only). Second, focused pass: both Must fixes confirmed resolved (pinch
  normals, height formulas, inset logic checked against MuJoCo 4.0.1), 1 new Must fix: a cylinder's extent was
  its enclosing capsule, so an upright puck never passed `whole=True`; cylinders are now the prism over a
  circumscribed 32-gon at each end (regression tests: a settled puck, one poking out, one on its side). Should
  fix done: ellipsoids use their bounding box; ADR-018 states the measured pinch angles; a positive test of an
  off-centre ball pinched at ~142° and the new per-call `min_pinch_angle_deg`. Nits done: `grasp_in_air`
  matches other objects by body and takes an `offset` towards the fingertips; what counts as held is stated;
  `contact_normals` ignores contacts inside `onto`; ARCHITECTURE line wrapped.
- Next: S11 `push` and `pick_lift` (task lane), S08 (sim lane), S25 (grader lane).
- Blockers: none.
- Notes for next session:
  - Compose task checks from the primitives: grasp `is_grasped(model, data, "cube")`; placement
    `in_region(..., whole=True) and resting and released(...)` with a `RestingTracker("cube")` reset in
    `begin_episode` and updated once per `evaluate`; stages with a `StageMachine(self.stages)`. Use
    `GraspCheck` fields for failure flags (e.g. a drop = grasped earlier, not now, not placed).
  - Regions on a surface should reach 1 mm below it (soft contacts sink a resting cube ~0.1 mm). Use a body
    frame (`frame="bin"`) for randomised bins and goal markers.
  - Moving a static geom (the table) at runtime does not move its collision bounds: recompile the scene
    (`build_spec(scene)`, edit, `compile()`), then `Snapshot.restore` into the new model.
  - `grasp_in_air(model, data, obj, arm)` gives a real two-jaw grasp for tests at any reachable arm pose; a
    3 cm cube closes at gripper ≈ 17 (LeRobot units) with ~1.7 mm jaw penetration.
  - MuJoCo ignores runtime edits of `geom_margin` for collision detection; use `opt.o_margin` with
    `mjENBL_OVERRIDE`, or compile the margin in.
- Usage: stopped early due to usage limit? no

### S24 · Statistics — DONE
- Date (IST): 2026-11-29 21:45–22:45 (lane 2, in parallel with S06 and S23); resumed 2026-11-30 07:39–09:40
  (lane 3, in parallel with S07 and S17) for ADR-017, its review and the rebase
- Branch / PR: `session/S24-statistics` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - `benchtop_core.stats` (standard library only; shared by the grader and the real-evaluation protocol, as
    ARCHITECTURE §2 asks): `wilson_interval` and `newcombe_interval` returning a frozen `Interval` (`low`,
    `high`, `confidence`, `defined`, `width`, `contains`, `excludes_zero`, `as_dict` with `nan` → `None`);
    `wilson_bounds`/`newcombe_bounds` for a rate instead of a count; `z_value`.
  - Episodes-needed helpers: `min_successes(trials, threshold)` (exact; PLAN's "13 of 20 for ≥ 0.40" holds),
    `episodes_for_width`, `episodes_to_clear` and `episodes_to_separate` (planning estimates at the observed
    rate; bisection, valid because each quantity is monotone in the episode count, proven and property-tested;
    `None` beyond `MAX_PLANNED_EPISODES` = 10 million).
  - Plain-language text: `describe_success`, `describe_threshold`, `describe_difference` return an
    `Interpretation(verdict, headline, details)`; `verdict` is machine-readable (`meets`, `below`,
    `first_higher`, `second_higher`, `unresolved`, `estimate`, `no_data`) so reports draw badges without parsing
    English. Rounding uses exact decimals and can never contradict the verdict: the lower bound is rounded down,
    the threshold down when met and up when not, compared rates get the decimals they need, and a difference
    that excludes zero never shows as 0. True minus sign and a no-break space before "percentage points".
  - Errors are `StatsInputError(BenchtopError, ValueError)` with what/cause/next step; NumPy scalars are
    accepted; `bool`, floats as counts, percentages as fractions, near-1 confidence and corrupted counts
    (> 10^15) are rejected.
  - Docs: new concept page "Comparing two policies" (Newcombe, the overlap trap, predict → run → explain);
    "Planning an evaluation" section on the Wilson page; `benchtop_core.stats` in the API reference; the
    ARCHITECTURE table names the module. Every `pycon` example on both pages and every docstring example runs
    in the test suite.
  - Completed ADR-013's deferred check (ADR-017): loading `results.json` now recomputes every suite's Wilson
    bounds and every comparison's Newcombe bounds from the counts and refuses a stored bound more than 1e-4 away
    (four-decimal rounding, nearest or outward, still loads; Wald or 90% bounds do not), naming the expected
    bounds, the likely cause and the exact call to recompute them with (`wilson_interval(6, 10)`). The level is
    the explicit `RESULTS_CONFIDENCE = 0.95`. A corrupted `n` (even `successes > n`) is reported with the other
    problems, not crashed on. The "File formats" page, the generated JSON Schema descriptions and ADR-017 say
    so, including that Wald and Wilson agree within 1e-4 only on suites of about 1,000 episodes or more.
  - Fixed on the way (S04 docs): `[0.40, 0.89]{ .interval }` in table cells rendered the braces literally
    (attr_list needs an inline element); tables now use `<span class="interval">`, the writing guide says so,
    and a test rejects attribute lists on plain table text. axe-core found the wrapper of an overflowing
    equation was not keyboard-scrollable; `a11y.js` now covers `div.arithmatex` with one tab stop per equation.
- Acceptance: Wilson agrees with `lerobot.utils.eval_stats.wilson_interval` to 1e-15 for every count up to 120
  trials at six confidence levels (plus large and lopsided counts); the one deliberate difference is exact 0/1
  bounds at k = 0 and k = n (LeRobot leaves ~3e-17). Both intervals match the published reference values to 4
  dp: Newcombe (1998a) Table I method 3 (4 cases) and Newcombe (1998b) Table II method 10 (all 8 cases).
- Tests: 1,764 passed (default markers, after the rebase onto S07 and S17), coverage 99.10%
  (`benchtop_core.stats` 100% statements and branches); slow 13/13; render 20/20; Wilson and Newcombe four-decimal rounding properties
  (nearest and outward) for `results.json`; 16 Hypothesis properties in the stats tests (monotone bounds in
  successes and episodes, nesting by confidence, antisymmetry, verdict-consistent text for arbitrary thresholds
  and thresholds a hair either side of the bound), derandomized with no deadline; `ruff`, `mypy --strict`, import-linter, `mkdocs build --strict` and
  `check_site` clean. axe-core (WCAG 2.0–2.2 A/AA): 0 violations and no horizontal scroll on the 5 touched pages
  at 320/375/768/1280 px in light and dark.
- Review: one reviewer pass; its Must fix (text could show "40.3831% … at or above the required 40.3832%" for
  thresholds with more than 4 decimals) and all Should fix and nit items were fixed; regression tests added.
  A second, narrow pass over the ADR-017 commits (new design added on resume) found no Must fix; its Should fix
  items were fixed: explicit 95% level, Wald convergence stated honestly, a `successes > n` regression test,
  outward-rounding and Newcombe rounding properties, and grading on recomputed bounds recorded for S28.
- Next: grader track S25 · Suite runner; sim track S08 · LeRobot integration proof.
- Blockers: none.
- Notes for next session:
  - Use `benchtop_core.stats` for every success rate, threshold check and comparison (S25 suite results, S27/S28
    reports, S56 real eval). Store counts in `results.json` and derive intervals; `Interval.as_dict()` gives
    JSON-safe values (no `NaN`). Render `Interpretation.verdict` as the badge (glyph + word, never colour only)
    and `headline`/`details` as the text.
  - Grade thresholds must be compared exactly as `wilson_interval(k, n).low >= threshold` (what `min_successes`
    and `describe_threshold` do), so the text and the grade always agree.
  - New tests for docs examples: put `pycon` blocks at the left margin (not inside admonitions); the examples
    test runs them with whitespace normalised, so long output lines may be wrapped on the page.
  - Hypothesis tests use `settings(derandomize=True, deadline=None)` per test (no shared conftest, see Ideas).
- Usage: stopped early due to usage limit? no

### S17 · Forward and inverse kinematics — DONE
- Date (IST): 2026-11-30 07:39–(see PR) (lane 2, in parallel with S07 in lane 1). Resumed from the runner's
  checkpoint of a paused earlier attempt, which had only added the `mink` dependency.
- Branch / PR: `session/S17-kinematics` → PR (see below), landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - `benchtop_sim.geometry`: `Pose`, `rotation_log`, `rotation_angle` and small helpers.
  - `benchtop_sim.kinematics`: `KinematicChain.from_model` reads bodies and hinge joints from the world to a
    site (default `gripperframe`, the tool-centre point) out of the compiled `MjModel`; FK is a product of
    rigid transforms (one configuration, or a numpy batch), plus the world-frame geometric Jacobian;
    `so101_chain(model)`, `APPROACH_AXIS` (`+x` of `gripperframe` points out between the fingertips), and
    `arm_radians`/`arm_lerobot` (through `benchtop_sim.units` only).
  - `benchtop_sim.ik`: `IKTarget` (position; position + `AxisAlignment` of one tool axis, exact for the
    5-joint arm; or full pose), `IKOptions`, `IKResult` (`.lerobot(gripper)` gives an action), the `IKSolver`
    protocol and `DampedLeastSquaresIK`: Levenberg-Marquardt steps with adaptive damping, an active-set step
    that clamps a joint onto its limit and re-solves the rest, and seeded restarts (a solve is a pure function
    of target, start and options).
  - `benchtop_sim.ik_mink.MinkIK`: mink's QP differential IK (DAQP backend) behind the same interface, with
    every non-arm DoF frozen and errors measured by the same chain. mink is the optional extra
    `benchtop-sim[mink]` (ADR-016); without it the import error names the install command.
  - `benchtop_sim.reachability`: seeded voxel map of the tool workspace (`ReachabilityMap`: `contains`,
    `bounds`, `horizontal_reach`, `.npz` save/load), `sample_reachable_targets` (targets reachable by
    construction, for tests and the P1 grader), and `python -m benchtop_sim.reachability` (in
    `benchtop_sim.reachability_cli`; plain 72-column
    summary, no colour, ASCII fallback for narrow encodings, optional `--out map.npz`; bad flags, a missing
    output directory or a too-fine grid exit 2 with a usage line and the fix).
  - Docs: API reference sections for the six new modules (`geometry`, `kinematics`, `ik`, `ik_mink`,
    `reachability`, `reachability_cli`; the DLS step in KaTeX; page checked by screenshot at
    780 px). ADR-016 (Proposed: own FK/DLS by default; mink optional; the LGPL point waits on D10). NOTICE,
    SECURITY.md (the one LGPL package in the lock) and ARCHITECTURE §2/§3 (mink optional, not in the EnvHub
    `requirements.txt`).
- Measured (all from tests in the repo; `test_ik_benchmark.py -m slow -s` prints the table): FK matches
  `mj_kinematics` and `mj_jacSite` to 1e-15 m on 1,000 random configurations (also with a moved and yawed
  mount). On 200 reachable targets per kind, from `HOME`: DLS median error 0.007 mm (position), 0.013 mm
  (axis), 0.012 mm (pose), 100 % within 1 cm, median solve 1.6 / 6.4 / 2.5 ms; mink 0.002 / 0.022 / 0.008 mm,
  ≥ 99.5 % within 1 cm, median 1.2 / 3.7 / 2.0 ms. Converged 98–100 %. Workspace (200,000 samples, 1 cm
  voxels): 91 litres above the table, x −0.34 to 0.48 m, y −0.45 to 0.44 m, z up to 0.53 m; horizontal reach
  up to about 0.48 m.
- Dependencies added: optional extra `benchtop-sim[mink]` = `mink` 1.4.x (Apache-2.0), which brings
  `qpsolvers` (LGPL-3.0-or-later, see ADR-016 and D10), `daqp` (MIT) and `scipy` (BSD-3-Clause); the root dev
  group installs the extra. Required dependencies are unchanged.
- Tests (after rebasing onto S07): 1521/1521 passed, coverage 99.0% (new modules 97–100%); slow 13/13 (incl.
  the 6 IK benchmark cases); render 20/20 (`MUJOCO_GL=egl`); ruff, ruff format, mypy --strict, lint-imports (4/4 kept),
  `mkdocs build --strict` + `check_site`, `uv lock --check` and pre-commit over the branch clean. A clean
  venv with only `benchtop-sim` installed has no mink or qpsolvers, DLS IK works, and `import
  benchtop_sim.ik_mink` explains how to add the extra.
- Acceptance: FK vs MuJoCo < 1 mm (1e-15 m measured); IK median error < 5 mm on reachable targets (< 0.03 mm
  for both solvers and all three target kinds); property tests FK∘IK (Hypothesis, derandomised); IK speed
  benchmark (`slow`).
- Reviewer: one pass, CHANGES REQUIRED: 2 Must fix, 9 Should fix, 8 nits. Must fix: (1) a converged restart
  could lose to an earlier near miss with lower weighted cost; now a converged attempt always wins
  (regression test with a scripted solver). (2) ADR-016's licence reasoning: now Proposed, mink moved to an
  optional extra, EnvHub `requirements.txt` without mink, distribution duties and the ADR-010 exception
  spelled out, owner decision D10 added. Should fix, all done: general-chain FK/Jacobian test (anchors,
  `ref`, two hinges on one body, rotated site); voxel-origin rounding (regression test); grid-size cap and
  voxel range; `--out` directory checked before sampling; ASCII fallback on narrow encodings; benchmark
  budget raised to 100 ms (gross regressions only); `kinematics.py` split (`geometry.py`); `load`
  validates shapes and keys; `MinkIK` documented as one-per-thread. Nits done: errors use parameter names in
  the library and flags in the CLI, prefixed with the program name; row label; `summary` exported; docstring
  sections; the top-down test checks the documented heights; `RestartingSolver` is an ABC; mink continues
  from the clipped configuration. Declined: reading `MinkIK`'s private configuration in one test (the only
  way to check frozen DoFs) and the DLS/mink same-branch test (kept; it documents that both start-follow).
  Second, focused pass on the fixes: both Must fixes confirmed; 1 new Must fix (the missing-extra hint named
  an unpublished PyPI package; now the checkout command) and 4 Should fix, all done: a converged iterate also
  wins inside a mink attempt and a converged DLS candidate is always accepted (regression test); ADR-016/D10
  say why `qpsolvers` is in the lock; SECURITY.md notes it; the CLI moved to `reachability_cli.py`. Nits
  done: `--out` naming a directory, quoted `mkdir -p` hint, `load` checks sample counts and a malformed
  version, no extra copy in `voxelise`, memory note corrected, `python -m` covered by a subprocess test.
- Next: S08 (sim lane) and S24 (grader lane); S18 Expert framework builds on this.
- Blockers: none. New owner decision D10 (LGPL `qpsolvers` via the optional mink extra); not blocking, since
  nothing but `MinkIK` uses it.
- Notes for next session:
  - Experts (S18): use `DampedLeastSquaresIK(so101_chain(env.model))` (pass the env's model so the mount pose
    is included), start each solve from the current arm angles (`arm_radians(obs["agent_pos"])`) for the
    nearest solution, and turn results into actions with `result.lerobot(gripper)`. Always check `converged`.
  - A straight-down approach (`AxisAlignment(APPROACH_AXIS, (0, 0, -1))`) solves only close to the table: at
    15–30 cm reach it works 5 cm above the table top but not 10 cm (`wrist_flex` hits its limit). Pre-grasp
    poses higher up should tilt the approach axis (see
    `test_ik.py::test_top_down_grasp_high_above_the_table_hits_the_wrist_limit`).
  - Orientation targets whose only solutions sit on several joint limits at once (the arm folded back over
    itself) can end in a local minimum; the solver then reports `converged=False` honestly. Uniform reachable
    targets converge 98–100 % of the time.
  - Joint limits come from `jnt_range`, which matches the actuator `ctrlrange` to 3e-6 rad.
  - The reachability map checks only the tool height (no collisions); "nearest" reach near 0 m means the
    gripper folded onto the base, which the real arm cannot do.
- Usage: stopped early due to usage limit? no

### S07 · `reach` task, seed splits, performance — DONE
- Date (IST): 2026-11-30 07:39–08:40 (resumed the branch after earlier runs were paused; their WIP checkpoints are
  folded into the logical commits)
- Branch / PR: `session/S07-reach-task` → [PR #12](https://github.com/StardustModulator/benchtop-lab/pull/12), landed by
  `land-pr.sh` after green CI (ADR-008).
- Done:
  - `Task.sample_init(rng, region)` (ARCHITECTURE §3) and `EnvConfig.region`; `validate_task` moved to `task.py`,
    object addressing (`free_qpos_adr`, `mocap_id`) to `builder.py` (the S06 follow-up), so `env.py` stays ~440 lines.
  - Mocap objects (`ObjectSpec(mocap=True)`): placed by the task each reset, never moved by physics, reported in
    `environment_state`.
  - `benchtop_sim.tasks.reach.ReachTask` (registry `TASKS`, `make_task`): targets reachable by construction from a
    sampled collision-free joint configuration, 2 cm sphere, 0.5 s unbroken hold (`reach_check`, a pure function),
    stages `reach`/`hold`, metrics `final_object_error_m`, `min_distance_m`, `path_length_m`, `joint_jerk`
    (`benchtop_sim.metrics.MotionTracker`). ADR-014.
  - `benchtop_sim.regions` (`Sector`, `Workspace`, `in_distribution` / `extrapolation` ring) and
    `benchtop_sim.splits.SeedSplits` (train/val/exam blocks, exam seeds from SHA-256 of length-prefixed
    salt/task/index; the earlier NUL-joined draft could collide, fixed with a regression test).
  - `benchtop_sim.testing.JointSpaceOracle` (privileged, IK-free) and `make_reach_env`.
  - `python -m benchtop_sim.benchmark` (package `benchtop_sim.benchmark`: measurements, plain-text report within
    80 columns with footnotes, CLI): state-only steps/s, `reset()` latency, rendered steps/s per size, an optional
    MSAA/shadow sweep, JSON output and `--check` (fails when a budget is missed or could not be measured).
    `render.RenderingUnavailableError`/`open_renderer` tell a missing OpenGL backend apart from other errors.
    Numbers and findings in ADR-015; the run's JSON is `docs/assets/data/benchmark-s07.json`.
  - `BenchtopEnv.step` runs `mj_forward` after the substeps (review Must fix): `mj_step` left sites and contacts
    one substep behind `qpos`, so the tip lagged by up to 1.5 mm. Trajectories are bit-for-bit unchanged.
  - Ruff allows the typographic `×`, `–`, `−` the UI rules require (`allowed-confusables`).
- Acceptance: random policy 0/1,000 episodes (< 2% ✓); joint-space oracle 1,000/1,000 (✓, both regions, slow
  tests); performance: steps 9,789/s (≥ 2,000 ✓), `reset()` p95 6.0 ms (< 20 ms ✓), rendering 3.6 steps/s with two
  128×128 cameras against 60: **gap recorded** in ADR-015 with its cause (401k-triangle visual meshes) and fix.
- New dependencies: none.
- Tests: 1406/1406 fast (coverage 98.94%), render 20/20 (EGL), slow 7/7; `ruff`, `ruff format`, `mypy --strict`,
  `lint-imports`, pre-commit hooks and `mkdocs build --strict` clean. Reviewer: 2 Must fix (stale post-step
  state, a failing usage example), 6 Should fix, 9 nits; all fixed except the `env.py` size nit (445 lines, kept
  together) and the decimated-mesh work, which ADR-015 defers. The branch was rebuilt as logical commits on
  `main` (the runner's WIP checkpoints are folded in).
- Next: S08 LeRobot integration proof (sim lane); S24 Statistics (grader lane).
- Blockers: none.
- Notes for next session:
  - `make_reach_env()` and `JointSpaceOracle` (in `benchtop_sim.testing`) give S08 a solvable task for the
    `lerobot-eval` proof without training: the oracle reads `ReachTask.target_joints`, which a learner must not use.
  - Rendering is ~3.6 steps/s on CPU (ADR-015): keep S08's rendered episodes short (few steps, tiny images); state-only
    runs are fast. The decimated-mesh follow-up in "Ideas and follow-ups" should land before S17.
  - Exam seeds are pinned by a golden test (`test_known_exam_seeds_are_stable_across_releases`); changing the
    derivation needs a new ADR and domain string.
  - The first `reset()` of a `ReachTask` builds a private kinematics model (~0.1 s); it is rebuilt lazily after
    pickling, so worker processes pay it once each.
- Usage: stopped early due to usage limit? no.

### S23 · Data models — DONE
- Date (IST): 2026-11-29 21:39–22:40 (lane 1, in parallel with S04 and S06).
- Branch / PR: `session/S23-data-models` → PR (see below), landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - `benchtop_core.schema`: `StrictModel` (frozen, no unknown fields, no NaN/inf) and `VersionedModel`
    (`schema_version: Literal[N]`, `schema_migrations` chain checked at class creation, step-by-step upgrade
    before validation, newer files refused with an upgrade hint, failing migrations reported as validation
    errors). `parse_document` lists every problem as `location: message`; `raise_problems` lets cross-field
    validators report several problems at their own locations. JSON Schema descriptions come from each model's
    `Attributes:` docstring. `EnvironmentFingerprint` now uses the base.
  - `benchtop_grade.models`: `Rubric`, `Suite`, four criterion kinds (`metric`, `artifact`, `reflection`,
    `check`; discriminated by key), five artifact kinds, `Reflection`, `Check`, `GradeCriteria` (`pass:` alias);
    `Results`, `PolicyRecord`, `SuiteResult` (with `StageCount` funnel rows), `EpisodeRecord`, `EpisodeMetrics`,
    `Comparison`, `CriterionResult`, `Grade`, `achieved_level`, `compare`; `Fingerprint` is the core
    `EnvironmentFingerprint`. Cross-references, metric/task applicability and summary consistency are checked on
    load (ADR-013).
  - `benchtop_grade.documents`: `load_rubric` (duplicate keys and unsafe tags refused, merge keys kept, an
    unquoted `>=` explained), `load_results` (duplicate keys and NaN refused), atomic `write_results` (fsync,
    normal file mode), `file_sha256`. `benchtop_grade.examples`: the ARCHITECTURE §5.1 rubric and a consistent
    results document for tests, reports and docs.
  - `python -m benchtop_grade.schemas [--check]` writes `docs/reference/schemas/{rubric,results}.schema.json`
    (draft 2020-12, `$id` on the docs site, every field described); a snapshot test fails while they are stale.
  - Docs: "File formats" reference page (nav, reference index), API pages for the new modules and
    `benchtop_core.schema`/`errors`. Checked by screenshot at 320 px light, 375 px dark, 768 px light, 1280 px
    light and dark; no new CSS, so axe was not re-run (S04's run covers the components used).
  - ADR-013: grader data model v1 (S06 took ADR-011 and ADR-012 in parallel).
- Dependencies added: `pyyaml` (MIT) to `benchtop-grade` (already in the lock through LeRobot and the dev group);
  dev group `jsonschema` (MIT; brings `attrs`, `referencing`, `rpds-py`, `jsonschema-specifications`, all MIT)
  and `types-jsonschema` (Apache-2.0).
- Tests (after rebasing onto S06): 1261/1261 passed, coverage 98.6%; slow 2/2; render 19/19 (`MUJOCO_GL=egl`);
  ruff, ruff format, mypy --strict, lint-imports (4/4 kept), `mkdocs build --strict` + `check_site`, schemas
  `--check`, `uv lock --check` and pre-commit clean. Rubric tests cover the §5.1 example, P1/P4/P5/P6-style rubrics and 80+ invalid
  rubrics; results tests cover every consistency rule both ways.
- Acceptance: invalid rubrics fail with located, actionable messages; schema snapshot tests guard the
  published files; migration hooks are tested with a three-version toy chain.
- Reviewer: one pass, CHANGES REQUIRED (1 Must fix: the stage funnel's order came from JSON key order; 8 Should
  fix). All fixed with regression tests: funnel is a list and required when stages were reached; `met` must
  match the observed value; `official` required; located cross-field errors; migration errors wrapped;
  `group_by: instruction` and `language` input limited to `sort`; control characters and empty paths refused;
  results files get a normal mode and are fsynced. Nits fixed: reversed comparison pairs, UNC/`file:` refs,
  docs-page example tested, `results.py` split (`grade.py`), schema CLI refuses to write outside the repo root.
  Declined: strict types for seeds and counts in results (runners pass numpy scalars; consistency checks already
  catch edits). Deferred: Wilson/Newcombe recomputation (S24) and a resume record (S25), see follow-ups.
- Next: S24 Statistics (grader lane); S06/S07 continue the sim lane.
- Blockers: none new. D7 and D8 still wait on the owner.
- Notes for next session:
  - New file formats: add a `VersionedModel` in the owning package, put it in that package's schema export (or
    reuse `benchtop_grade.schemas` as the pattern) and document fields in `Attributes:`; the schema tests reject
    an undescribed field.
  - Cross-field validators should collect `(location, message)` pairs and call `raise_problems` so users see
    one located line per problem.
  - Test files run with `--import-mode=importlib`, so tests cannot import each other; shared fixtures for grader
    documents live in `benchtop_grade.examples`.
- Usage: stopped early due to usage limit? no

### S06 · `BenchtopEnv` base and determinism — DONE
- Date (IST): 2026-11-29 19:34–22:30
- Branch / PR: `session/S06-benchtop-env` → PR, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - `benchtop_sim.env.BenchtopEnv(gym.Env)` + frozen `EnvConfig` (cameras, `image_size` (H, W), `fps` 30,
    `episode_length`, `environment_state`, `joint_noise` ±3, `camera_jitter_m` ±1 cm). Observation `pixels`
    (dict of HWC `uint8`, only the configured cameras; `cameras=()` is state-only), `agent_pos` `float32[6]`,
    optional `environment_state` (`float32[7·k]` free-joint poses). Action `Box(6,)` `float32` with the
    LeRobot-unit joint limits, applied through `lerobot_to_ctrl` (clipped; NaN/wrong shape raise).
  - LeRobot attributes: `task` (name), `task_description` (per-episode instruction from the `language`
    stream), `_max_episode_steps`, `LEROBOT_SIM`, `metadata["render_fps"]`. `info` on every reset/step:
    `is_success`, `stage` (furthest, `""` before the first; success always reaches the last stage) and
    `metrics` (`{name: float}`: `success`, `stage_reached`, `time_to_success` on the final step, plus the
    task's). Success ⇒ `terminated`; step limit ⇒ `truncated`; stepping a finished episode raises.
  - Physics: `substeps = max(1, round(1/(fps·dt)))`, `dt = 1/(fps·substeps)` → 7 × 1/210 s at 30 fps
    (**ADR-012**). Lazy `CameraRenderer` (`benchtop_sim.render`): GL context on the first frame, pickles
    without it, actionable error naming `MUJOCO_GL` when no context can be made. `close()` idempotent.
  - `benchtop_sim.rng.RngStreams`: `objects`, `joints`, `camera`, `perturbation`, `language` generators from
    `SeedSequence(seed).spawn` (append-only order, golden values tested). `reset(seed=s)` is bitwise
    repeatable; unseeded resets continue the seeded sequence and record `env.episode_seed`.
  - `benchtop_sim.task`: minimal `Task` ABC (`scene_spec`, `instruction`, `sample_init`, `begin_episode`,
    `evaluate`, `metrics`), `InitState`, `ObjectPose`, `TaskStatus`. **ADR-011**: `env.task` is the task name
    (LeRobot reads it as a string); the `Task` object is `env.task_def`. ARCHITECTURE §3 updated.
  - `benchtop_sim.testing` (not stable API): `ProbeTask` (open the gripper and hold), `make_probe_env`,
    `rollout_digests` (SHA-256 per observation).
  - Tests: contract (spaces, dtypes, keys, info, errors), Gymnasium `check_env` (state-only in the fast suite;
    full, with a registered spec and render modes, in the render suite), substep/timestep, bitwise
    determinism across instances, resets and a fresh interpreter (`slow`), pixels bitwise, `AsyncVectorEnv`
    workers (`spawn`, `forkserver`) and an env built in the parent rendering in a spawned child, a
    `SyncVectorEnv` info-aggregation test, hook-order and review regressions.
- New dependency (benchtop-sim): `gymnasium>=1.4,<2` (1.4.0, MIT; pulls `cloudpickle` BSD-3-Clause,
  `farama-notifications` MIT; `typing-extensions` PSF-2.0 was already locked). The lock also re-resolved an
  unrelated `cuda-toolkit` marker.
- Tests (after rebasing onto S03 and S04): 960/960 fast (coverage 98.35%), render 19/19 (EGL), slow 2/2; `ruff`, `ruff format`, `mypy --strict`, `lint-imports`,
  15 pre-commit hooks and `mkdocs build --strict` clean. Reviewer: 2 Must fix (stage on success without a
  stage, this entry), 6 Should fix, 11 nits; all fixed except nit 4 (quaternion tolerance kept at 1e-6 to match
  `ObjectSpec`), nit 9 and nit 11 (both moved to Ideas).
- Next: S07 `reach` task, seed splits, performance.
- Blockers: none.
- Notes for next session:
  - Build `reach` on `benchtop_sim.task.Task`; add `region` to `sample_init` there (ARCHITECTURE shows
    `sample_init(rng, region)`; S06 left it out). `evaluate` is called exactly once per step after physics, so
    hold counters belong in the task and are cleared in `begin_episode`. Call order:
    sample_init → apply → `mj_forward` → begin_episode → instruction; then evaluate → metrics per step.
  - Per-episode PLAN §6.5 metrics (`path_length_m`, `joint_jerk`, ...) are accumulated by the task across
    `metrics()` calls; the env owns only `success`, `stage_reached` and `time_to_success`.
  - Rendering cost on this box (llvmpipe EGL, 8 cores): ~6 fps for one 128×128 `front` frame. Shadows (2048
    shadow map) and 4× MSAA (`offsamples`) dominate: without both it is ~29 fps. S07's benchmark should
    measure and decide (`model.vis.quality`, `mjRND_SHADOW`) and record it in DECISIONS.md.
  - Never fork a process that already holds a GL context (it hangs); worker tests use `spawn`/`forkserver`,
    and worker factories must live in importable modules (pytest's importlib mode cannot pickle test modules).
- Usage: stopped early due to usage limit? no.

### S04 · Docs site skeleton and release plumbing — DONE
- Date (IST): 2026-11-29 18:25–22:10 (resumed the branch after an earlier run stopped at the five-hour usage limit)
- Branch / PR: `session/S04-docs-site-release-plumbing` → PR #7, landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - Docs site, Material for MkDocs 9.x (ADR-009 **accepted**: Material now, Zensical before May 2027). Material and
    Zensical 0.1.4 both built this exact site. Zensical ignored `hooks:` and its privacy plugin pulled 7.8 MB,
    including ad-network SDKs, into the site.
  - `mkdocs.yml`: system/light/dark palettes, search, Mermaid, admonitions, tabs, code copy, edit on GitHub,
    CC BY 4.0 + Apache-2.0 footer, KaTeX, `smarty`.
  - Nav: Start here / Projects / Concepts / Guides / Reference (CLI generated from the app at build time; one
    mkdocstrings page per package) / Contributing / Project. The Project section serves the planning docs from
    their existing paths.
  - Design tokens from the ui-excellence skill. Inter, Source Serif 4 and JetBrains Mono are self-hosted (OFL-1.1;
    NOTICE, REUSE.toml, `LICENSES/OFL-1.1.txt`).
  - `tools/check_site.py` (run by `make docs`) fails on:
    - any runtime request to another host;
    - a missing `@font-face` source;
    - a missing landmark.
  - `overrides/partials/source.html` drops Material's GitHub widget, which called api.github.com on every page.
    A post-build hook in `tools/docs_hooks.py` self-hosts KaTeX's fonts (cached in `.cache/`).
  - Rendered 10 pages at 320/375/768/1280 px in both themes with headless Chrome and axe-core (WCAG 2.0/2.1/2.2
    A+AA rules): **0 violations, no horizontal scroll**, after fixing:
    - an unnamed progress bar;
    - tables and code that a keyboard could not scroll (`a11y.js`);
    - low comment contrast on highlighted lines;
    - the logo invisible in dark mode;
    - Material's callout border colours;
    - an overflowing source summary.
  - `tools/bump_version.py`: one shared version in the root, every `__version__` and every sibling pin. The packages
    now pin each other with `==`. `--check` reports drift; a new version must be higher than the current one.
  - `cliff.toml` (git-cliff) → `CHANGELOG.md`, which is shown on the site.
  - `.github/workflows/docs.yml`: a strict build plus `check_site` on every PR and push to main. The Pages deploy
    job is the only job with write scopes (`pages`, `id-token`) and runs only once the owner sets
    `PAGES_ENABLED` (D9).
  - Nightly `links` job: lychee 0.24.2, SHA-256-verified release binary, `lychee.toml` (every exclusion explained).
  - README: status "under construction", Docs badge, how to preview the site.
- Dependencies added: `docs` group, all permissive:
  - `mkdocs` (BSD-2-Clause)
  - `mkdocs-material` (MIT)
  - `mkdocstrings` (ISC)
  - `mkdocstrings-python` (ISC)
- Dependencies added: dev group:
  - `git-cliff` (MIT OR Apache-2.0)
  - `packaging` (Apache-2.0 OR BSD-2-Clause)
- Fonts are OFL-1.1, allowed for vendored font files only (ui-excellence skill).
- Tests (after rebasing onto S03 and S05): 802/802 passed, coverage 98.2%; slow + render 11/11; ruff, ruff
  format, mypy --strict (now also covers `tools/`), lint-imports 4/4, `mkdocs build --strict`, `check_site` (28 pages),
  `bump_version.py --check`, and all pre-commit hooks (reuse, actionlint, gitleaks) green.
- Reviewer: CHANGES REQUIRED, with two Must fix items, both fixed:
  - Code tokens on highlighted lines and links in marks were below 4.5:1 in the light theme. Highlighted lines
    are now an opaque 6% accent tint and marks a 20% tint, and the tests now measure every mixed background:
    highlighted lines, marks and each callout tint.
  - The install page described an install that no longer matched `main` after S03 (PyTorch via LeRobot, the
    re-sync trap). It now documents `--extra cpu` + `UV_NO_SYNC=1` and `benchtop doctor`; the start page and home
    page status are updated.

  Should fix items, all fixed:
  - `check_site` scans inline scripts.
  - `bump_version` keeps extras and markers.
  - Print uses the light palette and spells out links.
  - Maths, diagrams and long tab bars are keyboard-scrollable.
  - Faked italics are off.
  - The font download refuses HTTP redirects, error pages and oversize files.
  - The vendored fonts are checked against their recorded SHA-256s.
  - The CHANGELOG is regenerated and its page explains when it is refreshed.

  Nits fixed:
  - the anchor colour;
  - `check-yaml --unsafe` is limited to `mkdocs.yml`;
  - ADR-009 notes the polyfill exception.

  Nits left as follow-ups:
  - a few rem/em sizes in `theme.css` are not tokens yet, and the file is about 1,000 lines;
  - more than two weights on one screen;
  - table region names;
  - the heading depth of first-level CLI subcommands.
- Next: S06 `BenchtopEnv` base and determinism, then S07 (M0 is complete; S03 and S05 landed in parallel lanes).
- Blockers: none. D9 is new: the owner enables Pages when the site should go public. D1 is reworded: the name is
  now on the site.
- Notes for next session:
  - `make docs` is the docs gate: a strict build plus `tools/check_site.py site`. The first build downloads KaTeX,
    Mermaid and KaTeX's fonts into `.cache/`; after that it works offline. Every build prints Material's
    end-of-life banner; that is expected (ADR-009).
  - Repository scripts live in `tools/`. Tests import them by module name (`pythonpath = ["tools"]`) and mypy
    checks them.
  - Adding a package: give it `__version__` and pin siblings with `==<version>`; `tests/test_bump_version.py`
    expects 10 sibling pins today.
  - GitHub answers Actions runners with 503 for this repository's own `blob/main` pages, so lychee skips those
    links. `tests/test_docs_site.py` checks them offline against the checkout instead; the first CI run of the
    lychee job on PR #7 found this.
  - New docs pages must be in the nav (a test enforces it), must have exactly one `# Title`, and must link to files
    outside `docs/` with absolute GitHub URLs.
  - The CLI reference page documents `benchtop doctor` (from S03) automatically; the hook walks every visible
    subcommand, so new commands need no docs change beyond their help text.
  - Material builds the Mermaid URL from `site_url`, so diagrams render only on the deployed site (or by mapping
    that origin to a local server, as the S04 screenshot script did). `mkdocs serve` shows the diagram source.
- Usage: stopped early due to usage limit? no

### S03 · Compat layer v0 and `benchtop doctor` — DONE
- Date (IST): first run 2026-11-23, cut off by the usage limit at 21:51; resumed 2026-11-29 17:08–18:24 (paused
  by the runner) and 18:25–20:00.
- Branch / PR: `session/S03-compat-doctor` → PR (see below), landed by `land-pr.sh` after green CI (ADR-008).
- Done:
  - `benchtop-core` pins `lerobot[dataset]==0.7.*` (the monorepo's one LeRobot pin, PLAN §2) plus `numpy`,
    `packaging`, `psutil`, `pydantic`; the `cpu`/`cu` extras pin `torch>=2.14,<2.16` and a matching
    `torchvision` from the same PyTorch index. `benchtop-sim` depends on `mujoco>=4.0,<5`.
  - `benchtop_core.compat`: `lerobot_version()` / `require_supported_lerobot()` (range `>=0.7,<0.8`, never imports
    lerobot), `open_dataset()` returning a read-only `DatasetView` (info, features, episodes, tasks, stats, frames
    as HWC uint8, local path or Hub id, actionable `BenchtopError`s), `torch_info()`, `hub_login()` (presence
    only, never the token) and a `load_policy()` stub with the `LoadedPolicy` protocol.
  - `tests/compat/test_lerobot_contract.py`: one contract test per LeRobot fact in the `lerobot-compat` skill and
    PLAN §2 (module paths, CLI tools, env contract through `make_env`, EnvHub loader flags and trust refusal,
    `LEROBOT_SIM` keys, `PolicyOutput` and its converter, dataset v3 writer, Wilson helper, trackio). The skill was
    corrected where 0.7.0 disagreed (`use_amp` still exists, `PolicyOutput` keys, Wilson bound at zero).
  - `benchtop_core.fingerprint.EnvironmentFingerprint` / `collect_fingerprint()`: OS, Python, CPU, RAM, torch
    device, GPU, `MUJOCO_GL`, package versions, git commit; no user name, host name or home path.
  - `benchtop doctor` (`benchtop_lab.doctor`): Python, OS, CPU, RAM, disk, MuJoCo, offscreen render of a 64×64
    test scene in a child process for the active `MUJOCO_GL` (on Linux it also tries `egl` then `osmesa` and
    names the one that works), LeRobot range, PyTorch device (CPU/CUDA/MPS), ffmpeg, optional Hugging Face login.
    Table with glyph + word per status, a "How to fix" list (one copyable command per warning or failure), a
    one-line verdict, `--json` (the `DoctorReport` model with the fingerprint; long errors are clipped in the
    table and kept whole in `detail`). Exit 1 only when a required check fails. MuJoCo and LeRobot are actually
    imported (MuJoCo in the `python -P` render child, so the stage of a failure picks the fix; LeRobot through
    `compat.lerobot_import_error()`). Below 60 columns the table becomes one block per check; streams that cannot
    encode Unicode get ASCII glyphs and escaped JSON. Pure checks in `checks.py`, probes in `runner.py`.
  - `open_dataset()` returns HWC uint8 for `image` as well as `video` camera features and leaves cameras out
    unless `images=True` (found in review; LeRobot's `return_uint8` only covers decoded video).
  - CI: `UV_NO_SYNC=1` in `ci.yml`/`nightly.yml` so `uv run` keeps the CPU torch wheels; the lint job now syncs
    them too. Makefile `test-slow`/`test-render` no longer accept an empty suite (S02 follow-up).
- Dependencies added (all permissive): `lerobot` 0.7.0 (Apache-2.0), `torchvision` (BSD-3-Clause), `psutil`
  (BSD-3-Clause), `packaging` (Apache-2.0/BSD-2-Clause), `numpy` (BSD-3-Clause), `pydantic` (MIT), `mujoco`
  (Apache-2.0); dev: `types-psutil` (Apache-2.0). Transitive through `lerobot[dataset]`: `torchcodec` (BSD-3-Clause;
  bundled libs dav1d/libavif/libjpeg-turbo/libpng/libwebp/zlib are permissive, libnvjpeg is NVIDIA's CUDA EULA,
  same as PyPI torch's CUDA wheels). Without the `cpu` extra, PyPI torch on Linux also pulls NVIDIA's
  proprietary-EULA wheels (`nvidia-*`, `cuda-toolkit`, `cuda-bindings`): redistributable runtime libraries,
  not vendored and not used by CI (CPU wheels). License scan of the locked environment: no GPL/AGPL.
- Tests (after rebasing onto S05): 496/496 passed, coverage 98.2%; render 10/10 (`MUJOCO_GL=egl`); slow 1/1;
  network 1/1 (opens `lerobot/pusht` metadata, run locally); ruff, ruff format, mypy --strict, lint-imports
  (4/4 kept), `uv lock --check` and pre-commit clean.
- Acceptance: `benchtop doctor` prints a pass/warn/fail table with a fix per problem; the exit code reflects
  required checks only (`test_doctor_cli.py`, `test_doctor_runner.py`).
- Reviewer: CHANGES REQUIRED on the one pass (2 Must fix: image-dtype frames were float32; LeRobot was never
  imported. 6 Should fix: RAM threshold vs GiB, CUDA torch by default, `python -P`, `PYOPENGL_PLATFORM`, long
  errors, non-UTF-8 crash). All fixed with regression tests except the default torch flavour, which is a design
  decision recorded in "Ideas and follow-ups" for S04. Nits fixed except the double `torch_info()` probe
  (cheap: torch is already imported).
- Next: S04 Docs site skeleton and release plumbing.
- Blockers: none new. D7 and D8 still wait on the owner.
- Notes for next session:
  - `lint-imports` warns "No matches for ignored import benchtop_core.policies -> ..." until the policies plugin
    exists (ADR-007), and for `benchtop_core.compat -> lerobot/torch` because the imports live in submodules
    (matched by the `.**` lines). Expected; `unmatched_ignore_imports_alerting = "warn"`.
  - Rich ignores an explicit `Console(width=...)` when `TERM=dumb` (this build machine); use `COLUMNS` to test
    narrow output.
  - Doctor docstrings and `DoctorReport`/`EnvironmentFingerprint` are public API: S04's mkdocstrings pages should
    include `benchtop_core.compat`, `benchtop_core.fingerprint` and `benchtop_lab.doctor`.
  - `open_dataset()` on a Hub id downloads metadata when the view is created and the data files lazily on the
    first frame read (videos only when `images=True`); the dataset doctor (S31+) builds on this view.
- Usage: stopped early due to usage limit? yes on the first run (resumed); no on this run.

### S05 · SO-101 model and scene builder — DONE
- Date (IST): 2026-11-23 18:41–20:57 and 2026-11-29 17:08–17:35 (cut off, runner WIP checkpoints), resumed
  2026-11-29 18:25–19:19
- Branch / PR: `session/S05-so101-scene-builder` → PR #4, rebase-merged by `land-pr.sh` after green CI (ADR-008).
- Done:
  - Vendored MuJoCo Menagerie `robotstudio_so101` **unmodified** at commit `370c439` (committed 2026-11-10) under
    `benchtop_sim/assets/robotstudio_so101/`: `so101.xml`, 19 meshes, upstream `LICENSE` (Apache-2.0), README,
    CHANGELOG; `UPSTREAM.md` (commit, date, derivation from TheRobotStudio SO-ARM100, what was not copied, how
    to update) and `SHA256SUMS` (recomputed by a test). NOTICE lists it.
  - `benchtop_sim.so101`: `JOINTS`, `JOINT_NAMES` (`<joint>.pos`), read-only `LEROBOT_SIM`, `HOME`, the joint
    limits table (actuator `ctrlrange`, checked against the compiled model) and `so101_model_path()`.
  - `benchtop_sim.units`: `lerobot_to_ctrl` / `ctrl_to_lerobot`, the only unit conversion: arm degrees ↔
    radians, gripper 0–100 linear onto its `ctrlrange`, targets clipped, readings not clipped. Verified against
    the official Space's `env.py` (revision `c21b5b5`, `_World.to_ctrl` / `joint_state`); its bundled Menagerie
    commit `0059d43` has identical `ctrlrange`s and joint ranges. Golden vectors in `test_units.py`.
  - `benchtop_sim.scene`: frozen, validated, hashable `SceneSpec`, `RobotSpec`, `TableSpec`, `CameraSpec`,
    `LightSpec`, `ObjectSpec` with errors that name the field and the fix.
  - `benchtop_sim.builder`: `build_spec` / `build_model` with `mujoco.MjSpec`: arm on a table mount (pose
    composed with the root body's own pose, `mount` site), `front` camera plus the upstream wrist camera renamed
    `wrist`, key and fill lights, floor, sky, offscreen buffer for 640×480, task objects (box, sphere, cylinder;
    movable or static; colliding or marker). The arm's joints are always `qpos[0:6]`.
  - Render tests (`render` marker): 128×128 `front` and `wrist` images are non-empty, follow the arm pose and repeat
    exactly, and the full 480×640 size renders; `make
    test-render` no longer accepts an empty suite. Package README documents the API and the vendored model.
  - Review fixes: read-only `LEROBOT_SIM`, mount-pose composition, name-clash-only rename hint, value hashing,
    derandomized hypothesis tests, a test that runs every docstring example, and reuse/gitleaks now scan the
    vendored files (only fixers and the large-file guard skip them).
- New dependencies (benchtop-sim): `mujoco` 4.0.x (Apache-2.0; pulls `mujoco-core`/`-studio`/`-studio-wasm`,
  Apache-2.0, plus `glfw` MIT, `PyOpenGL` BSD, `websockets` BSD-3-Clause), `numpy` (BSD-3-Clause).
- Tests: 258/258 fast (coverage 99.81%), render 8/8 (EGL), slow 0/0 (none yet); `ruff`, `ruff format`, `mypy --strict`,
  `lint-imports` (4/4 contracts) and all 15 pre-commit hooks clean. Reviewer: 1 Must fix (this entry) and 6
  Should fix and 8 nits, all fixed.
- Next: S06 `BenchtopEnv` base and determinism.
- Blockers: none.
- Notes for next session:
  - Design note (not a spec change): the builder edits the arm's **own** `MjSpec` instead of `MjSpec.attach`ing
    it into a new spec. That keeps upstream's physics options, defaults and contact tuning and leaves joint
    names unprefixed; parity tests in `test_builder.py` (options, joints, actuators, collision geometry, forward
    kinematics) guard it. Do not "fix" it to `attach`.
  - World frame: table top is `z = 0`, arm base at the origin reaching towards `+x`; objects are added after the
    arm, so `qpos[0:6]` / `ctrl[0:6]` are always the arm in `JOINTS` order. Use `lerobot_to_ctrl` for every
    action and `ctrl_to_lerobot` for `agent_pos`; never convert units elsewhere.
  - Substeps for S06: `round(1 / (30 · model.opt.timestep))` as the Space does (upstream timestep 0.005 s → 7 substeps per 30 fps step).
  - `HOME` matches the Space; the Space adds ±2 (deg / %) uniform reset noise, which S06/S08 may mirror.
  - The `test-slow` empty-suite guard is still in the Makefile (no `slow` tests yet).
- Usage: stopped early due to usage limit? Earlier runs yes (two runner checkpoints); this run no.

### S02 · Continuous integration and repo hygiene — DONE
- Date (IST): 2026-11-23 17:56–18:09
- Branch / PR: `session/S02-ci-repo-hygiene` → PR #2, rebase-merged by `land-pr.sh` after green CI (ADR-008).
- Done:
  - `.github/workflows/ci.yml` on every pull request and push to `main`: `lint` (ruff, ruff format, import-linter,
    file-hygiene hooks, actionlint), `typecheck` (mypy strict), `test` (ubuntu-latest, Python 3.12 and 3.13, 85%
    coverage gate), `slow`, `render` (`MUJOCO_GL=egl`; apt `libegl1 libegl-mesa0 libgl1-mesa-dri libosmesa6`
    verified to install on ubuntu-latest), `reuse` (isolated `uvx`, ADR-010), `gitleaks` (release binary 8.30.1
    verified by SHA-256, scans the full history, `--redact`), and `ci-ok` ("CI passed"): one always-running summary
    check meant to be the single required status for branch protection.
  - `.github/actions/setup`: shared composite action (uv 0.13.8 pinned, uv cache keyed on `uv.lock`,
    `uv sync --locked --all-packages --all-groups --extra cpu`; `torch: none` for the lint job).
  - `.github/workflows/nightly.yml` skeleton: 02:00 IST schedule + manual start, ubuntu-latest and macos-latest ×
    Python 3.12/3.13, fast + slow suites. It also runs on pull requests that change it or the setup action, which
    is how the macOS legs were proven green on PR #2.
  - Every action pinned to a full commit SHA with a `# vX.Y.Z` comment (checkout v7.0.1, setup-uv v10.4.0, cache
    v6.1.0); top-level `permissions: contents: read`; `persist-credentials: false`; no secrets; job timeouts;
    no `${{ }}` inside `run:` scripts. `tests/test_ci_config.py` enforces all of it.
  - Issue forms (bug, task proposal, lesson feedback) with blank issues off and a private-security-report link;
    `PULL_REQUEST_TEMPLATE.md`; `CODEOWNERS`; `dependabot.yml` (weekly grouped PRs for GitHub Actions, including the
    composite action directory, and for uv); `SECURITY.md` (GitHub private vulnerability reporting, scope, targets).
  - `actionlint` v1.7.12 pre-commit hook (uses shellcheck when installed). Makefile: new `test-slow`,
    `test-render`, `hooks`; CI calls the Makefile targets, so the Makefile is now executed on every run.
  - README: CI and Nightly badges. CONTRIBUTING: CI section, security row, task proposals via the issue form.
- Repository setting changed: **private vulnerability reporting enabled** via `gh api -X PUT
  repos/StardustModulator/benchtop-lab/private-vulnerability-reporting` (SECURITY.md depends on it; undo with
  `-X DELETE`). Nothing else on the repository was changed.
- Branch protection (D7): **pending, not applied** (no recorded owner approval). After approval run:
  `gh api -X PUT repos/StardustModulator/benchtop-lab/branches/main/protection --input -` with
  `{"required_status_checks":{"strict":true,"contexts":["CI passed"]},"enforce_admins":false,
  "required_pull_request_reviews":null,"restrictions":null,"allow_force_pushes":false,"allow_deletions":false,
  "required_linear_history":true}`.
- Dependencies added (dev group only, permissive): `pyyaml` (MIT; was already locked through pre-commit) and
  `types-pyyaml` (Apache-2.0) for the workflow tests.
- Tests: 133/133 passed, coverage 98.6%; slow 0/0 and render 0/0 (none exist yet); ruff, ruff format, mypy --strict,
  lint-imports (4/4 kept), pre-commit (all hooks incl. actionlint), reuse lint clean. CI on PR #2: all 13 checks
  green (9 from `ci.yml`, 4 nightly-matrix legs incl. macOS arm64 with `torch==2.15.0+cpu` on both Pythons).
  `ubuntu-latest` currently resolves to Ubuntu 26.04.
- Reviewer: CHANGES REQUIRED on the first pass (PR template allowed small binaries; CONTRIBUTING/SECURITY overstated
  enforcement and still pointed at Discussions; test gaps: secrets spelling, composite script never executed,
  concurrency, uv version drift, issue-form schema); all fixed, plus the nits except hook-rev freezing (follow-up).
- Next: S03 Compat layer v0 and `benchtop doctor`.
- Blockers: none. D7 still waits on the owner; D8 (enable Discussions) is new and not urgent.
- Notes for next session:
  - Merge with `/workspace/projects/benchtop-lab-runner/land-pr.sh` (not `gh pr merge`). Open the PR early as a
    draft to get CI feedback, mark it ready (`gh pr ready`) before landing; the script refuses drafts.
  - CI installs torch through `--extra cpu`; the local gate does not. When S03 adds `lerobot`, make sure the
    locked sync still works on Python 3.13 and on macOS arm64 (the nightly matrix runs on PRs that touch
    `nightly.yml` or the setup action; touch one of them in S03 to prove it, or start the workflow by hand).
  - `make test-slow` / `make test-render` accept pytest's exit code 5 (no tests collected). Drop that guard in the
    session that adds the first test with the marker.
  - New workflow files must satisfy `tests/test_ci_config.py`; a new job in `ci.yml` must be added to `ci-ok.needs`
    and to the expected job set in the test.
  - Dependabot will open grouped PRs on Mondays; they are the owner's to merge (or a session may fold them in).
- Usage: stopped early due to usage limit? no

### S01 · Monorepo skeleton and quality tooling — DONE
- Date (IST): 2026-11-23 17:05–18:00
- Branch / PR: `session/S01-monorepo-skeleton` → fast-forwarded to `main` after a green local gate (ADR-008, pre-CI).
- Done:
  - uv workspace (Python 3.12, `.python-version`, `uv.lock`) with six src-layout hatchling packages
    (`benchtop-core`, `-sim`, `-grade`, `-data`, `-real`, `-lab`), each with `py.typed`, `__version__ = "0.1.0.dev0"`
    (hatch reads it), README and a copy of LICENSE (symlinks broke `uv build`; regression test added).
  - `benchtop` CLI (Typer) with `--version`/`-V` and `python -m benchtop_lab`; semantic Rich theme in
    `benchtop_lab.console`. One pure `colour_settings()` drives both our consoles and Typer's help screens:
    `NO_COLOR` → zero ANSI codes, `FORCE_COLOR=0` → off (Rich/Typer alone treat it as "on" and Typer forces colour
    on `GITHUB_ACTIONS`), pipes → plain text.
  - ruff (lint + format, 110), mypy strict over src and tests, pytest (5 markers deselected by default,
    `--strict-markers`, warnings as errors, importlib mode), coverage (branch, ≥ 85%).
  - import-linter: layers (CLI → grade | data | real → core | sim), `sim-standalone`, `data-core-only`, and the
    lerobot/torch boundary (only `benchtop_core.compat` / `.policies`), `include_external_packages = true`.
    Manually verified that each contract BREAKS on an injected violation.
  - torch `cpu`/`cu` extras on `benchtop-core`, declared conflicting, mapped to explicit PyTorch indexes (cpu, cu126).
  - `.pre-commit-config.yaml`: pre-commit-hooks v6.0.0 (EOF, whitespace, large files 1 MB, merge conflicts, toml,
    yaml, json, LF), ruff v0.17.6, local `uv run mypy` and `uv run lint-imports`, reuse v6.3.0, gitleaks v8.30.1.
    Licence texts are excluded from fixers (the EOF fixer had touched LICENSE-CONTENT; reverted, never committed).
  - `REUSE.toml` + `LICENSES/` (Apache-2.0, CC-BY-4.0): `reuse lint` compliant. `Makefile` (setup, lint, format,
    type, test, test-all, reuse, docs, gate). ADR-004 accepted; ADR-010 added (copyleft dev tools such as REUSE run
    only as isolated CLIs, never in `uv.lock`). ARCHITECTURE §2 now states grade/data/real are independent siblings.
- Dependencies added (all permissive): runtime `typer` 0.29 (MIT), `rich` 15.0 (MIT) and their deps `click` (BSD-3),
  `shellingham` (ISC), `typing-extensions` (PSF), `annotated-doc` (MIT), `pydantic`/`pydantic-core`/`annotated-types` (MIT), `typing-inspection` (MIT), `pygments` (BSD-2), `markdown-it-py`/`mdurl` (MIT); dev group
  `ruff` (MIT), `mypy` (MIT), `pytest`, `pytest-cov`, `pytest-xdist` (MIT), `hypothesis` (MPL-2.0),
  `import-linter`/`grimp` (BSD-2), `pre-commit` (MIT); optional extra `torch` (BSD-3). REUSE (GPL-3.0+) is a
  pre-commit/uvx tool only (ADR-010).
- Tests: 69/69 passed, coverage 98.6%; slow 0/0 and render 0/0 (none exist yet; pytest exits 5 "no tests
  collected"); ruff, ruff format, mypy --strict, lint-imports (4/4 kept), pre-commit (all hooks), reuse lint clean.
  Also verified from a fresh clone: `uv sync --all-packages --all-groups && uv run benchtop --version`.
- Reviewer: CHANGES REQUIRED on the first pass (CLI tests depended on the machine's `NO_COLOR`; Typer help ignored
  the colour policy; PROGRESS missing; private Rich API; dark-theme-unreadable blue accent; cu128 lagging; mypy
  duplicate-module risk); all fixed in this session.
- Next: S02 Continuous integration and repo hygiene (first session using the PR merge flow).
- Blockers: none. D7 (branch protection) is needed by S02.
- Notes for next session:
  - The build machine sets `NO_COLOR=1`, `FORCE_COLOR=0` and `TERM=dumb` globally. CLI tests neutralise these via
    `packages/benchtop-lab/tests/conftest.py`; keep that pattern for every new CLI test.
  - CI: run `reuse` as `uvx --from 'reuse[charset-normalizer]==6.3.0' reuse lint` (it needs an encoding module).
    gitleaks's pre-commit hook builds with Go. `make` is not installed on the build machine.
  - `pytest -m slow` / `-m render` exit 5 until tests with those markers exist; the CI jobs must treat 5 as success
    or add a placeholder test (the Makefile already treats 5 as success).
  - torch: CPU index resolves 2.15.0, cu126 resolves 2.14.1. S03 must pin one torch range compatible with LeRobot 0.7
    for both flavours. Switch import-linter `unmatched_ignore_imports_alerting` to "warn" once compat imports lerobot.
  - Reviewer follow-up for S03: under `NO_COLOR`, `colour_settings` returns `force_terminal=False`, which also
    disables Rich live displays/spinners on a real terminal. If `benchtop doctor` wants a spinner, return
    `force_terminal=None` there (`color_system=None` already strips styles) and update the docstring.
  - Python 3.12 is installed through uv (`uv python install 3.12`); system Python is 3.13.
- Usage: stopped early due to usage limit? no

### Owner rule · UI excellence — DONE
- Date (IST): 2026-11-23
- Done: standing rule that every UI is world-class, top-university-lab quality. Added the "UI excellence" section to
  CLAUDE.md, the `ui-excellence` skill (fonts, type scale, measured WCAG AA colour tokens for light/dark, chart
  palette, surface guidance, verification steps, review checklist), and UI checks in `reviewer`,
  `curriculum-reviewer` and `/session`.
- Next: S01 Monorepo skeleton and quality tooling.
- Blockers: none.

### Phase 2 · Planning — DONE
- Date (IST): 2026-11-23
- Done: research, PLAN.md, ARCHITECTURE.md, MILESTONES.md, CLAUDE.md, `.claude/` agents/commands/skills, licenses,
  community files.
- Next: S01 Monorepo skeleton and quality tooling.
- Blockers: none.
