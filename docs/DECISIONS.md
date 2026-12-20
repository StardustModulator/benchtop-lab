# Architecture Decision Records

Short records of decisions that shape the project. Add a new entry for any change to scope, architecture,
dependencies, thresholds or licensing. Never rewrite an accepted record; supersede it.

Format: `ADR-NNN · Title` — Status (Proposed | Accepted | Superseded by ADR-MMM) — Date — Context — Decision — Consequences.

## ADR-001 · Fully open source, no paid tier
- Status: Accepted — 2026-11-23
- Context: The owner decided this first project is a pure open-source contribution; monetization starts with project #2.
- Decision: No payments, no gated content, no paid tier, no telemetry.
- Consequences: Success is measured by adoption, completions and contributors (PLAN §17).

## ADR-002 · Build on LeRobot 0.7 and its EnvHub/sim-robot contract; never fork
- Status: Accepted — 2026-11-23
- Context: LeRobot 0.7 can run any Gymnasium env following its conventions as a batched eval env or as a sim robot,
  and loads environments from EnvHub folders/Spaces. An official SO-101 MuJoCo Space defines the conventions.
- Decision: Our tasks implement that contract and match the official conventions (30 fps, joint degrees, gripper 0–100,
  cameras `front`/`wrist`, semantics `so101-joint-degrees-v1`). All LeRobot imports go through `benchtop_core.compat`.
- Consequences: Learners use LeRobot's own commands; upstream changes are absorbed in one module.

## ADR-003 · Licenses: Apache-2.0 for code, CC BY 4.0 for content and datasets
- Status: Accepted — 2026-11-23
- Context: Upstream LeRobot, MuJoCo, Menagerie SO-101, mink and SO-ARM100 are Apache-2.0; Gymnasium is MIT.
- Decision: Apache-2.0 for all code (incl. starters and solutions); CC BY 4.0 for lessons, docs, figures and datasets;
  checkpoints Apache-2.0. Graded projects avoid Gemma-licensed weights (π0/π0.5).
- Consequences: SPDX headers on every file; `reuse lint` in CI; vendored assets keep their LICENSE files.

## ADR-004 · uv workspace monorepo with six packages
- Status: Accepted — 2026-11-23 (S01)
- Decision: `benchtop-core`, `benchtop-sim`, `benchtop-grade`, `benchtop-data`, `benchtop-real`, `benchtop-lab`
  (CLI meta-package), released together under one version. Dependency rules in ARCHITECTURE §2, enforced by import-linter.

## ADR-005 · CPU-first curriculum
- Status: Accepted — 2026-11-23
- Context: Many learners have no GPU; Kaggle offers 2× T4 for ~30 h/week to phone-verified accounts.
- Decision: P0–P3 and P7 run on CPU (state-based policies); P4 and P5 are GPU projects sized to ≤ 4 h and P6 to ≤ 6 h
  on one free T4.
- Consequences: P3 uses privileged object state (`environment_state`); vision is introduced in P4.

## ADR-006 · Thresholds use the Wilson 95% lower bound and are calibrated from measurements
- Status: Accepted — 2026-11-23
- Decision: Pass/Merit/Distinction thresholds compare against the Wilson lower bound on exam seeds. Provisional values
  in PLAN §5.3 are replaced in M6 by values measured on reference policies, recorded here.

## ADR-007 · The MLP behavior-cloning policy lives in `benchtop_core.policies`
- Status: Accepted — 2026-11-23
- Context: P3 compares a plain MLP behavior-cloning policy with ACT. LeRobot has no plain MLP policy, but supports
  "bring your own policy" plugins, which must import `lerobot` and `torch`.
- Decision: The plugin lives in `benchtop_core.policies.mlp` (no seventh package). Import-linter allows `lerobot`/`torch`
  imports only in `benchtop_core.compat` and `benchtop_core.policies`.

## ADR-008 · Session merge flow: branch → PR → CI → merge
- Status: Accepted — 2026-11-23
- Decision: Before CI exists (S01), sessions merge to `main` after the local gate. From S02 on, every session pushes
  its branch, opens a PR, waits for CI (`gh pr checks --watch`), and merges with a rebase merge only when CI is green;
  otherwise the PR stays open as a draft with the blocker recorded. The headless runner commits and pushes
  work-in-progress on the session branch when a run is cut off, and the next run resumes that branch.

## ADR-009 · Docs toolchain: Material for MkDocs 9.x now, Zensical before May 2027
- Status: Accepted — 2026-11-29 (S04); proposed 2026-11-23
- Context: Material for MkDocs entered maintenance mode in Nov 2025 (critical fixes until 5 May 2027); its authors build
  Zensical as the successor, compatible with `mkdocs.yml`. S04 built the same site with both on 2026-11-29:
  - Material 9.8.2 on MkDocs 1.6.1 with mkdocstrings-python 2.0.11: `mkdocs build --strict` passes; the API pages,
    mermaid, admonitions, tabs and KaTeX render; the `hooks:` entry generates the command-line reference from the
    installed CLI; the privacy plugin self-hosts exactly the two libraries we use (KaTeX, Mermaid; 3.8 MB).
  - Zensical 0.1.4 (MIT, "Beta"): builds the same `mkdocs.yml` and renders the mkdocstrings pages, but ignores
    MkDocs `hooks:` (the CLI reference page shows its placeholder) and its privacy plugin downloads 7.8 MB of
    assets for features we do not use, including video-player and ad-network SDKs, into the site.
- Decision: Pin Material for MkDocs 9.x on MkDocs 1.x (`mkdocs>=1.6.1,<2`, `mkdocs-material>=9.7.5,<10`, both upper
  bounds deliberate: MkDocs 2.0 does not load Material) with mkdocstrings for the API reference. Re-evaluate Zensical
  when it leaves beta, and migrate before Material's end of life: the migration is a tracked follow-up that must land
  by April 2027. Keep the site portable meanwhile: configuration only in `mkdocs.yml`, styling only through CSS
  custom properties (`docs/assets/stylesheets/tokens.css`), one small template override, and build-time logic in
  one hook file (`tools/docs_hooks.py`) that can become a generated page.
- Consequences: The docs toolchain lives in its own `docs` dependency group. Every build prints Material's
  end-of-life notice; that is expected until the migration. `tools/check_site.py` checks the built site for runtime
  requests to other hosts, whichever generator produced it, so the migration cannot regress ADR-001.
  One documented exception: Material loads a ResizeObserver polyfill from unpkg.com only in browsers that lack
  ResizeObserver (none that the site supports); `check_site.py` allows exactly that URL.

## ADR-010 · Copyleft developer tools run only as isolated external CLIs
- Status: Accepted — 2026-11-23 (S01)
- Context: PLAN §11 and ADR-003 require `reuse lint`, but the REUSE tool is GPL-3.0-or-later. CLAUDE.md forbids GPL
  dependencies so that nothing we ship, import or lock carries a copyleft obligation.
- Decision: A copyleft tool may be used only as a standalone command that never enters `uv.lock`, is never imported by
  our code and is never vendored: a pre-commit hook in its own isolated environment, or `uvx` in CI/Makefile. REUSE is
  the only such tool today; `pip-licenses` and other checks we import stay permissive. Every dependency in `uv.lock`
  must still pass the permissive/weak-copyleft allowlist.
- Consequences: `reuse lint` runs from `.pre-commit-config.yaml` and `make reuse` (S02 adds it to CI the same way).
  Using the tool does not change the licence of our code, as with git (GPL-2.0) on the same machines.

## ADR-011 · `BenchtopEnv.task` is the task name; the `Task` object is `task_def`
- Status: Accepted — 2026-11-29 (S06)
- Context: ARCHITECTURE §3 drew `BenchtopEnv.task: Task`. LeRobot 0.7 reads `env.task` from every sub-env
  (`lerobot.sim.local_vector_env._ENV_ATTRS`, `lerobot_eval` falls back to `env.call("task")` as the policy's task
  string, and its own integrations set `self.task` to the task name). A `Task` object there would reach language
  policies as a non-string.
- Decision: `env.task` is the task's `name` (`"reach"`), `env.task_description` the episode's instruction, and the
  `Task` object is `env.task_def`. ARCHITECTURE §3's diagram is updated to match.
- Consequences: Experts, the grader and perturbations use `env.task_def` for stages and checks. Nothing else changes.

## ADR-012 · A control step lasts exactly `1/fps`: the physics timestep is adjusted to the substeps
- Status: Accepted — 2026-11-29 (S06)
- Context: The Menagerie SO-101 uses `timestep = 0.005 s`. The official `lerobot/so101-tabletop-mujoco` Space runs
  `round(1/(30·0.005)) = 7` substeps of 5 ms, so each "30 fps" step simulates 35 ms and simulated time runs 5% faster
  than the 33.3 ms a real 30 fps SO-101 gets between commands. PLAN §6.1 asks for substeps "computed from the
  timestep" and conventions that match the Space.
- Decision: `BenchtopEnv` keeps the Space's substep count, `substeps = max(1, round(1/(fps·dt)))`, and then sets
  `dt = 1/(fps·substeps)` (1/210 s at 30 fps), so one control step is exactly `1/fps` of simulated time. Speeds,
  hold windows (`reach` holds 0.5 s = 15 steps) and `time_to_success` then mean the same in sim and on the real arm.
- Consequences: Trajectories differ slightly from the Space's for the same actions (4.8 ms instead of 5 ms steps;
  a slightly smaller step is at least as stable). S08's parity check against the Space compares conventions (names,
  units, cameras, `LEROBOT_SIM`), not bitwise trajectories. Tested by `test_substeps_make_exactly_one_control_period`.

## ADR-013 · Grader data model v1: strict versioned documents, checked on load
- Status: Accepted — 2026-11-29 (S23)
- Context: ARCHITECTURE §5 sketches `rubric.yaml` and `results.json` and asks for Pydantic v2 models, published
  JSON Schemas and explicit migrations. The sketch leaves open how criteria name what they measure, how several
  policies are graded together and how much a loaded file is trusted. The projects need more than a single
  threshold per suite: P1 grades project checks (FK error), P4 a mean over three suites, P5 route shares, P6 a
  rate per instruction.
- Decision:
  - `benchtop_core.schema` holds the shared bases. `StrictModel` records are frozen, forbid unknown fields and
    refuse NaN/infinity. `VersionedModel` documents carry `schema_version: Literal[N]` and a
    `schema_migrations` chain checked at class creation; older files are migrated step by step before
    validation, newer ones are refused with an upgrade hint. Files must state `schema_version`; Python callers
    may omit it. The environment fingerprint uses the same base.
  - Criteria have four kinds, chosen by key: `metric` (a threshold on one suite or, with `aggregate`, several
    suites or `group_by` groups; metrics `success_lb95`, `success_rate`, `success_ub95`, `wrong_object_rate`,
    `collision_rate`, `drop_rate`, `route_share`, each limited to the tasks it applies to), `artifact`,
    `reflection` (with `min_words`) and `check` (a named project measurement listed under `checks`).
  - A rubric may list `policies` (primary first) for comparison projects; criteria and comparison artifacts may
    name only those. Without the list there is one policy called `policy`. `task` may be set per suite.
  - Results nest suite results under each `PolicyRecord`; `SuiteResult.perturbation` is a `{family, severity}`
    object rather than a string; `Comparison` records both rates; `Results.official` (required) marks practice runs; a
    failed episode may have no failure category (the classifier could not place it). Episode metrics are a typed
    model of the PLAN §6.5 fields. The stage funnel is an ordered list of `{stage, entered}` rows, never a JSON
    object whose key order would carry meaning.
  - Loading recomputes what can be recomputed: suite counts, rate, stage funnel and taxonomy from the episodes,
    comparison rates and seed sets from the suite results, each criterion result's `met` from its observed value
    and threshold, and the grade level from the criterion results. Wilson and Newcombe bounds are only checked
    to contain their estimate until S24 can recompute them. Policy refs may not be absolute paths (they would
    leak a home folder). Cross-field problems are reported one per line at their own location.
  - JSON Schemas (draft 2020-12, `$id` under the docs site) are generated by `python -m benchtop_grade.schemas`
    into `docs/reference/schemas/`; field descriptions come from the models' `Attributes:` docstrings and a
    snapshot test fails while the committed files are stale.
- Consequences: a typo, a dangling reference or an inconsistent result fails before any episode runs or any
  report is drawn, with every problem listed. New metrics or criterion kinds are schema changes: bump
  `schema_version` and add a migration when existing files could break. S24 (statistics), S25 (runner), S27
  (taxonomy) and S28 (grading) produce these models; the consistency checks are their contract.

## ADR-014 · `reach` targets, workspace regions and seed splits
- Status: Accepted — 2026-11-30 (S07)
- Context: PLAN §6.2–6.4 asks for a randomized `reach` target with a 0.5 s hold, `in_distribution` and
  `extrapolation` regions, and train/val/exam seed splits whose exam is derived from a project salt and disjoint by
  construction. The plan leaves open how targets are kept reachable, what shape a region has, and how exam seeds are
  derived.
- Decision:
  - **Reachable by construction.** `ReachTask.sample_init` draws a joint configuration (pan limited to the workspace's
    outer directions ± 15°, wrist roll and gripper at `HOME`), rejects it if the arm touches anything there or its tip
    (`gripperframe` site) falls outside the requested region or within 8 cm of the `HOME` tip, and puts the target
    at that tip. The configuration is kept as `target_joints` (privileged; for oracles and tests). No IK is
    needed, so a joint-space oracle succeeds on every seed.
  - **The target is a mocap body** (`ObjectSpec(mocap=True)`, `collide=False`): physics never moves it, the task
    places it each reset, and `environment_state` reports it like a movable object (position + quaternion, scene
    order). `mj_resetData` returns it to its `ObjectSpec` pose when a task does not place it.
  - **Success** is a pure function (`reach_check`): the tip within `radius_m` (2 cm) of the centre for an unbroken
    `hold_s` (0.5 s = 15 steps, ADR-012) of simulation time, with a 1 ns allowance for float time. Leaving for a
    single step restarts the hold. Stage `reach` while inside, `hold` on success.
  - **Regions** are annular sectors around the arm's base (distance, direction, height band); the extrapolation
    region is an `outer` sector minus the in-distribution one, so the two never overlap. `EnvConfig.region`
    selects one and `Task.sample_init(rng, region)` receives it.
  - **Seed splits** are fixed blocks of the 63-bit seed space: train `[0, train_size)`, val
    `[10⁹, 10⁹ + val_size)`, exam `[2⁶², 2⁶³ − 1]`. Exam seed *i* is `2⁶² + SHA-256(domain ‖ salt ‖ task ‖ i) mod 2⁶²`
    over length-prefixed fields (so no salt/task pair can collide with another), skipping repeats. A longer exam
    extends a shorter one; a golden test pins the derivation.
- Consequences: Later tasks reuse `Workspace`, `SeedSplits`, `MotionTracker` and the mocap path. Changing the exam
  derivation changes every published exam, so it needs a new ADR and a new domain string. Random-policy success on
  `reach` is 0/1,000 and the oracle 1,000/1,000 (slow tests, both regions).

## ADR-015 · S07 performance baseline: step and reset meet PLAN §6.6, rendering does not yet
- Status: Accepted — 2026-11-30 (S07)
- Context: PLAN §6.6 sets budgets (≥ 2,000 state-only steps/s on one core, two 128×128 cameras at ≥ 60 fps on a
  CPU-only machine, `reset()` < 20 ms) and asks S07 to measure rendering and record it here. S05 found shadows and
  4× MSAA expensive.
- Measurements (`MUJOCO_GL=egl uv run python -m benchtop_sim.benchmark --steps 10000 --resets 500 --render-steps 90
  --sizes 128x128 640x480 --quality-sweep --json docs/assets/data/benchmark-s07.json`; build box: 8 CPUs, Mesa
  llvmpipe EGL, MuJoCo 4.0.1, Python 3.12; task `reach`; the JSON is committed):

  | Measurement | Result | Budget |
  | --- | --- | --- |
  | State-only step | 9,789 steps/s | ≥ 2,000 ✓ |
  | `reset()` median / 95th percentile / worst | 1.63 / 5.96 / 12.25 ms | p95 < 20 ms ✓ |
  | First `reset()` (builds the target-sampling kinematics model once) | 95 ms | excluded (one-off) |
  | Rendered step, 2 cameras 128×128 (defaults: 4× MSAA, shadows) | 3.6 steps/s | ≥ 60 ✕ |
  | Rendered step, 2 cameras 640×480 | 3.9 steps/s | none |
  | Frame pairs 128×128: MSAA+shadows / MSAA only / shadows only / neither | 3.6 / 9.7 / 5.5 / 15.5 per s | – |
  | Frame pairs 128×128, arm visual meshes hidden (geom group 2 off)¹: MSAA+shadows / shadows only / neither | 34 / 50 / 145 per s | – |


  ¹ A one-off probe, not a benchmark option: the sweep's loop with `MjvOption.geomgroup[2] = 0` passed to
  `update_scene`, 30 frame pairs per setting, on the same box the same morning. It bounds what lighter meshes can
  gain.

  Since S07's review `BenchtopEnv.step` also runs `mj_forward` after the substeps, so checks, metrics and images
  describe the state at `data.time` (`mj_step` leaves positions and contacts one substep old). The trajectory is
  bit-for-bit unchanged; the state-only rate drops from ~10,800 to ~9,800 steps/s.
- Findings: on llvmpipe the cost is per vertex, not per pixel (640×480 is no slower than 128×128). The Menagerie
  SO-101 visual meshes have 401,340 triangles (each STS3215 servo ~19k); every shadow-casting light adds a pass over
  all of them. Turning off shadows and MSAA alone stays at ~16–18 frame pairs/s, so no quality switch meets the budget.
- Decision: keep the current look (shadows from the key light, 4× MSAA) for now and record the gap. The fix is
  decimated **visual** meshes for rendering (collision meshes untouched), targeted at ~10% of the triangles, plus a
  measured choice of MSAA and shadows at 128×128; it needs an asset pipeline and a licence-compatible
  simplification tool, so it is its own piece of work (PROGRESS "Ideas and follow-ups"), due before M3's demo
  recording (S17), where rendering speed starts to cost hours. OSMesa could not be measured here (not installed);
  the benchmark reports it on any machine that has it.
- Consequences: state-only projects and the grader's state-based checks are fast today. Pixel-based recording and
  evaluation on CPU stay slow (~3.6 rendered steps/s, so a 150-step `reach` episode takes ~40 s) until the meshes are
  decimated. `benchmark --check` fails on the render budget until then, so it is not yet in CI.

## ADR-016 · Kinematics: our own FK and DLS IK by default; mink only as an optional extra (LGPL question open)
- Status: Proposed — 2026-11-30 (S17). The technical structure below is in place; the licence point (keeping
  LGPL-3.0 `qpsolvers` in `uv.lock` through the optional extra) awaits the owner as decision D10.
- Context: PLAN §11 (tech stack) and the P1 project pick mink 1.4 (Apache-2.0) for IK, and ARCHITECTURE §2
  listed it as a `benchtop_sim` dependency. mink cannot run without `qpsolvers` (LGPL-3.0-or-later), which it
  imports unconditionally, plus a QP backend (DAQP, MIT) and SciPy (BSD-3-Clause). CLAUDE.md admits
  "permissive or weak-copyleft" licences with Apache-2.0, MIT, BSD, ISC, PSF and MPL-2.0 as its examples;
  `SECURITY.md`, the pull-request template and ADR-010 (every package in `uv.lock`) read as that exact list, so
  LGPL-3.0 needs an explicit owner decision. The SO-101 has five arm joints, so a full 6-D pose target is
  usually over-determined.
- Decision:
  - `benchtop_sim.kinematics` computes FK and the geometric Jacobian itself from the frames of the compiled
    `MjModel` (no `MjData`), and `benchtop_sim.ik.DampedLeastSquaresIK` is the solver for experts, teleop and
    graders. Neither needs mink.
  - mink is an **optional extra**, `benchtop-sim[mink]`, used only by `benchtop_sim.ik_mink.MinkIK` (the P1
    comparison solver, same `IKSolver` interface, measured with the same FK). The default install of every
    Benchtop package contains no LGPL code. Importing `ik_mink` without the extra raises an `ImportError` that
    names the checkout install command and the DLS alternative. uv locks every extra of every workspace
    member, so declaring the extra alone puts `qpsolvers` in `uv.lock` (the dev dependency group also installs
    it so the tests run): this is the exception to ADR-010's lock clause that D10 asks the owner to accept.
    `SECURITY.md` says so until D10 is decided.
  - Nothing Benchtop distributes bundles mink: the EnvHub export's `requirements.txt` lists only `mujoco`,
    `gymnasium` and `numpy` (ARCHITECTURE §3, amended here). A vendored `benchtop_sim` runtime in an export
    may include `ik_mink.py` (Apache-2.0 code whose mink import is guarded), but nothing in it imports that
    module. If a later artefact (for example the planned
    Docker image) installs the extra, it must ship the GPL-3.0 and LGPL-3.0 texts and keep `qpsolvers` a
    separately replaceable, unmodified installed package (LGPL-3.0 §4).
  - IK targets state how much of the pose they fix: position (3 equations), position plus one tool axis
    (`AxisAlignment`, 5 equations, exact for this arm) or the full pose (6, least squares). The tool frame is
    the Menagerie `gripperframe` site; its `+x` axis (`APPROACH_AXIS`) points out between the fingertips.
    Joint limits come from the model's `jnt_range` (equal to the actuator ranges to within 3 × 10⁻⁶ rad).
- Consequences: graders, experts and exports never depend on a QP solver or on LGPL code. If the owner
  declines D10, delete `ik_mink.py`, its tests and the extra (nothing else imports them) and record mink as
  dropped in PLAN §11; if the owner accepts, mark this ADR Accepted and add LGPL-3.0 (installed, unmodified
  libraries only) to the lists in `SECURITY.md`, `CONTRIBUTING.md` and the pull-request template.

## ADR-017 · `results.json` interval bounds are recomputed on load (completes ADR-013)
- Status: Accepted — 2026-11-30 (S24)
- Context: ADR-013 left the Wilson and Newcombe bounds in `results.json` checked only to contain their
  estimate, because the statistics module did not exist yet. With `benchtop_core.stats` (S24) an edited or
  miscomputed bound can be caught like every other summary number. Bounds are often written rounded to four
  decimals (report tables, hand-written examples), sometimes outward (a lower bound rounded down).
- Decision: loading a `SuiteResult` recomputes `wilson_interval(successes, n)` and loading `Results`
  recomputes each comparison's `newcombe_interval(a.successes, a.n, b.successes, b.n)` (policy A minus
  policy B, from the two suite results). Stored bounds must be within `BOUND_TOLERANCE = 1e-4` of the
  recomputed ones; otherwise the file is refused with the stored and the expected bounds and the function to
  recompute them with. The level is `RESULTS_CONFIDENCE = 0.95`, as the field names promise, so bounds at
  another confidence level are refused; so are bounds from another method (such as Wald) at the episode counts
  Benchtop uses. The methods converge as `n` grows (at a 50% rate, Wald and Wilson differ by 0.0018 at 100
  episodes but by only 0.00006 at 1,000), so the check cannot tell them apart on very large suites; there the
  stored bound is within the rounding slack of the right one anyway. The schema shape is unchanged, so `schema_version` stays 1: no results files exist outside the
  repository yet, and every committed example already carries Wilson/Newcombe bounds.
- Consequences: producers (S25 runner, S28 grading) must take bounds from `benchtop_core.stats`, never compute
  them separately. Because the slack also admits a bound rounded inward (a lower bound up to 0.0001 above the
  exact one), criteria such as `success_lb95 >= 0.60` are evaluated on the recomputed bounds, never on stored,
  possibly rounded ones (S28). A future change of interval method or confidence level is a schema change
  (new version and migration), not a silent edit.

## ADR-018 · Success primitives: what counts as touching, grasped, released, inside and resting
- Status: Accepted — 2026-11-30 (S10)
- Context: PLAN §6.3 asks for success checks that cannot be faked: a grasp needs both jaws in contact and the
  object off the table; a placement needs the object in the region, below a height threshold, slower than
  1 cm/s for 10 consecutive steps and not touching the gripper. Every later task (S11–S16) and the experts
  (S18) build on one shared definition of these words, so the edge cases are decided once, here.
- Decision:
  - **Touching** (`benchtop_sim.contacts`) is an active MuJoCo contact (`exclude == 0`) between two collision
    geoms with signed distance ≤ 0. Contacts reported only because geoms are within a positive `margin`, or
    excluded because they lie in the `gap`, do not count; flex contacts are never geom contacts; geoms that
    cannot collide (visual meshes, reach markers) are never part of a query; selecting only such geoms is an
    error, since no contact with them is possible. Queries name a `geom`, a `body` or a `subtree`; a bare
    string is a body (task objects are bodies whose geom has the same name). Resolution is cached per
    compiled model and recomputed when its collision flags change.
  - **Jaws** are bodies: the fixed jaw is the Menagerie `gripper` body (all its collision geoms, the palm box
    included), the moving jaw is `moving_jaw_so101_v1`. Defining them by body rather than by geom-name
    prefix keeps every upstream collision primitive, including the unnamed collision meshes.
  - **Grasped** (`benchtop_sim.grasp`): both jaws touch the object, the jaws *pinch* it (some fixed-jaw and
    some moving-jaw contact normal are more than 135° apart, adjustable per call), it does not touch
    the table top, and its lowest point is more than `min_clearance_m` (default 0) above the top of the
    surface passed as `table`. The pinch rejects an object perched on the outside of the open gripper, on the
    palm box and the moving jaw's hinge (both jaws touch, both push upwards; found in review). Flat-sided
    objects between the jaw faces measure 180°; off-centre balls measured about 140–175° while held, and
    below 135° only once they were already slipping out (S10 probes). The height test
    rejects an object that tunnelled below the table while still between the jaws. An object squeezed by
    both jaws while it also rests on another object (stacking) still counts.
  - **Released** means no collision geom of the *whole arm* (`subtree("base")`) touches the object, stricter
    than "not touching the gripper": a cube pinned by the forearm or wrist is not placed. Tasks may pass
    `by=GRIPPER` when only the jaws matter.
  - **Regions** (`benchtop_sim.placement`) are boxes or upright cylinders in the world frame or in a named
    body's frame (a randomised bin or goal marker). Their height limits are the placement's height
    threshold. Containment tests the object's centre, or with `whole=True` every geom's extent
    (`benchtop_sim.extent`): points grown by a radius, exact for boxes, spheres and capsules at any
    orientation; a cylinder is the prism over a 32-gon around each end (ends exact, rim at most 0.5 % of the
    radius too wide); an ellipsoid and a mesh use their local bounding box. A convex
    region contains such an extent exactly when it contains every point after shrinking by the radius.
    Heights (the lowest point of an object, the top of a surface) are exact for every primitive shape at any
    orientation. Placement checks use `whole=True`, and regions that sit on a surface reach 1 mm below it:
    soft contacts sink a resting object about 0.1 mm, and more slack would let a partly tunnelled object pass.
  - **Resting** counts consecutive control steps in which *both* the instantaneous linear speed and the
    displacement since the previous step divided by the elapsed time are strictly below 1 cm/s; the default
    window is 10 steps. The displacement speed catches motion that a velocity sample misses: the top of a
    throw, motion in step with the control rate, or a pose written into `qpos`.
  - **Stages** (`benchtop_sim.stages.StageMachine`) advance strictly in order, possibly several in one step,
    and are never un-reached in an episode; a cube knocked into the bin without a grasp stays before
    `grasp`. Tasks flag regressions such as drops themselves.
- Consequences: the checks are pure functions of `(MjModel, MjData)` after `mj_forward`, except the resting
  window and the stage machine, which keep explicit per-episode state with `reset`. A grasp check costs about
  50 µs, a release check about 20 µs and a whole-object containment test about 18 µs on the S10 build
  machine, well inside the step budget of PLAN §6.6. An object moving at exactly 1 cm/s is not still (strict
  limit). Tests build states by hand with `benchtop_sim.constructed`, including a physical two-jaw grasp
  made by closing the gripper with gravity off (other objects are put back afterwards).

## ADR-019 · Dataset doctor: check registry, scoring and `DoctorReport` v1
- Status: Accepted — 2026-11-30 (S31)
- Context: PLAN §8 asks for checks with a severity, a "score contribution", an explanation and a fix, and a 0 to
  100 score; ARCHITECTURE §5.3 sketches the report. It does not say how findings become a score, what a check
  that cannot run does, or how a stored report is kept honest. The score must mean something to a learner
  (S36: reference datasets score at least 95; P2 and P7 use it to compare their own recordings), and it must not
  depend on how many findings one problem happens to produce.
- Decision:
  - **Checks** are `benchtop_data.registry.Check` subclasses with an id (`D1`–`D99`), title, one-line
    `catches`, an integer `weight`, an optional `skip_reason` and a pure `run(dataset, config)`. They run on an
    in-memory `DoctorDataset` (metadata plus each episode's numeric columns as NumPy arrays), so tests build
    datasets directly; `load_dataset` fills it read-only through a new `DatasetView.columns()` bulk read in the
    compat layer. Weights: D1 20, D2 15, D3 10, D4 10, D5 20; later checks add theirs.
  - **Penalties are decided per check, from all its findings together.** Any error costs the check's whole
    share; otherwise any warning costs `0.2 + 0.8 × extent`, where `extent` is the fraction of episodes named by
    at least one of the check's warnings (a dataset-wide warning names none and costs the 0.2 floor); infos cost
    nothing. So splitting one problem into several findings, or naming an episode twice, changes nothing. (The
    first draft charged every finding separately, with extent 1 for dataset-wide warnings: one missing
    `robot_type` cost D1 its whole share, and an episode idle at both ends cost twice. Review caught it.)
  - **Score** = `floor(100 × Σ w(1 − p) / Σ w)` over the checks that ran; a skipped check (not applicable, or
    missing the data it needs, with the reason in the report) is left out. Any error caps the score at 50.
    Rounding down makes 100 mean "no warning or error". `null` when no check ran.
  - **`DoctorReport` v1** (`VersionedModel`, JSON Schema `doctor-report.schema.json`) extends §5.3 with
    `generator`, the required `config` (thresholds) used, `robot_type`, `n_frames` and one `CheckOutcome` per
    requested check (status `passed`, `warned`, `failed` or `skipped`, penalty, skip reason). Like ADR-013,
    loading a report recomputes every check's status and penalty from its findings and the dataset's episode
    count, and the score from the checks; it refuses findings for skipped or unknown checks and out-of-order
    lists, so an edited finding, penalty or score does not load.
  - D5's ranges live in `benchtop_data.so101` (the package may not import `benchtop_sim`); a cross-package test
    checks they contain the simulator's limits. The wrist roll is widened to ±180° for real arms.
- Consequences: scores are comparable only between reports that ran the same checks (each report lists them and
  names the doctor version). Adding a check changes existing datasets' scores, so S32–S34 record their weights
  here. Severity and thresholds are part of a check's contract: tests pin each finding's severity, and S35's
  broken-dataset fixtures must each trigger exactly their intended finding. Changing the scoring rule is a
  schema change (new `schema_version`), because stored scores would no longer recompute.

## ADR-020 · EnvHub export: a static `env.py`, a vendored runtime and a manifest; exports are not committed
- Status: Accepted — 2026-11-30 (S08)
- Context: ARCHITECTURE §3 asks for a self-contained EnvHub folder per task that LeRobot 0.7 can load locally and,
  later, as a Hugging Face repository, without `benchtop-sim` on PyPI. LeRobot imports `env.py` with
  `importlib.util.spec_from_file_location` (never into `sys.modules`), may call `make_env` in a process that already
  imported another copy of `benchtop_sim`, and rebuilds envs in `forkserver` workers from cloudpickled factories.
- Decision:
  - **Layout.** `env.py`, `_vendor/benchtop_sim/` (the runtime and its assets; not `benchmark`, `envhub` or
    `testing`, whose oracle reads privileged targets), `requirements.txt`, a generated `README.md` task card,
    `LICENSE`, `NOTICE` and `benchtop_export.json` (format `benchtop-envhub-v1`: task, versions, pins, SHA-256 of
    every file; `envhub.verify` checks it). The runtime sits under `_vendor/` rather than the folder root, so only
    `benchtop_sim` becomes importable, not `env` or `README`.
  - **`env.py` is a real module, copied unchanged** (`benchtop_sim/envhub/hub_env.py`, linted and type-checked):
    no code templating. It reads the task from the manifest and builds `LEROBOT_SIM` from the vendored
    `so101.LEROBOT_SIM`, so the conventions have one source. It puts `_vendor` first on `sys.path`; if a
    `benchtop_sim` was imported earlier it is used only when its version matches (with a warning), otherwise
    `ImportError` says to use a fresh process. Because it runs only from copies, it is omitted from coverage
    measurement and tested from copies, in process and in an interpreter where the installed package is hidden.
  - **`make_env` options** are `EnvConfig` fields except `fps` (the SO-101 runs at 30 fps and LeRobot's sim robot
    reads the rate from `LEROBOT_SIM`). They are validated once in the calling process; the factories are
    `functools.partial` of a module-level function, which cloudpickle sends to workers by value.
  - **Requirements** pin the installed `mujoco`, `gymnasium` and `numpy` exactly (the combination that was tested).
    `mink` is not pinned: `ik_mink` imports it lazily as an optional extra (ADR-016), so the default runtime
    never needs it.
  - **Reproducible and safe to re-run.** Files are copied in sorted order, written UTF-8 with LF, JSON sorted, no
    timestamps: the same source and dependencies give byte-identical folders. The folder is built beside the target
    and renamed into place; `overwrite=True` replaces only a folder that holds an earlier export.
  - **Exports are generated, not committed.** One is ~18 MB, nearly all meshes; `/envhub/` is git-ignored and PLAN
    §10's `envhub/` is the default output location (`benchtop envs export`, S09).
  - **Contract tests** (`slow`) use LeRobot's real entry points on a real export: the env factory with worker
    processes, the `lerobot-eval` command with a tiny untrained ACT checkpoint built in the test (the trivial
    policy; no download), and `lerobot-record --robot.type=sim` driven by a test-only teleoperator plugin
    (`tests/plugins/benchtop_scripted_keys`, loaded with `--teleop.discover_packages_path`) that replays key
    presses as joint jogs. CI's slow job (and nightly's on Linux) installs EGL for their camera images.
- Consequences: an export runs anywhere its three pinned dependencies install, and drifts only when re-exported.
  Changing the folder layout or manifest needs a new `format` string. A Hub repository will need front matter for its
  repository type (decision D3, S36); the card carries licence, library and tags only. The guide
  `docs/guides/lerobot-commands.md` documents the commands the tests run.

## ADR-021 · Dataset doctor D6–D9 and D12: weights, success-label sources and the annotations file
- Status: Accepted — 2026-11-30 (S32)
- Context: ADR-019 asks S32–S34 to record the weights of the checks they add (ADR-019 itself is accepted and
  stays unchanged, so they are recorded here). PLAN §8 says D9 reads success "from info" in simulation and "from
  annotations" for real robots, but no annotation format existed, and LeRobot's own recorder does not store
  success for real robots. D6–D8 and D12 also needed a rule for robots other than the SO-101, whose units are
  unknown.
- Decision:
  - **Weights**: D6 15, D7 10, D8 10, D9 15, D12 5 (with ADR-019's D1 20, D2 15, D3 10, D4 10, D5 20: 130 in
    all). D6 and D9 are as heavy as D2 because misaligned columns and failed demonstrations directly teach the
    wrong behaviour; D12 is light because identical starts limit robustness rather than corrupt the data, and
    its one finding is dataset-wide (it costs the 0.2 floor of its share).
  - **Success labels** come from the per-frame `next.success` column (configurable as `success.feature`; an
    episode succeeded if it is true on any frame), which LeRobot's simulation datasets already use and S21's
    recorder will write from `info["is_success"]`, and from a hand-written **annotations file**
    (`DatasetAnnotations` v1, `dataset-annotations.schema.json`: `episode_index`, optional `success` and `note`,
    each episode at most once). Annotations win over the column; disagreements, labels for episodes the dataset
    does not have (a sign of renumbering after deletions) and unlabelled episodes (info) are reported. D9 is
    skipped when neither source exists. `diagnose(..., annotations=...)` and `load_dataset(..., annotations=...)`
    take a path or a model; S35's CLI exposes it. S33 may extend the file (new optional fields keep version 1;
    anything else bumps it with a migration).
  - **Units**: for an SO-101 (by `robot_type` and the six joint names) thresholds are absolute, in degrees and
    gripper percent; for other robots they are fractions of each component's 1st–99th percentile range, and the
    gripper is the first component whose name contains "gripper".
  - **Measures**: D6 uses the cross-correlation of commanded and measured joint velocities (not positions),
    both smoothed with the same 3-frame moving average so sensor noise does not decide the peak; a lead counts
    only from about one frame (refined delay ≤ −0.75), because a zero delay can peak at −1 by chance; a state
    that never changes while the command moves "does not follow". D7's jitter index uses a robust (MAD) noise
    estimate of third differences, so isolated glitches are reported as spikes once (one glitch across joints
    counts once) instead of also making an episode "jittery", and noise under about one encoder step
    (`smoothness.min_noise_deg`) counts as none. D8 counts swings with a zigzag filter.
  - `benchtop_data.synthetic` episodes now start within ±3° of `HOME` on every arm joint (the simulator's
    default `joint_noise`), drawn from a separate generator seeded `[seed, 1]`, so every other random draw
    (targets, timing, noise) is unchanged although each trajectory now starts elsewhere; `success_labels=True`
    adds `next.success`.
- Consequences: the doctor's scores changed for every dataset (more checks, new total weight), as ADR-019
  anticipated; reports name the doctor version. Thresholds were calibrated on synthetic data (clean picks have
  a jitter index near 0.001 and a lag of exactly 2 frames) and are provisional until S36 runs the doctor on real
  reference datasets; changing them is a contract change that tests pin.

## ADR-022 · Risk spikes: grasp physics GO; CPU ACT for P3 GO with a smaller ACT
- Status: Accepted — 2026-12-01 (S09)
- Context: MILESTONES S09 asks two go/no-go questions before M2–M7 build on them. **A:** can a hand-written
  joint-space trajectory grasp and lift a 3 cm cube with the vendored Menagerie SO-101 in at least 9 of 10 seeds
  (`pick_lift`, PLAN §6.2)? **B:** how long does `lerobot-train` take for ACT with state + `environment_state` on
  the 8-core build box, and does P3 fit its provisional CPU budget (PLAN §5 P3: under 45 minutes)? Both spikes are
  scripts under `tools/spikes/` with committed results (`results/*.json`) and unit tests (`tests/test_spike_*.py`);
  `tools/spikes/README.md` describes the method.
- Decision:
  - **A: GO, with the default physics.** The baseline scored 10/10 (and 200/200 in a separate 200-seed run;
    MuJoCo 4.0.1). Every harder placement (45° yaw, near edge, far corners, wide region), a 5 mm grasp offset, a
    shallow grasp, a 100 g cube, contact friction 0.3 and a gripper limited to 0.5 N·m also scored 10/10. Only
    the deliberate stress case (100 g, friction 0.2, 0.2 N·m) scored 0/10, and both controls (never closes,
    never lifts) scored 0/10, as they must. No contact parameter, cube friction or gripper gain changes; S11's
    `pick_lift` uses the model and `grasp_check` (ADR-018) as they are.
  - **B: GO with a smaller ACT on CPU.** Steady step times (median of LeRobot's `step_s` windows, batch 8):
    default ACT 0.421 s (40.2 M parameters), `act_small` 0.184 s, `act_tiny` 0.109 s (4.3 M: dim_model 256,
    feed-forward 1024, 2 encoder and 2 VAE-encoder layers, chunk 50). The provisional P3 recipe, 20,000 steps
    × batch 8 (about seven passes over 50 demonstrations), takes 141, 62 and 36 minutes respectively. P3's
    ACT-state recipe (S37 "CPU training recipes") and lesson therefore start from the `act_tiny` settings on CPU; default ACT stays the
    choice where a GPU is available (P4, optional notebooks). MLP-BC remains the first P3 policy.
- Consequences: the 45-minute figure in PLAN §5 stays provisional; M6 must confirm with a learning curve that
  `act_tiny` reaches the P3 Pass bar (success lower bound ≥ 60% on 100 exam seeds) in at most about 24,000 steps
  (what fits in 45 minutes here). If it does not, the options recorded in the spike result apply in order: train
  fewer steps with a larger batch, then make ACT-state optional on a free GPU notebook with MLP-BC as the CPU
  path. Timings are from one shared 8-core Xeon; a learner's laptop may differ by 2× either way, which the
  lesson must say. `lerobot-train` needs `accelerate` (the `lerobot[training]` extra); the workspace does not
  install it yet, so the baseline sessions (M6) must add it as a dependency of the training path.
- Related (S09, `benchtop envs view`): videos are written with PyAV (`av`, BSD-3, already in the lock through
  LeRobot), now a direct dependency of `benchtop-core` (`benchtop_core.video`). The H.264 encoder is OpenH264,
  whose code is BSD-2; Cisco's patent licence covers only binaries Cisco distributes, not the copy built into
  PyAV's wheels. Rendered sweeps are local previews and nothing is distributed, but if published videos ever
  matter, `benchtop_core.video.CODECS` can put `mpeg4` (MPEG-4 Part 2) first.

## ADR-023 · The box of `pick_place` and `sort`: a fixed tray, what "in the box" means, and multi-object layouts
- Status: Accepted — 2026-12-01 (S12)
- Context: PLAN §6.2–6.4 asks for a box to place cubes in, randomised per episode, and for `sort` to succeed
  "only for the named cube with all others outside the box" (MILESTONES S12). `ObjectSpec` held one primitive
  geom per object, `push` used a flat goal circle, and the SO-101 pointing straight down only reaches about 6.5 cm
  above the table at the far and near edges of its workspace (measured with `DampedLeastSquaresIK`), which bounds
  how tall a box can be for top-down placing.
- Decision:
  - **Shape.** `ObjectSpec(shape="bin", size=(half_x, half_y, half_z, wall))` builds an open-top container: a
    floor geom with the object's name and four wall geoms `<name>_wall_{px,nx,py,ny}` in one body whose origin is
    the centre of its outside box. A bin must not be movable: it is a fixture (`movable=False`, `mocap=True` to
    place it each episode). A movable box could be dragged over a cube, which would "place" it without picking
    it up. `describe` calls a colliding mocap object a "placed fixture".
  - **The box.** 8 cm square, 3 cm tall, 4 mm walls and floor (7.2 cm and 2.6 cm inside), dark slate so that no
    cube colour word names it. Low enough that a top-down carry clears the rim everywhere in the workspaces.
  - **Placed** (both tasks): the *whole* cube inside the inner walls, from 1 mm below the floor's top (ADR-018
    slack) to `max_height_m` = 4 cm above it; resting 10 steps; released by the whole arm. The 4 cm ceiling is
    above the rim because a 3 cm cube on the floor sticks out over a 2.6 cm wall; it still rejects a cube held
    above the box, one stacked on another cube in the box, one on the rim and one tunnelled through the floor.
  - **In the box** (`sort`'s other cubes, the per-colour metrics): centre over the inside of the box and either
    the lowest point below the rim or touching another cube already in the box. The contact clause is what
    catches a wrong cube stacked on the named one (its bottom is 3 cm up, above the rim). A wrong cube carried
    over the box touching nothing there is not in it. Touching the box itself needs no clause: every part of
    the box is at or below the rim.
  - **`wrong_object`** is sticky: 1 once any other cube has been in the box during the episode (the grader's
    `EpisodeMetrics.wrong_object` says "was moved into the box"), and each such step carries the failure flag
    `wrong_object`. `<colour>_in_box` metrics give the current contents for P6's confusion matrix.
  - **Drops** are the jaws letting go of the grasped cube in the air *except* over the inside of the box, which
    is how a cube is put in, or onto a support (anything but the arm touches it: the table, the rim, a cube).
  - **Layouts.** The box centre and cubes are uniform in the region with yaw-independent gaps (1.5 cm to the box,
    2 cm between `sort` cubes, measured on half-diagonals). Five objects do not fit in the thin extrapolation
    ring (a first version took up to seconds per `reset()`), so in `extrapolation` the box and the *named* cube
    are in the ring and the other `sort` cubes anywhere in the outer sector; `in_distribution` layouts do not
    depend on which cube is named.
  - **Language.** `sort` names a cube drawn from the `objects` stream (so a scene and its target depend only on
    the seed) and words it with the `language` stream from four `train` templates or, with
    `SortTask(instructions="held_out")`, four paraphrases that use words never seen in training (P6 Distinction).
    `SortTask(target=...)` fixes the cube for per-instruction evaluation.
- Consequences: oracle success over seeds 0–199 (MuJoCo 4.0.1): `pick_place` 200/200 in distribution, 199/200 in
  the ring; `sort` 200/200 in both. `reset()` stays well under 1 ms. The oracle turns the jaws across the
  cube-to-box line when the box centre is within 12 cm of the cube and within 45° of the radial jaw axis (ahead
  or behind), because the open moving jaw otherwise hits the wall; S18–S19 experts will meet the same
  constraint.

## ADR-024 · Visual perturbations: per-field restore, material swaps, visual-only distractors
- Status: Accepted — 2026-12-01 (S14)
- Context: PLAN §6.4 and ARCHITECTURE §3 sketch a `Perturbation` with `apply_model(model, rng)`,
  `restore_model(model)` and a "small set of pre-compiled model variants" for `textures` and `distractors`. The
  milestone's acceptance asks that perturbations change only what they claim, with object placement unchanged.
  Building S14 showed four places where the sketch needed to be precise.
- Decision:
  1. **Declared fields, restored from a snapshot.** Each family lists the `MjModel` fields it writes
     (`model_fields`). The environment takes `perturbation.snapshot(model)` (copies of those fields only) when it
     is built and calls `restore_model(model, snapshot)` before every episode. A full pristine `MjModel` copy was
     rejected: the SO-101 scene model is ~45 MB, and vector envs hold one per worker.
  2. **`apply_model(model, data, rng)` runs after the objects are placed** (and `mj_forward`), so a family can
     read where they are (distractors keep clear of them); it draws from the episode's own `perturbation`
     stream (`benchtop_sim.rng.RngStreams`, one generator per concern), so placement, joint noise, camera jitter and the instruction are
     bitwise identical with or without a perturbation. `reset(rng)` clears per-episode state; `apply_step`
     (identity for visual families) is applied to validated actions in LeRobot units.
  3. **One compiled variant per (scene, family, severity), with per-episode material and pose swaps** instead
     of several variants per severity: `textures` compiles every pattern of its severity as its own material
     and picks one per episode through `geom_matid` and `mat_rgba`; `distractors` compiles its bodies once and
     moves and recolours them through `body_pos`, `body_quat` and `geom_rgba`. A model swap per episode would
     need a new renderer context each time. Variants are cached per (scene, class, family, severity): the 3
     most recent, about 135 MB of memory held after their envs close, which a suite runner working through
     one task at a time reuses; the compile (~0.5 s) is paid outside `reset()`. Textures are procedural (seeded NumPy patterns
     uploaded as texture data); no image files.
  4. **Distractors are visual only** (no joints, no collisions, zero mass) and are placed on the table, in the
     `front` camera's central view and clear of every task object. Physical clutter would change reachability
     and contacts, which is a different question from "does the policy look at the right thing?". Object
     textures only modulate the object's brightness, so colours named in instructions stay true; `camera_pose`
     moves fixed scene cameras only (the wrist camera rides on the gripper), by 2–5 cm and 3–8° as PLAN §6.4
     says, in adjacent bands per severity so that even severity 1 clearly exceeds the ±1 cm nominal jitter.
  5. **Severity 3 of `distractors` adds a look-alike** of the first task object (same shape and size, hue
     6–15° off) next to two unrelated objects. PLAN §6.4 says "1 to 3 unrelated objects"; a near-twin is
     the hardest visual distraction a policy meets on a real bench (two red-ish blocks), and severities 1
     and 2 stay unrelated. Reports name the family and severity, so results remain comparable.
- Consequences: Tests can hold every visual family to a strict contract: the physical trajectory is bitwise
  identical under the same actions, `apply_model` writes nothing outside `model_fields`, variants only append
  prefixed (`perturbation_`) elements, and segmentation and depth images are unchanged by lighting and
  textures. S15's physical and step-level families use the same base class, snapshot and `apply_step` hook;
  the arm can pass through a distractor, which a video may show.

## ADR-025 · Type-specimen look: Instrument Serif + Geist + Geist Mono, and a palette from the same reference
- Status: Accepted — 2026-12-01
- Context: The owner chose the post "The 6 fonts behind almost every clean product"
  (<https://x.com/athrix_codes/status/2127262050686841286>) as the reference for every Benchtop Lab interface: an
  editorial type-specimen layout (big serif display type, small monospace uppercase eyebrow labels, spec-sheet
  key/value rows, warm paper backgrounds, a smooth size ramp) and six coloured specimen cards. Its six fonts are
  Instrument Serif, General Sans, Geist, Satoshi, Cal Sans and Inter. The project must stay fully open source
  (ADR-001, ADR-003) and self-host its fonts.
- Decision:
  - **Fonts.** Instrument Serif (400, roman + italic) for display, h1 and h2; Geist (variable 100–900, roman +
    italic) for h3 and below, UI, navigation and body prose; Geist Mono (variable 100–900) for code, numbers,
    eyebrow labels and spec rows. All three are SIL OFL-1.1 **without** a Reserved Font Name, so subsets may keep
    their names. Satoshi and General Sans are excluded: their ITF Free Font License allows free use but is not an
    open-source licence (it restricts redistributing and modifying the font files). Cal Sans (OFL) and Inter
    (OFL) are not needed. Inter, Source Serif 4 and JetBrains Mono are removed from the repository; nothing else used them.
  - **Vendoring.** `tools/subset-fonts.sh` downloads pinned upstream files (Google Fonts `ofl/instrumentserif` at
    commit `0b58fb3`, Geist release v1.9.2), checks their SHA-256, and subsets them with fontTools 4.69.1 to Latin
    and Latin-Extended WOFF2 (10 files, 206 KB in total; a page loads two or three of them). The output is
    deterministic; each `docs/assets/fonts/<family>/UPSTREAM.md` records sources and checksums, which a test
    compares. Metric-matched local fallbacks (`size-adjust` and ascent/descent overrides) avoid layout shift.
  - **Type.** Instrument Serif has one weight, so headings use 400 with `--tracking-display` (-0.02em) and size for
    hierarchy. New patterns: the eyebrow label (Geist Mono, `--fs-micro`, 500, uppercase, 0.08em) used for
    eyebrows, table headers, nav section titles, h5/h6 and footer directions; and spec rows (`<dl class="spec">`).
  - **Colour.** Six tonal ramps (`--paper-*`, `--sand-*`, `--charcoal-*`, `--blue-*`, `--coral-*`, `--sage-*`,
    50–900) sampled with PIL from the post's cards. Light theme: paper page `#F2F1EC`, sand surface `#E6E2DA`,
    charcoal ink `#1F1F1F`; dark theme: charcoal page `#1F1F1F`, paper ink `#F2F1EC`. Accent and Merit: royal blue
    (`#3B4FD4` / `#909CE6`); success and Pass: sage (`#4B6148` / `#A4B5A2`); Distinction: coral (`#A2462F` /
    `#EC9F8C`); warning stays ochre and danger becomes a cool raspberry (`#B3245A` / `#FF8FB3`) so Fail never reads
    as coral. Where a sampled step missed WCAG 4.5:1 on any surface it was darkened or lightened just enough; the
    skill records every ratio and the existing contrast tests (surfaces, highlighted code, marks, callouts) pass.
  - **Charts and CLI.** Data series keep Okabe–Ito: under simulated deuteranopia and protanopia the post's coral
    and sage collapse to a similar olive, so they may only highlight. The CLI keeps ANSI base colours, which each
    terminal theme remaps; hex tokens would ignore the terminal's background.
- Consequences: The docs site, and later the report cards, charts and landing page (ui-excellence §1, §2 and §4),
  take on the reference's look with no licence change: every vendored font is OFL-1.1 (NOTICE, REUSE.toml). A
  future font change reruns `tools/subset-fonts.sh` with new pins.

## ADR-026 · Dataset doctor D13–D17: weights, frame measurements and a rest-pose calibration fingerprint
- Status: Accepted — 2026-12-01 (S34)
- Context: ADR-019 asks S32–S34 to record the weights of the checks they add. PLAN §8 describes D17 as a
  "joint-offset signature vs a reference dataset from the same arm". Read literally (per joint, `state − action`
  while the arm is still), that signature cannot see a recalibration: in leader–follower teleoperation both
  arms read through their own calibration and the follower settles where its own reading equals the command,
  so the difference stays the same when either arm is recalibrated. What a recalibration changes is which
  numbers the same physical pose reads as. D13–D15 also need camera frames, which are slow to decode.
- Decision:
  - **Weights**: D13 10, D14 10, D15 10, D16 10, D17 10 (with ADR-019 and ADR-021: 180 in all). Cameras, stats
    and calibration hurt training as much as D3/D4/D7/D8 problems; none is as basic as D1 or D5.
  - **Frames**: camera videos are decoded only on request (`diagnose(..., video=True)`; S35's CLI exposes it),
    one camera at a time through `benchtop_core.compat` (`DatasetView.camera_frames`), and each frame is reduced
    at once to a few numbers and a small background plate (`benchtop_data.vision.CameraTrack`), so memory stays
    flat. Without frames D13–D15 are skipped with the reason and the flag to pass.
  - **Cameras on the arm** (a name containing a word of `camera.arm_mounted`): their view moves with the arm,
    so D13 leaves them out, D14 does not judge their frame-to-frame exposure or single-frame blur and reports
    their brightness and focus between episodes as info, and D15 reports their stalls and repeats as info. D13
    judges a camera pose only when the agreeing features cover `camera.min_spread` = 25% of a 4 × 4 grid
    (one moved object is not a moved camera) and falls back to the second or third episode as the reference.
  - **D17 signature**: per arm joint, the episode's *rest pose* (the median over the frames before any arm joint
    leaves its first value by `calibration.rest_deg`), read from the state (the action without one). Within a
    dataset D17 looks for one persistent shift: the least-absolute-deviation change point over episodes in
    recording order, with at least `calibration.min_episodes` = 5 episodes on each side, a change larger than
    `calibration.max_shift_deg` = 2° held by 90% of each side, and at least `calibration.min_z` = 5 standard
    errors (spread from the larger of the within-side and successive-difference estimates). A steady drift is
    not a step: where a Theil–Sen line through the episodes fits each moved joint at least as well as the step,
    no step is claimed, and a drift (the line's rise beyond the limit and `min_z` standard errors, from the
    largest of three robust spreads) is an info. On null data with starts varying ±3° D17 claims a step or a
    drift in 8 of 2000 seeded datasets of 10 episodes (0.4%) and 1 of 2000 of 20 (0.05%);
    `test_null_false_positive_rate_backs_adr_026` re-runs this. The step stays a warning (not an info until
    S36): its evidence bar is high and a mixed calibration is a real defect. A reference
    fingerprint (`CalibrationFingerprint` v1, `calibration-fingerprint.schema.json`: per joint `rest`,
    `spread`, `episodes`) is compared by medians and their standard errors. The finding says that a changed
    starting habit looks the same, and that recalibrating only the follower is invisible to joint data.
  - **D16** recommends `lerobot-edit-dataset … --operation.type recompute_stats --operation.overwrite true`
    (with `--new_root` for a local folder, otherwise LeRobot writes a copy under its cache), which in LeRobot
    0.7 also writes the quantiles; never `augment_dataset_quantile_stats`, which pushes to the Hub. LeRobot 0.7
    does not recompute camera statistics and training replaces them with ImageNet's by default, so off-scale
    camera statistics are an info.
- Consequences: scores change again for every dataset (new total weight). D17 needs operators who start from a
  habitual rest pose; datasets whose starts vary widely pass without a claim either way. Thresholds were
  calibrated on synthetic data and are provisional until S36 runs the doctor on real reference datasets.

## ADR-027 · `stack` and `obstacle_place`: what a stack is, the wall, and how `route` is read and reported
- Status: Accepted — 2026-12-01 (S13)
- Context: PLAN §6.2 lists `stack` ("stack cube A on cube B", stages reach, grasp, transport, align, release) and
  `obstacle_place` ("place a cube on the far side of a wall; two equally valid routes", stages reach, grasp,
  route, place), with the metrics `collisions_with_obstacle` and `route` (§6.5). MILESTONES S13 asks for an
  alignment tolerance, `route ∈ {left, right, none}` and route detection that is correct for constructed
  trajectories. P5 grades mode coverage from the route of successful episodes; the grader's `EpisodeMetrics`
  already has `route: Identifier` and `collisions_with_obstacle: Count` ("steps in contact with the obstacle").
  Environment metrics are `{name: float}` (`info["metrics"]`), so a categorical route needs an encoding.
- Decision:
  - **Stack.** The red cube (`cube_red`) on the blue one (`cube_blue`), both free. *Aligned*: the two centres
    within `align_tolerance_m` (default 1 cm, inclusive, at most half an edge) in the table plane, a distance
    and not a per-axis box; yaw is free. *Seated*: the cubes touch, the red centre is one edge (3 cm) above the
    blue one ± 4 mm, both lie flat (some face within 10° of level, so a blue cube on its side still counts)
    and the blue cube's lowest point is within 2 mm of the table. Plus the usual resting window on the red cube
    and *released* by the whole arm from both cubes. This rejects a red cube held, hovering, leaning on an
    edge, sunk into the blue one, offset beyond the tolerance, under the blue one, and a stack held or lying
    off the table. Drops exclude letting go over the blue cube's top face. Extra metric
    `base_displacement_m` (the furthest the blue cube has been from its start).
  - **The wall.** A mocap fixture like the box (ADR-023): 12 cm × 1 cm × 5 cm, dark slate, never moved by
    physics. Its centre is drawn from the task's workspace region (in distribution 0.21–0.23 m, ±25°; outer
    0.20–0.24 m, ±35°), standing square to the arm ± 10°. The cube starts 6 cm (± 4 mm) in front of its centre
    line, the goal circle (`push`'s, radius 4.5 cm) 6 cm (± 5 mm) behind it, each within 1 cm of the wall's
    middle: the straight line always runs through the wall and both ends are about equally far, so both routes
    are equally valid. The SO-101 gripper is narrow across its jaw axis (±1.6 cm) but reaches 2 cm past the
    fixed fingertip and up to 6 cm past the moving one when open, which is why the cube and goal sit 6 cm from
    the wall's centre line (at 4.5 cm the gripper hit the wall on most grasps).
  - **Success** of `obstacle_place` is the placement check of PLAN §6.3 on the goal circle (whole cube inside,
    up to 3.5 cm above the table, resting, released) *and* a route of `left` or `right`. The task has exactly
    PLAN §6.2's two routes: a cube lifted over the 5 cm wall (which the SO-101 can do) or pushed through it and
    placed does not count, so a one-path pick-and-place cannot pass P5 and tunnelling cannot fake success
    (PLAN §6.3). Every successful episode therefore has a route for P5's mode coverage.
  - **Route** (`benchtop_sim.route`, pure). In the wall's frame (`u` across toward the far side, `v` along it,
    `+v` the arm's left `+y`), each step that crosses `u = 0` from the near side (`u <= 0`) to the far side
    sets the route from the linearly interpolated crossing point: `left` if `v > half_length + margin`,
    `right` if `v < −(half_length + margin)`, else `none` (along the wall, over or through it, or so close past
    an end that the cube must have overlapped the wall); a step back to the near side resets it to `none`.
    `obstacle_place` uses a 1 cm margin: a little under the cube's 1.5 cm half-edge, leaving slack for the
    chord between two steps cutting inside a path that hugs the end. The route therefore always says how the cube reached the side it is on now, and only the latest
    crossing counts. The cube's centre is the point tracked.
  - **As a metric** `route` is `+1.0` (left), `−1.0` (right), `0.0` (none), `ROUTE_CODES`; `route_name` maps
    back. It is a category: aggregation code must convert it, never average it. The grader (S25+) converts it to `EpisodeMetrics.route` with `route_name`. Task attribute
    `ObstaclePlaceTask.route` gives the name directly. The `route` stage is reached once the route is `left`
    or `right`.
  - **Collisions.** `collisions_with_obstacle` counts control steps that *end* with the arm or the cube
    touching the wall (matching the grader's "steps in contact"); each such step carries the failure flag
    `collision` (PLAN §7.4). Contact is read once per control step, so a graze that starts and ends within
    one step's physics substeps is missed; counting across substeps needs an environment hook (follow-up).
  - **Oracles** `StackOracle` and `ObstacleOracle(side=...)` live in `benchtop_sim.carry_oracles` (test-only,
    true state), keeping `oracles.py` under the 400-line guideline.
- Consequences: oracle success over seeds 0–99 (MuJoCo 4.0.1): `stack` 100/100 in both regions;
  `obstacle_place` 100/100 by each route in both regions, every episode reporting its own route and zero wall
  contacts. Random policies (`uniform`, `random_walk`, 100 episodes each) stay under 2%. `reset()` median
  0.17 ms (`stack`) and 0.20 ms (`obstacle_place`); state-only step rate 2,860/s and 3,045/s (PLAN §6.6
  provisional budget ≥ 2,000/s). Experts for P5 (M3) must carry with the jaw axis along the wall, as the
  oracle does, and pick a side at random to produce the equal left/right demo mix.

## ADR-028 · Physical perturbations: recompiled-equivalent mass, every contact's friction, calibrated noise, held latency
- Status: Accepted — 2026-12-01 (S15)
- Context: PLAN §6.4 lists `object_mass`, `friction`, `action_noise` and `latency` with three severities each
  and says model-field families are restored before every episode (ADR-024). It does not say what "change the
  mass" or "change the friction" means inside MuJoCo, how strong each severity is, or how suites name a
  perturbation. Building S15 showed five choices that need recording.
- Decision:
  1. **`object_mass` yields the model MuJoCo would compile with those masses.** It multiplies the mass and
     inertia of every free body (a denser material, not a bigger object; the arm, table and mocap box are
     untouched) by one gain `exp(±m)` per episode (×1.2–1.5, ×1.5–2, ×2–3, or the inverse). Changing
     `body_mass` alone would leave the compiler's derived fields stale; `body_invweight0` sets contact
     softness, so a heavier cube would sink into the table. The family calls `mj_setConst` on a scratch
     `MjData` (the episode's state is untouched) and sets the two statistics MuJoCo 4.0's `mj_setConst`
     skips: `stat.meaninertia`, which scales the solver's tolerance, and `stat.meanmass`. Every field it may
     write is declared and restored (`DERIVED_FIELDS`, including camera and light reference poses
     recomputed from the jittered cameras). A test compares the result with a recompiled scene: bitwise
     equal apart from rounding in `stat`. `model_fields` may now name scalar settings (`stat.meaninertia`).
  2. **`friction` scales every geom (and every explicit pair)**, by `exp(±m)` (×1.15–1.3, ×1.3–1.6,
     ×1.6–2.2, or the inverse). MuJoCo takes a contact's friction from the higher-`priority` geom, or the
     larger of the two, so scaling only the objects would often change nothing (a grippy fingertip wins).
     Scaling everything scales every contact's friction by exactly the gain, which a test checks contact by
     contact, and a flicked cube slides `1/gain` times as far.
  3. **`action_noise` is calibrated against an open-loop grasp.** It adds independent Gaussian noise
     (`sigma` 0.25–0.5°, 0.5–1°, 1–2°; the gripper gets the same jaw angle) to each joint target, from a
     generator spawned off the episode's `perturbation` stream; a target past a joint limit is clipped to the
     limit first, so it still jitters (inward only). The first bands tried (0.5–1°, 1–2°,
     2–3.5°) left the test-only `pick_lift` oracle 75% and 5% successful at severities 1 and 3, so
     "mild" was not mild. With the calibrated ladder the oracles of `pick_lift`, `push`, `pick_place` and
     `sort` solve 18–20, 14–17 and 7–13 of 20 seeds at severities 1, 2 and 3 (a slow test pins it).
  4. **`latency` is a fixed delay of 1, 2 or 3 control steps** (33–100 ms at 30 fps). Until the first action
     arrives, the arm holds the joint targets it started the episode with (read in `apply_model`), so a
     delayed episode is bitwise the nominal episode with its actions shifted, which a test checks. Actions
     still in flight at the end of an episode are dropped, and `reset()` clears the queue.
  5. **One registry and one spec syntax.** `FAMILIES` maps the eight family names (PLAN order) to their
     classes, as a read-only mapping like `TASKS`; there is no runtime registration (a new family is a
     reviewed code change). Suites and reports write `family:severity` (`"object_mass:2"`) or the mapping
     `{family, severity}`; `PerturbationSpec` parses both, refuses zero-padded or out-of-range severities,
     so every accepted string is the one `str(spec)` prints back, and suggests the nearest family name.
- Consequences: Physical families keep ADR-024's contract (declared fields restored every episode; placement,
  joint noise, camera jitter and instruction identical with and without them), and the test-only oracles
  still solve at least 19 of 20 seeds of every object task under `object_mass:3`, `friction:3` and
  `latency:3`, which is consistent with P2's 70% Merit bar under mass and friction. `object_mass` also
  rewrites the camera and light reference poses (`cam_pos0`, ...); images are unaffected because every
  camera and light is fixed, which a test asserts so that a future tracking camera fails loudly.
  `Workspace.distance_outside` (exact distance to the in-distribution sector) lets coverage studies bin
  `extrapolation` episodes by how far out they start. `benchtop_grade` keeps its own `PerturbationSpec`
  and `PERTURBATION_FAMILIES` (it may not import `benchtop_sim`); a cross-package test keeps the family
  order and every `family:severity` label identical, and the suite runner (S25) converts between the two.

## ADR-029 · Scripted experts read the policy observation and track Cartesian waypoints
- Status: Accepted — 2026-12-01 (S18)
- Context: M3's experts are the demonstrations and the classical baseline. PLAN §4 asks for IK-based scripted
  experts at or above 95% success (provisional). ARCHITECTURE §3 draws `Expert.reset` / `Expert.act` on the same
  observation a learner's policy receives, and says the oracles are not those experts: oracles read the
  simulator to prove a task is solvable. S17's note to always require a converged IK solve does not match how
  the oracles execute a straight-down wrist, which stops a few millimetres to a couple of centimetres short of
  the bench edge and is still the configuration the task tests were measured with.
- Decision:
  1. **Observation contract.** An expert implements `reset(obs, info)` and `act(obs, info) -> float32[6]`. It may
     read `agent_pos` and `environment_state` (one xyz + `(w, x, y, z)` pose per placeable object, in scene
     order). It must not read `MjData`, a mocap id, or a task attribute such as `ReachTask.target_joints`.
     `make_expert(env)` requires `EnvConfig(environment_state=True)` and builds `so101_chain(env.model)`, so the
     mount pose is part of the chain. `reach`, `push` and `pick_lift` ship in S18; later tasks get an expert
     with their session.
  2. **Two machines.** `FSMExpert` is the base (a named phase, changed after the action that requested it).
     `PlaybackExpert` plans a whole script of trajectories at `reset` and plays it open-loop; that is `reach`
     and `pick_lift`. `PushExpert` is closed-loop during the stroke, because a line planned up front stops short
     of the cube and a wrist that flips mid-push lets go of it.
  3. **Planner.** `CartesianPlanner` solves waypoints with `DampedLeastSquaresIK` (restarts are seeded, so a
     plan is a pure function of its waypoints and `IKOptions`). Free space uses `interpolate_joints`: one solve,
     then a minimum-jerk in joint space, which has zero velocity at both ends. A path that must stay straight
     uses `interpolate_cartesian` (minimum-jerk or linear samples, IK at every step from the previous
     configuration). A push uses `local_step`: one restart-free solve from the current joints, executed even
     when the tool stops short. A waypoint solve whose tool is within 2 cm and 20° of the request is usable;
     anything further raises `PlanError`. The solver's own convergence test stays at 0.1 mm for tracking along
     a line.
  4. **Gripper.** Openings are LeRobot units, 0 closed to 100 open. `OPEN` is 50 (clears a 3 cm cube) and
     `CLOSED` is 0 (the pinch, and the flat face that pushes). A change of opening uses the same blend as the
     arm, so the jaws do not snap.
  5. **The three scripts**, matched to the oracles that the task tests were measured with. `reach` aims the
     tool at the observed target centre with the orientation free (a straight-down wrist cannot reach the
     higher targets), moves for 1.5 s and holds. `pick_lift` grasps from above: the pinch is solved from the
     middle of the joint limits, then the pre-grasp and the lift are solved from that configuration, because
     starting from the current pose can flip the wrist. The lift is 7 cm, or 2 cm above the task's required
     lift when that is higher. `push` descends behind the cube with the jaw axis across the push, drives the
     tool at 8 cm/s, backs away when the cube arrives or leaves the line, and pushes again up to 4 times.
- Consequences: On MuJoCo 4.0.1, seeds 0–199, the experts succeed on at least 190 of 200 episodes in each
  region (the S18 acceptance of 95%). Measured with this implementation: `reach` 200/200 in distribution and
  199/200 in the extrapolation ring (seed 153); `push` 198/200 in distribution (seeds 83 and 130) and 193/200
  in the ring (seeds 31, 64, 81, 131, 157, 161 and 178); `pick_lift` 200/200 in both. `push` in the ring matches
  the privileged `PushOracle` (194/200 over the same 200 seeds, S11): the misses are the stroke running out of
  episode, not a different plan. The short golden seeds run in the default suite; the 200-seed rates are
  `slow` (every pull request's slow job, and nightly). S19's `pick_place`, `sort` and `stack` experts subclass
  the same machines and must carry with the tool at or below about 6.5 cm, turning the jaws off a nearby box
  wall (S12). S20's report and S21's dataset writer call `make_expert`.

## ADR-030 · Demonstration datasets: LeRobot's writer, a recording log, checkpoints and roll back
- Status: Accepted — 2026-12-02 (S21)
- Context: `benchtop demo` (PLAN §4, M3) turns scripted-expert episodes into LeRobotDataset v3 datasets that
  `lerobot-train` reads, and S22's teleop records through the same writer. MILESTONES asks for per-episode
  metadata (seed, initial object poses, route), success-only filtering, image size options and resumable runs;
  ARCHITECTURE §7 says long runs are interruptible and resume. LeRobot 0.7's writer has no field for
  per-episode metadata of our own, and its Parquet files are valid only after `finalize()` writes their footers:
  a killed process leaves a half-written file and up to `metadata_buffer_size` unflushed episode rows.
- Decision:
  1. **Layering.** `benchtop_sim.demo.record_episode(env, controller, seed, sink)` runs one episode and hands
     LeRobot-shaped frames (`observation.state`, `observation.environment_state`, `observation.images.<camera>`,
     `action`, `task`) to a sink; it imports no LeRobot. `benchtop_core.compat.DatasetRecorder` is the sink and
     the only writer; `benchtop_lab.demo` connects them. A controller's `ExpertError` ends the episode as the
     `expert_error` outcome with its message, so it is counted and reported, never hidden and never saved.
     The loop that joins them (seed order, the keep rule) lives in `benchtop_lab` because no lower package may
     import both `benchtop_sim` and `benchtop_core.compat` (ARCHITECTURE §2); it stays a thin loop.
  2. **Recording log.** `meta/benchtop/recording.json` (`RecordingLog`, schema version 1) holds the settings,
     one JSON object per saved episode (entry `i` is LeRobot episode `i`), the episodes left out, the last
     checkpoint number and a manifest of every dataset file with its size. LeRobot ignores the folder.
  3. **Checkpoints.** `create` records checkpoint 0 (the empty dataset). Every `checkpoint_every` tried
     episodes (default 10), and on any exit including Ctrl-C, the recorder finalizes the dataset, copies the three files LeRobot rewrites in place (`meta/info.json`,
     `meta/stats.json`, `meta/tasks.parquet`) to `meta/benchtop/checkpoint-N/`, writes the log atomically and
     reopens with `LeRobotDataset.resume`, which appends to new files. A killed process therefore loses at most
     the episodes since the last checkpoint. An exit while LeRobot is inside `save_episode` (its frames are
     written before the videos and metadata) does not checkpoint: the half-saved episode stays outside the
     manifest and the next resume removes it. An advisory lock (`meta/benchtop/.lock`, released by the
     operating system when the process ends) stops two recorders sharing a folder. Writes are not fsynced, so
     a power cut is not covered.
  4. **Resume and roll back.** A recording resumes only with the same settings (task, cameras, image size,
     storage, region, success filter, first seed, repo id, `benchtop_sim` version); the target episode count
     may grow. Before reopening, files not in the manifest are deleted and the three metadata files restored;
     a checkpointed file that is missing or changed size is an error, not a guess. A dataset without
     `meta/info.json` is never reopened, because LeRobot would then look for it on the Hugging Face Hub.
  5. **Seeds.** Episode `k` uses train seed `first_seed + k` whether it was saved or left out, so the same
     command gives the same dataset and a resume continues with the next seed. Only successes are saved by
     default; `--keep-failures` also saves time-outs. Cameras default to `front` and `wrist` at 128 by 128 as
     AV1 video (32 px minimum: the encoder crashes on 24 px frames); `--images` stores PNG; `--cameras none`
     gives a state-only dataset.
- Consequences: A `benchtop demo` dataset loads with `open_dataset` and LeRobot, and `lerobot-train` trains ACT
  on it on the CPU (the slow test runs 10 steps on a two-camera dataset). Each resume or checkpoint starts new
  data and video files, so a dataset checkpointed every 10 episodes has about one file per 10 episodes per
  stream. `accelerate` (Apache-2.0, LeRobot's `training` extra) joins the dev group for that test. S22 records
  teleop through `DatasetRecorder`; the dataset doctor can read the recording log for seeds and routes.

## ADR-031 · M2 review: every task exported for EnvHub, conventions pinned to the official Space, and four corrections
- Status: Accepted — 2026-12-02 (S16)
- Context: S16 closes M2: export all seven tasks, check `pick_place` against LeRobot's official
  `lerobot/so101-tabletop-mujoco` Space, and review the milestone. The review and the approving cross-reviews of
  S13 and S15 found statements in accepted ADRs that are wrong or too loose. Accepted ADRs are not edited, so
  the corrections are recorded here and supersede the named items.
- Decision:
  1. **Exporting every task.** `benchtop_sim.envhub.export_all(root, overwrite)` (and `benchtop envs export
     --all`, `make envhub`) writes `root/<task>` for every task in `TASKS` order, after checking every target
     first, so a folder `export` would refuse stops the run with nothing written. The exports differ only in
     `README.md` and `benchtop_export.json`. Every export passes the S08 contract (LeRobot's `make_env`,
     `lerobot-eval`, `lerobot-record` with the sim robot), parametrized over all tasks in the `slow` suite.
     Task cards gain a metrics table (`info["metrics"]`), and a test keeps every card free of references to
     the planning docs.
  2. **Official Space conventions.** The Space's `env.py` at revision `4f09010` (2026-11-19, Apache-2.0) is
     recorded as literals in `test_official_space_conventions.py`: `LEROBOT_SIM` (the exported `env.py`
     declares exactly the Space's dict, lists and all), joints, units, home pose, cameras, image layout,
     observation and action shapes and dtypes, step length, render metadata and the per-step `is_success`.
     Intended differences (task, default image size, episode limit, initial-joint noise, action bounds,
     reward, extra `info` keys, optional `environment_state`) are documented with the options that match the
     Space in `docs/guides/official-space.md`. **Supersedes part of ADR-012's context:** at revision `4f09010`
     the Space also shortens the timestep to `1/(fps·substeps)`, so a control step lasts exactly 1/30 s in both
     and the "4.8 ms instead of 5 ms" difference no longer holds.
  3. **Route margin (supersedes ADR-027's 1 cm).** `obstacle_place`'s `ROUTE_MARGIN_M` is the cube's
     half-diagonal, `√2 × 1.5 cm ≈ 2.1 cm`: the farthest any part of the cube reaches from its centre in the
     table plane at any yaw. With 1 cm, a cube square to the wall crossing 1.1 cm past its end was `left`
     although it overlapped the wall by 4 mm. The chord slack ADR-027 allowed for is negligible (a 1 cm step on
     a 5 cm-radius curve cuts inside by 0.25 mm). Tests place the cube at table height inside the margin (it
     touches the wall: `none`) and just beyond it at 0° and 45° (no contact: the route counts). The test-only
     `ObstacleOracle` clears the end by 5.5 cm, so its trajectories are unchanged.
  4. **Wall frame wording (clarifies ADR-027).** `left` is the wall frame's `+v` end, on the arm's left as
     the cube crosses from the arm's side; it is the world `+y` only for an unturned wall on the `+x` axis.
     Later tasks and the grader must read routes in the wall's frame, never as world `+y`.
  5. **`stat.meaninertia` (corrects ADR-028 item 1).** MuJoCo 4.0.1's `mj_step` reads neither
     `stat.meaninertia` nor `stat.meanmass`: scaling both by 1000 leaves a 300-step `push` rollout bitwise
     identical with the PGS, CG and Newton solvers. `object_mass` still recomputes them so the perturbed model
     equals a recompiled one; they do not scale the solver's tolerance.
  6. **`Sector` at ±180°.** `atan2` puts the `-x` axis at `+180°` or `-180°` by the sign of a zero `y`;
     `Sector.contains` and `Sector.distance` now treat both as the same direction, so a sector reaching either
     edge contains that axis and its distance is 0 exactly where `contains` is true (regression tests).
- Consequences: Metric sets differ by task (`Task.metric_help` plus `ENV_METRICS`); the grader treats a
  metric a task does not report as not applicable, never 0 (ARCHITECTURE §3, "Metric sets"). `obstacle_place`
  classifies a few more close crossings as `none`; no oracle, expert or
  recorded number depended on the 1 cm margin. The slow suite gains about four minutes for the per-task
  contract tests. A newer Space revision is checked by reading its `env.py` and updating the test's literals
  and the guide together.

## ADR-032 · The suite runner spawns workers, resumes from JSONL, and acts on obs and info
- Status: Accepted — 2026-12-02 (S25)
- Context: ARCHITECTURE §4 and §7 sketch a process pool (`spawn`, default physical cores minus one), adapters
  with `reset` / `act(obs)`, Rich progress, and resume from partial results. ADR-029's experts need the first
  observation and `info`, and the environment exists only inside the worker. A `SuiteResult` cannot validate
  until every seed has a record (`n`, the success count, the rate, the Wilson bounds, and one funnel row per
  stage). S26 adds the LeRobot checkpoint adapter. S27 fills the failure taxonomy and the videos.
- Decision:
  1. **Adapter protocol.** `PolicyAdapter` is `bind(env)`, `reset(obs, info)`, `act(obs, info) -> float32[6]`,
     `close()` and `describe(task) -> (kind, ref)`. `ExpertAdapter` turns `environment_state` on and calls
     `make_expert`. `CallableAdapter` imports `module:object` in the worker, or wraps a live function with
     `from_callable` (that form refuses more than one worker). `ReplayAdapter` plays a `(T, 6)` recording per
     seed and checks every planned seed before the first episode. `LeRobotCheckpointAdapter` is S26 and will
     implement the same protocol. A policy that raises, including `PlanError`, or returns something other
     than six finite joint targets, fails that episode and the suite continues. An error outside the policy
     (including a `ValueError` from `env.step` once the action passed that check, and a `SuiteRunnerError`
     raised by a policy) stops the suite; finished episodes stay in the checkpoint. A failing `close()` is
     logged and never replaces the error being reported. The protocol lives in `policy_adapter`,
     `CallableAdapter` in `callable_adapter` and `ReplayAdapter` in `replay`; `benchtop_grade.adapters`
     re-exports all of them.
  2. **Workers.** `workers=1` runs in this process. More than one uses `ProcessPoolExecutor` with a `spawn`
     context and does not call `set_start_method`. The pool is never larger than the episodes still to run, so
     one pending episode stays in-process. The default is one less than the usable logical processors
     (`os.process_cpu_count()` on 3.13+, else the affinity mask, else `os.cpu_count()`; at least 1), because
     Python cannot report physical cores portably and a container may allow fewer CPUs than the host has. The
     pool keeps at most two jobs per worker submitted; on an error or Ctrl-C it cancels the rest and waits
     only for the episodes already running. A worker whose setup fails returns that error with its first seed
     rather than dying. Records are stored in the plan's seed order, not the order they finish. The grade
     `PerturbationSpec` is built into the sim perturbation inside the worker (ADR-028).
  3. **Resume.** The checkpoint is JSONL, not a partial `SuiteResult`: a `RunPlan` line (`schema_version` 1;
     not one of `schemas.DOCUMENTS`) and then one `EpisodeRecord` per finished episode, flushed and fsynced. A
     last line that is not valid JSON is cut off in place with `os.truncate` at the end of the last complete
     line, and a complete last line missing its newline only gains it; both are fsynced, and the file is never
     rewritten, so a second kill during the repair cannot lose a finished episode. A finished plan is returned
     without re-running and the file does not grow. `max_episodes` and a replay's missing seeds are checked
     before the file is created. Lines are ASCII JSON, so a cut at any byte still decodes. Known limit: the
     plan names the policy only by kind and ref, so editing the code behind `module:object`, or swapping a
     replay file of the same name, resumes into the old checkpoint; use a new checkpoint path after changing a
     policy (a policy fingerprint is a follow-up).
  4. **Progress.** A stream that is a TTY, can redraw a line (`TERM` is not `dumb`) and has no `NO_COLOR` gets
     a Rich bar (no spinner) named with the suite, the task and the successes and failures in words, finished
     in the semantic `success` style. Anything else, including a pipe with `FORCE_COLOR` (which may colour the
     lines but never draws a bar), prints a start line, one unwrapped line per episode and a summary. The
     summary states the rate to four decimals and the 95% Wilson interval. Grade cannot import `benchtop_lab`,
     so it duplicates that package's colour theme and status glyphs and a test keeps the two copies equal.
  5. **Dependencies.** `benchtop-grade` declares `numpy>=2.1` and `rich>=13.9`. Both were already in the
     workspace. `taxonomy_counts`, `failure_category` and `video` stay empty until S27. The stage funnel is
     filled now, including zeros, so a finished suite validates.
- Consequences: S26's checkpoint adapter implements `PolicyAdapter`; a GPU batched vector env is that
  session, not this runner. S27 classifies failures and captures video on records this runner already writes.
  S28 calls `SuiteRunner.run`. One worker and N workers return the same records for the same seeds. An
  interrupted run is resumed by calling `run` again with the same checkpoint path.

## ADR-033 · Carrying experts share one script, and the `sort` expert reads the instruction
- Status: Accepted — 2026-12-02 (S19)
- Context: S19 adds scripted experts for `pick_place`, `sort` and `stack` (MILESTONES S19: at least 95% of 200
  seeds in each region, failures logged with their seeds). ADR-029 item 1 lets an expert read only `agent_pos`
  and `environment_state`. In `sort` nothing in either says which cube is wanted: the instruction is the only
  place the episode names it (ADR-023), and a learner's policy receives that text as LeRobot's `task`. The
  privileged `PlaceOracle` and `StackOracle` already solve these tasks on every seed but one from the true
  poses, with one grasp, carry and release motion.
- Decision:
  1. **Instruction input.** An expert for a language-conditioned task may also read the episode's
     instruction, the same text a language policy receives, and nothing else beyond ADR-029 item 1.
     `SortExpert` takes `instruction`, a callable read once at every `reset`; `make_expert` passes
     `lambda: env.task_description`. It finds the one colour word in the text (`named_colour`, a whole-word,
     case-insensitive match that covers the `train` templates and the `held_out` paraphrases) and raises
     `ExpertError` when the text names none or several. It never reads `SortTask.target`.
  2. **One carrying script.** `CarryExpert` is a `PlaybackExpert` whose subclasses return a `CarryPlan` (what
     to pick, the grasp heading, where to release, the heading there). The script is approach, descend, close,
     lift, carry, lower, release, retreat and hold, with the oracles' waypoints: pinch at 8 mm, pre-grasp 6 cm
     above it, carry and release at 5.8 cm and 4.4 cm over the box centre (`pick_place`, `sort`) or 6 cm and
     4 cm over the blue cube then a 2.5 cm higher retreat (`stack`). The grasp takes the cube faces nearest the
     radial direction unless an obstacle (the box, the blue cube) is within 12 cm and within 45° of that axis
     (`clear_heading`, the ADR-023 rule); over the destination the jaws turn to its faces. Durations are
     seconds in `CarryTiming` and convert with `fps`; the defaults are `PlaceOracle`'s step counts at 30 fps,
     and at 60 fps the script lasts as long. `stack` uses the same defaults, so it lowers and settles in 25
     steps where `StackOracle` takes 33; measured 200/200 in both regions, so the faster lower stays.
     `onto(item, destination)` builds the plan for all three, so they cannot drift apart. A `reset` whose
     planning raises (for example an instruction with no colour) leaves the expert unready, so `act` refuses
     instead of replaying the previous episode's plan.
  3. **No wrist-camera flip.** `pick_place` seed 167 in the extrapolation ring misses for the expert and the
     oracle alike: the cube is 16 cm from the base, and the folded elbow swings the wrist camera mount into the
     shoulder, so the descent stalls 4 cm above the cube. Turning the jaws 180° (same faces, camera facing
     out) fixes that seed, but measured over seeds 0–199 it is worse: applied to every grasp and release it
     drops `pick_place` to 185/200 and 189/200 and `stack` to 165/200 in distribution, with large arm
     contact forces, and `sort` (both regions) and `stack` in the ring stop with `PlanError` at a waypoint the
     turned wrist cannot reach (the `wrist_roll` range is about -157° to +163°); applied to grasps
     within 20 cm of the base it still drops `pick_place` to 196/200 in distribution. The validated heading
     stays, and seed 167 is a recorded miss.
- Consequences: On MuJoCo 4.0.1, seeds 0–199: `pick_place` 200/200 in distribution and 199/200 in the
  extrapolation ring (seed 167); `sort` 200/200 in both; `stack` 200/200 in both. The rates are in the `slow`
  suite, which reports each missed seed with the stage it reached; short golden seeds run in the default
  suite. S21's demos and S25's `ExpertAdapter` call `make_expert(env)` and get the instruction for free. An
  expert built without `make_expert` must be given the instruction source. A self-collision-aware grasp (the
  arm model, not the live simulator) could recover seed 167; it is in PROGRESS "Ideas and follow-ups".

## ADR-034 · LeRobot checkpoints: loaded like `lerobot-eval`, checked against the rubric, reseeded per episode
- Status: Accepted — 2026-12-02 (S26)
- Context: ARCHITECTURE §4 and §6 call for a `LeRobotCheckpointAdapter` that loads `pretrained_model/` with
  its processors through `compat.load_policy`, handles `PolicyOutput` and action chunks, offers the
  `--rename_map` equivalent and selects a device, and §8 makes a mismatch between a policy's inputs and the
  rubric's `policy_inputs` an error. ADR-032 promises that results do not depend on the worker count, but
  Diffusion samples its noise from torch's global generator, and spawned workers start with fresh state.
  `compat.load_policy` was a stub (S03) whose `LoadedPolicy.reset()` took no seed.
- Decision:
  1. **Load like `lerobot-eval`.** `compat.load_policy(path, device="cpu", *, rename_map=None, threads=1)`
     reads `config.json` (after importing `lerobot.policies` and `register_third_party_plugins()`, without
     which a spawned worker knows no policy type), loads the class with `from_pretrained`, and loads the saved
     pre- and post-processors with the device override. Each step runs the saved preprocessor,
     `select_action` under `torch.inference_mode`, `policy_output_to_transition` and
     `transition_to_policy_action` (so a `PolicyOutput` and a tensor are the same), then the postprocessor.
     The observation is converted as `preprocess_observation` converts it (images float CHW in `[0, 1]`,
     `observation.state`, `observation.environment_state`, a batch of one) and carries `task`.
     `bind_relative_anchor` is called as in `lerobot-eval`, and a config with `use_amp` runs under
     `torch.autocast`. A `(1, T, A)` return is queued and played one step at a time. LeRobot's stdout print
     while loading weights is swallowed so progress lines stay intact. Departures from `lerobot-eval`: a PEFT
     adapter checkpoint is refused with a clear error (merge it first), and a Hub id always loads its default
     revision (no `pretrained_revision`). Card reading and checkpoint lookup live in `compat._policy_card`.
  2. **Rename map.** It maps environment keys to checkpoint keys, as LeRobot's `--rename_map`, and replaces
     the map saved in the checkpoint's rename step, as `lerobot-eval` does; compat applies it before the
     preprocessor.
  3. **Rubric check before any worker.** The adapter reads the checkpoint's card (`read_policy_card`: inputs
     and action shape, no weights) in the parent and `plan_policy_inputs` matches it to `policy_inputs`:
     every input must be one the rubric grants (`observation.state` -> `state`,
     `observation.environment_state` -> `environment_state`, `observation.images.{front,wrist}` -> that
     camera, after the rename map), images must be `(3, H, W)` at the rubric's `image_size`, and the action
     must be six joint targets. A rename may not take away or cross-wire an input the checkpoint reads (two
     cameras may swap), and its target must be an input the checkpoint reads. All problems are reported in one `SuiteRunnerError`. The policy is given only
     the granted inputs it reads; the instruction only when the rubric grants `language`. `bind` checks that
     the worker's environment renders those inputs, then loads the weights.
  4. **Determinism.** `LoadedPolicy.reset(seed)` seeds torch's global generator with the episode seed, so a
     sampling policy's actions depend only on the seed (a policy cannot be handed its own generator). Only
     torch is seeded: a third-party policy that samples from Python's `random` or NumPy's global generator is
     not reproducible per seed (LeRobot's `set_seed` seeds those too; Benchtop code never uses them). Torch
     runs one CPU thread per worker by default (`threads=1`): results do not change with the thread count, and
     one thread per worker is also the fastest layout for a CPU pool.
  5. **Devices.** `resolve_device` accepts `auto` (CUDA, then MPS, then CPU), `cpu`, `cuda`, `cuda:N` and
     `mps`, and refuses one this machine lacks. A non-CPU checkpoint runs with one worker, in-process: the
     new `PolicyAdapter.default_workers_limit` caps the default worker count (so `--device auto` works without
     `--workers`), and `ensure_workers` refuses an explicit count above one. Stepping a batch of environments per GPU call (ARCHITECTURE §4, which
     ADR-032 assigned here) is not in S26's tasks; it is recorded as a follow-up.
  6. **Errors.** Errors from the policy while acting or resetting fail that episode (`act_failed`); a missing
     or damaged checkpoint (any error while loading), a missing LeRobot extra, an unusable device, a rubric
     mismatch or running out of memory (`MemoryError`, torch's `OutOfMemoryError`: the machine, not the
     policy) stops the suite with what happened, the cause and the next step. A checkpoint outside the working directory needs an
     explicit `ref`, so `results.json` never records a home directory.
  7. **Dependency.** `diffusers` (Apache-2.0) joins the dev group so the slow tests run a Diffusion
     checkpoint. It pins `huggingface-hub<2`, and uv's lock is universal, so every install from the lock
     (with or without dev dependencies) moves from hub 2.5 to 1.33 (with `httpx` instead of `httpx2`). LeRobot and `datasets` accept hub 1.31 or later, and Benchtop code only calls
     `huggingface_hub.get_token`. Learners who grade a Diffusion checkpoint install `lerobot[diffusion]`;
     the error says so.
- Consequences: S28's `benchtop grade` builds the adapter with `LeRobotCheckpointAdapter.for_rubric(path,
  rubric, device=..., rename_map=...)` and its env config from the rubric. Tiny random ACT and Diffusion
  checkpoints run end to end through `SuiteRunner` in the slow suite, and an image ACT with a renamed camera
  in the render suite. `LoadedPolicy.reset` gained `seed` and `act` gained `task`. A GPU run is
  single-worker until batched GPU stepping lands.

## ADR-035 · The failure taxonomy is an ordered rule list over a per-step trace, and every episode is filmed
- Status: Accepted — 2026-12-02 (S27)
- Context: PLAN §7.4 names ten failure categories "assigned automatically from per-step info", and PLAN §7.3
  asks for a failure gallery of MP4s and GIFs (failures and a sample of successes). The environment reports,
  per step, the furthest stage (`info["stage"]`), the task's running metrics (`info["metrics"]`) and the
  measured joints (`agent_pos`). It does not report a per-step grasp flag, and tasks' `failure_flags` stay
  inside `TaskStatus`. S25's runner leaves `failure_category`, `taxonomy_counts` and `video` empty.
- Decision:
  1. **Read only what the environment already reports.** `benchtop_grade.trace.TraceRecorder` keeps the stage
     index, the joints and the cumulative `drops` / `collisions_with_obstacle` per step, and the final metrics.
     No change to `benchtop_sim` (no task-version bump, EnvHub exports unchanged).
  2. **An ordered rule list, first match wins** (`benchtop_grade.taxonomy.classify`): wrong object, collision,
     jitter, two or more drops (unstable grasp), one drop (dropped in transport), not released, misplaced
     (`pick_lift`: unstable grasp), jaws closed on nothing after reaching (missed grasp), hesitation, grasped
     but never carried (unstable grasp), reached but never closed (missed grasp), never reached. "Not
     released" needs the object at the goal: the stage before `release`, or `final_object_error_m` within the
     task's `goal_tolerance_m` (box half-width 4 cm, goal radius 4.5 cm, stacking tolerance 1 cm; a test pins
     them to the simulator's constants) with the gripper still closed. Earlier rules
     name causes, later ones consequences. A per-task `TaskProfile` maps each task's stages onto approach,
     grasp, carry and release; a test pins it to the real stage tuples. Successes, policy errors
     (`PolicyActError`) and zero-step episodes are not classified. `classify` also returns one sentence of
     evidence; it is not stored in `results.json` (the schema has no field for it) and is for the report and
     debugging.
  3. **Thresholds, measured on 2026-12-02 at 30 fps** with the reach, push and pick_lift experts (seeds 0–5)
     and broken versions of them (`/tmp` scripts; the `slow` tests in `test_taxonomy_episodes.py` rerun the
     broken experts): expert RMS jerk 0.8k–14.2k deg/s³, ±8° alternating targets 108k–116k, a held pose under
     `action_noise` 3 ~115k and the pick_lift expert under `action_noise` 1 50k–60k → `JITTER_JERK = 40,000`,
     skipped in `action_noise` suites. Peak arm contact force is ~150 N for an ordinary pick_lift grip, so
     force is not used for `collision`; only obstacle contact for ≥ 3 steps is. Gripper reads ~17 on a cube,
     ~28–32 in the home pose, 0 closed on nothing → `HELD_GRIPPER_MAX = 25`, `EMPTY_GRIPPER_MAX = 8`. A held
     pose under `action_noise` 3 moves each joint's 0.5 s moving average by ≤ 1.5° → idle when every joint's
     smoothed range over the final max(1 s, 25 % of the episode) is < 3°.
  4. **Film every episode, keep failures and a deterministic sample of successes**
     (`benchtop_grade.video`). A worker renders the chosen camera with its own `CameraRenderer` at the video
     size (default `front`, 320 × 240; the policy's observation is untouched) and streams frames to an MP4
     through the new `benchtop_core.video.Mp4Writer`, so memory stays flat. At the end the video is kept for
     a failure, or for a success whose SHA-256 draw of `suite_id:seed` is below `success_fraction` (default
     0.1), so the choice is the same for 1 or N workers; otherwise it is deleted (with any stale copy from an
     earlier run of that seed); when failures are off and a success would not be sampled, nothing is rendered.
     A kept episode also gets a GIF thumbnail (by default 24–48 evenly spaced frames, at most 91 so every
     frame shows ≥ 40 ms; 240 px; one shared palette) that **plays once** in ≤ 3.6 s and rests 1.2 s on the
     outcome (≤ 4.8 s in all, WCAG 2.2.2), and a PNG poster of the first frame (PLAN §7.3 "first frames"). Paths are `<folder>/<suite_id>/seed-<seed>.{mp4,gif,png}` under `VideoPlan.run_dir`;
     the record stores the MP4 path relative to the run folder.
  5. **API**: `SuiteRunner.run(..., videos: VideoPlan | None = None)` (keyword-only, default unchanged);
     `run_episode(..., *, capture=None, perturbation=None)`; `WorkerSpec` gains `suite_id` and `videos` with
     defaults.
- Consequences: S29's report reads `failure_category`, `taxonomy_counts`, `CATEGORY_INFO` (title, summary,
  docs anchor on `concepts/failure-taxonomy`) and the video/thumbnail/poster paths. S28 decides the run folder
  and passes `VideoPlan(run_dir, folder=f"artifacts/videos/{policy_id}")` when it grades several policies.
  Filming costs one render per step (~150 ms per 320 × 240 frame with software OpenGL on the build machine; far
  less with a GPU). `benchtop-grade` now depends on `mujoco` and `pillow` (MIT-CMU) directly; both were already
  in the lock. Known limits: without a per-step grasp flag, "not released" for tasks without a release stage
  reads the final gripper aperture; a grasp lost on the table is only caught as "grasped but never carried".
  Exposing `failure_flags` and a grasp flag in `info` is a possible later refinement (PROGRESS Ideas).

## ADR-036 · Grading: exam salt, criterion evaluation, practice runs, verification tolerance and the batch flow
- Status: Accepted — 2026-12-03 (S28)
- Context: S28 turns suite results into a grade (PLAN §7.1–7.7, ARCHITECTURE §4–5). Several inputs had no home
  yet: the "project salt" exam seeds derive from (the rubric had no field), the `task_version` results record
  and `--verify` compares (tasks did not carry one), where reflection answers and check values come from, how
  `--verify` re-runs a subset of seeds, what "tolerance documented across platforms" means, and how batch
  grading treats untrusted submissions.
- Decision:
  1. **Exam salt.** `Rubric.exam_salt` (optional, 1–200 characters, no outer spaces); `Rubric.salt` is it or,
     by default, the project id. An instructor can set a private salt in their copy of the rubric. Additive:
     rubric `schema_version` stays 1.
  2. **Task versions.** `benchtop_sim.task.Task.task_version: ClassVar[int] = 1` on every task (validated by
     `validate_task`), bumped whenever a task's physics, randomization or success logic changes. Results record
     the versions they ran at; `--verify` flags an older one as *stale* and does not re-run it.
  3. **Criteria** (`benchtop_grade.scoring`, pure). Success bounds are recomputed with `wilson_interval` from
     the counts (ADR-017), never read from stored fields. `wrong_object_rate`, `collision_rate` and
     `drop_rate` are fractions of episodes with the event; `route_share` is per route (`left`, `right`) among
     successes, so `aggregate: min` fails when every success takes one route. `group_by` groups each suite's
     episodes by instruction or route; `aggregate` combines suites and groups. A criterion that cannot be
     measured (suite not run, policy not graded, file missing) is *not met* with a reason, never an error.
     Comparison artifacts are met when both policies ran the listed suites on the same seeds; comparisons are
     reported for every pair of graded policies on every shared suite (Newcombe, A minus B, primary first).
  4. **Hand-ins** (`benchtop_grade.submission`). The submission folder (default: the project folder) holds
     `reflections.md` (one `## <id>` section per reflection; headings in code fences ignored; an id answered
     twice is an error), `checks.json` (an object of finite numbers) and the artifact files. Words are runs of
     letters or digits joined by `'` or `-`. Artifacts count only if they are non-empty files whose first
     bytes match their type (PNG, JPEG, WebP, GIF, MP4, WebM, SVG), a dataset folder has `meta/info.json`,
     and nothing resolves outside the folder.
  5. **Official and practice runs.** A run is official only when it runs every rubric suite at the rubric's
     episode counts; `--suites` or `--episodes` make it practice (`Results.official = false`, labelled in the
     output), with the grade those episodes would earn, in its own default run folder
     (`<project>-practice/`) so it never overwrites the official `results.json`.
  6. **Run folder and resume.** `outputs/benchtop/grade/<project>/` by default: `results.json`,
     `episodes/<policy>/<suite>-<key>.jsonl` and `artifacts/videos/<policy>/...` (S27's `VideoPlan`). The
     key hashes the policy identity (checkpoint files, replay bytes, callable source file, or simulator
     version for an expert) and device, the task's `task_version` and the simulator version, the salt, the
     suite, the camera settings and whether episodes are filmed, so a retrained checkpoint, a changed task or
     a practice run never resumes another run's episodes. `seed_list_sha256` is the SHA-256 of compact JSON
     `{suite_id: [seeds in record order]}` with sorted keys. Environment options come from the rubric
     (cameras from `policy_inputs`, `image_size`, `environment_state`).
  7. **Verification.** Static checks (task versions, rubric SHA-256, salt, each suite's seeds against the
     salt, `seed_list_sha256`, checkpoint weights, the criterion list against the rubric when the rubric is
     unchanged, every metric criterion re-evaluated) then a re-run of `--sample` seeds per suite (default 5,
     drawn with `numpy.random.default_rng(seed)`; the seed is fresh and printed unless `--sample-seed` gives
     it, so a student cannot predict which episodes are re-run) through the new keyword-only
     `SuiteRunner.run(seeds=...)`; suites whose recorded seeds are not the salt's are reported, not re-run.
     Policies are reloaded from the refs in the file, but a ref is never run as Python code or downloaded
     from the Hub unless the same policy is passed again with `--policy`. Same platform (OS, architecture, MuJoCo version): every
     re-run must match success, steps, furthest stage and failure category exactly. Other platforms: success
     only, with up to `max(1, round(0.1 × re-runs))` flips tolerated.
  8. **Batch flow.** Each submission is graded from `policy/` (or `policies/<name>/`), which must be a LeRobot
     checkpoint; submissions holding any pickle-format file (`.pt .pth .bin .pkl .pickle .ckpt .joblib
     .dill`), a symbolic link out of the folder, or processor files naming a step by Python `class` (LeRobot
     imports and calls it) are refused; a submission folder that is itself a link is refused in its row;
     `module:object` and Hub ids are not accepted; outputs may not be inside the submissions folder. Any
     failure of one submission (not only Benchtop errors) is recorded in `grades.csv` and the batch
     continues; CSV cells that a spreadsheet would read as a formula are quoted. These checks narrow the risk;
     the container is the boundary, because loading a model still runs PyTorch and LeRobot on student data. `docker/grader/Dockerfile` (python:3.12-slim-bookworm, uv 0.13.10, `uv sync --frozen
     --no-dev --all-packages --extra cpu`, OSMesa, non-root, `HF_HUB_OFFLINE=1`) runs it with
     `--network none --read-only --cap-drop ALL` and read-only submissions.
  9. **Offline image checkpoints.** `benchtop_core.compat.load_policy` clears
     `config.pretrained_backbone_weights` before loading (ACT, Diffusion and VQ-BeT otherwise fetch
     torchvision's ImageNet weights, which the checkpoint's own weights then replace), so a checkpoint loads
     with no network and no torch hub cache. The loaded model is unchanged.
  10. **Console.** An earned grade is `✓ Pass` / `✓ Merit` / `✓ Distinction` (Merit and Distinction in the
     accent style), `✕ Fail` in the error style; `▲` is kept for warnings (practice run, stale, no videos).
- Consequences: S29's report reads `Results.official`, `Grade.criteria[*].detail` (plain sentences with
  Markdown code spans) and the run-folder layout; reflection answers are read with
  `benchtop_grade.submission.parse_reflections` (results do not store them). Projects (S41+) may set
  `exam_salt`; changing it changes every exam seed. A task change must bump `task_version`, which makes earlier
  grades stale. The Docker image is built and documented but not built in CI (no publishing; the owner may
  add an image build job later).

## ADR-037 · The `obstacle_place` expert draws its route from the episode seed, and `envs expert-report`
- Status: Accepted — 2026-12-02 (S20)
- Context: `obstacle_place` has two equally valid routes, around the wall's `left` or `right` end (ADR-027).
  P5 trains policies on the expert's demonstrations to see whether they keep both modes, so the route must not
  be a function of the scene, and MILESTONES S20 asks for a route "sampled 50/50 (seeded)" with a balance
  within 45–55% over 200 episodes and at least 95% success. ADR-029 item 1 lets an expert read only
  `agent_pos` and `environment_state` (plus the instruction for language tasks, ADR-033). Neither carries a
  seed, and a generator owned by the expert would make an episode's route depend on how many episodes ran
  before it in that process (S21's resumed recordings, S25's worker pool). `ObstacleOracle` grasps with the
  jaw axis along the wall toward the route's end and turns the jaws round when a simulator self-contact test
  fails; an expert does not read the simulator. S20 also adds the expert analysis tool.
- Decision:
  1. **Route draw.** `draw_route(seed, episode)`: episodes are paired by seed (`2k`, `2k + 1`); a `PCG64`
     generator seeded by `SeedSequence((seed, k))` flips one fair coin per pair; the even episode takes that
     route and the odd one the other. Each episode's route is a fair draw, never computed from the
     observation; the same seed gives the same route in any order or process; any run of consecutive seeds
     splits within one episode of half and half (200 consecutive seeds: exactly 100 and 100). Another expert
     `seed` gives another balanced assignment.
  2. **Episode seed input.** `ObstaclePlaceExpert` may read the episode seed through `episode_seed`, a
     callable read once at every `reset`; `make_expert` passes `lambda: env.episode_seed`. The seed is not
     task state: it only chooses the expert's own randomness, as a learner may seed its own sampling. Without
     that source (or when it returns `None`) the expert numbers its resets 0, 1, 2, ... and draws from those.
     `route="left"` or `"right"` fixes the route.
  3. **Grasp direction.** The jaw axis stays along the wall toward its `-v` end (the arm's right) for both
     routes (`along_wall`). Measured once while building it (seeds 0–39, `along_wall`'s sign flipped; not in
     the test suite): with the axis toward `+v`, 11 of 20 `left` and 4 of 20 `right` episodes stalled before
     reaching the cube (the folded wrist turns its camera mount into the shoulder near the base); toward `-v`,
     40 of 40. The rest of the script is `ObstacleOracle`'s: opening 35, pinch at 8 mm, carry at 3.5 cm (the
     held cube's bottom 2.7 cm up, below the wall's 5 cm top), 5.5 cm past the chosen end, release at 1.4 cm
     and a 3 cm retreat, with its 30 fps step counts as seconds (`OBSTACLE_TIMING`, `DetourTiming`). Phases:
     `approach`, `descend`, `close`, `lift`, `around`, `carry`, `lower`, `release`, `retreat`, `hold`.
  4. **`benchtop envs expert-report <task>`** runs `make_expert` on seeds `seed … seed + episodes − 1`
     (default 200 from 0) in one region and prints the success rate with its Wilson 95% interval, the stage
     funnel, the routes drawn and taken with the balance verdict (45–55%), metric spreads (median, 90th
     percentile, max, with units) and every failed seed with a one-line reason. `--json` prints the report
     (`benchtop-expert-report/1`); `--videos DIR` replays the failed seeds (up to `--max-videos`, default 5)
     and the first success of each route with the front and wrist cameras into MP4 files and writes
     `report.json`. A replay is checked against the report's run (outcome, steps, stage) and flagged when it
     differs.
- Consequences: On MuJoCo 4.0.1, seeds 0–199: 200/200 in distribution and 200/200 in the extrapolation ring,
  100 `left` and 100 `right` in each, every episode on the route it drew and no step touching the wall;
  forcing one route on all 200 seeds also succeeds 200/200 for each route in each region. The rates and the
  balance are in the `slow` suite (`test_expert_obstacle.py`, drawn and forced routes); golden seeds run in
  the default suite. Every task now has an expert (`EXPERT_TASKS`). Datasets recorded on consecutive seeds
  (S21's `benchtop demo`) are balanced by construction; seeds skipped by retries keep each kept episode a fair
  draw. An expert built without `make_expert` should be given `episode_seed`, or its routes follow its own
  reset count.

## ADR-038 · Report cards: one view, self-contained HTML, honest robustness and taxonomy charts
- Status: Accepted — 2026-12-03 (S29)
- Context: PLAN §7.3 asks for `report.md` and a self-contained `report.html` (no external assets) with the
  headline grade, interval bars, stage funnel, robustness chart, failure taxonomy, failure gallery, reflection
  answers and a reproduction command; MILESTONES S29 adds `benchtop report` and "HTML has no external URLs".
  Open points: where reports are written, what "robustness radar/bar" should show, how fonts and media stay
  self-contained, and where reflection answers come from (they are not in `results.json`, ADR-036).
- Decision:
  1. **One view, two renderers.** `benchtop_grade.report.view.build_view` computes the content once (frozen
     dataclasses in `report.content`); `report.markdown` and `report.html` only format it, so both show the
     same numbers. Every interval is recomputed from counts with `benchtop_core.stats` (ADR-017).
  2. **Where.** `grading.grade()` writes `report.md` and `report.html` beside `results.json`, so batch
     submissions get report cards too. A report failure there only warns (with the `benchtop report` command
     that rebuilds it), since the grade is already saved. `benchtop report RESULTS [--out] [--submission]
     [--rubric]` rebuilds them, for example after editing `reflections.md` or for a shared results file.
     Learner text is escaped in both formats (Markdown viewers render raw HTML).
  3. **Charts.** Inline SVG with no colours of their own: marks carry classes that the page's style sheet maps
     to the design tokens, so one chart works in light, dark and print. Series differ by marker shape as well
     as Okabe–Ito colour, and marks are outlined in the text colour (Okabe–Ito orange alone is under 3:1 on
     paper). Rate axes always span 0–1. **Robustness is a chart of differences, not a radar**: each perturbed
     suite against the unperturbed suite of the same task, split and region, with the 95% Newcombe interval
     (radar areas exaggerate and cannot show intervals). Both suites usually run the same exam seeds
     (`suite_seeds` ignores the perturbation), so outcomes are paired; the independent-samples interval is
     kept, as for comparisons (ADR-036), and the report says it is wider than a paired one when outcomes are
     positively correlated. Lower-bound thresholds are drawn on the row of the policy the criterion measures. The taxonomy shows each category's
     share of a policy's failures with a 95% Wilson interval. Each suite says how many episodes would narrow
     its interval to ±0.05 at the same rate, and the threshold note says how many successes a lower-bound
     threshold needs on that suite (PLAN §7.2).
  4. **Self-contained.** One HTML file from a Jinja2 template (autoescape, `StrictUndefined`): style sheet
     inline; the Latin subsets of Instrument Serif, Geist and Geist Mono embedded as `data:` URIs (byte-identical
     copies of the docs subsets with their OFL texts, about 140 kB; a test keeps them equal, as it does the
     colour, type and space tokens); gallery stills re-encoded as JPEG and embedded up to 600 kB (later stills are
     linked by relative path); GIF thumbnails (inside a closed `<details>`) and MP4s linked by relative path
     and loaded only on request. Media links are percent-encoded and start with `./` or `../`, so a file name
     can never become a URL scheme. The page
     contains no network URL at all, so docs pages (e.g. `concepts/failure-taxonomy`) are named in text, not
     linked. JavaScript only adds the theme toggle (saved in `localStorage`, no cookies).
  5. **Reflections and rubric.** At grading time the answers come from the `Submission`; `benchtop report`
     reads `reflections.md` from `--submission` (default: the project folder). The rubric's title and prompts
     are shown only when its SHA-256 still matches `results.rubric_sha256`; otherwise the report says it changed.
  6. **Dependency.** `jinja2>=3.1` (BSD-3-Clause), already in the lock (MkDocs needs it).
- Consequences: A report card opens offline from a single file and prints as a light A4/Letter document; moving
  it away from the run folder keeps everything but the GIF/MP4 links. Reports are deterministic for the same
  results and media (a test checks), so they can be committed or diffed. A future results-schema field for
  reflection answers (S28 follow-up) would let `benchtop report` quote them without the submission folder.

## ADR-039 · Teleoperation: a Cartesian controller in `benchtop_sim`, terminal keys in `benchtop_lab`, leader arms through LeRobot
- Status: Accepted — 2026-12-03 (S22)
- Context: MILESTONES S22 asks for `benchtop teleop <task>`: keyboard (and gamepad if available) Cartesian
  control of the gripper through the S17 IK, episode start/stop/discard keys, recording through the S21 writer,
  and a tested LeRobot route for leader-arm owners. LeRobot 0.7's `keyboard` teleoperator emits key presses and
  `keyboard_ee` end-effector deltas, so neither drives a joint-space SO-101 simulation. The arm has five joints:
  a 6-D pose target is over-constrained, and position-only IK lets the wrist wander. `DampedLeastSquaresIK`
  restarts from random configurations when a solve stalls, which for a person at the keys would be a jump to
  another arm posture. P0 needs a five-episode keyboard dataset of `reach`, and CI has no keyboard, gamepad or
  leader arm.
- Decision:
  1. **Pose and solver.** A target is a `ToolPose`: tip position (world frame), approach pitch below the
     horizontal, and the `wrist_roll` angle set directly. `JogSolver` moves the other four joints by a
     prioritised damped-least-squares step from the previous command: the position task first, the pitch in its
     one-dimensional null space; if the pitch holds the tip back (a joint at its limit), it solves again for
     the position alone. It never restarts, and `CartesianTeleop` refuses any step that changes a joint by more
     than 0.35 rad.
  2. **Controller.** Inputs move a target (keys by whole steps: 2/5/10 mm, 2/5/10°, 5/10/20 % at the fine,
     normal and coarse levels; a gamepad by stick deflection × speed per step). Each control step the command
     follows the target at ≤ 0.25 m/s and 120°/s, so a burst of presses is a smooth move. The target stays
     5 mm–40 cm above the table, 8–45 cm from the base axis and at −30° to 90° pitch. When the arm cannot
     follow (a joint limit, a pitch more than 1° short of the request, or a move the bounds cut short), it
     keeps the part of the move it managed, the target and the command take the pose actually reached (so
     the pitch never winds past what the wrist can do) and `at_limit` is set until the next input. The
     controller has the experts' `reset`/`act` interface and reads only `agent_pos` at reset.
  3. **Layering.** `benchtop_sim.teleop` is pure (key map, solver, controller, gamepad mapping, `reach` key
     scripts). `benchtop_lab.teleop` reads devices (the terminal in POSIX cbreak mode or the Windows console,
     holding a trailing `ESC` or unfinished escape sequence for one poll so a split arrow key is not a quit,
     and dropping Alt+key; a `pygame` SDL game controller, triggers 0–1, when that optional LGPL-2.1 package
     is installed by the user: it is never declared, so no new dependency), opens
     MuJoCo's passive viewer when a display exists (a failure is a note, not an error), runs the loop and
     prints. `benchtop_sim.demo.EpisodeRun` is the stepwise core of `record_episode`, so teleop frames and
     metadata are exactly `benchtop demo`'s (ADR-030).
  4. **Episodes.** Ready (scene reset, nothing moves, nothing recorded) → `episode` key → recording. A success
     ends the episode and is saved; a time-out or the operator's `episode` key ends it and it is saved only
     with `--keep-failures`; `discard` always leaves it out. `episode` or `discard` before the first frame
     changes nothing (a double tap is not a stop). Finished attempt `k` uses train seed `first_seed + k`
     (ADR-030 item 5). The recording log adds `ended_by` and `input` per episode; the settings kind is
     `benchtop-teleop`. Episodes last 60 s by default (people are slower than experts); checkpoints every 5.
  5. **Scripted key events.** `--keys-from FILE` replays one line of keys per control step, so tests, lessons
     and docs record real teleoperated datasets without a person; `reach_key_script` writes the presses for
     `reach`.
  6. **Leader arms.** `benchtop teleop <task> --leader-port P --leader-id I` prints `benchtop envs export`,
     `lerobot-teleoperate` and `lerobot-record` with `--robot.type=sim` and `--teleop.type=so101_leader`.
     `--dataset.episode_time_s` is twice the simulated limit (at least +10 s), because LeRobot times episodes
     by the wall clock and a CPU-rendering machine steps below 30 fps; `episode_length` is the real limit.
     `--dataset.no_stamp=true` keeps the printed `repo_id`. Cameras, image size and region go into
     `make_env_kwargs`; options only Benchtop's recorder uses are refused. A `slow` test parses the commands
     with LeRobot's `RecordConfig`/`TeleoperateConfig` and runs both on a real export with the scripted-key
     plugin in place of the leader.
- Consequences: Anyone can record a teleoperated dataset with a laptop keyboard, over SSH, or from a script,
  in the same format as `benchtop demo`. Keys arrive as the terminal sends them (one press, then auto-repeat
  after a delay), so motion starts with a short pause; a gamepad gives continuous speed. The viewer window
  shows the scene but the keys are read in the terminal, so the terminal keeps the focus; on macOS the viewer
  needs `mjpython`. The gamepad reader and the viewer are tested against stand-ins only. LeRobot stores one
  `single_task` per recording, so the leader route suits tasks with a fixed instruction (`sort` varies).
  LeRobot's sim robot resets without a seed, so leader episodes are not replayable and not confined to the
  `train` seeds (ADR-030 item 5 holds only for `benchtop demo` and `benchtop teleop`); a seeded EnvHub reset is
  a follow-up.

## ADR-040 · Dataset doctor D10 and D11: path shapes and gaps for strategies, a declared area for coverage
- Status: Accepted — 2026-12-02 (S33)
- Context: PLAN §8 asks D10 to find "clusters of trajectories (DTW + clustering) indicating mixed strategies"
  and D11 to report "grid coverage of initial object positions (sim metadata or annotated real start
  frames)". Two things make the literal reading fail. First, a clustering algorithm always returns clusters, and
  whole-trajectory DTW distances are dominated by where the object was: in the synthetic pick dataset (targets
  ±40° on five joints) routes 60° apart did not separate from the continuum by any gap or projection test we
  measured (single-linkage gap ratio 99th percentile 2.0 on clean data, 2.0 with a 90° detour). Second,
  `benchtop_data` may not import `benchtop_sim` (ARCHITECTURE §2), so it cannot know a task's workspace, and a
  grid over the area the starts happen to span cannot show that part of the intended area is missing.
- Decision:
  - **Weights**: D10 10, D11 10 (the checks so far total 200). Mixed strategies and missing coverage are common
    reasons a policy fails; both are judgements about the dataset as a whole rather than corrupt data.
  - **D10 measure**: arm joints of the action (else the state), each episode resampled to 64 points, minus
    the straight line from its first to its last pose (its *path shape*), compared by DTW with a 10% Sakoe–Chiba
    band, distance per point in degrees (other robots: divided by the arm joints' median range, one scale for
    all joints so a joint that swings far is not shrunk by its own swing). Pure NumPy, vectorised over pairs;
    no numba (500 episodes take about 4 s; larger datasets use 500 evenly spread episodes).
  - **D10 rule**: single linkage at max(2.5 × median nearest-neighbour distance, 5°); a strategy is a group of
    at least max(3, 10% of the episodes). Measured on the synthetic data with the seeded generator: 0 false
    alarms in 300 clean datasets (8, 20 and 60 episodes, 100 seeds each); routes ±25° over targets half as
    varied found in 99 of 100 (20 episodes) and 100 of 100 (60), 81 of 100 with 10 episodes; ±60° routes on the
    stock data found in 100 of 100. A slow test asserts the 0/300 and 100/100 figures. The warning names every
    episode outside the largest group, so its cost grows with the minority's size.
  - **D11 sources**: annotated `start_positions` win; otherwise the first finite frame of
    `observation.environment_state`, whose `<object>.x` / `<object>.y` names Benchtop's recorder writes. The
    recording log (`meta/benchtop/recording.json`) is not read: it repeats the same poses.
  - **D11 area**: `DoctorConfig.coverage.area`, else the annotations file's `workspace`, as a `Rectangle` or a
    `Sector` (the simulated workspaces' shape, same fields as `benchtop_sim.regions.Sector`). Gaps are judged only
    against a declared area; without one D11 reports the spanned rectangle as info. The lab CLI (S35) can pass the
    recorded task's in-distribution sector from the recording log.
  - **D11 test**: a 3×3 grid (like the real-evaluation mat); every row, column and cell is tested with an exact
    binomial lower tail against an even spread weighted by area, at 0.01 for the whole grid (Bonferroni over the
    15 parts), so a missing third is found from 19 episodes and a single empty cell from 63. Objects whose
    start varies by less than 5 mm are fixtures unless every object does, which is the same-place warning.
  - **Annotations**: `EpisodeAnnotation.start_positions` and `DatasetAnnotations.workspace` are optional fields
    added to schema version 1 (files without them read as before; ADR-021's note allowed this).
- Consequences: D10 does not fire on mixtures that the continuum of object positions hides; the thresholds are
  provisional until real datasets exist (PROGRESS ideas: "Doctor thresholds on real data"). D11's gap warnings
  need a declared area, so on simulated datasets they wait for S35 to pass the task's workspace. Clean
  synthetic datasets still score 100 (D11 skipped without positions).

## ADR-041 · `benchtop data check`: a CI gate with three exit statuses, and broken datasets as fixtures
- Status: Accepted — 2026-12-03 (S35)
- Context: PLAN §8 asks for a doctor that works on a local folder or a Hub id, with "JSON for CI, and a
  Markdown report"; ADR-019 asks that broken-dataset fixtures "each trigger exactly their intended finding";
  P2 (planted problems) and P7 (the clinic's cases) need the same broken datasets. Three questions were open:
  what fails a CI run, where the fixtures live and how far they can go on disk, and where a simulated
  dataset's coverage area (D11) comes from, since `benchtop_data` may not import the simulator (ADR-040).
- Decision:
  - **Exit statuses**: 0 passes, 1 fails the gate, 2 could not check (missing or unreadable dataset, bad
    option or settings file), matching `benchtop doctor` and `benchtop report`. The gate is `--fail-on error`
    by default (a dataset with an error is never "mostly fine", ADR-019), `warning` or `never`, plus an
    optional `--min-score`. `--json` and `--markdown` print only the report on standard output and the
    verdict with the gate's reasons on standard error, so CI can pipe one and log the other; `--out DIR`
    saves `doctor-report.json`, `doctor-report.md` and `doctor-points.svg`. Thresholds come from
    `--config` (a `DoctorConfig` JSON file).
  - **Markdown** is a pure function of the report (`benchtop_data.markdown.render_markdown`): summary table,
    one row per check with the points of the 100 it cost, skipped checks with reasons, each finding with its
    severity in words, episodes (runs shortened, `0–499`), evidence, fix and link, and the report's `plots`.
    PLAN §8's "plots": `--out` draws `doctor-points.svg` (`benchtop_data.figures.points_figure`), a bar per
    check of the points it cost, labelled with the number and the status in words, in the site's tokens
    with a `prefers-color-scheme` dark variant, `<title>` and `<desc>`. It describes the whole report, so
    `Plot.check_id` becomes optional (`null`), an additive change to `DoctorReport` v1 (old files still
    load). Its bars share an axis from 0 to a round number of points, and it paints its own background so
    its text stays readable whatever page and system theme show it. Per-check figures (D11's grid, D3's
    lengths) are follow-ups.
  - **Fixtures**: `benchtop_data.broken` (a package: `problems` holds the registry and planters, `camera`
    the D13–D15 planters, `draft` the dataset being broken) builds a clean synthetic dataset (success labels
    and statistics always; object positions, filmed frames or a calibration reference when a problem needs
    them) and plants
    eighteen named problems, one or more per check D1–D17, each into its own seeded episodes. The contract
    tested for every problem (in the slow suite over three more seeds and 12 random triples; seeds 2–9 and
    30 triples were run once locally): only the
    intended check reports anything, at the intended severity, naming exactly the planted episodes (all of
    them for a habit, none for a dataset-wide problem). Combinations that would break that contract are
    refused with the reason (`BrokenDatasetError`, a `ValueError` whose `kind` is `unknown`, `episodes` or
    `combination`; two problems for one check; `renamed-joints` or `wrong-fps` with others; a
    habit with a problem that cuts or pads episodes; `mixed-strategies` with a camera problem). Problems are
    planted in a fixed order (what the arm did, then which frames were kept, then the metadata) so they
    compose.
  - **On disk**: `benchtop_data.writer.write_dataset` writes through `compat.DatasetRecorder` (LeRobot's own
    writer), then sets `meta/info.json`'s fps and `meta/stats.json`'s statistics to the in-memory values
    (what `wrong-fps` and `stale-stats` change). The coverage area and calibration reference go to
    `meta/benchtop/annotations.json` and `meta/benchtop/calibration-reference.json`, and the CLI prints the
    exact `check` command that passes them; the doctor does not discover them by itself (ADR-021's
    annotations stay an explicit input). Camera problems and dropped frames are memory-only: the writer stores
    no video and LeRobot re-stamps frames. `benchtop data broken PROBLEM… --out DIR` exposes it.
  - **Simulated coverage**: `benchtop data check` reads `meta/benchtop/recording.json`; for a recording in a
    task's `in_distribution` region it passes that sector as D11's area (in `benchtop_lab`, which may import
    `benchtop_sim`), unless `--config` or the annotations name one, and says so. Other regions (the
    extrapolation ring) get a note and no area.
- Consequences: the fixtures double as the doctor's regression suite: a change to a check's thresholds that
  makes a fixture fire elsewhere fails the tests. Filmed fixtures sweep the arm 25° (the plain pick moves too
  little per frame for D15 to tell a stalled camera), which is why they cannot carry `mixed-strategies`.
  P2 and P7 build on `broken_dataset` and `write_dataset` rather than on their own corruptions.

## ADR-042 · Reference datasets: 30 rendered episodes per task, built locally, labelled and gated at 95
- Status: Accepted — 2026-12-04 (S36)
- Context: MILESTONES S36 asks for scripted datasets of every task (state, environment state, 128 × 128
  images) with CC BY 4.0 dataset cards and a doctor report each, every one scoring at least 95, pushed to the
  Hub only if D3 is approved. It does not say how many episodes, where the datasets and their descriptions
  live, how a simulated dataset gets success labels (`benchtop demo` writes no `next.success`, so D9 was
  skipped), or how anyone can tell a rebuilt dataset from ours. ADR-020, ADR-021 and ADR-026 left the
  doctor's thresholds provisional until it ran on these datasets.
- Decision:
  - **Builder**: `tools/reference_datasets.py` (`build [TASK…] [--jobs N]`, `verify`), a repository script
    rather than a `benchtop` command, because it writes the repository's own `baselines/` and docs. It records
    through `benchtop demo`'s recorder (`benchtop_lab.demo.record.record_demos`), one process per task.
  - **Recipe** (`Recipe`): 30 successful episodes per task from `train` seed 0 (failed seeds left out and
    listed), `in_distribution` starts, `front` and `wrist` cameras at 128 × 128 as AV1 MP4, `repo_id`
    `local/<task>-reference`. Thirty, not fifty, because rendering bounds it: on the 8-core build machine
    without a GPU (Mesa llvmpipe) two cameras render at about 4.5 frames/s per process and seven processes
    reach about 18 frames/s in total, so 50 episodes of every task (about 75,000 frames) would take more than
    an hour longer than a session can spend. A recording resumes and can grow (`episodes` is not part of the
    resume settings), so raising `Recipe.episodes` later extends the same seeds.
  - **Where things live**: the datasets in `outputs/benchtop/reference/<task>` (not committed, not uploaded:
    D3 is open); their description in `baselines/datasets/<task>/` (committed, CC BY 4.0): the card
    `README.md` (also copied into the dataset), `doctor-report.{json,md}` and, when points were lost,
    `doctor-points.svg`; `baselines/datasets/manifest.json` (`ReferenceManifest` v1: size, seeds, score,
    finding counts, data digest per task); and a table generated from the manifest between marker comments
    in `docs/reference/reference-datasets.md` and `baselines/datasets/README.md`.
  - **Success labels**: the builder writes `meta/benchtop/annotations.json` (ADR-021's format, as S35's
    writer does) from the recording log's per-episode `success`, which is the simulator's success check, so D9
    runs on every reference dataset. Adding `next.success` to `benchtop demo` recordings would change that
    command's dataset features and is left as a follow-up.
  - **The bar**: the builder runs `benchtop data check DATASET --annotations … --video --min-score 95 --out
    baselines/datasets/<task>` (every check, cameras included, the exact command the card prints) and fails
    the build below 95. Tests pin the committed result: every task present, score ≥ 95, no errors, all 17
    checks run and none skipped, cards, reports and tables consistent with the manifest.
  - **Reproducibility**: the manifest's `data_sha256` hashes the state, environment-state and action
    columns (float32, episode order); `verify` recomputes it. Videos are not hashed (encoders differ across
    builds), and MuJoCo can differ in the last bits across platforms, so a different digest on another
    machine is reported, not judged.
  - **Cards** carry Hugging Face front matter (`license: cc-by-4.0`, `task_categories: robotics`, tags,
    `size_categories`, the parquet `data_files`), so publishing after D3 is an upload, not a rewrite.
  - **Doctor thresholds on clean simulated data** (ADR-020, ADR-021, ADR-026, ADR-040 deferred this to S36):
    with every check on all 210 episodes, D1–D5, D7–D9, D12 and D14–D17 found nothing, so their thresholds
    stand. Findings, kept as they are: D10 warns on `obstacle_place` (two routes, 15/15; intended, P5's
    subject) and on `push` (three approach directions chosen by the start state; D10 cannot tell a choice
    the observation explains from a changed habit); D6 warns on 2 `push` episodes whose joints trail by
    6.2 and 6.7 frames while pushing against the cube (the limit of 5 stays, since a 6-frame column shift is
    a real fault); D13 cannot measure the `front` camera's pose on any dataset (the simulated backdrop is too
    plain at 128 × 128 to match features; an info). One bug was fixed: `benchtop data check` handed
    `obstacle_place`'s wall region to D11 as the cube's and goal's area (two false warnings);
    `benchtop_lab.data.workspace.recorded_area` now gives no area when 64 sampled starts leave the region.
    Scores: five tasks 100, `obstacle_place` 97, `push` 95.
- Consequences: anyone can rebuild and check the reference datasets in about 40 minutes on an 8-core CPU
  (43,750 frames, 85 MB), and `verify` tells them whether they got our data. The committed cards and reports
  change only when the builder runs; tests fail if they disagree with the manifest or fall below 95. `push`
  sits at the bar, so a doctor change that costs it a point fails the tests and needs a decision here.
  Publishing (D3) uploads `outputs/benchtop/reference/<task>` as is. Follow-ups: `next.success` in
  `benchtop demo` recordings; 50 episodes per task on a faster renderer.

## ADR-043 · Debugging clinic cases: nine faults on scripted `pick_place` data, six per seed, deployments that keep their secret
- Status: Accepted — 2026-12-04 (S55)
- Context: PLAN §5.3 P7 asks for nine cases "generated deterministically by `benchtop clinic`" (calibration
  offset on one joint, camera moved, a training-only cue like the leader arm in view, two grasp strategies,
  wrong fps metadata, stale normalisation statistics, action/state misalignment, idle starts, flipped gripper
  units), six assigned to each learner, each diagnosed "without being told" and fixed so that success comes
  back to within 10 points of the clean baseline. It does not say what a case is on disk, how a deployment
  fault reaches the evaluation without being written down, which task, how many episodes, or how a checker
  finds the answer later. ADR-041 asks P7 to build on `benchtop_data.broken` and `write_dataset`, but those
  fixtures are synthetic: a policy trained on them cannot be evaluated in the simulator.
- Decision:
  - **Where**: `benchtop_lab.clinic` (CLI `benchtop clinic list | generate`). A case needs the simulator
    (recording, deployment) and the doctor's dataset tools (planting, writing); only `benchtop_lab` may import
    both (`benchtop_data` may not import the simulator, ADR-040), as `benchtop_lab.demo.record` and
    `benchtop_lab.data.workspace` already do.
  - **Data**: every state case records successful `pick_place` episodes (PLAN §6.2 lists P7 under `pick_place`)
    with the scripted expert, state only, in memory, as a `DoctorDataset` (state, the cube's and box's poses,
    action, `next.success` on the last frame); the fault is planted on that dataset with the broken-dataset
    tools where they fit exactly (`flipped-gripper`, `lagging-actions` from `benchtop_data.broken.PROBLEMS`,
    `Draft.resize`) and written with `write_dataset`, which gains an additive `task=` keyword so the dataset
    stores the task's own instruction. Default 50 episodes (10–500). Sizes: one of `shoulder_lift`,
    `elbow_flex`, `wrist_flex` reads ±15° off; every other frame kept (15 fps) while the metadata and
    timestamps say 30; statistics computed before the units were converted (radians, gripper 0–1); actions
    logged 6 frames late; 1.5–3 s idle starts (nothing cut off the end); gripper 100 − value; every other
    seed grasping the cube by its other faces (the wrist turns a quarter turn more, an `_OtherFaces` subclass
    of the expert; chosen by seed parity so the clean variant keeps the same seeds); the tracker following the
    leader arm (the forward kinematics of the action) while recording. **Every** state case, and every clean
    variant, ends its environment state with the three tracker readings of the parked leader (home pose), so
    no case stands out by its columns (review: a column only one case had gave it away). The optional vision
    case is filmed with the front camera (96 × 96) and **without object poses**, so its policy needs the
    pictures; it keeps its fault in the deployment. Being the only filmed case, its diagnosis is evident: S56
    should credit its fix, not its diagnosis.
  - **Secrets stay out of the folder**: `case.json` (`CaseFile` v1, JSON Schema published) holds the label,
    seed, variant, deployment (task, region, fps, cameras, environment-state names) and a SHA-256 of the
    frames, never the fault. What a person setting up the robot would not know (the knocked camera,
    `camera_pose:3`; the tracker reading the parked leader at the home pose) is derived by
    `benchtop_lab.clinic.deploy.conditions` from the seed and label, so an evaluation harness applies it and
    the learner has to find it. A harness takes the seed from its own roster, not from the editable
    `case.json`, and always passes every named environment-state number; a fix may change the dataset, the
    training settings and which inputs the policy selects (by name), never the deployment. `BRIEF.md` says what the learner has and what to hand in, and nothing about
    symptoms: no trained policy has been measured on the cases yet (S38/S57), so it makes no claim.
  - **Determinism and the answer key**: faults and labels are ranked by SHA-256 of the seed and the fault id
    (not by a NumPy generator, whose streams may change between versions), so `assign(seed)` is a stable
    answer key a checker (S56) can recompute. Each case records from its own block of 1,000 `train` seeds,
    so cases never share an episode (comparing two cases would give their faults away), and draws its sizes
    from a generator seeded by the case's own digest. A case's clean variant records the same seeds without
    the fault; the clean `leader-in-view` keeps the tracker reading the parked leader, so its baseline uses the
    same observation. Default assignments come from the eight state faults; `--vision` swaps in the camera
    case. Clean variants are for instructors: `--clean` is left out of `--help` and writes `case-N-clean`
    (a learner diffing a case against its clean variant would see the fault). Grading diagnoses is on the
    honour system, like the open solutions: the code that computes a seed's key is public.
  - **Intended evidence and fix where the doctor is silent**: `wrong-fps`, episodes half as long and joint
    speeds twice those of the expert replayed in the simulator, fixed by resampling to 30 fps (interpolating
    the missing frames); `leader-in-view`, tracker readings that track the action in training and sit still
    at deployment, fixed by leaving them out of the policy's inputs; `mixed-strategies`, a two-way split of the
    wrist roll before the grasp, fixed by keeping one strategy. `wrong-fps` and `stale-stats` are the faults
    most likely to need resizing in S38 (absolute position targets and consistent normalisation may tolerate
    them).
  - **Writing**: a case goes to a hidden `.case-N.partial` folder and is renamed when complete; a failed run
    lists the cases written and the `--case` options that finish the job.
  - **Measured on the doctor** (20 episodes, seeds 11 and 12, slow tests): `calibration-offset` → D17 (and D5
    when the shifted joint leaves its range), `stale-stats` → D16, `action-lag` → D6, `idle-start` → D4,
    `flipped-gripper` → D5; `leader-in-view`, `mixed-strategies` and `wrong-fps` leave the doctor silent (score
    100), as do the clean variants. Recorded as `Fault.doctor_check` and pinned by tests.
- Consequences: a learner's six cases are reproducible from one number; the state cases generate in about
  two minutes on a CPU, the vision case films at about 37 s an episode without a GPU. Whether each fault
  actually breaks a trained policy, and by how much a fix restores it, is not known until the CPU recipes
  (S37) are measured on the cases: the fault sizes above are provisional until S38/S57 record them, and a
  fault that does not hurt a policy is resized here. Digests compare on one machine only (MuJoCo can differ
  in the last bits across platforms). Follow-ups: the deployment harness in the grader (P7 rubric, S56/S57)
  applies `deploy.conditions`; D11's area for clinic datasets; symptom notes in the brief once measured.

## ADR-044 · CPU training recipes: the `benchtop_mlp` plugin, act_tiny from state, pinned threads, measured times
- Status: Accepted — 2026-12-04 (S37)
- Context: MILESTONES S37 asks for the MLP-BC policy as a LeRobot plugin in `benchtop_core.policies.mlp`
  (ADR-007), an ACT-state configuration (state + `environment_state`, no images), training scripts with fixed
  seeds, and the wall time on the 8-core build machine, held to P3's provisional budget (PLAN §5: under 45
  minutes on 8 cores; ADR-022 chose the small `act_tiny` ACT for it).
- Decision:
  - **Plugin**: `benchtop_mlp` follows LeRobot 0.7's naming convention, so the stock commands find it with
    `--policy.discover_packages_path=benchtop_core.policies.mlp`: `configuration_mlp.BenchtopMlpConfig`
    (registered type), `modeling_mlp.BenchtopMlpPolicy`, `processor_mlp.make_benchtop_mlp_pre_post_processors`
    (LeRobot's default pipelines). An MLP (default 3 × 256, ReLU) from the normalised state then object poses to
    `chunk_size` actions (default 1), MSE loss (L1 optional) masked by `action_is_pad`, AdamW 1e-3. State,
    object poses and actions are mean/std-normalised. It refuses camera inputs and more than one observation
    step instead of ignoring them. benchtop-core is not a `lerobot_policy_*` distribution, so LeRobot's
    automatic plugin discovery does not see it; `benchtop_core.compat` imports it before reading any
    checkpoint, which is how `benchtop grade` and spawned grading workers know the type.
  - **Recipes** (`tools/train_baselines.py`, a repository script like ADR-042's builder): both on 100
    state-only `pick_place` demonstrations (`benchtop demo … --cameras none`, 25,993 frames), `--seed=1000`,
    stock `lerobot-train` on the CPU, no evaluation, tracking or uploads, one checkpoint at the end.
    `mlp_bc`: 20,000 steps × batch 256. `act_state`: spike B's act_tiny (dim 256, feed-forward 1024, 2 encoder
    and 2 VAE-encoder layers, chunks of 50), 20,000 steps × batch 8, and `ENV` added to the normalisation
    mapping (ACT leaves object poses unnormalised by default, which hides centimetre differences).
  - **Threads are part of a recipe** (`OMP_NUM_THREADS`: 2 for the MLP, 4 for ACT). With torch's default of
    one thread per core, any other busy process stalls each step at the thread barrier: at a load average of
    about 5, ACT took 0.152 s per step with 8 threads and 0.047 s with 4, and the MLP 0.013 s with 2 and 0.015
    s with 4 (`baselines/training/thread-check/`).
  - **Timing evidence**: `train` writes `baselines/training/<recipe>.json` (format v1: flags, steps, batch,
    seed, threads, dataset, wall/CPU/calendar minutes, median step time, loss curve, machine and load) and the
    docs page's tables are generated from the records and the recipes (`table`; a test keeps them equal).
    Wall time uses the monotonic clock: the build sandbox is suspended between agent turns, so the system
    clock ran up to 6× longer than the training itself (`calendar_minutes` records it).
- Measured (8-core Xeon shared with other build jobs, load average 4–8, torch 2.15, LeRobot 0.7.0):
  `mlp_bc` 5.4 min (0.015 s/step, 14 CPU-min), `act_state` 17.4 min (0.050 s/step, 69 CPU-min). Both are inside
  the 45-minute budget for the *time per run*; the budget itself stays provisional (ADR-022) until S38 shows a
  recipe that reaches the P3 Pass bar inside it.
- Not yet met: success. A practice grade on 30 `val` seeds gave 0/30 for both (`sanity-check.json`): the MLP
  drifts off the demonstrations at once (compounding error; 11 episodes never reach the cube), ACT jitters (25
  episodes) and its loss was still falling at 20,000 steps. ADR-022's Pass-bar confirmation therefore moves to
  S38, which grades on exam seeds and tunes inside the same budget: for ACT more samples per step (timed
  against the budget) or temporal ensembling; for the MLP a short action chunk
  (`--policy.chunk_size`), already supported by the plugin.
- Consequences: P3's lesson can cite the times and the thread advice; the thresholds wait for S38.
  `tests/plugins/benchtop_tiny_policies.save_tiny_mlp` gives S38 a tiny `benchtop_mlp` checkpoint for golden
  tests. No new dependencies.

## ADR-045 · Calibration check: read-only bus access, matched poses posed by a person, max offset under 3°
- Status: Accepted — 2026-12-04 (S58)
- Context: PLAN §9 asks `benchtop real calib-check` to read leader and follower "while the user moves the
  leader (or moves both through matched poses)", report per-joint offset mean and max, flag joints above 3°,
  stay read-only by default and show a safety checklist before any motion; ARCHITECTURE §6 puts hardware access
  behind `benchtop_core.compat.connect_so101`. Three facts shaped the design. (1) LeRobot's `SOFollower.connect()`
  is not read-only: it may start an interactive calibration that writes the motors' EEPROM, writes PID gains and
  torque limits, and leaves the torque on (with a stale goal the arm can jump), and `disconnect()` turns the
  torque off by default. (2) Comparing readings while the follower tracks the leader measures nothing: a servo
  settles where its own reading equals the command, so a miscalibrated pair reads the same numbers in two
  different physical poses (ADR-026). (3) LeRobot's motor driver (`rustypot`, the `feetech` extra) is not
  installed with Benchtop Lab, so CI cannot build a real bus.
- Decision:
  - **Hardware access** (`benchtop_core.compat._hardware`): `connect_so101(role, port, arm_id, *,
    calibration_dir=None, allow_motion=False, backend=None) -> SO101Arm` builds LeRobot's `SerialMotorsBus` for
    the arm from its `lerobot-calibrate` file (via `SOFollower`/`SOLeader`, never their `connect()`), opens the
    port with the handshake and writes nothing. A read-only arm reads positions, the torque state and whether the
    motors hold the file's calibration; every writing method raises `MotionNotAllowedError`, and `close()` closes
    the port without touching the torque. Motion (`allow_motion=True`, followers only): `hold()` sets each goal to
    the present position and only then runs LeRobot's `configure()`, so the torque comes on without a jump;
    `command()` sends absolute targets; `release()` turns the torque off. `hold()` copies the goals as raw servo
    values and refuses an arm whose torque is already on (LeRobot's `configure()` turns the torque off while it
    writes, which would drop a stiff arm); `close()` turns the torque off only if this arm turned it on, so an
    arm found stiff is left stiff. The calibration file is hashed before the port opens, and a failure after
    opening closes the port without writing. `use_degrees=True` is passed explicitly. A missing or damaged calibration file,
    a missing motor driver or a port that does not open are `BenchtopError`s naming the next command. The
    `ArmBackend(bus, configure)` seam and `FakeSO101Bus` (physical pose + per-joint calibration offset + gravity
    sag, recording every write) let tests and `--rehearse` run without hardware; a contract test pins the
    `SerialMotorsBus` signatures `MotorBus` relies on. No dependency is added: reading a real arm needs
    `uv pip install "lerobot[feetech]>=0.7,<0.8"`, and the error says so.
  - **Procedure** (`benchtop_real.calib`): seven reference poses (calibration pose, base ±45°, half-folded,
    folded = the simulator's `HOME`, wrist flexed and rolled both ways), each at least 15° (5 points for the
    gripper) inside the joint limits, every joint spanning at least 40°. In each pose both arms are read 15 times
    at 30 Hz and averaged; a reading in which any joint of either arm changed by more than 1.5 is asked again (3
    attempts). *Passive* (default): the person poses both arms by hand; the follower's torque must be off
    (checked, never changed: the fix is a power cycle) and nothing is written. *Active* (`--allow-motion`): the
    five-item safety checklist must be confirmed with `yes`; the follower drives along straight joint-space lines
    at ≤ 30°/s (≤ 1° per command at 30 Hz), stops and holds if a joint falls more than 10° behind; the person
    matches the leader to it; at the end, on a stop or on Ctrl-C, it drives back to where it started from the
    last goal sent (re-sent first, so an interrupted write cannot cause a jump), or holds where it is after a
    stall or on trouble on the way back; the person is asked to support it and the torque is released in a
    `finally`. `speed / fps` may not exceed 1° per command. The follower must start folded (shoulder_lift ≤ −60°,
    elbow_flex ≥ 60°) with its torque off: every collision-free folded start in the simulated SO-101 reaches the
    first pose, and every pose parks back to it, with the arm clear of the table (tested). The poses and every
    path between them (from the folded rest) are tested in the simulated SO-101 to keep ≥ 5 mm from the table
    and clear of the arm itself. Both arms' calibrations must match their files and the leader's torque must be
    off, or the check refuses to start.
  - **Verdict**: offset = follower − leader per joint and pose. A joint passes while its **largest** absolute
    offset is **strictly below** the threshold (3° for arm joints, P8's "< 3° on all joints"; 5 points of opening
    for the gripper, whose unit is not degrees); the check passes when every joint does. The mean signed offset
    (the bias), mean absolute offset and worst pose are reported. Readings outside the SO-101's limits (the
    simulator's, wrist roll widened to ±180° as the doctor's D5) and poses read > 20 from their target are notes,
    not failures.
  - **Report**: `CalibCheckReport` v1 (`calib-check.json`, schema `calib-check.schema.json`) with both arms'
    calibration-file SHA-256 (for `RealEvalLog.robot.calibration_sha256`, S59), the captures, per-joint results,
    verdict and notes; loading recomputes each pose's offsets and every joint's mean, mean size, largest offset,
    worst pose, unit and status (and the verdict) and refuses a report that disagrees, lists other joints, or
    numbers its poses out of order. `calib-check.md` and the terminal table show glyph + word status. CLI
    `benchtop real calib-check` validates every argument and the `--out` folder before opening a port, and exits
    0 pass, 1 fail, 2 could not run, lost contact or stopped. `--rehearse` uses two simulated
    arms (follower elbow 4.1° off, 0.1 reading noise, 0.3 hand error, seeded) so the docs show a real run.
- Consequences: The relative check catches leader–follower disagreement only; offsets both arms share need
  PLAN §9's *absolute* part (three reference poses against the grid mat's alignment marks), which depends on
  the mat (S60) and is left to it. A relative offset cannot say which arm is wrong; the report says so and
  gives both `lerobot-calibrate` commands. Hand matching limits precision to roughly a degree, so a pair near
  3° may need a careful re-run; the threshold stays P8's. Real-device tests carry the `hardware` marker
  (env `BENCHTOP_{FOLLOWER,LEADER}_{PORT,ID}`), read-only, and never run in CI; the active mode has only been
  exercised against the fake bus until an owner with an arm (D5) runs it. Passive mode's "no writes" is proven
  against the fake bus and by reading LeRobot's code path (handshake, `is_calibrated` and `sync_read` read;
  `disconnect(disable_torque=False)` only closes); a contract test on a recording stand-in for `rustypot.Bus`
  needs `rustypot` in the dev group (a dependency decision left open).

## ADR-046 · Real evaluation: a logger that never touches the arm, a seeded zone plan, a checked log
- Status: Accepted — 2026-12-04 (S59)
- Context: PLAN §9 asks for "20 trials (≈ 2 per zone + 2 random), fixed reset procedure, a CLI that records each
  trial's zone and outcome, computes the Wilson interval and renders a zone heatmap", with the video path stored;
  P8 (PLAN §5.3) grades a real success lower bound ≥ 40% on 20 trials (Pass) and a success map across the nine
  zones (Merit), self-reported with video evidence. ARCHITECTURE §5.4 sketched `RealEvalLog{schema_version,
  robot{type, id, calibration_sha256}, protocol{mat, zones, trials}, trials[{index, zone, outcome,
  failure_category, note, video}], summary{n, successes, lb95, ub95, zone_map}}`. `benchtop_real` and
  `benchtop_grade` may not import each other (ARCHITECTURE §2), and the grid mat itself is S60's.
- Decision:
  - **The logger never moves or reads the arm.** Policies run in the learner's own tool (`lerobot-record` with
    `--policy.path`, their own script), one run per trial; `benchtop real eval` plans, prompts and records. No
    `--allow-motion` is needed and nothing can move by mistake; any policy runner works.
  - **Zones** `A1`–`C3`: row `A` nearest the robot to `C` farthest, column `1` on the robot's left to `3` on its
    right (seen from above, base at the bottom). The mat id is `benchtop-grid-3x3-v1`; S60's printed mat labels
    its zones with these ids.
  - **Plan**: every zone gets `n // 9` trials and `n % 9` zones, drawn without replacement, one more (20 → seven
    zones × 2 + two zones × 3, "2 random" read as two extra zones rather than off-grid positions, so every trial
    has a zone); the order is shuffled from `--seed` with a NumPy `Generator`, so drift during a session spreads
    over the zones. The plan is stored in the log (`protocol.schedule`), checked to be balanced on load (not
    regenerated from the seed: NumPy does not promise the same stream across versions, NEP 19), and trial *k*
    must be in its *k*-th zone; there is no zone override (a misplaced object is a failure with a note).
  - **Every trial counts**: no repeats, no void trials. Failure categories are the simulator's ten taxonomy ids
    and titles (a contract test keeps them equal) plus `safety_stop` and `other` (which needs a note).
  - **`RealEvalLog` v1** (`real-eval.json`, schema published) extends §5.4 additively: `kind`, `created`,
    `updated`, `generator`; `robot.calib_check` (the verdict of the `calib-check.json` the hash came from);
    `protocol.seed`, `schedule`, `reset` (`benchtop-reset-v1`), `time_limit`, `task`, `policy`; `trial.recorded`;
    `summary.rate` and `failure_categories`; `zone_map` maps each zone id to `{trials, successes}`. Loading
    recomputes the whole summary (Wilson from `benchtop_core.stats`) and checks the plan, so an edited log does not
    load. The log is written atomically after every trial; `--resume` continues it (refusing a different
    protocol) and, on a complete log, rewrites the reports. An existing log is never overwritten.
  - **Robot identity** comes from `--calib-check` (follower id, calibration SHA-256 and verdict; a rehearsal
    report is refused) or from `--robot-id` (the SHA-256 of `<id>.json`, found through
    `compat.calibration_file`). A resume refuses another arm or calibration.
  - **Report-card integration through `checks.json`**: `--checks PATH` merges `real_trials`, `real_successes`,
    `real_success_rate`, `real_success_lb95`, `real_zones_tested`, `real_zones_succeeded` and `real_videos` into a
    project's `checks.json` (with `real_complete`, 1 or 0; re-read at write time; every earlier `real_*` value
    is dropped first), which the
    grader already reads for `check` criteria; the heatmap is an ordinary `image` artifact. No grader change and
    no cross-sibling import. `real_videos` counts video *files* that exist, not paths. A partial or short run
    has a lower bound too (3/3 → 43%), so P8's rubric (S61) must pair `real_success_lb95 >= 0.40` with
    `real_trials >= 20` and `real_complete >= 1`; the CLI and report call the bar *provisional* until a complete run of ≥ 20 trials.
  - **Heatmap**: a self-contained SVG with the docs tokens (ADR-025) and a dark variant; robot base drawn at the
    bottom; each zone a card with its id, rate and count; fills on the cividis scale reversed (light = 0%, dark =
    100%), ink chosen per fill for ≥ 3.8:1 (large text); untested zones hatched and labelled. The Markdown
    report's alt text states the finding (the headline and the zones without a success).
- Consequences: real results are traceable to the arm's calibration and reproducible in their plan; the logger
  is testable without hardware (scripted input). The protocol depends on the person's honesty, as P8's
  self-reported grading already does; videos are the evidence, and missing ones are flagged in the report. S60
  must print the zone ids above on the mat; S61's P8 rubric uses the check ids above.

## ADR-047 · Threshold calibration: P1 and P2 confirmed with evidence; P3 and P7 stay provisional until a CPU policy works
- Status: Accepted — 2026-12-04 (S38) for the evidence format and for P1 and P2. P3 and P7 are not decided here:
  the resumed S38 records their calibration in a new ADR that extends this one.
- Context: PLAN's preamble says no threshold ships unmeasured; MILESTONES S38 asks to grade reference
  policies, set P1–P3 and P7 thresholds from measured results with margin, add tiny CI checkpoints for golden
  tests, and record the thresholds with evidence here. ADR-022 and ADR-044 left P3's Pass bar (ACT-state Wilson
  lower bound ≥ 0.60 on 100 exam seeds) to this session; ADR-043 left P7's "fix restores success to within 10
  points" to the first measured CPU policy.
- Decision:
  - **Where thresholds live**: `baselines/calibration/thresholds.json` lists every threshold (project, level,
    comparison, value, unit) with JSON-pointer references into the evidence files beside it, the margin every
    reference must clear and known-bad values it must reject; `tools/calibration_evidence.py check` and
    `tests/test_calibration_evidence.py` enforce both, and a test pins the table's values, so changing one means
    changing PLAN §5.3 and this record with it. A threshold is *calibrated* only with evidence; a *provisional*
    one names what blocks it. The M7/M8 project sessions copy these values into their `rubric.yaml`.
  - **P1 (calibrated, PLAN values kept)**, `tools/calibrate_kinematics.py` → `p1-kinematics.json`, and the
    scripted expert graded with `benchtop grade` → `p1-expert.json`:

    | Criterion | Threshold | Reference | Known-bad |
    | --- | --- | --- | --- |
    | FK vs MuJoCo, 1,000 configurations, max | < 1 mm | 2.9e-13 mm | tool offset forgotten: 98.9 mm |
    | IK, 200 position targets, median | < 5 mm | DLS 0.0056 mm, mink 0.0015 mm | — (a sanity bar) |
    | IK, share within 1 cm | ≥ 0.95 | DLS 1.00, mink 1.00 | DLS without restarts: 0.88 |
    | Expert `pick_lift`, 100 exam seeds (Pass) | LB ≥ 0.85 | 100/100, LB 0.963 | — |
    | Expert under `object_mass:2` / `friction:2` (Merit) | LB ≥ 0.70 | 100/100 each, LB 0.963 | — |

    A lower bound of 0.85 on 100 episodes needs 92 successes (91 gives 0.838; a test derives it), so a
    learner's simpler expert has room for eight failures. The reference expert also succeeds 100/100 at
    severities 1 and 3 of both perturbation families, so Merit's suites use severity 2 and 100 episodes; no
    measured expert fails the Merit bar yet, so it is PLAN's value with the reference's margin and no known-bad
    value, and the failure-mode analysis P1 asks for needs a severity that breaks a hand-written expert (a
    follow-up for P1's lesson). IK targets are the tool-centre points of configurations drawn uniformly inside
    the joint limits; P1's rubric must use the same distribution, since the 0.88 depends on it.
  - **P2 (calibrated, PLAN values kept)**, `tools/calibrate_dataset.py` → `p2-dataset.json`: the expert's 100
    state-only `pick_place` demonstrations score **100** with **0 errors**, as the 30 rendered reference
    episodes do with `--video` (ADR-042; the reference `push` dataset scores 95), against ≥ 90 and no errors.
    D11's 3 × 3 grid over the training region holds the cube and the box in **9/9** cells at 50 and 100
    episodes and the cube in 8/9 at 25, against ≥ 0.80 (on a 3 × 3 grid: at least 8 cells); 3 episodes cover
    2/9 (known-bad). The planted-problem diagnosis (3/3) is exact by design and has nothing to calibrate.
  - **P3 (provisional, not met)**: no CPU recipe reaches the Pass bar. Practice grades on 30 `val` seeds
    (`p3-tuning.json`: 10 grades of 7 trained checkpoints, plus one on training seeds): S37's recipes 0/30; ACT
    with a 10× learning rate, batch 32 and 8,000 steps 1–4/30 (best 4/30, LB 0.053, playing whole 30-step
    chunks; temporal ensembling 3/30); the MLP 2/30 on 100 demonstrations, 7/30 on 400 and 5/30 on 1,000 with
    chunks of 10, best **8/30 (LB 0.14)** on 400 with 30-step chunks; a linear input-to-output skip did not help
    (4/30, 2/30) and was not kept. As graded, `jitter` is the most common failure of every MLP run (16–26 of
    30), ACT with ensembling or long chunks fails mostly by `missed_grasp` (12–13), and playing fewer steps of
    each chunk makes jitter worse (8 → 2 successes): the hand-over between chunks and the closed-loop reaction
    to it are a likely cause. Ad-hoc checks (not committed, provisional until re-measured) found an exact
    replay of demonstrations in the grader's environment, a teacher-forced error of 0.2–0.6° per joint against
    10–14° of closed-loop drift within 50 steps, and an arm action leading the measured joints by only
    0.0–0.26° per step at 30 fps. The parent's decision (Sylvie, question Q1204145835, 2026-12-04): resume S38
    with one session's budget for corrective, noise-injected expert demonstrations (DART-style, a demonstration
    change with its own ADR) and/or actions relative to the state, grade on the 100 exam seeds, and if the
    lower bound stays below 0.60 apply ADR-022's fallback (ACT-state on the GPU notebook path, S39/S40; the CPU
    Pass bar re-set from the best measured CPU recipe). Not a slower expert or a lower control rate.
  - **P7 (provisional)**: "fixes restore success to within 10 points of the clean baseline for ≥ 4 of 6
    cases" stays as written; measuring that each fault hurts a policy and each fix restores it needs the
    working CPU policy P3 lacks. ≥ 5 of 6 correct diagnoses is a count with nothing to calibrate.
  - **Golden tests** (`tests/test_calibration_golden.py`, slow): tiny `benchtop_mlp` and ACT checkpoints written
    by the test (`tests/plugins/benchtop_tiny_policies.py`, never committed) are graded on three exam seeds of
    `pick_place`, and the scripted expert on three exam seeds of each P1 suite; seed, success, furthest stage,
    failure category, length and the episode metrics to four significant figures must equal
    `baselines/calibration/golden/outcomes.json` (regenerate with `BENCHTOP_UPDATE_GOLDEN=1` when a change is
    intended, and say why).
- Consequences: P1's and P2's lessons and rubrics (S41–S50) can cite measured references and known-bad values.
  P3's and P7's rubrics must not ship as calibrated before the resumed S38's ADR. Grading on the shared build
  machine changes wall times, not outcomes. No new dependencies; `baselines/calibration/**` is CC-BY-4.0.

## ADR-048 · P3 on CPU: noise-injected demonstrations, relative actions, and a Pass bar measured on the exam
- Status: Accepted — 2026-12-04 (S38 resumed; extends ADR-047; parent decision Q1204145835)
- Context: ADR-047 left P3's and P7's thresholds open because no CPU policy came near P3's Pass bar (ACT-state
  Wilson lower bound ≥ 0.60 on 100 exam seeds of `pick_place`): the best practice grade was 8/30. The parent
  (Sylvie, 2026-12-04) chose: one session's budget for DART-style noise-injected demonstrations and/or actions
  relative to the state, grading on the exam seeds, and ADR-022's fallback if the lower bound stays below 0.60
  (ACT-state on the GPU notebook path, S39/S40, and the CPU Pass bar re-set from the best measured CPU recipe).
- Measured (`baselines/calibration/p3-resume.json`, 30 `val` seeds; `p3-exam.json`, the 100 exam seeds):

  | Policy (state + object poses) | Demonstrations | 30 val | 100 exam (LB) |
  | --- | --- | --- | --- |
  | MLP, absolute, 30-step chunks (`mlp_m3`, ADR-047) | 400 clean | 8 | 19 (0.13) |
  | MLP, absolute, 30-step chunks | 1,000 clean | 13 | 35 (0.26) |
  | **MLP, absolute, 30-step chunks** | **400 with 1.0° noise** | **14** | **54 (0.44)** |
  | MLP, relative, chunks of 10 / 30 | 100 clean | 1 / 0 | — |
  | MLP, relative, chunks of 10 | 100 with 1.5° noise | 1 | — |
  | ACT-state, absolute (`act_a1_n30`, ADR-047) | 100 clean | 4 | — |
  | ACT-state, relative | 100 clean | 7 | 9 (0.05) |
  | ACT-state, relative / absolute | 400 with 1.0° noise | not measured (stopped at 45% of training for the session's time; S39/S40) | — |

  The MLP's recipe is `mlp_bc`'s (3 × 256 ReLU, MSE, lr 1e-3, 20,000 steps × batch 256) with
  `chunk_size = n_action_steps = 30`; ACT's is `act_state`'s architecture with lr 1e-4, 8,000 steps × batch 32
  and 30-step chunks. Noise-injected demonstrations cut the MLP's `jitter` failures on the exam from 72 to 14
  and nearly triple its successes at the same data volume; 2.5× more clean data (at the same 20,000 × 256
  sample budget, so fewer passes over each demonstration) reaches 35: the failures were largely covariate shift,
  as P3's lesson predicts. Relative actions remove ACT's jitter (val 4 → 7); the relative MLP runs (on 100
  demonstrations, against absolute runs on 400) fail by `missed_grasp` instead.   Validation on 30 seeds flatters small differences (ACT
  relative: 7/30, then 9/100), so only exam grades set thresholds. Wall times on the shared machine (load
  average 6–12 from parallel runs and other projects) were 58 minutes for the MLP and 72 for ACT; S37 measured
  the same MLP loop (chunks of 1) at 5.4 minutes unloaded, so the 45-minute budget is expected to hold, but the
  new recipe's time is unmeasured until a clean timing record exists (a follow-up).
- Decision:
  - **Demonstrations**: `benchtop demo --noise DEG [--noise-correlation R]` (`benchtop_sim.demo_noise`): the arm
    executes the expert's target plus a stationary AR(1) disturbance per arm joint (σ = DEG, step-to-step
    correlation R, default 0.9; the gripper is never disturbed), drawn from a generator derived from the episode
    seed, while each frame stores the expert's clean target, so the dataset shows how to recover (DART, Laskey
    et al. 2017). The expert replans nothing, so some disturbed episodes fail and are left out as before (1.0°:
    400 kept of 461 tried; 1.5°: 100 of 145). Off by default; a recording without noise has the same settings
    record as before.
  - **Relative actions**: `benchtop_mlp` and a new `benchtop_act` plugin (LeRobot's ACT with the config switch
    LeRobot 0.7's ACT lacks) take `use_relative_actions` and `relative_exclude_joints` (default `["gripper"]`),
    using LeRobot's own `RelativeActionsProcessorStep`/`AbsoluteActionsProcessorStep`
    (`benchtop_core.policies._relative`); they need relative statistics (`lerobot-edit-dataset --operation.type
    recompute_stats --operation.relative_action true --operation.chunk_size N`), and compat already holds a
    chunk's anchor until it is played. `benchtop_act` refuses relative actions with temporal ensembling. Off by
    default: kept as measured tools for P3's lesson and the GPU path, not as the reference.
  - **P3's CPU reference** is the MLP on 400 demonstrations recorded with `--noise 1.0`, 30-step chunks.
  - **P3 thresholds** (`thresholds.json`): CPU Pass, the better of the learner's two CPU policies, Wilson lower
    bound **≥ 0.30** on the 100 exam seeds (39 successes; the reference's 54 give 0.44, margin 0.10); both
    clean-demonstration recipes fail it (400: 0.13; 1,000: 0.26, only 0.04 below). The margin covers exam
    sampling only: each recipe was trained once (seed 1000), the reference was the better of two candidates
    graded on the exam, and training-seed variance is a follow-up to measure before M7's P3 rubric ships. PLAN's ACT-state bars (Pass ≥ 0.60, Distinction ≥ 0.80) move to the
    GPU notebook path with ADR-022's fallback and stay provisional until S39/S40 measure them. On CPU, Merit
    is the MLP vs ACT comparison with intervals and the scaling plot, and Distinction is Merit plus the written
    explanation of the scaling result, with no success bar beyond Pass: judgements, nothing to calibrate.
  - **P7 stays provisional** (parent decision): "fix restores success to within 10 points" is measured with
    the working reference once the clinic cases are recorded with it (S57, or S39/S40's GPU policy).
- Consequences: PLAN §5.3's P3 entry gains the CPU Pass bar and the GPU path for ACT-state; P3's lesson and
  rubric (M7) record noise-injected demonstrations (`--noise 1.0`, 400 episodes) and cite these numbers. The
  scaling experiment (25/50/100 clean demonstrations) is Merit evidence, not a Pass route. New public options
  are additive and off by default; no new dependencies.

## ADR-049 · Grid mat: one 60 mm-zone drawing on every paper, ArUco corners, a dependency-free PDF writer
- Status: Accepted — 2026-12-04 (S60)
- Context: PLAN §9 asks for "a printable A3/Letter grid mat (3×3 zones, SVG + PDF)"; MILESTONES S60 for "A3,
  Letter, A4 tiled with fiducial corners" and a test that verifies the mat's dimensions from the SVG. ADR-046
  fixed the zone ids (`A1`–`C3`, row `A` nearest the robot, column `1` on its left) and the mat id
  `benchtop-grid-3x3-v1`; ADR-045 left PLAN §9's *absolute* calibration check, which uses alignment marks on the
  mat, to this session. The zones only mean the same thing across labs if every print has the same size.
- Decision:
  - **One physical mat on every paper.** The drawing is a 250 × 358 mm canvas in the simulator's base frame
    (`x` forward, `y` to the robot's left): a 3 × 3 grid of 60 mm zones with centres at `x` = 160, 220, 280 mm
    and `y` = +60, 0, −60 mm. All nine centres lie in the pick tasks' workspace (radius 155–290 mm, ±50°);
    `A1`, `A3` and row `B` in its in-distribution region (tests check both against `benchtop_sim`). A 60 mm zone
    holds the 3 cm cube with room to place it; larger zones would push row `C` past the workspace.
  - **Papers.** A3 and US Tabloid hold the canvas on one portrait sheet. US Letter cannot (279 mm tall), so
    "Letter" is a two-sheet print, like A4: two landscape sheets overlapping 12 mm around a seam through row `B`
    (between its crosses and the `A`/`B` line), with a dashed cut line on sheet 1 and `+` registration marks on
    both. A smaller Letter-only mat was rejected: its zones would differ from the A3 mat's under the same id.
    Tabloid is added as the US one-sheet print.
  - **Marks.** A cross at each zone centre and corner ticks of a 30 mm square (the cube's footprint); the front
    edge and front corners of the SO-101's base plate, measured from the simulator's model at table height
    (`x` = 64.6 mm, 111 mm wide; a test reads the mesh); four **ArUco** markers from OpenCV's `DICT_4X4_50`,
    ids 0–3, 24 mm (4 mm cells), one beyond each grid corner, clockwise from far left, so a camera image can be
    matched to the mat (OpenCV comes with LeRobot; the bit patterns are OpenCV's, Apache-2.0, and a test
    regenerates and detects them); two ringed grid intersections `T1` (190, 30) and `T2` (250, −30) mm as touch
    points; a vertical 100 mm ruler on the left edge (clear of the arm's base, whole on sheet 1 of a two-sheet
    print) and 180 mm dimension lines, to verify the print scale in both directions. Printed text is at least
    2.5 mm (about 7 pt) for labels and 2.8 mm (8 pt) for instructions; indentation comes from positions, never
    from spaces (SVG collapses them).
  - **Rendering.** A small drawing model (lines, rectangles, circles, text, groups, clipped views in
    millimetres) rendered to SVG (user unit = 1 mm, `width`/`height` in mm, ids and `data-*` attributes with
    base-frame positions, the docs font stacks unembedded) and to PDF by our own ~250-line writer: vector only,
    the standard Times/Helvetica/Courier fonts in WinAnsi (text anchored at its middle or end must be mono,
    whose widths are exact), Flate streams, `/PrintScaling /None`, no timestamps, so output is byte-for-byte
    reproducible. No new dependency (reportlab, cairo and svglib were not needed for this much drawing).
    Ink is the docs' charcoal, with pure black only for the machine-read markers, on unprinted white.
  - **Files.** `benchtop real mat [--paper a3|tabloid|a4|letter|all] [--out DIR]` writes
    `<mat id>-<paper>.pdf`, one SVG per sheet and `mat.json` (the geometry). Copies live in `hardware/grid-mat/`
    (PLAN §10) and `docs/assets/grid-mat/` (site downloads); a test fails when either drifts from the generator
    (PDF streams are compared inflated, so a different zlib build does not fail it).
  - **The absolute calibration check is not built yet.** Its expected joint angles at `T1`/`T2` and the folded
    rest pose depend on how LeRobot's calibration zero relates to the model's zero, which needs a real arm (D5)
    to establish. The mat carries the marks and publishes their coordinates, so the check can be added later
    without a new mat; it is listed as a follow-up in PROGRESS.md.
- Consequences: real results from any of the four prints are comparable, and `RealEvalLog.protocol.mat` names
  exactly one drawing; changing any printed dimension needs a new mat id (`…-v2`). Two-sheet prints add a
  taping error, bounded by the guide's re-measurement of the 180 mm side across the seam (±1 mm). The mat's
  printed text is limited to WinAnsi characters (a renderer error names the offending character).
## ADR-050 · GPU recipes and notebooks: one platform-aware notebook per recipe, a CPU dry run in CI, fp16 on the T4
- Status: Accepted — 2026-12-04 (S39)
- Context: MILESTONES S39 asks for Kaggle and Colab notebooks for ACT-vision (P4), Diffusion (P5) and SmolVLA
  (P6), sized for a 16 GB T4 without bfloat16, with a CPU dry run in CI, and a re-check of Kaggle's free GPU
  quota. There is no GPU on the build machine and no Kaggle account yet (D2), so nothing here has run on a T4.
- Decision:
  - **Recipes are data in the package** (`benchtop_lab.notebooks.recipes`: `GpuRecipe`, `RECIPES`,
    `plan_run`, `practice_rubric`), so they are typed, tested and the same in a notebook, a terminal and CI.
    A run is four child processes a learner can copy into a terminal: `benchtop demo` (noise-injected
    demonstrations, ADR-048), `lerobot-edit-dataset remove_feature` (drops `observation.environment_state` so a
    vision policy cannot read the object poses), stock `lerobot-train`, and `benchtop grade` on a practice
    rubric (30 `val` seeds, the PLAN's provisional Pass bar, the run's image size).
  - **One notebook per recipe for both services** (`notebooks/p4_act_vision.ipynb`, `p5_diffusion`,
    `p6_smolvla`): Kaggle and Colab are detected from their environment variables (`KAGGLE_KERNEL_RUN_TYPE`,
    `COLAB_RELEASE_TAG`), not shipped as two copies. Sources are percent-format Python
    (`notebooks/src/<name>.py` header + shared `_body.py`), linted by ruff; `tools/notebooks.py build` writes
    the `.ipynb` (no outputs, stable cell ids) and a test keeps them equal. Cells use no IPython syntax, so
    `tools/notebooks.py run` executes the committed notebook cell by cell in one namespace, without adding
    Jupyter to the lock.
  - **Dry run** (`BENCHTOP_DRY_RUN=1`): the same cells on the CPU with one 64-pixel episode, two training steps
    at batch 2 and one graded episode, and download-free policy flags (no ImageNet backbone, an untrained
    SmolVLA of the same architecture). P4 and P5 run in CI's slow integration shard (about 5 and 8 minutes);
    P6 needs LeRobot's `smolvla` extra and SmolVLM2's configuration from the Hub, so it is marked `network` and
    the nightly workflow runs it with the extra installed into a throwaway `uv run --with` environment.
  - **Precision**: `benchtop_core.compat.describe_accelerator` / `choose_precision`: `bf16` from compute
    capability 8.0, `fp16` (LeRobot's accelerate gradient scaler) on older CUDA GPUs such as the T4 (7.5),
    fp32 on the CPU and MPS. fp32 leaves `--accelerator.mixed_precision` out: draccus parses the value as YAML
    and a bare `no` becomes `False`, which LeRobot rejects (found by the dry run).
  - **SmolVLA on a T4**: `lerobot/smolvla_base` stores 447M of its 450M weights in bfloat16 and its config
    builds the language model in bf16 (`load_vlm_weights: true`). The recipe passes
    `--policy.load_vlm_weights=false`, so the model is built in fp32 and all weights come from the checkpoint
    (no second download), and trains with fp16 autocast. Only the action expert trains (LeRobot's default);
    LoRA (`--peft.method_type=LORA --peft.r=16`) is not needed to fit (memory below) and stays a documented
    option. The full-run flags (`--policy.path`, the camera rename, `--policy.empty_cameras=1`) have not run
    yet: the dry run builds a fresh SmolVLA, so S40's first T4 run is their test. Cameras are renamed to the checkpoint's `camera1`/`camera2` (`--rename_map`, also given to
    `benchtop grade`), with `--policy.empty_cameras=1`; LeRobot refuses a rename for a freshly built policy,
    so the dry run keeps the dataset's names.
  - **Does it fit in 16 GB** (`tools/gpu_memory.py`, `baselines/gpu/memory.json`): peak resident memory of the
    real `lerobot-train` (the recipe's flags with only its downloads swapped out, 128-pixel images) for two
    fp32 CPU steps at three batch sizes, a least-squares line extrapolated to the
    recipe's batch, plus 2 bytes per parameter for autocast's fp16 weight copies and 1 GiB for the CUDA context
    and workspaces; it must stay under the T4's usable 15.0 GiB. The notebooks also sample `nvidia-smi` during
    every step and record the peak in `notebook-run.json` (format v1), the measured answer S40 records.
    Estimates: ACT 3.9 GiB at batch 32, Diffusion 8.9 GiB at batch 64 (LeRobot's
    default U-Net, 278M parameters), SmolVLA 13.0 GiB at batch 32 (450M parameters, 100M trained;
    extrapolated from batches 1–4, so the tightest; batch 16 would be about 8.7 GiB).
  - **Kaggle's quota, re-checked 2026-12-04**: Kaggle's docs pages render only with JavaScript and could not be
    read directly; their indexed text says the weekly GPU quota is "30 hours or sometimes higher depending on
    demand and resources", sessions run up to 12 hours, and since the P100's retirement (15 Sep 2026) "T4 x2" is
    the only GPU, with users reporting scarce T4 availability. Colab's FAQ: free notebooks run "for at most 12
    hours", GPU access "is heavily restricted" and limits are not published. Every recipe is sized under PLAN's
    4 h (P4, P5) and 6 h (P6) budgets; times stay provisional until S40.
- Consequences: S40 runs the notebooks on a T4 (if D2 is approved) and turns `notebook-run.json` records into
  P4–P6 thresholds; until then the recipes' step counts, times and Pass bars are provisional. The project ids
  in the practice rubrics (`p4_seeing_is_believing`, `p5_when_averaging_fails`, `p6_language_in_the_loop`)
  are proposals for M7/M8. Notebook links and the install cell's `REF` point at `main` on GitHub (they work
  once the repository is public); pin `REF` to a release tag once releases exist.
  No new dependencies in the lock; the P6 notebook installs `lerobot[smolvla]` (adds `transformers`,
  Apache-2.0, and `num2words`, LGPL-2.1) into the notebook's own environment only, like D10's question for
  the lock.

## ADR-051 · GPU thresholds without a GPU: provisional bars, measurement rubrics, an opt-in exam step and help-wanted drafts
- Status: Accepted — 2026-12-05 (S40)
- Context: MILESTONES S40 says: if D2 (a free Kaggle account for the build) is approved, run the reference
  trainings and record results; otherwise mark the thresholds provisional and open "help wanted: verify on
  GPU" issues. D2 is not approved, and the build machine has no GPU, so no P4–P6 policy (and no GPU
  ACT-state for P3, ADR-048) can be measured here. ADR-047 says no threshold is calibrated without evidence;
  the S39 notebooks grade only 30 practice (`val`) seeds, which cannot set an exam threshold. CLAUDE.md forbids
  agents to post anything, which includes issues on a public repository.
- Decision:
  - **Provisional, PLAN's values, in the table.** `baselines/calibration/thresholds.json` gains
    `p4_seeing_is_believing` (vision ACT nominal lower bound ≥ 0.60; mean lower bound ≥ 0.40 across the
    `lighting`, `camera_pose` and `distractors` suites), `p5_when_averaging_fails` (Diffusion nominal lower
    bound ≥ 0.60; `route_share` min ≥ 0.25 and max ≤ 0.75) and `p6_language_in_the_loop` (SmolVLA nominal lower
    bound ≥ 0.50; worst instruction's success rate ≥ 0.40; wrong-object rate ≤ 0.10), all `provisional`, each
    naming D2 and this ADR as its blocker. Distinction criteria are analyses (ablation, collisions,
    paraphrases), not success bars, and are not in the table.
  - **Two choices PLAN left open**, both provisional with the bars: P4's robustness suites run at
    **severity 2 of 3**, as P1's Merit suites do (ADR-047); P6's "every instruction ≥ 40%" is the **success
    rate** of the worst instruction, not a lower bound (about 25 episodes per colour bound too loosely to grade).
  - **Measurement rubrics, generated.** `benchtop_lab.notebooks.measure` builds one rubric per GPU recipe from
    the recipe (project id, so the project's own exam seeds; task, policy inputs and image size) with 100 exam
    seeds per suite and every Pass and Merit success bar. The committed copies
    (`baselines/calibration/rubrics/p4-exam100.yaml`, `p5-`, `p6-`) are byte-identical to the generator (a
    test), so the `rubric_sha256` of a grade proves which rubric ran. A threshold may name its criterion
    (`rubric: rubrics/p4-exam100.yaml#/grades/pass/0`); `calibration_evidence.py check` fails when the
    criterion's level, comparison or value differs from the table's.
  - **An opt-in exam step in the notebooks.** `MEASURE = True` (or `BENCHTOP_MEASURE=1`) adds section 8: the
    practice grade's command on the measurement rubric (the same policy, device and camera rename), its
    summary in `notebook-run.json` under `exam` (per-suite outcomes, each criterion's observed value, the
    rubric's SHA-256, the exam salt and `official`). Off by default: it grades 100 more episodes (P5, P6) or
    400 (P4), and learners practise on `val`. A failed exam step is reported and the record is still written. CI's dry runs exercise it for P5 and P6 (one episode per suite, which is
    practice and never evidence); P4's four suites would add about six minutes to the slow shard.
  - **Adopting a contributed run.** `calibration_evidence.py adopt notebook-run.json` (`tools/gpu_runs.py`)
    accepts only a full run (not the dry run) trained on CUDA whose exam graded the committed rubric
    officially, on the project's exam salt, every suite at 100 episodes, with the recipe's own commands
    (rebuilt with `plan_run` for the run's folder); a changed recipe (say, a halved batch on a full T4) needs
    `--accept-changes "why"`, kept in the record as `accepted_changes`. It copies the record to
    `baselines/gpu/runs/` and prints the JSON pointers `thresholds.json` can name as evidence. The record is
    self-reported: these checks make it consistent, not proven; the maintainer's review of the issue that
    brought it is the trust step. A threshold then becomes `calibrated` only if the reference
    clears it with the recorded margin (0.10 of lower bound for the Pass and robustness bars, as P3's;
    0.05 for shares and rates); if it misses, the bar is re-set from the measurement in a reviewed change with
    its own ADR (ADR-022's fallback, as ADR-048 did for P3), never by the run itself.
  - **Help wanted, drafted, not posted.** Four issue drafts in `docs/launch/drafts/` (P4, P5, P6 runs and a GPU
    recipe for P3's ACT-state), each with the `gh issue create` command the owner can run after approving, and
    a *GPU reference result* issue form (`.github/ISSUE_TEMPLATE/gpu-result.yml`, label `help wanted`) for
    volunteers to submit `notebook-run.json`. The guide's "Help calibrate the GPU thresholds" explains the steps.
- Supersedes: the expectation in ADR-047, ADR-048 and ADR-050 (and P7's blocker in `thresholds.json`) that
  S39/S40 would measure a policy on a GPU; that measurement now happens whenever D2 is approved or a
  volunteer's run is adopted.
- Consequences: M7/M8's P4–P6 rubrics copy these values and must say they are provisional until a run is
  adopted. **Known risk for S50, S52 and S54**: MILESTONES' "the solution earns Distinction in `benchtop
  grade`" needs a GPU-trained P4–P6 policy, which cannot exist without D2 or an adopted volunteer run. Before
  S50 the owner chooses: approve D2, wait for a volunteer, or accept an ADR that, for GPU projects only,
  replaces that acceptance item with "the solution earns Distinction on the CPU dry-run scale or is
  verified on a GPU later" (recorded in PROGRESS as a decision waiting on the owner). M6 closes with P1, P2 and P3's CPU bar calibrated and the GPU bars provisional with a defined path to
  calibration; D2 or a volunteer's run (any session) can calibrate them without a code change. P3's ACT-state
  bars still need a GPU recipe (`p3_act_state`), left as a follow-up. No new dependencies.

## ADR-052 · Checks-only rubrics for projects that grade no policy (P0), and lessons served from `projects/`
- Status: Accepted — 2026-12-05 (S41)
- Context: PLAN §5.3 grades P0 on three things: `benchtop doctor` passes, a five-episode teleoperation dataset
  of `reach` with a valid schema, and a tour quiz ≥ 80 %. None of them is a policy run. ARCHITECTURE §5.1's
  rubric format required at least one suite and one policy input, so P0's rubric could only be written by
  inventing a policy to grade (the scripted expert, say), which would grade nothing the learner did. PLAN §5.2
  also puts each project's lesson in `projects/pN_<slug>/lesson/`, while the MkDocs site is built from
  `docs/`, and nothing yet carried a lesson onto the site.
- Decision:
  1. **Checks-only rubrics.** `suites` and `policy_inputs` default to empty. A rubric with no suites grades no
     policy: `policy_inputs` and `policies` must then be empty (a validation error names them), and its
     criteria are checks, artifacts and reflections only (a metric criterion already fails as an unknown
     suite). A rubric with suites still needs at least one policy input, so every existing rubric means what
     it meant. `Rubric.grades_policy` tells callers which kind they hold. The published JSON Schema follows;
     the cross-field rule lives in the model.
  2. **Until the checks-only grade flow exists,** `benchtop grade` (single and `--batch`) refuses such a rubric
     with an error that says so and points at the hand-in table (`benchtop_grade.grading.require_policy_rubric`).
     S42 (P0 part b) adds the checker that writes `checks.json` from the hand-in and the grade/report path
     for checks-only rubrics; the rubric's check ids are its contract (`doctor_failures`, `dataset_episodes`,
     `dataset_errors`, `dataset_score`, `quiz_score` in percent).
  3. **P0's bars** (not provisional: none depends on a trained policy): Pass = no required doctor check failed,
     ≥ 5 episodes, no error-level dataset-doctor finding, quiz ≥ 80 %, the doctor report and dataset present.
     Merit adds LeRobot's replay log and a ≥ 60-word reflection on why replay is open loop. Distinction adds a
     100 % quiz, a dataset-doctor score ≥ 90 and a ≥ 150-word reflection tracing one frame through the
     observation–action contract (PLAN §5.2's "stretch result plus a written analysis").
  4. **Lessons on the site.** `tools/docs_hooks.py` adds every file under `projects/<project>/lesson/` to the
     site at `projects/<project>/` (so pages link to `../../concepts/…` as if they lived in `docs/projects/`),
     sets their "edit on GitHub" link to the real file, and refuses a lesson page that would shadow a page in
     `docs/`. A `<!-- benchtop:quiz projects/<project>/quiz.yaml -->` marker renders a project's quiz from its
     YAML, so questions have one source. Learners work in the project folder and write to its `outputs/`,
     which `.gitignore` excludes; project tests live in `projects/<project>/tests/` and join pytest's
     `testpaths` and mypy's `files`.
- Alternatives: grading the scripted expert as P0's "policy" (rejected: it measures nothing the learner did);
  a separate `benchtop p0 check` command outside the grader (rejected: P0 would be the only project without a
  report card); symlinking lesson folders into `docs/` (rejected: symlinks break on Windows checkouts).
- Consequences: no existing rubric, results file or command changes behaviour. The quiz key sits beside the
  quiz in `quiz-key.yaml` (the honour system, as for solutions). No new dependencies.

## ADR-053 · Grading checks-only rubrics: measured checks, results with no policy, and P0's by-hand evidence
- Status: Accepted — 2026-12-05 (S42)
- Context: ADR-052 let P0's rubric have no suites and made `benchtop grade` refuse it until a checker existed.
  P0's checks (doctor failures, episodes, by-hand episodes, dataset errors and score, quiz score, replay steps)
  are facts about files the learner hands in, so a hand-written `checks.json` would be self-reported, and the
  `Results` model required at least one policy. MILESTONES also asks that P0's solution earn Distinction,
  which needs five episodes driven by a person.
- Decision:
  1. **Results with no policy.** `Results.policies` may be empty; then `task_versions` and `comparisons` must
     be empty too (`Results.checks_only`, `Results.primary_suites`). The JSON Schema relaxes `minItems`; every
     existing results file still validates (schema version unchanged). `grade()` grades a rubric with no suites
     from the submission alone (official, `seed_list_sha256` of the empty seed list) and refuses policies,
     `--suites` and `--episodes` (`require_checks_only_options`); `require_policy_rubric` is removed.
  2. **Measured, not reported.** A project may register a *checker* in `benchtop_lab.checkers`
     (`(project folder, hand-in folder) → Measurement`), which reads files only and never runs hand-in code.
     When one exists, `benchtop grade` (and `--batch`, through `grade_batch(measure=...)`) measures the checks,
     prints each value with where it came from, writes them to the run folder's `checks.json`, and ignores the
     hand-in's own `checks.json`. Projects without a checker keep reading `checks.json` (P8's real evaluation
     writes it). P0's checker runs the dataset doctor exactly as `benchtop data check` does with its defaults,
     so the learner sees the same score; a dataset whose recording log names another task counts 0 episodes,
     and by-hand episodes count only when the log lists as many episodes as the dataset holds. Without a
     recording log naming `reach`, no episode counts (only the log says which task they are of).
  3. **Quizzes are a grader concept.** `benchtop_grade.quiz` validates `quiz.yaml` and `quiz-key.yaml`
     (unique ids, the key answers exactly the questions with one of their choices) and scores an answers file;
     a blank, an unknown letter or several letters count as wrong.
  4. **Reflections ignore HTML comments**, so a starter `reflections.md` can carry each prompt as a comment
     without the prompt counting as the answer.
  5. **The report card** of a run with no policy keeps the headline, criteria (with Checks / Files /
     Reflections met), reflections and reproduction sections and drops success, comparisons, robustness,
     stages, failures and the gallery.
  6. **By-hand evidence in CI.** The P0 end-to-end test types the key script into `benchtop teleop` through a
     pseudo-terminal, one key per control step, so the keyboard path is exercised end to end and the log says
     `keyboard`. The lesson's own reference outputs (a key script) earn Merit, and chapter 7 says why. The
     checker cannot tell who pressed the keys: the files it reads are the learner's, so measuring raises the
     cost of misreporting without ruling it out, and P0 stays on the honour system (as the quiz key does).
  7. **Notes in the criteria.** A checker returns, with each value, where it came from or why it has none
     (`MeasuredChecks.notes`, `Submission.check_notes`); a check criterion that is not met quotes it, and one
     that could not be measured reads "not measured: …" instead of pointing at a `checks.json` that is not
     read. With a checker, the submission's own `checks.json` is not read at all (`read_submission(...,
     read_checks_file=False)`), so a leftover or broken one cannot fail the grade.
  8. **Recorded reference outputs.** `projects/<p>/reference/` keeps the outputs a lesson quotes; each quoted
     block is marked `<!-- benchtop:output reference/<file> -->` and tested against its file.
- Alternatives: trusting `checks.json` (rejected: self-reported numbers for a graded project); a P0-only
  command (rejected in ADR-052); a person-recorded reference dataset committed to the repository (rejected:
  binary data that cannot be regenerated, and it would not test the keyboard path).
- Consequences: `benchtop grade p0` works; the grader's public API changes (`require_policy_rubric` removed,
  `Results.policies` may be empty), recorded for other sessions. No new dependencies.

## ADR-054 · P1's rubric, learner contract and recorded lesson evidence
- Status: Accepted — 2026-12-05 (S43)
- Context: PLAN §5.3 grades P1 on FK (< 1 mm on 1,000 configurations), IK (median < 5 mm, ≥ 95 % within
  1 cm on 200 targets), the learner's `pick_lift` expert (lower bound ≥ 0.85 on 100 exam seeds; ≥ 0.70 under
  `object_mass` and `friction` for Merit) and an analysis of failure modes for Distinction. S38 calibrated
  every bar (ADR-047) and found no measured expert that fails the Merit perturbations, leaving "a severity
  that breaks a hand-written expert" to P1's lesson. The lesson (S43) must also name the code the learner
  writes before the starter exists (S44), and quote only numbers from recorded runs.
- Decision:
  1. **Rubric.** `projects/p1_kinematics/rubric.yaml` applies thresholds.json's six calibrated P1 bars
     unchanged: checks `fk_max_error_mm` < 1, `ik_median_error_mm` < 5, `ik_within_1cm` ≥ 0.95 (a share, 0–1),
     suite `nominal` (Pass), suites `mass` and `friction` at severity 2 (Merit), all 100 exam seeds. A test
     keeps the rubric and thresholds.json in step.
  2. **The breaking perturbation is action noise.** Measured on the exam seeds, the built-in open-loop expert
     succeeds 93, 84 and 48 times in 100 under `action_noise` severities 1–3 (missed grasps dominate) and
     100 times under every `latency` severity. The rubric therefore runs a fourth suite, `noise`
     (`action_noise` severity 2), with **no threshold**: it supplies the report card's evidence (funnel,
     categories, failure videos) for the Distinction reflection `failure_modes` (≥ 200 words). A threshold
     would need a measured closed-loop expert; none exists yet, so none is invented.
  3. **Learner contract** (implemented by S44's starter): package `starter/p1/` with `kinematics.fk(q_deg)`
     → TCP position `(3,)` in metres in the arm's base frame and `kinematics.jacobian(q_deg)` → `(3, 5)` in
     metres per radian; `ik.ik(target_m, start_deg, rotation=None)` → five angles in degrees inside the limits
     (best attempt when not converged; an optional 3 × 3 rotation target for the top-down grasp); and
     `expert.PickLiftFSM` (`bind`, `reset`, `act`), graded as `PYTHONPATH=starter uv run benchtop grade
     rubric.yaml -p p1.expert:PickLiftFSM`. Angles cross the interface in degrees (LeRobot units).
  4. **Recorded evidence beside the project.** `projects/p1_kinematics/evidence/` holds `noise-sweep.yaml`
     (the built-in expert's sweep on the exam seeds, kept only to reproduce the recorded run chapter 7
     quotes) and the summaries of the runs the lesson quotes (`tools/calibration_evidence.py summarise`);
     `lesson/code/` holds every program a chapter runs with its recorded output, included into the page
     with snippets; `lesson/figures/` holds SVG figures drawn by `tools/make_figures.py` from the model and
     the evidence. Tests fail when a program's output, a figure or a quoted count drifts from the record.
  5. **Learners tune on validation seeds.** `practice.yaml` at the project root sweeps nominal, action noise
     and latency at severities 1–3 on 30 `val` seeds per suite; its one criterion (nominal rate ≥ 0.92, what
     an exam Pass needs) is labelled a practice target. Lessons never send learners' own experiments to the
     exam seeds.
- Alternatives: a Distinction bar on the `noise` suite (rejected until a closed-loop expert is measured);
  `latency` as the breaking perturbation (rejected: the open-loop expert is unaffected at every severity);
  position-only IK for the expert (rejected: five joints leave the gripper's orientation to chance, and the
  top-down grasp needs it).
- Consequences: PLAN §5.2's project anatomy gains `evidence/` (recorded runs a lesson quotes),
  `lesson/code/` (runnable lesson programs), `lesson/figures/` with its generator in `tools/`, and a
  `practice.yaml` on validation seeds. The `noise` suite adds 100 cheap state-only episodes to every P1
  grade. Lesson code blocks that include a file use the brace fence form (`` ``` { .python title=… } ``),
  because ruff formats Python fences in Markdown and would break the `--8<--` marker. S44 must ship a
  checker whose protocol matches thresholds.json's descriptions (1,000 configurations; 200 targets from the
  home pose) and keep the lesson's commands true.

## ADR-055 · P3's rubric: the better of two policies, a practice suite, and training-seed variance
- Status: Accepted — 2026-12-05 (S47)
- Context: ADR-048 set P3's CPU Pass bar on "the better of the learner's two CPU policies" (MLP-BC and
  ACT-state): a Wilson lower bound ≥ 0.30 on the 100 exam seeds of `pick_place`. ARCHITECTURE §5.1's metric
  criterion measures one named policy, so no rubric could say "the better of two"; the rubric would have had
  to grade only one of the deliverables, or both against the bar. ADR-048 also left two follow-ups "before
  M7's P3 rubric ships": training-seed variance of the reference (each recipe was trained once) and a clean
  timing record of the recipe, which `tools/train_baselines.py` did not have.
- Decision:
  1. **Criteria over several policies.** A metric criterion may name `policies` (two or more of the rubric's
     `policies`) instead of `policy`; each is measured, and `aggregate` (now required with `policies`)
     combines the values: `max` is the better policy, `min` the worse, `mean` their mean. Every listed policy
     must be graded, so handing in only the stronger one leaves the criterion unmet. `policies` takes one
     `suite` and no `group_by` (a `max` over every suite of every policy would be the best single suite, not
     the better policy); the report's threshold sentence is read on the policy the aggregate picks. The report
     draws a `max`/`min` line on each listed policy's row (a mean on none), the text reads "for the better of
     `mlp`, `act`", and the CLI label "(max of mlp, act)". Additive: existing rubrics and results are
     unchanged; `rubric.schema.json` and `results.schema.json` are regenerated. `CriterionRow.threshold` (one
     tuple) became `thresholds` (a tuple of them), internal to the report.
  2. **P3's rubric** (`projects/p3_first_policy/rubric.yaml`): policies `mlp` and `act` from `state` and
     `environment_state`; suites `nominal` (exam, 100) and `practice` (`val`, 30; graded by no criterion, it
     gives learners a sanctioned place to iterate without touching the exam). Pass = the `max` lower bound ≥
     0.30 on `nominal` (thresholds.json `cpu_policy_nominal`, unchanged). Merit = the `comparison` artifact
     (both on the same exam seeds), `outputs/scaling.svg` and `outputs/scaling.json`, checks `scaling_sizes` ≥
     3 and `scaling_predicted` ≥ 3 (written to `checks.json` by S48's scaling script from the grades: sizes
     trained and practice-graded, and those whose prediction was saved before their grade ran), a ≥ 40-word
     `scaling_prediction` reflection and a ≥ 80-word `exam_comparison` reflection. Distinction = a ≥ 200-word
     `scaling_explanation`. ACT-state's GPU bars (0.60/0.80) stay out of the rubric (provisional, ADR-051).
     The exam salt is the project id, so the exam is the one ADR-048 measured.
  3. **The scaling experiment uses noise-injected demonstrations** (25, 50 and 100, recorded with the lesson's
     `--noise 1.0` command, the same seeds in the same order, so each size adds data; 20,000 × 256 samples at
     every size), not clean ones as ADR-048's consequences suggested: it then changes one variable against the
     learner's graded policy, which is its 400-demonstration end point, while chapter 4 already contrasts
     clean and noise-injected data with S38's exam numbers. Practice-graded on the 30 `val` seeds.
  4. **Training recipes and evidence.** `tools/train_baselines.py` gains `mlp_p3` (ADR-048's reference) and
     `act_p3` (`act_state`'s architecture, lr 1e-4, 8,000 × 32, chunks of 30, `ENV` normalised, on the same
     400 demonstrations), a per-recipe default dataset (`Recipe.dataset`/`repo_id`/`episodes`) and `--seed`.
     Both were timed with the tool (`baselines/training/mlp_p3.json`, `act_p3.json`) while three other build
     lanes loaded the machine (load average 13–34): `mlp_p3` 34 minutes on two threads, `act_p3` 47 minutes on
     one (31 CPU minutes), two minutes over the 45-minute budget; the lesson quotes these, labelled as loaded.
     **Training-seed variance** (`baselines/calibration/p3-seeds.json`): the reference recipe trained with
     seeds 2000 and 3000 on a fresh recording of the same 400 demonstrations scores 56/100 (LB 0.46) and
     59/100 (LB 0.49) on the exam, against seed 1000's 54/100 (S38's checkpoint, regraded with P3's rubric:
     identical, 54/100); `thresholds.json` names both as evidence, so the 0.10 margin now holds for three
     training runs, not one. The lesson's dataset, statistics, practice grade and the machine observations it
     quotes are recorded in `p3-lesson.json`.
- Alternatives: grading only the MLP (rejected: the deliverable is two policies, and the better one may be ACT
  on a GPU-less machine with another recipe); a Pass criterion on each policy (rejected: ACT-state's best CPU
  run in S38 scored 9/100 and P3's `act_p3` 26/100 (LB 0.18) in S47's official grade, so it would fail every
  learner, which is what ADR-048 moved away from); a dedicated "best-of" criterion type (rejected: `aggregate`
  over policies reuses the suite/group machinery and also expresses "both must pass" with `min`).
- Consequences: S48 implements the scaling script and the checks it writes; the lesson's numbers come from
  `p3-exam.json`, `p3-tuning.json`, `p3-seeds.json`, `p3-lesson.json` (its own dataset, practice grade and the
  official grade of both policies) and the two training records. The lesson's figures are generated from those
  records by `tools/lesson_figures.py` and inlined with the snippets extension, so they follow the site's
  light and dark themes; a test keeps them in step with the records. No new dependencies.

## ADR-056 · P5's rubric: Diffusion Policy graded, ACT compared, a CPU path from object poses, and mode coverage
- Status: Accepted — 2026-12-08 (S51)
- Context: PLAN §5.3 grades P5 on Diffusion Policy's success (Pass), mode coverage (Merit: both routes used,
  each between 25 % and 75 % of the successful episodes) and a collision-with-obstacle analysis comparing ACT
  and Diffusion Policy (Distinction), and allows "a state-only variant on CPU" for Pass. S40's measurement
  rubric (`baselines/calibration/rubrics/p5-exam100.yaml`, ADR-051) grants `state`, `front` and `wrist` only,
  so a CPU policy reading the object poses could not be graded at all. The grader already measures
  `route_share` (per route, on the successes) and `collision_rate` for `obstacle_place`, but its report card shows
  neither routes nor wall contact for policies or suites that no criterion names.
- Decision:
  1. **Two policies.** `diffusion` is the primary policy and every success and route-share bar names it;
     `act`, trained on the same demonstrations, is graded only for the Distinction `comparison` artifact
     (both on the same exam seeds). The suite, the Pass bar and the two route-share bars are the measurement
     rubric's, so `thresholds.json` stays the single source of the provisional values; a test keeps them in
     step.
  2. **The CPU path.** `policy_inputs` adds `environment_state` to the measured `state, front, wrist`. A
     learner without a GPU trains both policies from the poses on the CPU and is graded by the same rubric, at
     every level, not only Pass: the coin that picks the route is no more visible in the poses than in the
     pictures, so the project's question (does the policy average?) is unchanged, and the Merit and
     Distinction evidence (route shares, wall contact, the comparison) means the same. Both policies must take
     the same path (a comparison of a pose-reading policy with a camera-reading one would compare inputs, not
     policies), and the `collisions` reflection asks which one was taken. The vision path is still the one the provisional bars were sized
     for.
  3. **The collision analysis is a reflection, not a bar.** No measured reference says how much less a
     Diffusion Policy should touch the wall, so Distinction is the comparison artifact plus a ≥ 250-word
     `collisions` reflection that must quote both rates with intervals and Newcombe's difference; Merit adds a
     ≥ 80-word `predictions` reflection written before grading. `collision_rate` stays unthresholded.
  4. **Mode coverage, measured where the learner can see it.** The grade uses the grader's `route_share`
     (point estimate, inclusive band). `projects/p5_when_averaging_fails/mode_coverage.py` reads any P5
     `results.json` and prints, per policy, success with its Wilson interval, successes by route and each
     route's share with its interval, failures by route, the share of episodes touching the wall and the
     Newcombe difference in that share between policies. Its band constant is tested against the rubric and
     its verdict against the grader's `route_shares`. It is a project script, not a grader feature: no other
     project needs it.
  5. **Scripted stand-ins** (`lesson/code/blends.py`): mixes of the left- and right-route experts' commands
     show averaging with nothing learned, and give chapter 3 a practice grade to read without a GPU: `LeftOnly`
     (a collapsed policy) as `diffusion` and `AverageOfTwo` as `act`. The blend sweep and paths in chapter 2
     are recorded in `reference/blends.json` by `tools/p5_lesson_figures.py --measure`.
- Alternatives: a separate CPU rubric granting only `state` and `environment_state` (rejected: two exams for
  one project, and a learner's checkpoints would need regrading to switch); Pass-only grading on the CPU path
  (rejected: the grader cannot tell which path a checkpoint took except by its inputs, and the Merit and
  Distinction questions do not depend on cameras); a `collision_rate` bar (rejected: unmeasured, it would be a
  guess); adding routes and wall contact to every report card (deferred: a report-card change for one task,
  listed in PROGRESS.md's ideas).
- Consequences: S52 builds P5's starter, solution and the notebook's ACT run on this contract (checkpoints at
  `outputs/diffusion/` and `outputs/act/`; reflections `## predictions` and `## collisions`). When a T4
  reference run is adopted (D2), the measurement rubric and this rubric's bars move together; whether the CPU
  path then needs its own bars is decided with that evidence. No new dependencies.

## ADR-057 · P3's scaling experiment: a resumable script, and checks measured from its evidence
- Status: Accepted — 2026-12-08 (S48)
- Context: ADR-055 (decision 2) said P3's scaling checks `scaling_sizes` and `scaling_predicted` would be
  "written to `checks.json` by S48's scaling script". A `checks.json` is a file the learner can edit, and
  ADR-053 already decided, for P0, that a project with a checker has its checks *measured* from the hand-in
  and a `checks.json` in the folder ignored. But `benchtop grade` ran a project's checker only for
  checks-only rubrics (no suites), and P3's rubric grades two policies as well. The experiment itself is three
  recordings, three 34-minute trainings and three practice grades: easy to get subtly wrong by hand (a
  mistyped path, a size graded with `--episodes`, a prediction written after the grade).
- Decision:
  1. **The experiment is a library with a thin starter script.** `benchtop_lab.scaling` (`run_experiment`,
     `ScalingRecord`, `parse_predictions`, `scaling_svg`) runs chapter 7's own commands per size
     (`benchtop demo … --noise 1.0`, `lerobot-train` with chapter 2's recipe, `benchtop grade --suites practice
     --no-videos`), printing each before it runs; `projects/p3_first_policy/starter/scaling.py` is its CLI
     (`--sizes`, `--no-baseline`, `--workers`, `--dry-run`, `--project`). Learners run it rather than write it:
     P3 teaches the experiment, not its plumbing. It refuses to start unless `reflections.md` predicts every
     size, reads each prediction again just before that size's grade and records when, and resumes from
     finished datasets, checkpoints and grades: a size already in the record is kept only while its files
     still bear it out (decision 2), and a grade found on disk with no record entry (typed by hand, or a
     deleted record) is recorded as it is, never run again, so a prediction read after it does not count. A
     folder of the wrong size, an unfinished training run or files that no longer match are refused with the
     command to clear them. It adds the learner's chapter 2 policy as an unpredicted fourth point when
     its dataset is inside the project folder, and rewrites `outputs/scaling.json` and `outputs/scaling.svg`
     after every size. The SVG is standalone (opened on its own, not inside the site), so it carries the
     report card's tokens in light and dark, a log-scale x axis, Wilson intervals, predictions as a second
     shape and line style, and a `<title>`/`<desc>` stating the numbers.
  2. **P3 has a checker** (`benchtop_lab.checkers.p3_first_policy`, registered in `CHECKERS`), and it and the
     script share one judge, `benchtop_lab.scaling.evidence.check_run` (the package is split into `commands`,
     `evidence`, `experiment`, `record` and `plot`). The record only says where to look. A size counts for
     `scaling_sizes` when its practice grade's `results.json` graded that size's checkpoint (resolved path
     and `model.safetensors` SHA-256 both match) for P3, on the rubric's practice suite (task, split, region,
     perturbation, every episode and exactly its seeds), and the checkpoint's `train_config.json` shows
     chapter 2's recipe (`benchtop_mlp`, 20,000 steps of 256: the rubric's "trained" means the lesson's
     training, so a 20-step run earns nothing) on a dataset inside the hand-in whose `meta/info.json` has
     that many episodes. Every file read must resolve inside the hand-in, symbolic links included. It counts for
     `scaling_predicted` when, in addition, its prediction was read before the grade's `results.json` was
     created and still says the same number in `reflections.md` at hand-in. Successes typed into
     `scaling.json`, paths outside the hand-in, another project's or checkpoint's grade, a shortened grade
     and an edited or deleted prediction all count for nothing, with a note saying why.
  3. **`benchtop grade` runs a registered checker for every rubric**, not only checks-only ones, on official
     runs: the hand-in is measured before the episodes run, the values are printed under "Measured from your
     hand-in" and written to the run folder's `checks.json`. A practice run (`--suites`/`--episodes`) counts
     for nothing, so it measures nothing (chapter 3's practice grade does not complain about a scaling
     experiment not yet run). With a checker, a `checks.json` in the hand-in is never read. Projects without
     a checker read `checks.json` as before. This supersedes the `checks.json` wording of ADR-055
     decision 2; the criteria and thresholds are unchanged.
  4. **The reference run is recorded, not re-run, in CI.** The reference checkpoints are too large to commit,
     so `projects/p3_first_policy/reference/` keeps the scaling record and plot, the three practice grades
     and the official grade of the reference MLP and ACT with the solution's reflections (MLP 54/100, ACT
     26/100, Distinction, every criterion met), its terminal output and measured `checks.json`.
     `tests/test_p3_reference.py` re-scores that grade with the current grader and rubric (`verify`'s static
     checks) and re-grades the solution hand-in from it; the slow `tests/test_p3_end_to_end.py` runs the
     experiment's real commands (recording, training for 20 steps, practice grades of all 30 seeds) at 1, 2
     and 3 demonstrations and checks that the checker, told that tiny recipe, counts all three and the hand-in
     earns Distinction with the recorded exam, and that under chapter 2's recipe the same files count for
     nothing.
- Alternatives: the script writing `checks.json` (ADR-055's wording; rejected for the reason ADR-053 gives:
  a learner-editable number is not a measurement); trusting `scaling.json`'s successes (rejected: the same
  file is the learner's to edit, so the counts come from the grades it names); a learner-written script with
  TODOs (rejected: the learning goal is the prediction and the interpretation, and a broken script costs
  hours of CPU); committing tiny checkpoints that reach Distinction (impossible: Pass needs a lower bound of
  0.30 on the exam, which a tiny checkpoint cannot reach).
- Consequences: P3's rubric and thresholds are unchanged (its comment now names the checker). `scaling_predicted`
  shows that predictions preceded their grades in the learner's own files, not that they were written blind;
  chapter 8's instructor note says so. No new dependencies.

## ADR-058 · P2 grading: a state-only quality gate, a named-problem diagnosis, teleoperation for Merit
- Status: Accepted — 2026-12-05 (S45)
- Context: PLAN §5.3 grades P2 on a dataset-doctor score ≥ 90 with zero errors, workspace coverage ≥ 80 % of
  the training region's grid cells and a 3/3 planted-problem diagnosis, and lists two deliverables: a
  100-episode `pick_place` dataset and a "bad" dataset whose three planted problems the learner finds. It does
  not say how coverage is counted, what a diagnosis answer looks like, how the objective "generate datasets
  with the scripted expert and with teleop" is graded, or whether the dataset must be rendered ("about 1 h,
  rendering included"). S38 calibrated the three dataset bars (`thresholds.json`, ADR-047) on the expert's
  state-only demonstrations.
- Decision:
  1. **Checks-only rubric** (ADR-052) with check ids that S46's checker writes to `checks.json`:
     `dataset_episodes`, `doctor_errors`, `doctor_score`, `workspace_coverage` (a fraction 0–1),
     `diagnosis_correct`, `diagnosis_wrong`, `teleop_episodes`, `teleop_errors`, `teleop_score`,
     `teleop_idle_episodes` (episodes D4 names in the teleoperated dataset). The three
     calibrated bars keep `thresholds.json`'s ids, levels, ops and values; a project test keeps them in step.
  2. **Coverage** is S38's measure: the share of the cells of D11's grid (`DoctorConfig().coverage`, 3 × 3)
     over the task's recorded training region (`benchtop_lab.data.workspace.recorded_area`) that hold at least
     one cube start (`benchtop_data.coverage.grid_coverage`). ≥ 0.8 means at least 8 of 9 cells.
  3. **Pass**: ≥ 100 expert episodes, doctor errors 0, score ≥ 90, coverage ≥ 0.8, the doctor report
     (`outputs/pick_place-expert-doctor/doctor-report.json`), and a diagnosis in `outputs/diagnosis.yaml`
     naming all three planted problems and nothing else (`diagnosis_correct` ≥ 3, `diagnosis_wrong` ≤ 0).
     Problems are named by their `benchtop data broken --list` names (not check ids: D2 has two
     problems, `wrong-fps` and `dropped-frames`, and the name says what was done, not where it showed), each
     entry also giving `check` and `episodes` (evidence for the learner, not graded). **Merit** (the
     teleoperation objective): ≥ 10 successful `benchtop teleop` episodes with no doctor errors and a
     ≥ 100-word `consistency` reflection. **Distinction**: the teleoperated dataset scores ≥ 90 **and**
     D4 names none of its episodes (`teleop_idle_episodes` ≤ 0: the trimming objective, met by trimming
     or by recording without pauses; the score alone would pass a pause in every episode at 93), plus a
     ≥ 150-word `costs` reflection on what each planted problem would teach a policy (PLAN §5.2's stretch
     result plus written analysis). None of these bars depends on a trained policy, so none is
     provisional.
  4. **State-only by default.** Both datasets are recorded with `--cameras none`: it matches the calibration
     evidence and P3's CPU path (ADR-048), takes about a minute for 100 expert episodes, and avoids the
     memory that rendering needs (two camera recordings of the reference teleoperation were stopped by the
     out-of-memory killer on a shared 15 GB machine). Cameras and D13–D15 are P4's subject.
  5. **The exam dataset and the checker come with S46** (P2 part b), like P0's: three problems from the
     folder-writable list, chosen so the learner cannot know them in advance. Until then `benchtop grade`
     refuses P2 with ADR-052's message and the lesson says so.
- Alternatives: grading the diagnosis by check id (rejected: ambiguous where one check finds several
  problems, and it reduces the diagnosis to copying the report's check numbers); requiring cameras on the
  100-episode dataset (rejected: over an hour of rendering without a GPU for checks P2 does not teach);
  grading teleoperation at Pass (rejected: Pass should not depend on keyboard dexterity, and the expert
  dataset already meets the PLAN bars).
- Consequences: no grading code or schema changes in S45. S45 adds
  `benchtop_sim.teleop.script.pick_place_key_script` (additive) so the lesson's teleoperation numbers are
  reproducible (`projects/p2_demonstrations/reference/runs.json`, re-recorded by a slow test). S46 must: write
  the checks above by **running the dataset doctor itself** on both datasets (the handed-in
  `doctor-report.json` is evidence only, since a learner can edit it); read each dataset's
  `meta/benchtop/recording.json` and refuse a dataset whose `config.task` is not `pick_place`, whose
  `config.kind` is not `benchtop-demo` (expert) or `benchtop-teleop` (teleoperated), or whose `config.region`
  is not `in_distribution`, so coverage is always measured over the training region; ship the trimming
  function chapter 5 promises (it must keep the recording log, so a trimmed dataset is still gradable);
  generate the exam dataset with at least one problem whose finding's text, not only its check id, identifies
  it (a D2 or D5-style problem), with an annotations file if a planted problem needs one; give the exam
  dataset the same side files whatever is planted (a calibration reference for D17, and object positions with
  an area in every draw if any planted problem needs them, so that D11's running or not names nothing), since
  a file or a check that exists only for one problem gives it away (chapter 7's blind draw does this by giving
  every draw the reference and leaving out `same-place`). (S42 already made checks-only rubrics gradable,
  ADR-053, so P2 needs no change to the grade command.) Known
  limit: `benchtop data broken` is deterministic and open source, so a determined learner can generate every
  triple of problems and match the exam, and the checker must ship its answer key; S46 should let an
  instructor generate private variants (another `--seed` and choice of problems), and the honest-practice
  framing stays the main safeguard.

## ADR-059 · P7's diagnosis sheet, its checker, and a Merit that waits for the deployment harness
- Status: Accepted — 2026-12-09 (S56)
- Context: PLAN §5.3 asks each P7 learner for "a diagnosis (multiple choice + free text) and a fix" for six
  cases, and grades ≥ 5 of 6 correct diagnoses (Pass), fixes that restore the success point estimate to within
  10 points of the clean baseline for ≥ 4 cases (Merit) and a new case contributed as a pull request
  (Distinction). ADR-043 made the answer key a pure function of the seed (`benchtop_lab.clinic.assign`) and left
  the answer format, the checker and the deployment harness to S56/S57. ADR-053 lets a checks-only project
  register a checker that measures its checks from the learner's files. No policy has been trained on the
  clinic's cases (ADR-047 keeps `fix_restores_within` provisional), and no harness grades a policy in a case's
  deployment yet.
- Decision:
  1. **One YAML sheet**, `outputs/diagnoses.yaml` (`benchtop_lab.clinic.diagnosis.DiagnosisSheet` v1, JSON
     Schema `clinic-diagnoses.schema.json`): `seed`, `vision`, and per case label a `diagnosis` (a fault id in
     any letter case, or its option number 1–9; anything else is refused with the options listed), free-text
     `evidence` and `fix`. `benchtop clinic sheet --seed N [--vision] --out …` writes the empty sheet with the
     options in a comment and never overwrites without `--force`. YAML, not JSON, because learners write
     paragraphs in it.
  2. **The P7 checker** (`benchtop_lab.checkers.p7_debugging_clinic`, registered for `p7_debugging_clinic`)
     recomputes the key from the sheet's seed and measures `diagnoses_correct` (multiple choice),
     `diagnoses_explained` (a diagnosis with ≥ 30 words of evidence) and `fixes_described` (≥ 20 words), as
     counts out of 6. It never says which diagnoses are wrong, only how many. (Changing one answer at a time
     and re-grading still reveals whether it was right; like the public code of the key, that is left to the
     honour system.) When the generated cases are in `outputs/cases/`, every `case.json` there must carry the
     sheet's seed and `vision` and be an assigned case (not a clean variant), or nothing is marked: a typo in
     the seed cannot mark the sheet against another learner's key. Grading stays on the honour system
     (ADR-043): the key's code is public.
  3. **The rubric** (`projects/p7_debugging_clinic/rubric.yaml`, checks only): Pass = the sheet, ≥ 5 correct,
     6 explained (the free text PLAN asks for, for every case); Merit = `fixes_restored` ≥ 4, ≥ 4 fixes
     described and a ≥ 150-word `method` reflection; Distinction = `outputs/new-case.patch` (a pull request
     cannot be verified from files; the patch is what it would contain) and a ≥ 200-word `new_case`
     reflection.
  4. **`fixes_restored` has no value until the harness exists.** The checker reports it as unmeasured with the
     reason, so Merit cannot be reached yet; the 10-point bar lives in the harness (`thresholds.json`'s
     provisional `fix_restores_within`). S57 builds the harness (train on a case and its clean variant, deploy
     with `benchtop_lab.clinic.deploy`, compare point estimates) and gives this check its value.
  5. **The vision case's diagnosis counts like the others.** ADR-043 noted it is evident (the only filmed case)
     and suggested crediting its fix rather than its diagnosis; PLAN's bar is "≥ 5 of 6 correct diagnoses" for
     every learner, and the vision case is optional, so it is marked like any case and its credit that matters
     is Merit's fix.
  6. **The lesson's worked example is seed 0.** Its six faults are diagnosed in the chapters from recorded runs
     (`reference/`, each quoted block checked line by line against its record); learners are told to use
     their instructor's seed or any seed but 0. `lesson/code/probes.py` measures what the doctor does not
     (frames and seconds per episode, peak joint speed, wide grasps, tracker travel); on seed 0 each
     doctor-silent fault stands out on one probe (wrong fps: 130 frames and 172°/s against 260 and 85–91°/s;
     mixed strategies: 40 % wide grasps against 2–6 %, all on odd-numbered episodes; leader in view: 218 mm
     of tracker travel against 0). The probes come complete (learners run and extend them); the worked sheet
     gives every diagnosis a second observation, as the lesson asks.
  7. **Contributed faults are opt-in** (`Fault.assigned`, default `True`). `assign` ranks every drawn fault by
     a hash of the seed, so a tenth fault in the draw would change most seeds' six cases and answer keys,
     including the contributor's own. A contributed fault (P7's Distinction) is added with `assigned=False`;
     a release that adds one to the draw does so on purpose and says so. The golden assignments are unchanged.
- Alternatives: JSON answers like P0's quiz (rejected: free text in JSON strings is error-prone to write by
  hand); reporting which diagnoses are wrong (rejected: it turns every grade into an answer key, where today a
  learner would have to probe deliberately, one answer per re-grade); requiring only 5
  explanations (rejected: PLAN asks for the free text for each case); a placeholder `fixes_restored` read from
  a learner-written number (rejected: it would grade a claim, not a measurement); refusing seed 0 in the
  checker (rejected: the honour system already applies, and the worked example must grade to show the report).
- Consequences: P7's Pass is gradable now; Merit waits for S57's harness, and Distinction for Merit. Learners'
  sheets stay valid when the harness lands (it adds a value, not a field). No new dependencies.

## ADR-060 · P6: held-out wording suites, per-colour grouping and the per-instruction confusion matrix
- Status: Accepted — 2026-12-08 (S53)
- Context: PLAN §5.3 grades P6 on "every instruction's success rate ≥ 40 %" and a "wrong-object rate ≤ 10 %"
  (Merit), with a "held-out paraphrased instructions analysis" (Distinction), and asks for a per-instruction
  confusion matrix ("which cube was moved for which instruction"). The grader could group a suite by the exact
  instruction text only: `sort` words each colour four ways, so "every instruction" meant 16 groups of about
  six exam episodes, and S40's measurement rubric used that grouping. A suite could not choose `sort`'s
  `held_out` paraphrases (`SortTask(instructions=...)`, S15), and `results.json` did not record which cube an
  instruction named or which cubes ended in the box, so no confusion matrix could be drawn from it.
- Decision:
  1. **Recorded per episode** (additive, optional, so older `results.json` files still load):
     `EpisodeRecord.named_object` (the colour word the instruction names, from the instruction) and
     `EpisodeMetrics.objects_in_box` (the cubes in the box when the episode ended, from `sort`'s
     `<colour>_in_box` metrics; a cube listed twice is refused).
  2. **`group_by: named_object`** groups a suite by the cube named, however it was worded: P6's Merit bar is
     the `min` success *rate* over the four colours (about 25 exam episodes each, too few for a lower bound,
     as ADR-051 already noted). `group_by: instruction` keeps its meaning (exact text). The S40 measurement
     rubric `p6-exam100.yaml` (and `benchtop_lab.notebooks.measure`, which generates it for the notebook's
     opt-in exam step) moves to `named_object`; its thresholds are unchanged and still provisional.
  3. **`instructions: train | held_out`** on a suite (and on `RunPlan`/`SuiteResult`), `sort` only, builds
     the task with that wording set. A `held_out` suite with the same split and count replays the same scenes
     and named cubes (they depend only on the seed), so the wording is the only change. The report card's
     robustness section lists such a suite against its `nominal` twin as a "held-out wording" change with a
     Newcombe interval, like a perturbation.
  4. **`benchtop_grade.confusion.confusion_matrix(episodes)`**: rows the named cube, columns each cube in the
     box at the end plus *box empty*; an episode with two cubes in the box counts in both columns. The report
     card (HTML and Markdown) gains a *Per-instruction confusion* section, one table per `sort` suite and
     policy, the named cell marked by weight, tint and visually hidden text, not colour alone. The matrix
     counts the box at the end; the `wrong_object_rate` bar counts any wrong entry during the episode, and
     the lesson says so.
  5. **P6's rubrics.** `rubric.yaml`: one policy `smolvla` reading `state`, `front`, `wrist` and `language`;
     suites `nominal` and `held_out` on 100 exam seeds each; Pass and Merit bars on `nominal` only (the S40
     values, PROVISIONAL, ADR-051) plus an 80-word `predictions` and a 100-word `architecture` reflection
     (what the fine-tune trained and froze, why it is expected to beat training from scratch, what LoRA
     would change: the lesson's VLA, fine-tuning and LoRA objectives are graded there); Distinction a
     250-word `paraphrases` reflection comparing the two confusion matrices. `practice.yaml` repeats both suites on 30
     `val` seeds. `warmup.yaml` grades three scripted *listeners* (`listeners.py`: the `sort` expert acting on
     a mis-heard instruction: deaf, swapped, parrot) and the expert on 40 `val` seeds from object poses, so
     chapter 1 shows each failure shape on any laptop before any training.
  6. **Recorded evidence.** The warm-up's numbers and figure come from `reference/warmup.json` (kept from a
     real run by `tools/p6_lesson_figures.py --record`), the SmolVLA and LoRA figures from
     `smolvla_parts.py` (LeRobot 0.7's `SmolVLAConfig` and `PeftConfig` defaults; nothing downloaded) and
     S39's `baselines/gpu/memory.json`; slow tests rerun the scripts and a sample of the warm-up. Nothing in
     the lesson claims a measured SmolVLA success rate: none exists until a T4 run is adopted (D2). Like
     P4's `act_size.py`, `smolvla_parts.py` is a learner-facing project script that imports `lerobot` to
     read its configuration classes; the LeRobot boundary (ADR-007) binds the `benchtop_*` packages, which
     import-linter checks, not the scripts under `projects/`.
  7. **Grading SmolVLA.** The official grade runs in the P6 notebook on the GPU (a cell in chapter 6 grades
     the trained checkpoint from the notebook's clone and copies the report card into the run folder);
     grading locally needs LeRobot's `smolvla` extra and a first load from the Hugging Face Hub, which the
     lesson documents rather than adding the extra to the workspace.
  8. **`--verify` compares the instruction and the cubes in the box** (extends ADR-036 §7). On the platform
     that recorded the run, a re-run must also match the recorded `instruction` and `metrics.objects_in_box`
     (skipped when the record has none, so older files still verify), because the box contents decide the
     confusion matrix. On another platform the instruction is compared as well as success, and only
     re-runs that differ in success alone use the flip budget: the instruction is drawn from the seed, not
     from contact physics, so a different instruction means a different exam (another wording set or a
     changed task) and is always a mismatch.
- Consequences: `results.schema.json` and `rubric.schema.json` are regenerated. LoRA is taught, not used by
  the recipe: the grader still refuses a PEFT adapter (S39), and the lesson says to hand in a full checkpoint.
  S54 builds P6's starter, solution and notebook changes on these rubrics; a reference T4 run adopted with
  `tools/calibration_evidence.py adopt` replaces the provisional bars. No new dependencies.

## ADR-061 · P1's kinematics checker runs the learner's code; the starter ships its own tests
- Status: Accepted — 2026-12-05 (S44)
- Context: ADR-054 left S44 a checker that writes `checks.json` with `fk_max_error_mm`, `ik_median_error_mm`
  and `ik_within_1cm`. These are properties of the learner's functions, so they can only be measured by
  calling them. ADR-053's `benchtop_lab.checkers.CHECKERS` holds file-reading checkers for checks-only
  rubrics and promises never to run hand-in code; P1's rubric grades a policy, so `benchtop grade` reads the
  hand-in's `checks.json` and never consults `CHECKERS`. The lesson also promises the starter's own tests
  (chapter 3), which fail on the unfinished starter by design.
- Decision:
  1. **The checker is `benchtop_lab.checkers.p1_kinematics`** (the measurement, pure) with its command line
     in `benchtop_lab.checkers.p1_cli`, typed and unit-tested like the package, run by learners as
     `uv run python tools/check_kinematics.py` from the project folder (a three-line script). It is not
     registered in `CHECKERS`. It imports `p1.kinematics.fk` and `p1.ik.ik` from `--package-dir` (default
     the project's `starter/`, whatever the working directory), so no `PYTHONPATH` is needed, prints the
     measurement and the three Pass bars with the grade's own criterion evaluation, and writes `checks.json`
     (default the project's). The file is always rewritten: empty, with exit 1, when the package does not
     load or nothing could be measured, so a stale value never survives. Its next-step commands repeat the
     options the learner used and are printed unwrapped so they can be copied.
  2. **Protocol = the calibration's** (`tools/calibrate_kinematics.py`): the same 1,000 configurations
     (seed 38) and 200 targets (seed 39) from the home pose. A test proves the arrays are identical and
     that Benchtop Lab's reference solvers reproduce the calibration record through the checker.
  3. **Measured, not trusted.** Every IK answer is scored with MuJoCo's forward kinematics, never the
     learner's; an answer that raises, is not five finite angles or leaves the joint limits (1e-6° slack) is a
     miss; the median has no value when half or more are misses. Learner code gets copies of its inputs.
     The checker runs the learner's code, as grading already runs the learner's expert: it is for a learner's
     own work and for an instructor re-measuring a hand-in, not for untrusted batch grading.
  4. **The starter's tests live in `starter/tests/`** and import `p1` through a conftest (from `starter/`,
     or `P1_PACKAGE_DIR`). `projects/p1_kinematics/conftest.py` keeps them out of the repository's run unless
     a command-line path points into them; `tests/test_p1_starter.py` runs them on the solution in a
     subprocess, checks that the starter and solution share one public interface, and that each numbered
     TODO (1–6) names its chapter.
  5. **The solution is a complete hand-in** (`solution/p1/`, `checks.json`, `reflections.md`), and
     `reference/` records its checker output, practice run and official Distinction grade (`results.json`);
     a slow test re-runs a sample of those episodes with `--verify`. Every number in the model failure
     analysis comes from a committed record: `tools/failure_evidence.py` replays each failed `noise` episode
     outside the grader (float32 actions, as graded), and a test checks that each replay ends at the graded
     stage and step and that the analysis quotes `reference/failure-evidence.txt`.
  6. **The grader's printed `Verify:` hint works for code policies.** `--verify` and `--batch` never run
     Python code that only a results file or a submission names (unchanged), so the hint after grading a
     `module:object` policy now repeats its `-p` option and the `PYTHONPATH` it was imported from
     (`benchtop_grade.policy_spec.is_code`, additive), and the refusal names both ways forward instead of
     only `--batch`.
- Alternatives: registering P1 in `CHECKERS` (rejected: it would break that registry's never-runs-code
  promise and has no effect on a policy rubric); a `benchtop` subcommand (rejected: one project's tool
  does not belong in the CLI's surface); trusting the learner's `fk()` to score their `ik()` (rejected: a
  consistent pair of bugs would pass).
- Consequences: projects whose checks are properties of learner code (P5's mode coverage, P6's confusion
  matrix) can follow this pattern: a module in `benchtop_lab.checkers`, a thin `tools/` script, learner
  tests ignored by a project conftest. Chapter 7's instructor commands now include `-p p1.expert:PickLiftFSM`
  for `--verify` (without it the callable expert cannot be re-run) and re-running the checker.

## ADR-062 · P2's exam: problems drawn from a seed, one named only by its finding's text
- Status: Accepted — 2026-12-11 (S46)
- Context: ADR-058 asks S46 for an exam dataset with three planted problems the learner cannot know in
  advance, the same side files whatever is planted, at least one problem "whose finding's text, not only its
  check id, identifies it (a D2 or D5-style problem)", an answer key the checker can use, and private
  variants for instructors. Two facts constrain it: D2's two problems cannot be in a three-problem folder
  (`wrong-fps` must be planted alone, ADR-041's `ALONE`; `dropped-frames` exists in memory only), and among
  the problems that can, each is found by its own check.
- Decision:
  1. **The answer key is a seed.** `projects/p2_demonstrations/exam.yaml` holds only `seed:`; the problems
     are drawn from it by `benchtop_lab.checkers.p2_exam` (one `numpy` generator from `[seed, 46]`) out of
     the folder-writable problems that combine with others. The checker draws them again to grade
     `outputs/diagnosis.yaml`, so no file names them. `python -m benchtop_lab.checkers.p2_exam [--seed N]`
     writes the dataset (20 episodes, state-only); an instructor's private exam is another seed.
  2. **The text requirement** is met as far as the folder problems allow, with D4 and D5, the checks among
     the exam's that report several kinds of fault (D4: idle starts, idle ends, an arm that never moves;
     D5: out of range, wrong units, the gripper the wrong way round): every exam holds `idle-start` or
     `flipped-gripper` (they cannot be planted together), whose finding's title confirms which fault it
     is. Within the pool each check still maps to one name in `--list`, so the title confirms rather than
     decides; a truly ambiguous check id (D2) cannot be planted with two others. The lesson does not say
     that one of the two is always present (that would narrow the answer).
  3. **The same side files in every draw**: object positions with their area (D11) and a calibration
     reference (D17), via `broken_dataset(..., needs=("positions", "reference"))`. Unlike chapter 7's blind
     draw, `same-place` can therefore be in the exam.
  4. **A draw is kept only if the doctor finds exactly the planted problems**, one per check and nothing
     else; otherwise the next draw from the same generator is taken. Tests check this for several seeds.
  5. **The report card never names a wrongly named problem**: `diagnosis_wrong`'s detail gives the count,
     and lists only entries that are not problem names at all (check ids, typos), since listing every
     problem and reading back the wrong ones would reveal the key in one grade. An instructor's private
     exam is graded from a project copy whose `exam.yaml` holds its seed (chapter 7 says how).
  6. **A reference diagnosis as a script** (`solution/diagnose.py`), which names problems from a report's
     findings by check and title cue, instead of a `diagnosis.yaml` in `solution/`: it shows the reasoning
     and works on any seed (tested on seven).
- Alternatives: hashing the answer key (rejected: 18 names are brute-forced instantly, and the seed already
  keeps it out of plain sight); committing the exam dataset (rejected: generated data in git, and a private
  variant would need another commit); planting a D2 problem (impossible with three folder problems, see
  Context); requiring a particular problem in every exam (rejected: a fixed member gives it away).
- Consequences: the key depends on the doctor's verdicts at draw time (a draw is kept only if the doctor
  finds it whole), so the exam and its grading must use the same Benchtop Lab version; a test pins the
  project seed's problems, and the written exam's files are checked to name none of them (its source label
  is neutral). Repeated grading can probe the key one name at a time; that, too, is left to the honour
  system. The code is open, so a learner can draw the answer, and `solution/` names it; ADR-058's
  honest-practice framing stays the safeguard, and the lesson says so. Changing the draw (the pool, the
  stream or `broken_dataset`) changes every seed's exam; a test pins the project seed's problems through the
  reference reflections. No new dependencies.

## ADR-063 · P8's rubric: real evidence, a checker that measures the files, and a sim twin for Distinction
- Status: Accepted — 2026-12-11 (S61)
- Context: PLAN §5.3 grades P8 "semi-automatic, self-reported with video evidence": calibration offsets < 3° on
  all joints, the dataset doctor passes, a real success lower bound ≥ 40% on 20 trials on the grid mat (Pass), a
  success map across the nine zones (Merit) and a sim-versus-real comparison (Distinction). S58–S60 built the
  evidence tools (`benchtop real calib-check`, `benchtop real eval --checks`, the grid mat); S62 builds P8's
  grading flow. No SO-101 is available to the build (D5), and `lerobot-record`, `lerobot-rollout` and
  `lerobot-train` cannot run on the build machine. PLAN §10 names the folder `p8_real_capstone`, but
  `benchtop real eval`'s help and the S59 contract test already say `p8_real_arm`.
- Decision:
  1. **Folder `projects/p8_real_arm/`**, matching the CLI's own example; PLAN §10's name is superseded.
  2. **Checks only** (ADR-052): the grader cannot run a real arm, so the rubric has no suites. The eight `real_*`
     checks are `benchtop_real.evaluation.CHECK_IDS`, same ids and descriptions (a test keeps them in step),
     written by `benchtop real eval --checks checks.json`. `calib_passed`, `calib_max_offset_deg`,
     `dataset_episodes` and `doctor_errors` are measured from the hand-in's files by P8's checker (S62, ADR-053
     registry). Until it ships they are absent, so their criteria are not met (fail-safe; a test checks it).
  3. **Pass**: the calibration report of the real arms with every joint passing (arm joints < 3°, the gripper
     < 5 points, the calib-check defaults; a rehearsal does not count) and the largest arm-joint offset < 3.0°;
     a real dataset of ≥ 50 episodes (PLAN gives no number: six per zone, about what LeRobot's real-robot guide
     records) with no doctor *error* ("passes" = `--fail-on error`, the doctor's default); a complete
     evaluation of ≥ 20 trials with lower bound ≥ 0.40; a video file for ≥ 20 trials (PLAN's "with video").
     **Merit**: the zone heatmap, all nine zones tested and a ≥ 150-word `zones` reflection. **Distinction**:
     the sim-twin dataset (the leader driving the simulator), the same recipe trained on it and graded with P4's
     rubric on its `nominal` suite (`outputs/sim-grade/results.json`), and a ≥ 250-word `sim_vs_real`
     reflection.
  4. **One recipe for both policies**: P4's ACT policy flags (50-step chunks, image augmentation) with LeRobot's
     default batch 8 × 100k steps, because 640 × 480 real images need about 19× the memory per sample of P4's
     128 × 128 and P4's batch of 32 may not fit a T4.
  5. **The lesson** runs every predict → run → explain experiment on something that needs no arm (calib-check
     `--rehearse`, `benchtop teleop`'s printed commands, a planted-problem dataset, a practice grade, the
     Wilson table, `lerobot-rollout --help`) and marks every command that needs an arm or a GPU; tests re-run
     the cheap ones and compare. Deployment uses `lerobot-rollout --strategy.type=base --duration=60`, one run
     per trial, speed-limited with `--robot.max_relative_target=3` for the first trial.
- Consequences: every P8 bar is provisional until measured on a real arm (D5); they are not in
  `baselines/calibration/thresholds.json`, which holds bars backed by reference runs. S62 registers the checker
  (it must also confirm that the calibration report's follower is the arm in `real-eval.json`, by id and
  calibration SHA-256, and read `real-eval.json` itself rather than trust `checks.json`; refuse calibration
  reports whose thresholds are looser than the defaults; accept as `sim_grade` only a `benchtop grade` result of
  P4's rubric with the full `nominal` suite for a checkpoint `act_vision`, not the scripted `expert` or a run
  cut short by `--episodes`; and consider `real_videos == real_trials` for runs longer than 20), writes the
  starter and solution, and reviews M9. Merit's `real_zones_tested >= 9` is met by every complete default
  plan: by design the map is the deliverable and the `zones` reflection is the work, as PLAN's "success map"
  asks. S61 also corrected the calib-check report's recalibration advice (LeRobot's 0° is the middle of the
  swept range, so sweep to both stops). `/projects/*/envhub/` is git-ignored for the twin's export. No new dependencies.

## ADR-064 · P5's notebook trains both policies and hands them in as one bundle; a starter on one number
- Status: Accepted — 2026-12-09 (S52)
- Context: ADR-056 grades P5 on two policies, `diffusion` and `act`, trained on the same demonstrations and
  read from `outputs/diffusion/` and `outputs/act/`. S39's notebook (ADR-050) trained Diffusion Policy only,
  so S51's chapter 5 had learners add a hand-written cell for ACT (with `{plan.root}` and `{sys.executable}`)
  and another to zip the checkpoints: error-prone, untested, and the ACT command could drift from P4's
  recipe. P5 has no code for a learner to write beyond running the recipes, yet MILESTONES asks for starter
  code with TODOs.
- Decision:
  1. **A comparison in the recipe.** The recipes move to `benchtop_lab.notebooks.catalog` (re-exported by
     `recipes`). `GpuRecipe` gains `comparison: Comparison | None` (a second policy trained on the same
     training set, seed, device and precision; its own flags, steps, batch, job name and download-free
     dry-run flags) and `hand_in: str` (the rubric's id for the primary checkpoint). P5's is P4's ACT recipe
     unchanged (a test keeps them equal) with `hand_in="diffusion"`. `plan_run(..., compare=True)` adds the
     step `train-act` **last**, after the practice grade (`RunPlan.compare`, `compare_checkpoint`,
     `compare_step`), so the record times it and the printed plan shows it. P4 and P6 recipes are unchanged.
  2. **ACT trains last, in P5's own section.** `tools/notebooks.py` appends a notebook's
     `notebooks/src/<name>_after.py` after the shared body; P5's adds section 10, which trains ACT only after
     Diffusion Policy has been trained, graded, recorded and bundled, then rewrites the record and the
     bundle. A failed ACT run is reported and changes nothing already saved. The switch is the header's
     `COMPARE` (P5 only, default on, `BENCHTOP_COMPARE`); the body reads it with `globals().get`. Distinction's
     ACT run needs Kaggle (a saved version, *Save & Run All*, up to 12 hours) or the CPU path; on Colab,
     `COMPARE = False` aims for Pass and Merit. `tools/gpu_runs.py` checks the `train-act` command when a
     record has one.
  3. **A hand-in bundle.** With `hand_in`, section 9 writes `checkpoints.zip` (`bundle_checkpoints(plan,
     comparison=False)`) and section 10 rewrites it with the comparison: one top-level folder per rubric
     policy id holding its `pretrained_model/` files, weights stored uncompressed, written to `.partial`
     and renamed (removed on any failure); a missing checkpoint is refused with the step to take.
     `uv run python -m zipfile -e checkpoints.zip outputs/` from the project folder is the whole hand-in
     step. The Colab record zip leaves every `checkpoints/` folder and the bundle out.
  4. **The P5 end-to-end test owns P5's dry run.** `projects/p5_when_averaging_fails/tests/test_p5_end_to_end.py`
     (slow) runs the notebook's dry run with the exam step, unzips the bundle into a fresh project folder with
     the solution's reflections and runs chapter 6's `benchtop grade .` (one episode per policy, unofficial, the
     project's rubric with only `image_size` set to the dry run's 64 × 64, as the notebook's dry-run rubrics are):
     the comparison artifact and both reflections must be met and the success bar measured. The generic
     dry-run test in `tests/` keeps P4 only, which moves about eight minutes from the integration CI shard to
     the packages shard.
  5. **Starter: denoising by hand.** `starter/denoise_by_hand.py` reduces each demonstration to one number
     (the side the cube passes the wall) and leaves four TODOs (the regression answer, `add_noise`, the ideal
     denoiser for a finite dataset, one DDIM step) on LeRobot's `squaredcos_cap_v2` schedule; the finished
     version in `solution/` prints chapter 4's recorded output (one step: all samples in the wall; ten steps:
     45.5 % left, 54.4 % right, 0.1 % wall from an 89/111 split). Its steps run noisiest first ("trailing"
     spacing); LeRobot's DDIM uses "leading" spacing and clips, which the script and chapter 4 say. Its behaviour tests run against either
     folder (`P5_CHECK=starter`). The solution's reflections are model answers written for the graded run
     that exists, chapter 3's stand-ins, and say so.
- Alternatives: training ACT in the body's section 6 right after Diffusion Policy (rejected in review: a
  failed or cut-off ACT run would lose Diffusion Policy's grade, record and bundle); an ACT-only mode for a
  second Colab session (rejected: the session has lost the training set, so it would re-record and
  re-strip; Kaggle runs both); practice-grading ACT in the notebook as well (rejected: 30 more
  episodes for a number the exam measures anyway); a starter that wraps the training commands in a script
  with TODOs (rejected: the TODOs would be flags to copy, not ideas to implement).
  6. **What "the solution earns Distinction" means for P5 (D11, owner decision via the parent,
     2026-12-11, answer to Q1209130148).** No GPU is available to the build and no trained P5 pair exists.
     P5 counts as done when it ships (a) a CPU-trained baseline pair: a real CPU training run on ADR-056's
     pose path, its checkpoints and grade recorded in `projects/p5_when_averaging_fails/reference/`; (b) the
     GPU recipe documented and tested (this ADR's notebook, the T4 settings, commands and expected time in
     chapter 5 and the GPU notebooks guide; the end-to-end test runs it at dry-run size); and (c) an honest
     note in the README, chapter 5 and PROGRESS.md that the GPU training run was not done and that Distinction
     is judged on the CPU baseline only, reported as met or not met as measured. S52 ships (b) and (c); the
     CPU run (estimated at four to six hours of the shared build machine) did not fit the session and is the
     P5 follow-up S52x, after which P5 is marked done. Distinction is never claimed for an unmet bar.
- Alternatives (D11): holding S52 until a T4 run is adopted (rejected by the owner: P5's code and lesson
  would wait on hardware the build does not have).
- Consequences: P4 (S50) and P6 (S54) can opt into a bundle by setting `hand_in`. Until S52x records the CPU
  baseline, the end-to-end test proves the hand-in path, not the bars, and P5's reference has no graded
  trained pair. No new dependencies.

## ADR-065 · P8's checker: every number from the files, the evaluated arm is the checked one, one video per trial
- Status: Accepted — 2026-12-12 (S62)
- Context: ADR-063 left P8's grading flow to S62: register a checker that measures `calib_passed`,
  `calib_max_offset_deg`, `dataset_episodes` and `doctor_errors`; read `real-eval.json` itself rather than trust
  `checks.json`; confirm that the calibration check's follower is the evaluated arm; refuse calibration reports
  with looser thresholds; accept as `sim_grade` only P4's full `nominal` grade of a checkpoint; consider one video
  per trial. Artifact criteria only test that a file exists, so the last three need checks of their own. P8 is
  "semi-automatic, self-reported with video evidence" (PLAN §5.3): no grader can run the arm.
- Decision:
  1. **`benchtop_lab.checkers.p8_real_arm`**, registered as `CHECKERS["p8_real_arm"]` (ADR-053), measures all
     fifteen checks from the hand-in's files and nothing from `checks.json` (ignored, as for every project with
     a checker). It reads files only and runs nothing, so it is safe on untrusted hand-ins: every input must
     resolve (symlinks followed) inside the hand-in, so one submission of a `--batch` cannot use another's
     files; the four JSON files (calibration report, evaluation log, doctor report, sim grade) are read up to
     64 MB each; any path that cannot be resolved counts as missing; and no note carries the hand-in's
     absolute path. It lives in three modules (`p8_real_arm`, `p8_dataset`, `p8_sim_grade`) plus `_p8_files`.
  2. **Calibration**: the report is re-validated by `CalibCheckReport` (every statistic must follow from its
     poses). `calib_passed` judges each joint at the *default* thresholds (3°, 5 points), whatever the report
     ran with: stricter thresholds change nothing, looser ones and rehearsals score 0. `calib_max_offset_deg` is
     the largest `max_abs_offset` of the five arm joints (none for a rehearsal).
  3. **New Pass check `calib_matches_eval`** (≥ 1): the log's `robot.id` and `robot.calibration_sha256` equal the
     report's follower's; a log without a hash (started with `--robot-id`) scores 0. A recalibration between
     check and evaluation is therefore caught.
  4. **Real dataset**: `dataset_episodes` and the doctor's errors come from running the doctor here with
     `benchtop data check`'s defaults (no video decoding); because the camera checks (D13–D15) need `--video`,
     `doctor_errors` is the larger of that count and the handed-in `doctor-report.json`'s, which must describe
     the same number of episodes and frames (else unmeasured: the dataset changed after the report), use the
     doctor's default thresholds (no `--config`) and, when the dataset has cameras, have run D13–D15. A
     dataset whose Benchtop recording log names a simulator recorder (`benchtop-demo`, `benchtop-teleop`) is
     refused as not real; deleting that log defeats this, which is accepted under self-reporting. The checker
     does not yet require a `front` camera in the real dataset (Benchtop's dataset writer cannot produce a
     filmed test fixture); a dataset without one cannot train P4's recipe anyway (follow-up).
  5. **Evaluation**: the eight `real_*` values are `benchtop_real.evaluation.check_values` of the log loaded with
     `RealEvalLog` validation (plan and summary re-checked, as `load_log` does), except `real_videos`, which
     counts a video only when it resolves (symlinks followed) to a file inside the hand-in of at least 1 KB that
     starts like a video container (MP4/MOV `ftyp`, Matroska/WebM, AVI) and that no earlier trial named. **New Pass check
     `unfilmed_trials`** (≤ 0): every trial needs its own video, so a run longer than 20 trials cannot leave
     some unfilmed (ADR-063's "consider `real_videos == real_trials`").
  6. **New Distinction check `sim_grade_nominal`** (≥ 1): `outputs/sim-grade/results.json` validates as
     `Results`, grades `p4_seeing_is_believing`, and its `act_vision` policy is a `lerobot_checkpoint` with its
     weights' SHA-256 (not `ref: expert`) and an unperturbed `exam` suite `nominal` of all 100 episodes
     (`NOMINAL_EPISODES`, kept in step with P4's rubric by a test); and the grader's own file checks
     (`benchtop_grade.verify.static_findings` against P4's rubric) find no `mismatch`: the exam seeds of P4's
     salt, the seed-list hash and the recorded criteria. `official` is not required: grading only
     `--suites nominal` is a non-official run by design, and it is the run chapter 4 asks for. Which data the
     checkpoint learnt from cannot be read from the file: an instructor confirms it, and the weights, with
     `benchtop grade --verify` and the checkpoint.
  7. **Starter and solution**: P8 has no code to write, so the starter is `starter/reflections.md` (the two
     questions as a template) and the solution a model answer about the synthetic example hand-in the tests
     build (`tests/plugins/p8_hand_ins.py`), its numbers marked illustrative until a real arm (D5). The
     end-to-end test grades that hand-in through `benchtop grade` and must reach Distinction with every
     criterion met; the starter's template earns no more than Pass.
- Consequences: P8's grade no longer depends on numbers the learner types or edits; what it cannot rule out is
  a fabricated report, log or recording, which the trial videos exist to expose to an instructor. Every bar stays
  provisional until measured on a real arm (D5) and stays out of `baselines/calibration/thresholds.json`
  (ADR-063). `benchtop real eval --checks` still writes `checks.json` as a preview; its `real_videos` can exceed
  the graded one when a video is outside the hand-in or shared. No new dependencies.

## ADR-066 · P6's hand-in is graded in the notebook; without a GPU run, P6 ships honestly unmeasured
- Status: Accepted — 2026-12-11 (S54)
- Context: MILESTONES' session (b) acceptance says the solution earns Distinction in `benchtop grade`. P6's
  rubric grades one fine-tuned SmolVLA (450 M parameters, 100 M trained) on 200 exam episodes that render both
  cameras. No GPU is available to the build (D2 not approved), the `smolvla` extra is not in `uv.lock` (LGPL
  `num2words`), and a CPU fine-tune of SmolVLA on the shared build machine is not feasible. D11's answer for P5
  (Q1209130148) asked for a CPU-trained baseline, which does not exist for a VLA. S53 left the official grade
  as two cells the learner pastes into the notebook. S54 asked the parent how D11 applies to P6
  (Q1211214742).
- Decision:
  1. **The notebook grades the hand-in** (`benchtop_lab.notebooks.official`, notebook sections 10 and 11,
     opt-in `OFFICIAL_GRADE`): it builds the lesson's hand-in folder inside the run folder (the project's
     `rubric.yaml` found in the clone the notebook installed from, the learner's `reflections.md`, a copy of
     the checkpoint as `outputs/smolvla/`) and grades it with the practice grade's device and camera renames;
     the clone is never written. A second run keeps the checkpoint and episodes and only scores again. The
     dry run grades one episode per suite at 64 pixels, practice only.
  2. **Starter and solution.** The learner's code is chapter 4's `lora_by_hand.py` (four TODOs: count, init
     with `B = 0`, merge, forward) with `P6_CHECK=starter` tests; the reflections template; and a model answer
     written on chapter 1's recorded `parrot` listener, every number of which a test ties to the record.
  3. **End to end without a GPU.** A slow test grades a hand-in built by `prepare_official_grade` with the
     scripted expert standing in for the policy (its inputs swapped for the object poses, every criterion and
     suite unchanged) on the first 26 exam seeds per suite, the first to name every colour: Distinction with
     the model answer, Pass with the empty template. CI's *Notebooks* job runs the real SmolVLA path at dry-run
     size.
  4. **Honesty.** README, chapter 6 and PROGRESS say that no SmolVLA has been graded, so whether the recipe
     reaches any grade is unknown until a GPU reference run is adopted (D2 or a volunteer).
- Consequences: P6's (b) acceptance item "the solution earns Distinction" is met by the grading path, not by
  a measured SmolVLA. The parent's answer to Q1211214742 (option (a), the same rule as D11 for P5): P6 counts
  as done with the starter and solution, the opt-in official grade exercised by CI's P6 dry run (two-step
  SmolVLA, one episode per suite, the reflection criteria met, the success bars honestly not met) and the
  offline end-to-end grade; no CPU SmolVLA contingency. Distinction for a real SmolVLA stays unverified until
  D2 or a volunteer GPU run is adopted. No new dependencies.

## ADR-067 · P4's (b) part: a by-hand frame walk, a worked-example answer and an ablation the grader verifies
- Status: Accepted — 2026-12-12 (S50)
- Context: MILESTONES' session (b) asks for starter code with TODOs, a reference solution and an end-to-end
  grade reaching Distinction. P4's learner work is a GPU training run, two checkpoints and two reflections;
  no trained `act_vision`/`act_front_only` pair exists (D2 open, no GPU on the build machine). The parent's
  answer to Q1212031417 applies P5's D11 answer to P4: ship the starter, solution and notebook, grade the
  solution at dry-run size, and say plainly that Distinction is unverified until a trained pair is graded.
  S49's reviewer also found that `wrist_ablation` (a `comparison` artifact) checked only
  that both policies ran the same seeds: one checkpoint graded under both names, or a "front-only" policy that
  still reads the wrist camera, met it.
- Decision:
  1. **Starter: `see_by_hand.py`, five numpy TODOs** done while the GPU trains (chapter 4): uint8 HWC → float
     CHW in 0–1, ImageNet normalisation per channel, a convolution's output size (giving ResNet-18's 4 × 4
     grid, 16 tokens), torchvision's contrast change (luma-weighted grey, clipped) and chapter 5's pixel-change
     measure (mean levels, share of pixels with a channel moved by more than 32). The program renders one
     `pick_place` frame and prints the walk; `reference/see-by-hand.txt` is its recorded output, quoted in
     chapter 4 and re-run by a `render` test within one level. `P4_CHECK=starter` runs the behaviour tests on
     the learner's file, as P5 does. Nothing is trained, so the starter needs no GPU and no torch.
  2. **The model `reflections.md` is a labelled worked example.** Its success counts are invented (stated in
     its header) until a trained pair is graded; every interval is the one the report card prints for those
     counts (Wilson, Newcombe), and every pixel-change or contrast figure is a recorded measurement. A test
     pins both, so replacing the example with a recorded grade is a deliberate edit.
  3. **A `comparison` between two checkpoints with the same weights is not met**, for every project; and a
     comparison may declare `ablated_cameras` (P4: `[wrist]`): then the first policy's checkpoint must declare
     each camera as an input (`observation.images.<camera>`) and the second's must not. A policy without
     declared inputs (an expert or a code policy) cannot satisfy an ablation. The field is optional, so every
     existing rubric and `results.json` still loads; the published rubric schema gains it.
  The grade records which environment cameras each checkpoint was fed, after any rename map
  (`config_summary.cameras`), and the ablation check reads that (older records fall back to the card's
  `inputs`), so a rename map can neither hide a camera nor make an honest policy look blind. A rubric that
  ablates a camera outside its `policy_inputs` is refused when it loads.
  4. **The P4 notebook trains the ablation.** `Comparison` (ADR-064) gains `drop_cameras`: before the
     comparison trains, `lerobot-edit-dataset` copies the pose-free training set without those cameras
     (`data/<policy id>`), and only the dataset, output folder and job name differ from the primary run. P4's
     recipe hands in `act_vision` and compares `act_front_only` (`drop_cameras=("wrist",)`); its section 10
     (`notebooks/src/p4_act_vision_after.py`) runs both steps after `act_vision` is graded and packed, and
     `checkpoints.zip` holds both. `COMPARE = False` skips it (Pass and Merit need `act_vision` only).
- Consequences: P4's Distinction now requires a real ablation. Hub checkpoints carry no weights hash, so the
  same Hub id under both names is not caught by the same-checkpoint rule (a follow-up could hash snapshots).
  The end-to-end test grades the solution folder with two dry-run-sized checkpoints: every reflection and
  artifact criterion is met and the success bars are evaluated honestly as not met; the solution reaching
  Distinction waits for a trained pair (contingency S50x if a CPU run fits the box, else the owner's GPU run,
  D2). No new dependencies.

## ADR-068 · One error helper, examples beside the commands' table, shell completion from Typer
- Status: Accepted — 2026-12-15 (S67)
- Context: ARCHITECTURE §8 asks every user-facing error for what happened, the likely cause and the next command.
  Before S67 three modules (`grade`, `demo`, `envs` commands) each had their own `fail` with an optional cause
  and next step, the `envs` one labelled `Run:`; some calls had neither, two named a command that does not
  exist (`benchtop envs expert`), a `BenchtopError` escaping a command showed a traceback, and so did every
  unexpected exception. No command had examples on its help screen, and Typer's rich help kept the docstrings'
  source line breaks, so prose broke mid-sentence on narrow and wide terminals alike. There was no completion.
- Decision:
  1. **One helper.** `benchtop_lab.errors.fail(what, *, cause, fix, code=1)` and `print_error` are the only
     way commands print errors; `cause` and `fix` are required (mypy rejects a call without them). Errors are
     three lines on standard error: `✕ what`, `Cause: …`, `Next: …`. The root group (`BenchtopGroup`) prints a
     `BenchtopError` that escapes a command the same way, with exit status 1.
     A value outside an option's choices (task, region, mode, level, paper) is refused before anything is
     printed or recorded, with exit status 2, like Click's own usage errors.
  2. **Unexpected errors.** `main` wraps the app in `unexpected_errors`: the exception's type and message, a
     cause ("a bug in Benchtop Lab, or an installation that is missing a piece") and a next step (`benchtop
     doctor`, then `BENCHTOP_DEBUG=1` and the issue tracker), exit status 70 (`EX_SOFTWARE`). Only `main` does
     this, so `CliRunner` tests still see the real exception.
  3. **Examples in one table.** `benchtop_lab.helptext.EXAMPLES` maps each command path to two or so examples,
     rendered as `# summary` comments over the command line (long ones continue with a backslash), so a pasted
     example is a valid shell command. One table, rather than examples in each docstring, lets a test check that
     every command has examples and that each still parses against its command. `BenchtopGroup` also re-wraps
     docstring paragraphs (indented blocks and lists keep their lines).
  4. **Completion from Typer.** `benchtop --install-completion` / `--show-completion` for the current shell and
     `_BENCHTOP_COMPLETE=source_<shell> benchtop` for another (bash, zsh, fish, PowerShell); value completers in `benchtop_lab.completion` for tasks, projects (paths fall back to the shell's file completion), regions,
     cameras, view modes, doctor checks and levels, planted problems, paper sizes, devices and inputs. They never
     raise. Task names import `benchtop_sim` (about 0.5 s per Tab); the CLI module itself must not.
  5. **The checklist is tests.** `docs/contributing/cli-ux.md` lists each rule with the test that enforces it
     (`packages/benchtop-lab/tests/test_cli_ux.py`), including a static audit of every `fail`, `print_error` and
     `BenchtopError` call in `packages/*/src` and a check that every `benchtop …` named in a source string exists.
- Consequences: a new command needs examples in `EXAMPLES` and a cause and next step on every error before its
  tests pass. Exit status 70 is new; scripts that treated any non-zero status as failure are unaffected. Usage
  errors stay Click's (usage line, the problem, a pointer to `--help`, status 2). No new dependencies.

## ADR-069 · House spelling and terms for lessons, checked by a test
- Status: Accepted — 2026-12-15 (S65)
- Context: Editorial pass 1 (S65) found the P0–P4 lessons mostly in British English but split on `-ize` /
  `-ise` (P3 wrote "normalized", P4 "normalised"; the concept page is titled "Normalization statistics"), with
  file paths sometimes outside code in the lesson boxes and no written rule to settle it. `writing-docs.md`
  covered alt text and figures but nothing checked them.
- Decision:
  1. **British spelling with `-ise` endings** in prose (behaviour, colour, centre, grey, modelling,
     normalise, optimiser, analyse). Code, file names, URLs and quotations keep their own spelling: LeRobot's
     `normalization_mapping`, the doctor's "FPS and timestamps" check, a rubric prompt quoted word for word
     (changing a rubric's text changes the `rubric_sha256` that recorded results pin, so a quote follows its
     rubric, not the other way round).
  2. **One form per project term**: SO-101, LeRobot, MuJoCo, dataset, checkpoint, teleoperation, success
     rate, report card, hand-in (noun) / hand in (verb), `30&nbsp;fps`; paths and commands in code, also
     inside the lesson boxes' HTML.
  3. **Accessible figures are tested**: Markdown images need alt text of at least 40 characters that does
     not open by naming the medium; every `<figure>` has a caption; inline charts name their scroll region
     after the caption; SVGs have `role="img"` and a `<title>`; Mermaid diagrams have `accTitle` and
     `accDescr`.
  `tests/test_lessons_editorial.py` enforces 1–3 on the prose (code, maths, URLs, link targets, HTML tags
  and blockquotes stripped) and on SVG titles and descriptions of the lessons in its `EDITED` list: P0–P4
  now; editorial pass 2 (S66) adds P5–P8 and renames the "Normalization statistics" concept page.
- Consequences: a lesson that slips into American spelling or ships an image without alt text fails the
  default test run. A rubric prompt with American spelling stays until that rubric changes for another
  reason. No new dependencies.

## ADR-070 · The fresh-machine check: install.md word for word, a timed quickstart, then P0–P3 end to end

- Status: accepted (S63, 2026-12-15)
- Context: M10's S63 asks for a clean Docker Ubuntu image and a macOS CI run that do P0→P3 non-interactively,
  with "quickstart to first graded result < 10 min (excluding downloads)" (PLAN §17). The README's quickstart
  was a placeholder (PyPI install, P3 flags "landing with M6"), and P3's own recipe trains for over 30 minutes
  on CPU, so it cannot be the 10-minute path. GitHub's macOS VMs cannot render offscreen at all (nightly).
  install.md never told Linux users to install the OpenGL packages that `benchtop doctor` asks for.
- Decision:
  1. **Quickstart** = install.md's two commands after `uv sync`: `benchtop doctor`, then the built-in scripted
     expert graded on P1's practice exam (`--suites nominal --no-videos`, 30 validation episodes, Pass, a report
     card). The budget counts `benchtop --version`, the doctor and that grade; the clone and `uv sync` are the
     downloads and are recorded but not counted. Filming is off because software rendering of every frame took
     over 10 minutes for 30 episodes on the shared build machine.
  2. **P0→P3** = each project's existing end-to-end test (the lesson's commands, a fresh hand-in folder, the
     reference hand-in graded): P0 keyboard path, P1's re-measured checks and re-run recorded Distinction, P2,
     P3 at the tiny recipe. Run with pytest because install.md installs the dev group and tells learners to run
     the tests.
  3. **Driver** `tools/fresh_machine.py`, standard library only (it runs before anything is installed); records
     every step's command, status and seconds in `fresh-machine.json` and a job summary; fails on any failed
     step or a missed budget. **Machines**: `docker/fresh-machine/Dockerfile` (stock `ubuntu:24.04`, git, uv and
     the doctor's four GL packages; no Python; clones the checkout as an unprivileged user) and `macos-latest`
     with uv's cache off. Workflow `fresh-machine.yml`: nightly, by hand, and on pull requests that change the
     run or install.md. It does not use the shared setup action (installing from nothing is the point).
  4. **macOS without rendering**: `--allow-no-render` continues state-only only when offscreen rendering is
     the doctor's sole failing required check, skips P0 (cameras, and its checker counts doctor failures) and
     says so in the record.
  5. install.md gains the Linux GL packages, `export MUJOCO_GL=egl` for machines without a display, and the
     quickstart; tests keep the driver, the image and install.md word for word in step.
- Consequences: a missing or wrong install step fails a nightly job before a learner meets it. P0 is proven on
  Linux only until macOS runners can render. The real-laptop time of P3's full recipe is not part of the budget.

## ADR-071 · P7's deployment harness: records per deployment, a bar that needs a baseline that succeeds
- Status: Accepted — 2026-12-15 (S57)
- Context: ADR-059 left `fixes_restored` without a value until S57 built a harness that trains on a case and
  its clean variant, deploys both with `benchtop_lab.clinic.deploy` and compares point estimates (PLAN §5.3:
  within 10 points of the clean baseline for ≥ 4 cases). Training is a learner's and an instructor's job (the
  project's CPU recipe, P3): the reference recipe took about an hour per policy on the shared build box under
  load (S38), and a CPU policy on 50 clean demonstrations succeeds rarely (S38: 19/100 even on 400 clean
  ones). A comparison with a baseline that almost never succeeds says nothing: a policy that never succeeds
  is "within 10 points" of a 5 % baseline.
- Decision:
  1. **`benchtop clinic deploy CASE --policy CHECKPOINT|expert [--episodes 50]`**
     (`benchtop_lab.clinic.harness.deploy`) runs a policy in the case folder's deployment with its hidden
     conditions on the `val` split's first seeds (the same for every case and variant, disjoint from all
     case data) and writes `deployment.json` into that folder: a `DeploymentRecord` v1 (schema
     `clinic-deployment`) with label, seed, `vision`, variant, deployment, the policy (`checkpoint` or
     `expert`, its path and a SHA-256 over its files), the seeds and each outcome. It never records the
     hidden conditions. Checkpoints are loaded with the deployment's inputs (state + environment state, or
     state + front camera) through the grader's checkpoint adapter; pickles and processor steps named by
     class are refused. The parked tracker is appended to what a checkpoint sees (an observation wrapper
     that also widens the space); the scripted expert reads the simulator's own poses and is never counted.
  2. **The checker** reads `outputs/fixes/case-N/deployment.json` (the learner's fixed policy) and
     `outputs/clean/case-N-clean/deployment.json` (the clean baseline the instructor deploys and hands out)
     and counts the cases where `harness.compare` finds the fixed rate ≥ the baseline's − 0.10. Two records
     are compared only when they are of the same case (and the sheet's seed), deployed alike on the same ≥ 50
     seeds (and like the generated case), by two different checkpoints, neither the expert; and only when
     the baseline succeeds in **more than 10 %** of its episodes (an addition to PLAN's rule, for the reason
     above). The detail gives both rates per deployed case or why it was not compared, never a fault. No
     record at all leaves the check without a value and says how to deploy. Records are trusted as written,
     like the rest of the hand-in (honour system, ADR-043).
  3. **`RESTORE_WITHIN = 0.10`** and the 50-episode minimum stay provisional (`thresholds.json`
     `fix_restores_within`; a test keeps the constant equal to it).
  4. **The (b) part:** `starter/fix_case.py` (six numpy TODOs, one per fault that changes frames; stale
     statistics and mixed strategies need none, `camera-moved` is a training setting and is refused) and
     its solution; `solution/reflections.md` and a model contribution, `solution/new-case.patch`: a
     `swapped-wrist` fault (wrist_flex and wrist_roll IDs crossed at motor setup; the doctor's D17 shows the
     two joints shifted by equal and opposite amounts), `assigned=False`, with a test, and
     the fix of a latent bug it exposed (the sheet schema's option pattern `^[1-9]$` cannot take 10). A test
     keeps the patch applying to the tree.
- Consequences: Merit is reachable as soon as trained policies exist. The end-to-end test grades the solution
  to Distinction with synthetic deployment records (as P8's does for its arm), and shows real harness records
  of the expert earn no Merit; that each fault costs a trained policy success and that the fixes restore it
  are **not measured** (a contingency session: record the cases with the reference recipe's noise-injected
  demonstrations, train case and clean policies with the CPU recipe, deploy, and calibrate the bar and the
  evaluation size). No new dependencies.

## ADR-072 · Nightly matrix in shards, regression thresholds beside the PLAN budgets, a canary that only blames upstream
- Status: Accepted — 2026-12-15 (S64)
- Context: PLAN §12 asks for a nightly platform matrix and step/render throughput benchmarks with regression
  thresholds; ARCHITECTURE §6 and PLAN §18 ask for a scheduled job that runs the compat contract tests against
  LeRobot `main` and opens an issue when they break. The nightly workflow failed every night from 10 to 14
  December 2026, for three reasons. lychee reported 33 "File not found" links to lesson pages that
  `tools/docs_hooks.py` adds only inside the MkDocs build. Four tests failed only on GitHub's macOS VMs. And the
  whole slow suite, run as one 60-minute job per platform, was cancelled on Linux. Rendering on a CPU-only
  machine still misses its PLAN §6.6 budget (ADR-015), so `benchmark --check` cannot guard it.
- Decision:
  1. **Nightly (`nightly.yml`)**: the fast suite with the coverage gate on Linux and macOS × Python 3.12 and
     3.13. The whole slow suite runs on Linux in ci.yml's shards, on Python 3.13, because pull requests
     already run it on 3.12; a test keeps the two shard lists equal. Also the benchmark job and the link
     check. A macOS slow subset (`benchtop-core`, `-data`, `-grade`, `tests/`) was tried on the pull request
     and left out: its first run found 18 failures (tests that need OpenGL without a skip probe, torch's
     paravirtual-GPU warning in other code paths, one figure's float digits), recorded in PROGRESS.md for
     a follow-up; the job returns when they are fixed.
     lychee excludes `file://…/docs/projects/pN_*/` (pages that exist only in the build); `mkdocs build
     --strict` checks those on every pull request.
  2. **Regression thresholds are separate from budgets.** `python -m benchtop_sim.benchmark --thresholds FILE`
     (`make benchmark`) checks each listed measurement against a floor (rates) or ceiling (latencies) recorded
     in `baselines/performance/nightly-ubuntu.json`. The file also holds the reference machine's baseline. Rates
     may fall to 40% of baseline and latencies rise to 2.5×. Local runs vary by about ±8% and shared CI runners
     by more, so these limits catch a doubled cost without flaking. They also sit inside the budgets the
     simulator meets today, which a test checks. A threshold whose measurement is missing, skipped (no
     OpenGL) or in another unit fails, so a job that stops measuring cannot pass silently. `--check` (the
     PLAN budgets) is unchanged.
  3. **The canary (`canary.yml`) is its own workflow**, so "Nightly" stays a statement about this
     repository's code. It runs the compat and policy-plugin tests (every marker except render, network, GPU
     and hardware) first against the locked LeRobot. Then it installs LeRobot `main` at a commit recorded
     before the install, with torch and torchvision held at the locked CPU builds, and runs them again.
     The install is tried twice and failing contract tests are re-run once (`--last-failed`), so a flaky
     fetch or test does not file an issue. Resolving the commit and pinning torch is a separate step whose
     failure makes the run `incomplete`, never upstream's. `tools/upstream_canary.py` classifies the run:
     - `green`;
     - `baseline-red`: ours, no issue, because the nightly and pull-request checks report it;
     - `install-broken` or `contract-broken`: upstream's;
     - `incomplete`.
     The job is red unless the verdict is `green`; on a pull request (which only proves the canary) an
     upstream verdict is reported but not red, so LeRobot `main` cannot block an unrelated merge.
  4. **One job may write, and only issues.** The `report` job has `issues: write` and is the only job that
     sees the workflow's ephemeral `github.token`; the repository stores no secrets. It runs only on `main`,
     on the schedule or by hand, never on pull requests. It never installs or runs LeRobot or the workspace:
     it checks the repository out, runs the standard-library script that writes the text, and calls `gh`.
     It opens an issue labelled `upstream-canary`, or comments on the open one. On the first green night it
     closes that issue. The canary job ran LeRobot `main`'s code, so its outputs are untrusted input here:
     they reach the shell only through `env:` and `--body-file`, the commit must be 40 hex digits and the
     version must look like a version (else "unknown"), and failure messages stay inside a code block, so
     they cannot @-mention anyone or break the Markdown. `tests/test_ci_config.py` allows exactly this
     write scope and this token use. The report job comments once per LeRobot commit and only on its own
     issue (`--author app/github-actions`), so a known breakage is not repeated nightly.
- Consequences: a red canary means LeRobot `main` has moved; the issue says which commit, which tests and how
  to reproduce locally, and the fix belongs in `benchtop_core.compat` before the next release. When LeRobot
  `main` bumps past `0.7.*`, the version-range test fails by design: that issue is the prompt to plan the
  upgrade. The thresholds' baseline is the first `ubuntu-latest` run (4 CPUs: 11,257 state-only
  steps/s, reset p95 5.34 ms, 2.3 rendered steps/s); an intended slowdown is a deliberate edit of that file
  with its reason. The macOS fixes:
  - `describe_accelerator` hides torch's "Skipping device … Metal 2.0" warning, which a learner would
    see too.
  - Two tests now use short relative paths.
  - The P1 kinematics record compares floats to 1 nm, because FK round-off near 1e-13 mm differs between
    platforms.
  No new dependencies.
## ADR-073 · Dependency licences are audited from `uv.lock` against a policy file; the SBOM is a build artefact
- Status: Proposed — 2026-12-15 (S68). The tooling and allowlist are in place; the NVIDIA CUDA exception awaits
  the owner as decision D12 (as qpsolvers awaits D10 under ADR-016).
- Context: PLAN §11 names a `pip-licenses` allowlist check and ADR-010 says every package in `uv.lock` must pass
  the permissive/weak-copyleft allowlist, but nothing enforced it. `pip-licenses` only sees what is installed,
  and CI installs the `cpu` torch flavour, so it would never see the CUDA wheels that PyPI's Linux torch (the
  default `uv sync`) and the `cu` extra pull in. Some locked packages' metadata is also vague: 19 of 173
  need an override (a bare "BSD" or "BSD License", a pasted licence text, nothing at all as for `git-cliff`
  and `cuda-toolkit`, or not installed in CI's `cpu` sync).
  The S68 audit found 31 NVIDIA CUDA runtime packages (`LicenseRef-NVIDIA-Proprietary`) in the lock, all
  dependencies of PyTorch itself, which no earlier session had recorded.
- Decision:
  1. **`tools/license_audit.py` (`make licenses`) audits the lockfile, not the environment.** Every package
     in `uv.lock` resolves to an SPDX expression from, in order: an override in `tools/license_policy.toml`
     (exact package names, no globs, with written evidence), the installed `License-Expression`, a `License`
     field that is SPDX or a known alias, or classifiers that all name one licence. A field that names
     something unrecognised is never skipped for a weaker one: it fails. A copyleft word (GPL, LGPL, AGPL,
     SSPL, ...) in any of a package's own fields fails the package unless its resolved licence is itself
     non-free and covered by an exception. An override that contradicts the metadata, hides such a word, or
     matches no locked package fails too, as does an unused exception. Packages that are not installed (the
     CUDA wheels in CI) rest on their overrides alone; their evidence was read when the override was written.
     A package locked at several versions (torch per flavour) is judged by its installed version, and the row
     says so. No new dependency: it reads `importlib.metadata` and the lock with `tomllib`.
  2. **The allowlist** is CLAUDE.md's list (Apache-2.0, MIT, BSD-2/3-Clause, ISC, PSF-2.0, MPL-2.0) plus four
     permissive OSI-approved ids that locked packages declare: MIT-CMU (Pillow), BSL-1.0 and Zlib (inside
     torch's expression), CNRI-Python (regex), and the `LLVM-exception` licence exception (torch).
     For `A OR B` one allowed branch suffices; for `A AND B` every part must be allowed.
  3. **Non-allowed licences need a named owner decision** in the policy's `[[exceptions]]`: qpsolvers
     (LGPL-3.0-or-later, D10) and the NVIDIA CUDA runtime wheels (D12). The recommendation for D12 is to
     accept: they come only with PyTorch's CUDA builds, are installed unmodified from PyPI or the PyTorch
     index, are never vendored, imported or redistributed by Benchtop Lab, and the `cpu` extra installs none.
  4. **`tools/sbom.py` (`make sbom`) writes a CycloneDX 1.5 SBOM** from `uv export --format cyclonedx1.5`,
     adding each component's licence from the audit, naming the root `benchtop-lab` at the workspace version
     and dropping the timestamp (the serial number derives from the lock's SHA-256), so the same lock, uv version
     and synced environment give the same bytes. It is a build artefact in `dist/`, not committed, so it cannot
     go stale; CI checks that it builds on every run and the v1.0 release (S70) attaches it. It refuses to
     build while the licence audit fails.
  5. CI's lint job runs `make licenses` and `make sbom`. `make secrets` runs gitleaks over every ref locally
     (CI's gitleaks job already scans the full history), and `make audit` runs REUSE, licences, secrets and the
     SBOM together. The results are written up in `docs/project/audit.md`.
- Consequences: a dependency update that brings a non-allowed or vaguely labelled package fails CI's lint job
  with the package, the cause and the file to edit. If the owner refuses D12, the default install must move to
  the `cpu` torch flavour and the `cu` extra become a documented opt-in; that is a packaging change for a later
  session. A vulnerability scan (pip-audit against OSV) is a point-in-time check in the audit report, not a CI
  gate, because new advisories would turn unrelated pull requests red; a scheduled job is a follow-up.

## ADR-074 · Launch GIFs may exceed the 300 KB image rule, within the large-file limit
- Status: Accepted — 2026-12-15 (S69; per the owner's brief for this session, which set "GIFs < 2 MB each,
  total < 10 MB" for the launch kit)
- Context: the ui-excellence skill keeps committed images under 300 KB. That rule was written for screenshots
  and figures. A launch demo needs motion: PLAN §16 asks for a 30-second demo GIF, and the S69 brief asks for
  GIFs under 2 MB each. Measured on the build machine with `tools/launch_assets.py` and one cached
  `pick_place` episode: 10 s of the front camera alone is 320–440 KB at 240 × 320 (10–15 fps, 64–128 colours),
  and front + wrist side by side is 450–680 KB even scaled to 75%, because the moving wrist camera changes half
  of every frame. A 30-second tour cannot reach 300 KB without becoming too small to read. The repository's
  pre-commit hook refuses any file over 1,024 KB.
- Decision: GIFs in `docs/launch/assets/` may be up to **1 MB** each (under the pre-commit limit and well
  under the brief's 2 MB), with the whole folder at most **3 MB**. Screenshots there stay under 300 KB. The
  exception covers that folder only: GIFs on the docs site, in lessons or in reports keep the 300 KB rule.
  `tools/launch_media.py` enforces the budgets, and `tests/test_launch_assets.py` runs them on every PR.
- Consequences: each regeneration of both GIFs adds about 1.4 MB to the git history, so regenerate them only
  when something visible changed (a new robot model, a new task look), not to refresh numbers. The report-card
  screenshots, which do change with the numbers, are small. `docs/launch/` is excluded from the docs site, so
  the GIFs never slow down a page.

## ADR-075 · Glacier look with one self-hosted font, and an OpenUI "Next experiment" on the report card
- Status: Accepted — 2026-12-20 (owner's design direction). Supersedes the fonts, type scale and colours of
  ADR-025; its spec rows, eyebrow labels, Okabe–Ito data series and ANSI colours in the CLI stay.
- Context: The owner asked for a distinct identity per product, with Dune Rise as the signature face, Glacier
  as Benchtop Lab's colour family, and real OpenUI components (<https://github.com/thesysdev/openui>) where
  they help the reader. A report card also stopped at the grade: a learner who missed Distinction had to work
  out from several sections what was missing and what to try. ADR-001 (no trackers, nothing fetched) and the
  1.5 MB limit on a report still apply.
- Decision:
  1. **One web font, Dune Rise** (Fontswan, SIL OFL-1.1). It has a Reserved Font Name, so the upstream WOFF2 is
     used unmodified, never subset or converted, with its `License.txt` beside each copy. The site preloads
     it and the report embeds it. Its one weight is never faked (`font-synthesis: none`). System fonts follow it
     in every stack, so a character it lacks is still drawn.
  2. **Glacier and Graphite.** Two ramps (`--glacier-*`, `--graphite-*`, 100–900) replace the six of ADR-025.
     Components use the `--color-*` roles only. The OKLCH stops are used where supported, over hex fallbacks.
     The one gradient sits behind the home page hero and the grade card. Accent and Merit are glacier,
     Distinction is the deepest glacier (light) or a pale one (dark); success is green, warning ochre and
     danger raspberry, always with a glyph and a word.
  3. **"Next experiment"** (`benchtop_grade.report._retry`) lists the unmet criteria of the next level and offers
     the most frequent failure categories as single changes to test. It reads the validated results and never
     scores. The suggestions are reviewed text; no language model is involved.
  4. **OpenUI renders it, plain HTML backs it.** `tools/report-ui` bundles the renderer with our components into
     `report-ui.js`, which the report inlines. The build removes the telemetry module and fails on network code,
     a licence outside its allowlist or a script over 512 KiB. The same plan is in the page as static HTML, so
     it can be read without JavaScript and in print.
- Consequences: `tests/test_docs_site.py` and `tests/test_docs_design_tokens.py` hold the site to one local font
  file, its licence and checksum, the ramps and WCAG AA in both themes. ADR-025's metric-matched fallback faces
  are gone, so text can shift when the font arrives on a slow first visit; the preload shortens that window. The
  Instrument Serif and Geist files stay in the repository, unused by the site and the reports, with their
  licences and checksums. Dune Rise is a wide display face: setting dense prose, tables and code in a text face
  (the owner's later guidance names Roboto) is a follow-up that needs its own font files, licence entry and
  rendered review. Rebuilding the renderer needs Node; using the grader does not.
