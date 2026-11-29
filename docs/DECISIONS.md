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

## ADR-014 · `results.json` interval bounds are recomputed on load (completes ADR-013)
- Status: Accepted — 2026-11-30 (S24)
- Context: ADR-013 left the Wilson and Newcombe bounds in `results.json` checked only to contain their
  estimate, because the statistics module did not exist yet. With `benchtop_core.stats` (S24) an edited or
  miscomputed bound can be caught like every other summary number. Bounds are often written rounded to four
  decimals (report tables, hand-written examples), sometimes outward (a lower bound rounded down).
- Decision: loading a `SuiteResult` recomputes `wilson_interval(successes, n)` and loading `Results`
  recomputes each comparison's `newcombe_interval(a.successes, a.n, b.successes, b.n)` (policy A minus
  policy B, from the two suite results). Stored bounds must be within `BOUND_TOLERANCE = 1e-4` of the
  recomputed ones; otherwise the file is refused with the stored and the expected bounds and the function to
  recompute them with. Other methods (Wald) or confidence levels than 95% are refused, as the field names
  promise. The schema shape is unchanged, so `schema_version` stays 1: no results files exist outside the
  repository yet, and every committed example already carries Wilson/Newcombe bounds.
- Consequences: producers (S25 runner, S28 grading) must take bounds from `benchtop_core.stats`, never compute
  them separately. A future change of interval method or confidence level is a schema change (new version and
  migration), not a silent edit.
