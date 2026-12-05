# Benchtop Lab: Architecture

This document describes how the pieces fit, the interfaces between them, and the data model. The product scope lives in
[PLAN.md](PLAN.md); the build order lives in [MILESTONES.md](MILESTONES.md). Architecture changes are recorded as ADRs in
[DECISIONS.md](DECISIONS.md).

## 1. System context

```mermaid
flowchart LR
    learner([Learner / Instructor])
    subgraph BL[Benchtop Lab monorepo]
        cli[benchtop CLI<br/>benchtop_lab]
        sim[benchtop-sim<br/>tasks, scenes, experts]
        grade[benchtop-grade<br/>rubrics, runner, reports]
        data[benchtop-data<br/>dataset doctor]
        real[benchtop-real<br/>calib-check, real eval]
        compat[compat layer<br/>benchtop_core.compat]
        projects[[projects/ P0–P8<br/>lessons, starters, rubrics]]
        docs[[docs site<br/>MkDocs Material]]
    end
    subgraph LRB[LeRobot 0.7.x]
        lrds[(LeRobotDataset v3)]
        lrtrain[lerobot-train]
        lrsim[sim robot + lerobot-eval<br/>EnvHub loader]
        lrpol[policies: ACT, Diffusion, SmolVLA]
        lrhw[so_follower / so101_leader]
    end
    mujoco[MuJoCo 4.0 + Menagerie SO-101]
    hub[(Hugging Face Hub<br/>datasets, checkpoints, Spaces)]
    arm[[SO-101 arm]]

    learner --> cli
    learner --> projects
    learner --> docs
    cli --> sim & grade & data & real
    sim --> mujoco
    grade --> sim
    grade --> compat
    data --> compat
    real --> compat
    compat --> lrds & lrpol & lrhw
    lrsim -->|loads env.py| sim
    lrtrain --> lrds
    lrtrain --> lrpol
    lrds <--> hub
    lrhw --> arm
```

Key idea: **LeRobot can drive our environments directly** (they satisfy its env contract and are exported as EnvHub
folders), and **our tools call LeRobot only through one compat layer**. Learners use LeRobot's own commands for
recording and training, so what they learn transfers.

## 2. Package responsibilities and dependency rules

```mermaid
flowchart TD
    cli[benchtop-lab<br/>CLI + doctor] --> grade[benchtop-grade]
    cli --> data[benchtop-data]
    cli --> real[benchtop-real]
    cli --> sim
    grade --> sim[benchtop-sim]
    real --> sim
    grade --> core[benchtop-core<br/>compat, shared models, logging]
    data --> core
    real --> core
    cli --> core
    sim --> mj[mujoco, gymnasium, numpy<br/>optional: mink]
    core -. the only import surface .-> lerobot[(lerobot 0.7.x)]
```

| Package | Owns | Must not |
| --- | --- | --- |
| `benchtop_core` | `compat` (the only module that imports `lerobot`, besides the `policies` plugin subpackage, ADR-007), shared Pydantic base models, success-rate statistics (`benchtop_core.stats`: Wilson, Newcombe, episodes needed), `schema_version` helpers, logging, paths, environment fingerprint | contain task or grading logic |
| `benchtop_sim` | MJCF assets, scene builder, `BenchtopEnv`, tasks, success checks, randomization, perturbations, experts, IK, EnvHub export | import `lerobot`, `torch` or any other `benchtop_*` package |
| `benchtop_grade` | Rubric models, suite runner, policy adapters, statistics presentation (built on `benchtop_core.stats`), taxonomy, results schema, report rendering | import hardware drivers |
| `benchtop_data` | Dataset doctor checks and reports | write to datasets (read-only) |
| `benchtop_real` | Calibration check, real evaluation protocol, grid mat generator | command motion without `--allow-motion` |
| `benchtop_lab` | The `benchtop` CLI (Typer), `benchtop doctor`, meta-package pulling everything in | contain domain logic |

`benchtop_grade`, `benchtop_data` and `benchtop_real` are independent siblings: none imports another. Shared logic
they all need (for example Wilson intervals used by both the grader and the real evaluation protocol) belongs in
`benchtop_core`.

Enforced with import-linter contracts in CI. `benchtop_sim` stays torch-free and dependency-light so EnvHub servers and
instructors' machines stay small.

## 3. `benchtop-sim` internals

```mermaid
classDiagram
    class SceneSpec {
        +robot: RobotSpec
        +objects: list~ObjectSpec~
        +cameras: Mapping~CameraSpec~
        +lights: list~LightSpec~
        +build() MjModel
    }
    class Task {
        <<abstract>>
        +name: str
        +instruction(rng) str
        +scene_spec() SceneSpec
        +sample_init(rng, region) InitState
        +stages: list~Stage~
        +begin_episode(model, data)
        +evaluate(model, data) TaskStatus
        +metrics(model, data) dict
    }
    class TaskStatus {
        +success: bool
        +stage: str
        +failure_flags: set~str~
    }
    class BenchtopEnv {
        +task: str
        +task_def: Task
        +task_description: str
        +perturbation: Perturbation | None
        +reset(seed) obs, info
        +step(action) obs, reward, terminated, truncated, info
        +render(camera) ndarray
    }
    class Perturbation {
        <<abstract>>
        +family: str
        +severity: int
        +model_fields: tuple~str~
        +params: Mapping
        +edit_spec(spec, scene)
        +snapshot(model) dict
        +restore_model(model, snapshot)
        +reset(rng)
        +apply_model(model, data, rng)
        +apply_step(action) action
    }
    class Expert {
        <<abstract>>
        +reset(obs, info)
        +act(obs, info) action
    }
    class SeedSplits {
        +train(task) range
        +val(task) range
        +exam(task, salt) list~int~
    }
    Task --> SceneSpec
    BenchtopEnv --> Task
    BenchtopEnv --> Perturbation
    Expert ..> BenchtopEnv
    Task --> TaskStatus
```

- **Scene builder.** MJCF is assembled with `mujoco.MjSpec` from the vendored Menagerie SO-101 plus task objects,
  cameras (`front`, `wrist`) and lights. No string templating of XML.
- **Physics.** `implicitfast` integrator (Menagerie default); `substeps = max(1, round(1/(fps·dt)))`, then
  `dt = 1/(fps·substeps)` so a control step lasts exactly `1/fps` (ADR-012).
- **Control.** Actions are degrees (gripper 0–100) converted to actuator radians/ctrl by one tested function shared
  with the experts, matching the official Space's mapping.
- **Rendering.** Lazy `mujoco.Renderer`: the OpenGL context is created on the first rendered frame (the first
  `reset()` when cameras are observed), never in `__init__`, so envs are EGL-safe in worker processes. Image size is a
  constructor option; CPU projects default to 128×128.
- **Determinism.** All randomness flows from `np.random.Generator(PCG64(seed))`, split per concern (objects, camera,
  joints, perturbation) with `SeedSequence.spawn`, so adding a perturbation does not change object placement.
- **EnvHub export.** `benchtop envs export <task> --out envhub/<task>` (or `--all`, one folder per task) writes a
  **self-contained** folder by default:
  `env.py` (a `make_env` that imports a vendored copy of the `benchtop_sim` runtime placed next to it), the assets,
  `requirements.txt` (only `mujoco`, `gymnasium` and `numpy`, pinned; no `mink`, see ADR-016), and a generated
  `README.md` task card with licenses. This works locally (`--env.hub_path=./envhub/<task>`) and as a Space
  without `benchtop-sim` being on PyPI. Once `benchtop-sim` is published (decision D4), a `--slim` export pins it instead.
  Layout, manifest and loading rules: ADR-020.
- **Success primitives.** Tasks compose their checks from `benchtop_sim.contacts` (who touches whom),
  `benchtop_sim.grasp` (contact-gated pinch grasp, release), `benchtop_sim.extent` (heights, shapes),
  `benchtop_sim.placement` (regions, containment, the resting window) and `benchtop_sim.stages` (hold
  windows, ordered stages); the definitions are in ADR-018.
- **Fixtures.** The box of `pick_place` and `sort` is an `ObjectSpec` of shape `"bin"` (a floor and four walls in
  one body) and a mocap fixture: the task places it each episode and physics never moves it, so a policy cannot
  drag it over a cube. Placement, "in the box" for the other `sort` cubes, layouts and drops live in
  `benchtop_sim.tasks._box`; the definitions are in ADR-023. The wall of `obstacle_place` is a fixture the same
  way; which way a cube went around it (`route`) is a pure function of its path in `benchtop_sim.route` (ADR-027).
- **Task cards.** Each task's docs page is generated at build time (`benchtop_sim.taskdocs`, a marker comment
  rendered by `tools/docs_hooks.py`) from its module docstring and a real environment, like the EnvHub card.
- **Metric sets.** A task reports its own metrics (exactly the keys of `Task.metric_help`) plus the environment's
  `ENV_METRICS`; tasks differ (`reach` has no `drops` or `max_contact_force`). LeRobot reads a metric that was
  never reported as 0, so the grader treats a metric missing from a task as not applicable, never as 0, and
  aggregates only within one task (ADR-031).
- **Oracles.** `benchtop_sim.oracles` (reach to `sort`) and `benchtop_sim.carry_oracles` (`stack`,
  `obstacle_place`) hold privileged, test-only policies that read true state (cube pose, goal) and prove each
  task solvable on every seed; they read the simulator. The curriculum's experts do not.
- **Experts.** `benchtop_sim.experts` (ADR-029) is the scripted policy a learner is measured against.
  `make_expert(env)` returns an `FSMExpert` for every task (`EXPERT_TASKS`). It reads only `agent_pos` and
  `environment_state` (and, for `sort`, the episode's instruction, the text a language policy receives;
  ADR-033) and returns joint targets in LeRobot units. The `obstacle_place` expert also reads the episode seed,
  only to draw its route (a fair coin per pair of seeds, never the scene; ADR-037). The four carrying experts
  share `CarryExpert`, one open-loop grasp, lift, carry, lower, release and retreat script timed in seconds;
  `obstacle_place` adds two waypoints around the wall. `benchtop envs expert-report` runs an expert on a run
  of seeds and reports its success rate, failed seeds, routes and videos. `CartesianPlanner` tracks tool waypoints with
  `DampedLeastSquaresIK` on `so101_chain(env.model)`: a minimum-jerk in joint space between solved poses when
  only the ends matter, and a straight Cartesian line, solved at each step, when the path itself matters. A
  push steps that line from the current joints and keeps the step when the wrist stops short. The gripper
  opening (0 closed, 100 open) blends on the same profile.
- **Teleoperation.** `benchtop_sim.teleop` (ADR-039) is a controller with the experts' `reset`/`act`
  interface: keys or gamepad sticks move a target tool pose (tip position, approach pitch, wrist roll), and
  `CartesianTeleop` follows it at a bounded speed with `JogSolver`, a warm-started IK step that never restarts
  (tip first, pitch in the remaining freedom). `benchtop_sim.demo.EpisodeRun` steps one recorded episode at a
  time, so `benchtop teleop` (`benchtop_lab.teleop`, which reads the terminal or a `pygame` gamepad) records
  through the same `DatasetRecorder` as `benchtop demo`. Leader-arm owners use LeRobot's own
  `lerobot-teleoperate`/`lerobot-record --robot.type=sim` on an EnvHub export; no Benchtop code runs there.
- **Perturbation application.** Each family declares the `MjModel` fields it writes; they are snapshotted when the
  env is built and restored before every episode, then `apply_model` draws new values from the episode's
  `perturbation` stream after the objects are placed. Families that add textures or bodies edit the `MjSpec` once
  per (scene, family, severity) and the compiled variant is cached; per episode they only swap materials or move
  bodies. Step-level perturbations implement `reset()` and `apply_step()` (see PLAN §6.4 and ADR-024).
  `object_mass` scales the free bodies' masses and inertias and then recomputes what the compiler derives from
  them (`mj_setConst` on a scratch `MjData`, plus the two statistics it leaves stale), so the model equals a
  recompiled one; `friction` scales every geom's and pair's coefficients (so every contact's friction scales,
  whichever geom wins); `action_noise` draws its step noise from a generator spawned off the episode's
  `perturbation` stream; `latency` queues actions and holds the initial targets until the first one arrives.
  `benchtop_sim.perturbations.registry` names every family (`FAMILIES`) and parses the `family:severity` specs
  suites and reports use (`PerturbationSpec`, `make_perturbation`; ADR-028).

## 4. `benchtop-grade` flow

```mermaid
sequenceDiagram
    actor U as Learner
    participant CLI as benchtop grade
    participant R as Rubric loader
    participant A as PolicyAdapter
    participant S as SuiteRunner
    participant E as BenchtopEnv
    participant ST as Stats/Taxonomy
    participant REP as Reporter

    U->>CLI: benchtop grade p3 --policy CKPT
    CLI->>R: load projects/p3*/rubric.yaml (validate)
    CLI->>A: resolve(policy spec) via compat (LeRobot checkpoint)
    loop each suite in rubric
        CLI->>S: run(suite, adapter)
        loop each exam seed
            S->>E: reset(seed) with perturbation
            loop until terminated/truncated
                S->>A: act(obs)
                A-->>S: action
                S->>E: step(action)
            end
            S->>S: record EpisodeRecord (+ video if failure/sampled)
        end
        S-->>ST: episodes
        ST-->>CLI: SuiteResult (Wilson CI, stage funnel, taxonomy)
    end
    CLI->>CLI: apply thresholds → Grade
    CLI->>REP: write results.json, report.md, report.html, artifacts/
    REP-->>U: grade + path to report
```

- **Policy adapters** implement `PolicyAdapter.bind(env)`, `reset(obs, info)` and `act(obs, info) -> float32[6]`
  (`info` carries the episode `seed`; a `PolicyActError` fails one episode, anything else stops the suite;
  ADR-032). Implementations:
  `LeRobotCheckpointAdapter` (loads `pretrained_model/` with its pre/post-processors through `compat`, handles
  `PolicyOutput` vs tensor returns, action chunk queues, `--rename_map` equivalent; checks the checkpoint's inputs
  against the rubric's `policy_inputs` and `image_size` before any worker starts, and reseeds torch with each
  episode seed; a GPU checkpoint runs with one worker, ADR-034), `CallableAdapter`
  (`module:object`), `ExpertAdapter`, `ReplayAdapter`.
- **Execution.** Episodes run in a process pool (`--workers`, default = usable logical processors − 1, ADR-032) for CPU policies, created
  with the `spawn` start method (never `fork`, which is unsafe with GL/EGL contexts and torch threads); each worker
  builds its own env and renderer. GPU policies run in-process with batched envs (gymnasium `SyncVectorEnv`).
  Results are identical regardless of worker count because every episode is fully determined by its seed.
  A JSONL checkpoint (plan line + one record per finished episode) makes a run resumable (ADR-032).
- **Cross-check.** A test runs the same checkpoint through `lerobot-eval` on our EnvHub export and asserts the success
  count matches the grader on the same seeds.

## 5. Data model

### 5.1 `rubric.yaml` (validated by `benchtop_grade.models.Rubric`)

```yaml
schema_version: 1
project: p3_first_policy
title: "Your first policy"
task: pick_place
policy_inputs: [state, environment_state]      # what the policy may observe
image_size: [128, 128]
suites:
  - id: nominal
    split: exam
    episodes: 100
  - id: mass
    split: exam
    episodes: 50
    perturbation: {family: object_mass, severity: 2}
grades:
  pass:
    - {suite: nominal, metric: success_lb95, op: ">=", value: 0.60}
  merit:
    - {artifact: scaling_plot}
    - {artifact: comparison}
  distinction:
    - {suite: nominal, metric: success_lb95, op: ">=", value: 0.80}
    - {reflection: scaling_explanation, min_words: 150}
artifacts:
  - {id: scaling_plot, kind: image, path: outputs/scaling.png}
  - {id: comparison, kind: comparison, policies: [mlp_bc, act_state], suites: [nominal]}
reflections:
  - {id: scaling_explanation, prompt: "Explain why success changed with the number of demos."}
```

This is the format's illustration, not P3's real rubric (which is in `projects/p3_first_policy/rubric.yaml`).
A rubric that grades several named `policies` may measure a metric on more than one of them: a criterion with
`policies: [mlp, act]` and `aggregate: max` is met when the better of the two meets it (`min`: both must;
ADR-055). It measures one `suite` per policy; `policies` cannot be combined with `suites` or `group_by`.
P3's Pass bar is written that way.

A project that grades no policy (P0) has a **checks-only** rubric: no `suites`, no `policy_inputs` or
`policies`, and criteria on `checks`, `artifacts` and `reflections` only (ADR-052). Its check values come from
the project's checker in `benchtop_lab.checkers`, which measures them from the hand-in's files (or, for a
project without one, from the learner's `checks.json`); its `results.json` lists no policies (ADR-053).

### 5.2 `results.json` (validated by `benchtop_grade.models.Results`; JSON Schema published in docs)

```mermaid
erDiagram
    RESULTS ||--|| FINGERPRINT : has
    RESULTS ||--o{ POLICY : evaluates
    POLICY ||--o{ SUITE_RESULT : produces
    SUITE_RESULT ||--o{ EPISODE : contains
    RESULTS ||--o{ COMPARISON : reports
    RESULTS ||--|| GRADE : yields
    RESULTS {
        int schema_version
        string project
        string rubric_sha256
        datetime created_at_utc
        string benchtop_version
        string sim_version
        json task_versions
        string exam_salt
        string seed_list_sha256
    }
    COMPARISON {
        string suite_id
        string policy_a
        string policy_b
        float diff
        float diff_lb95
        float diff_ub95
    }
    FINGERPRINT {
        string os
        string cpu
        string gpu
        string python
        json packages
        string git_sha
        string mujoco_gl
    }
    POLICY {
        string id
        string kind
        string ref
        string checkpoint_sha256
        json config_summary
    }
    SUITE_RESULT {
        string suite_id
        string task
        string perturbation
        int n
        int successes
        float rate
        float lb95
        float ub95
        json stage_funnel
        json taxonomy_counts
    }
    EPISODE {
        int seed
        bool success
        string stage_reached
        string failure_category
        int steps
        json metrics
        string video
    }
    GRADE {
        string level
        json criteria
    }
```

### 5.3 Dataset doctor report

`DoctorReport{schema_version, generator, dataset{repo_id|path, codebase_version, fps, robot_type, n_episodes,
n_frames, features}, config, score, checks[{check_id, title, weight, status, penalty, skipped_reason}],
findings[{check_id, severity, title, detail, episodes[], fix, docs_url}], plots[]}`, validated by
`benchtop_data.models.DoctorReport`. Statuses, penalties and the score are recomputed on load; the scoring rule
is ADR-019. Success labels for real datasets (D9) come from a hand-written
`DatasetAnnotations{schema_version, dataset, workspace, episodes[{episode_index, success, note,
start_positions}]}` file (ADR-021); `start_positions` (object → `[x, y]` metres on the first frame) and the
`workspace` they should cover (a rectangle or sector) feed D11 on real data (ADR-040).

### 5.4 Real evaluation log

`RealEvalLog{schema_version, kind, created, updated, generator, robot{type, id, calibration_sha256, calib_check},
protocol{mat, zones, trials, seed, schedule, reset, time_limit, task, policy}, trials[{index, zone, outcome,
failure_category, note, video, recorded}], summary{n, successes, rate, lb95, ub95, zone_map, failure_categories}}`,
validated by `benchtop_real.evaluation.RealEvalLog`; the summary is recomputed and every trial checked against the
plan on load (ADR-046).

`protocol.mat` names the printed grid mat. `benchtop_real.mat` generates mat `benchtop-grid-3x3-v1` (ADR-049): one
250 × 358 mm drawing in base-frame millimetres (zones, base edge, ArUco corner markers, touch points, ruler), rendered
to SVG and to a dependency-free PDF, on one sheet (A3, US Tabloid) or two taped sheets (A4, US Letter), with its
geometry as `mat.json`. Changing any printed dimension needs a new mat id.

Each task carries an integer `task_version` bumped whenever its physics, randomization or success logic changes;
results recorded against an older `task_version` are flagged as stale by `--verify` and the report.

All models are Pydantic v2, export JSON Schema to `docs/reference/schemas/`, and carry `schema_version` with explicit
migration functions.

## 6. Compat layer (`benchtop_core.compat`)

The single place that knows LeRobot's API (with one sibling exception: `benchtop_core.policies`, which contains the
small `benchtop_mlp` LeRobot policy plugin used in P3 and therefore imports `lerobot` and `torch`; see ADR-007). Surface:

| Function | Purpose |
| --- | --- |
| `load_policy(path, device="cpu", *, rename_map=None, threads=1) -> LoadedPolicy` | Load a pretrained policy and its processors; normalize `PolicyOutput`, tensor and chunk returns; `reset(seed)` seeds torch per episode (ADR-034) |
| `read_policy_card(path) -> PolicyCard`, `resolve_device(device) -> str` | A checkpoint's inputs and action shape without loading weights; `auto`/`cpu`/`cuda[:N]`/`mps` checked against this machine |
| `open_dataset(repo_or_path) -> DatasetView` | Read-only access to frames, episodes, metadata, stats, videos |
| `make_hub_env(path, **kwargs)` | Load an EnvHub folder through LeRobot (contract tests) |
| `lerobot_version()` | Report and verify the pinned range |
| `connect_so101(...)` | Hardware access for `benchtop_real` (follower/leader read-only by default) |

Contract tests in `packages/benchtop-core/tests/compat/` pin observable behaviour. A scheduled CI job runs them against
LeRobot `main` and opens an issue when they break (the "upstream canary").

## 7. Process and runtime model

- Everything runs locally; no services. Hub access is optional (download datasets/checkpoints, push results if the
  learner wants).
- Long runs (`grade`, `demo`) show Rich progress, are interruptible, and resume from a partial results file.
- Logs: structured (JSON lines) under `outputs/benchtop/logs/`; human output to the console.
- Configuration precedence: CLI flags > `benchtop.toml` in the project > defaults.

## 8. Error handling and UX rules

- Every user-facing error has: what happened, the likely cause, and the next command to run (often `benchtop doctor`).
- The grader never silently changes a rubric; mismatches between policy inputs and rubric `policy_inputs` are errors.
- Hardware commands default to read-only and print a safety checklist before any motion.

## 9. Versioning and releases

- Semantic versioning for all packages, released together (one version for the monorepo).
- `schema_version` for rubrics, results and reports, independent of package versions.
- Supported matrix per release: LeRobot minor, MuJoCo minor, Python 3.12 and 3.13, Linux and macOS.

## 10. Security and privacy

- No telemetry. No network calls except explicit Hub downloads/uploads.
- Secrets (HF tokens) are read only from the environment or the HF CLI cache; never logged, never written to results.
- `gitleaks` in pre-commit and CI. EnvHub exports contain no credentials.
