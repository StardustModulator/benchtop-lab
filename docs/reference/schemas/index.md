---
title: File formats
description: The rubric.yaml, results.json, doctor report, annotations, calibration, clinic and real-evaluation formats, their JSON Schemas, and how versions and migrations work.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# File formats

Benchtop Lab reads and writes nine file formats. The two the grader depends on are the hand-written
`rubric.yaml` and the machine-written `results.json`. Each format is validated by a Pydantic model and has a
published JSON Schema generated from that model, so the schema and the code cannot disagree.
{ .lead }

- **`rubric.yaml`**, written by the project author. Schema: [`rubric.schema.json`](rubric.schema.json);
  model: [`Rubric`](../api/benchtop_grade.md#benchtop_grade.models.Rubric); current version: 1.
- **`results.json`**, written by `benchtop grade`. Schema: [`results.schema.json`](results.schema.json);
  model: [`Results`](../api/benchtop_grade.md#benchtop_grade.models.Results); current version: 1.
- **The doctor report**, written by the dataset doctor. Schema:
  [`doctor-report.schema.json`](doctor-report.schema.json); model:
  [`DoctorReport`](../api/benchtop_data.md#benchtop_data.models.DoctorReport); current version: 1.
- **Dataset annotations**, written by a person after recording a dataset (for example, which real episodes
  succeeded). Schema: [`dataset-annotations.schema.json`](dataset-annotations.schema.json); model:
  [`DatasetAnnotations`](../api/benchtop_data.md#benchtop_data.annotations.DatasetAnnotations); current version: 1.
- **Calibration fingerprints**, saved from a dataset you trust to check later recordings of the same arm.
  Schema: [`calibration-fingerprint.schema.json`](calibration-fingerprint.schema.json); model:
  [`CalibrationFingerprint`](../api/benchtop_data.md#benchtop_data.calibration.CalibrationFingerprint); current
  version: 1.
- **Clinic cases**, written by `benchtop clinic generate` as each case's `case.json` (see
  [Debugging clinic cases](../clinic.md)). Schema: [`clinic-case.schema.json`](clinic-case.schema.json); model:
  [`CaseFile`](../api/benchtop_lab.md#benchtop_lab.clinic.models.CaseFile); current version: 1.
- **Clinic diagnosis sheets**, a P7 learner's answers in `outputs/diagnoses.yaml`, started by
  `benchtop clinic sheet` (see [The diagnosis sheet](../clinic.md#the-diagnosis-sheet)). Schema:
  [`clinic-diagnoses.schema.json`](clinic-diagnoses.schema.json); model:
  [`DiagnosisSheet`](../api/benchtop_lab.md#benchtop_lab.clinic.diagnosis.DiagnosisSheet); current version: 1.
- **Clinic deployment records**, written by `benchtop clinic deploy` as `deployment.json` in the deployed case
  folder (see [Deploying a policy in its case](../clinic.md#deploying-a-policy-in-its-case)). Schema:
  [`clinic-deployment.schema.json`](clinic-deployment.schema.json); model:
  [`DeploymentRecord`](../api/benchtop_lab.md#benchtop_lab.clinic.models.DeploymentRecord); current version: 1.
- **Calibration check reports**, written by `benchtop real calib-check` as `calib-check.json` (see
  [Calibration check](../calib-check.md)). Schema: [`calib-check.schema.json`](calib-check.schema.json); model:
  [`CalibCheckReport`](../api/benchtop_real.md#benchtop_real.calib.models.CalibCheckReport); current version: 1.
- **Real evaluation logs**, written by `benchtop real eval` as `real-eval.json` after every trial (see
  [Real evaluation](../real-eval.md)). Schema: [`real-eval.schema.json`](real-eval.schema.json); model:
  [`RealEvalLog`](../api/benchtop_real.md#benchtop_real.evaluation.models.RealEvalLog); current version: 1.

## `rubric.yaml`

A *rubric* says what the grader runs for a project and what each grade needs. It has four parts:

- **Suites.** A suite is a set of episodes graded together: a task, a seed *split* (`exam` for grading), an
  optional *perturbation* (one of eight families, severity 1–3) and an episode count.
- **Criteria** for Pass, Merit and Distinction. Levels are cumulative: Merit needs every Pass criterion too, and
  Distinction needs Merit. A criterion's kind is decided by its key: `metric`, `artifact`, `reflection` or
  `check`.
- **Artifacts and reflections.** Files the learner produces (a plot, a dataset, a comparison of two policies)
  and questions they answer in writing.
- **Checks.** Project-specific measurements, such as forward-kinematics error, that `check` criteria threshold.

```yaml title="projects/p3_first_policy/rubric.yaml (abridged)"
schema_version: 1
project: p3_first_policy
title: "Your first policy"
task: pick_place
policies: [mlp, act]
policy_inputs: [state, environment_state]
suites:
  - {id: nominal, split: exam, episodes: 100}
  - {id: practice, split: val, episodes: 30}
artifacts:
  - id: comparison
    kind: comparison
    policies: [mlp, act]
    suites: [nominal]
reflections:
  - id: exam_comparison
    prompt: "Compare your two policies on the exam."
grades:
  pass:
    # the better of the two policies' lower bounds must reach 0.30
    - {suite: nominal, metric: success_lb95, op: ">=", value: 0.30, policies: [mlp, act], aggregate: max}
  merit:
    - {artifact: comparison}
    - {reflection: exam_comparison, min_words: 80}
```

A robustness suite adds a perturbation. P1's rubric, for example, grades its expert under heavier objects with
`{id: mass, split: exam, episodes: 100, perturbation: {family: object_mass, severity: 2}}`.

Success thresholds use `success_lb95`, the lower bound of the 95% Wilson interval, rather than the raw success
rate, so a lucky small sample cannot pass ([ADR-006](../../DECISIONS.md#adr-006-thresholds-use-the-wilson-95-lower-bound-and-are-calibrated-from-measurements)).
Quote comparison operators (`op: ">="`): an unquoted `>` starts a folded block in YAML.

A `comparison` artifact is met when both policies ran the same seeds of every listed suite and, when both are
checkpoints, their weights differ. An ablation adds `ablated_cameras` (P4's `ablated_cameras: [wrist]`): then
the first policy's checkpoint must declare each listed camera as an input and the second's must not.

### Checking a rubric in your editor

Editors that use the YAML language server (VS Code with the Red Hat YAML extension, Neovim, Zed, JetBrains IDEs)
underline mistakes and show each field's description as you type. Make this the first line of the rubric:

```yaml
# yaml-language-server: $schema=https://stardustmodulator.github.io/benchtop-lab/reference/schemas/rubric.schema.json
```

### What is checked when a rubric loads

The JSON Schema covers field names, types and ranges. Loading a rubric with `benchtop_grade.documents.load_rubric`
also checks what a schema cannot express, and reports every problem with its location in one message:

- every `suite`, `artifact`, `reflection`, `check` and `policy` a criterion names exists;
- ids are unique within suites, artifacts, reflections, checks and policies;
- a metric applies to the suite's task: `wrong_object_rate` only to `sort`, `route_share` and `collision_rate`
  only to `obstacle_place`, `drop_rate` only to tasks with a grasp;
- several suites, or `group_by`, come with an `aggregate` (`mean`, `min` or `max`);
- Distinction criteria are only allowed when there are Merit criteria;
- a key written twice is an error (plain YAML would silently keep the last one), and artifact paths stay inside
  the project folder.

## `results.json`

The grader writes one results file per run. It records the environment fingerprint (operating system, Python,
package versions, commit), the SHA-256 of the rubric and of the seed lists, every episode of every suite for every
graded policy, the comparisons between policies, and the grade with one result per criterion.

Summary numbers must agree with what they summarise. When the file loads:

- a suite's `successes`, `rate`, stage funnel and failure-category counts are recomputed from its episodes, and
  its `lb95` and `ub95` must be the 95% Wilson interval of those counts;
- a comparison's rates must match the two suite results, both policies must have run the same seeds, and its
  `diff_lb95` and `diff_ub95` must be the 95% Newcombe interval of the two suites' counts;
- a criterion result's `met` must agree with its observed value and threshold, and the grade must be the one the
  criterion results earn.

Interval bounds are recomputed at 95% confidence with [`benchtop_core.stats`](../api/benchtop_core.md#statistics),
and a stored bound may differ from the recomputed one by at most 0.0001. A bound stored to four decimals, rounded
to the nearest or outward, still loads. A bound at another confidence level does not, and neither does one from a
different method (such as the normal-approximation interval) at the episode counts Benchtop uses; the methods
only agree to within 0.0001 on suites of about a thousand episodes or more.

A truncated file, or an edit to any of these numbers, is refused instead of producing a misleading report card.

## The doctor report

The [dataset doctor](../dataset-doctor.md) describes the dataset it examined (Hub id or folder, format version,
fps, robot type, episode and frame counts, features), the thresholds it used, one outcome per check (`passed`,
`warned`, `failed` or `skipped` with its reason) and every finding with its severity, evidence, affected episodes
and fix.

As with `results.json`, the summary must agree with what it summarises. When a report loads, each check's status
and penalty are recomputed from its findings, and the score from the checks; a skipped check may have no findings,
and every finding must belong to a check that ran. A report whose score was edited is refused.

## Dataset annotations

A real recording cannot say by itself whether an episode succeeded, so the person who recorded it can write an
annotations file and pass it to the doctor: one entry per episode with its `episode_index`, an optional `success`
(`true`, `false` or `null` when nobody judged it) and an optional `note`. Each episode appears at most once, and
unknown fields are refused, so a typo is an error instead of a silently missing label. The doctor's
[D9 check](../dataset-doctor.md#d9) shows an example and explains how the labels are used.

For workspace coverage, an entry can also give `start_positions`: where each object was on the episode's first
frame, object name → `[x, y]` in metres, in a frame fixed to the table. The file's optional `workspace` says
which area those positions should cover, a rectangle or a sector in the same frame. Both fields were added to
version 1 without changing its meaning, since files without them read as before; the
[D11 check](../dataset-doctor.md#d11) shows an example.

## Calibration fingerprints

A *calibration fingerprint* records where an arm rests before each episode starts, per joint: the median rest
pose over a dataset's episodes (`rest`), how much it varies (`spread`, a robust standard deviation) and how many
episodes were measured. Save one from a dataset you trust with `fingerprint(dataset).model_dump_json()` and pass
the file to the doctor with later recordings; its [D17 check](../dataset-doctor.md#d17) explains the comparison.
Each joint appears at most once.

## Versions and migrations

Every file states its `schema_version`. When a format changes, its version goes up by one and a *migration*, a
small function that rewrites a version-*N* document as version *N*&nbsp;+&nbsp;1, is added to the model. Older files
are upgraded step by step when they load, so a results file from an earlier release still opens. A file from a
newer release is refused with a message to upgrade Benchtop Lab.

!!! note "For contributors"

    After changing a model, regenerate the schemas with `uv run python -m benchtop_grade.schemas` (or
    `benchtop_data.schemas` for the doctor report, the annotations and the calibration fingerprint) and commit them; a test fails while the
    published files are out of date. If the change can break an existing file, bump
    `schema_version` and add a migration (see `benchtop_core.schema.VersionedModel`).
