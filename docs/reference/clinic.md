---
title: Debugging clinic cases
description: What benchtop clinic generates for project P7, how a learner's six cases follow from a seed, what a case folder holds, and how its policy is deployed.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Debugging clinic cases

The debugging clinic (project P7) hands each learner six broken cases. A case is a set of `pick_place`
demonstrations with one thing wrong, in the data or in the way the policy is deployed. The learner trains a
policy, finds what is wrong without being told, and fixes it. `benchtop clinic` generates the cases, the same
ones every time for the same seed.
{ .lead }

Four terms carry this page:

- A **fault** is the one thing wrong in a case. There are nine kinds, listed below.
- A **seed** is a whole number an instructor gives each learner. It decides which six faults the learner gets,
  in which order, and which demonstrations each case holds.
- The **deployment** is the simulated setup a trained policy is evaluated in: the task, where objects start,
  the frame rate, the cameras and what the policy observes.
- A **clean variant** is a case without its fault: the same demonstrations and the same deployment. Training on
  it gives the *clean baseline*, the success rate a fix is compared with.

## Generate your cases

```bash
benchtop clinic list                              # the nine diagnoses a case can call for
benchtop clinic generate --seed 7 --out cases     # your six cases, cases/case-1 … cases/case-6
benchtop clinic sheet --seed 7 --out outputs/diagnoses.yaml   # the empty diagnosis sheet (below)
```

Each case folder starts with a `BRIEF.md`: what the learner has, how the policy is deployed and what to hand
in. Nothing the command prints or writes names a case's fault.

| Option | Meaning |
| --- | --- |
| `--seed N` | Your seed; required. The same seed always gives the same cases. |
| `--out DIR` | Where the case folders go. A case never overwrites a folder that has files in it. |
| `--episodes N` | Demonstrations per case, 10 to 500 (default 50). |
| `--vision` | Make one of the six the vision case, which films the front camera (needs offscreen OpenGL). |
| `--case case-N` | Generate only this case (repeatable). |

Exit status: 0 when every case was written, 2 otherwise (with what happened, the likely cause and the next
command). A case is written into a hidden `.case-N.partial` folder and renamed when it is complete, so
an interrupted run leaves nothing half-written; the error says which `--case` options finish the job.

!!! note "How long it takes"
    The eight state-based cases record with the scripted expert and no rendering: six cases of 50
    demonstrations took 129 s on the 8-core build machine (`benchtop clinic generate --seed 7`). The vision
    case films 96 × 96 pictures from the front camera, which took about 37 s an episode on the same machine
    without a GPU, so it is opt-in.

## The nine diagnoses

`benchtop clinic list` prints the options a diagnosis chooses from. Every case carries exactly one of them; a
learner's six are six different ones.

| # | Diagnosis | What it means |
| ---: | --- | --- |
| 1 | `calibration-offset` | One joint's calibration differs between the recording arm and the deployment arm. |
| 2 | `camera-moved` | The camera moved between training and evaluation (the optional vision case). |
| 3 | `leader-in-view` | A cue present only while recording gives the answer away (like the leader arm in view). |
| 4 | `mixed-strategies` | Two different ways of doing the task are mixed in the demonstrations. |
| 5 | `wrong-fps` | The frame rate in the metadata is wrong. |
| 6 | `stale-stats` | The normalisation statistics are stale. |
| 7 | `action-lag` | Actions and states are misaligned by a few frames. |
| 8 | `idle-start` | The episodes start with idle frames. |
| 9 | `flipped-gripper` | The gripper's units are flipped. |

They are the data and setup problems behind most failed SO-101 projects in the research this project
started from ([PLAN §2](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/PLAN.md)). Some are visible to the [dataset doctor](dataset-doctor.md); others leave the data looking healthy and show
only when a trained policy is deployed.

## What a case folder holds

```text
cases/case-3/
  BRIEF.md       what you are handed: start here
  case.json      the case: seed, deployment, dataset digest (no fault)
  dataset/       a LeRobotDataset v3
    meta/benchtop/calibration-reference.json   rest poses measured on the deployment arm
```

The state-based cases hold, per frame, `observation.state` (the six joints), `observation.environment_state`
(17 numbers: the cube's and the box's position and orientation, then three readings of a tracker that watches
the leader arm), `action` and `next.success`, at 30 frames a second. Every state case has the same columns,
so no case stands out before its data are opened. The vision case holds `observation.state`, `action` and
`observation.images.front`, a 96 × 96 video, and no object poses: its policy has to find the cube in the
pictures. Every episode is a successful
demonstration by the scripted expert, from the case's own block of `train` seeds, so no two cases share an
episode and the `val` and `exam` seeds stay unseen.

`case.json` is validated by [`CaseFile`](api/benchtop_lab.md#benchtop_lab.clinic.models.CaseFile); its JSON
Schema is [`clinic-case.schema.json`](schemas/clinic-case.schema.json). Its `digest` is a SHA-256 of the
dataset's frames (`benchtop_lab.clinic.build.dataset_digest`), so a checker can tell the generated dataset from
an edited one. It covers the state, environment state and actions, not the timestamps, the success labels or
`meta/stats.json`.

## How a case is deployed

`case.json`'s `deployment` says what a person setting up the robot would know: the task, the region objects
start in, the frame rate, the cameras and the names of the environment-state numbers. What they would not know,
such as a knocked camera or what the tracker reads at deployment, is not written down: an evaluation harness
derives it from the seed and the label. It takes the seed from its own list of learners, not from
`case.json`, which a learner can edit.

The deployed policy always receives every number `deployment.environment_state` names, in that order. A fix
may change the dataset, the training settings and which inputs the policy uses, never the deployment itself:
a policy that should ignore some readings selects its inputs by name.

```python
from benchtop_lab.clinic import CaseFile
from benchtop_lab.clinic.deploy import assigned_case, conditions, deployment_env, observe

case = CaseFile.model_validate_json(open("cases/case-3/case.json").read())
hidden = conditions(assigned_case(case), clean=case.variant == "clean")
env = deployment_env(case)  # a BenchtopEnv, with the hidden perturbation if any
obs, info = env.reset(seed=100_000)
policy_input = observe(obs, hidden)  # the observation the deployed policy sees
```

## The diagnosis sheet

A learner answers in one YAML file, `outputs/diagnoses.yaml` in the P7 project folder (ADR-059). PLAN asks
for "a diagnosis (multiple choice + free text)" for each case; the sheet holds both, and the fix:

```bash
uv run benchtop clinic sheet --seed 7 --out outputs/diagnoses.yaml   # the empty sheet; --vision to match
```

```yaml
schema_version: 1
kind: benchtop-clinic-diagnoses
seed: 7            # the seed the cases were generated from
vision: false      # true if they were generated with --vision
cases:
  case-1:
    diagnosis: action-lag      # a fault id from `benchtop clinic list`, or its number (7)
    evidence: >-
      What you looked at and what it showed (at least 30 words to count as explained).
    fix: >-
      What you changed, and how you checked it (at least 20 words to count as described).
```

`diagnosis` accepts a fault id in any letter case or its option number, and refuses anything else with the
list of options; a case left out, or with an empty diagnosis, counts as not answered. The sheet is validated by
[`DiagnosisSheet`](api/benchtop_lab.md#benchtop_lab.clinic.diagnosis.DiagnosisSheet); its JSON Schema is
[`clinic-diagnoses.schema.json`](schemas/clinic-diagnoses.schema.json).

`benchtop grade .` in the project folder marks it with P7's checker: it recomputes the answer key from the
sheet's `seed` and `vision`, counts the right diagnoses, the diagnoses with enough evidence and the fixes
described, and never says *which* diagnoses are wrong. If the generated cases are in `outputs/cases/`, every
`case.json` there must have the sheet's seed and `vision` and be an assigned case (not a clean variant), or
the sheet is not marked. Whether a fix restores success (`fixes_restored`, P7's Merit) is measured from
deployment records, next.

## Deploying a policy in its case

`benchtop clinic deploy` runs a trained policy the way a case says, with the hidden conditions applied, on the
`val` split's first 50 seeds (the same for every case and variant), and writes how often it succeeded into the
case folder as `deployment.json` (ADR-070):

```bash
uv run benchtop clinic deploy outputs/fixes/case-3 \
  --policy outputs/train/case-3/checkpoints/last/pretrained_model   # a learner's fixed policy
uv run benchtop clinic deploy outputs/clean/case-3-clean \
  --policy outputs/train/case-3-clean/checkpoints/last/pretrained_model   # the clean baseline
uv run benchtop clinic deploy outputs/cases/case-3 --policy expert   # can this case be solved at all?
```

A checkpoint is loaded with the inputs the deployment gives (joint state and the environment-state numbers in
the state cases, joint state and the front camera in the vision case) and selects among them by name, as in
training. Checkpoints holding pickled files or processor steps named by Python class are refused, since they
run code when loaded. `--policy expert` runs the scripted expert, which reads the simulator's own object
poses: it shows that a case's deployment can be solved, and is never counted by the grade.

The record ([`DeploymentRecord`](api/benchtop_lab.md#benchtop_lab.clinic.models.DeploymentRecord), schema
[`clinic-deployment.schema.json`](schemas/clinic-deployment.schema.json)) holds the case's label, seed,
`vision`, variant and deployment, the policy (`checkpoint` or `expert`, its path and a SHA-256 over its
files), the evaluation seeds and each episode's outcome. It never names the hidden conditions.

P7's checker compares, for each case, the learner's record in `outputs/fixes/case-N/deployment.json` with the
clean baseline's in `outputs/clean/case-N-clean/deployment.json`
(`benchtop_lab.clinic.harness.compare`). A fix restores its case when its success rate is at least the clean
baseline's minus 10 percentage points (PLAN §5.3, `fix_restores_within`, provisional). The two records are
compared only when they are of the same case, deployed the same way on the same seeds (at least 50), by two
different trained checkpoints; and only when the clean baseline succeeds in more than 10&nbsp;% of its
episodes, since otherwise even a policy that never succeeds would be "within 10 points" of it. The report
gives both rates for each deployed case, or why it was not compared, and never names a fault.

!!! warning "Provisional"

    No policy has yet been trained on the clinic's cases with the project's recipe, so how much each fault
    costs and whether 50 episodes and a 10-point bar tell a fix from chance are not measured (ADR-070).

## For instructors

Grading the diagnoses works on the honour system, like the open reference solutions: the code is public, so a
learner who reads it can work out their answer key.

The answer key is a pure function of the seed: `benchtop_lab.clinic.assign(seed)` returns the six cases with
their faults, and `assign(seed, vision=True)` the assignment with the vision case. Faults are ranked by a
SHA-256 digest of the seed and the fault, not by a random generator, so a seed's key never changes with the
NumPy version. Hand each learner a different seed; their cases then differ in order and in data.

The simulation is deterministic on one platform: generating a case twice on the same machine gives identical
frames (the same `digest`). Across operating systems and CPUs, MuJoCo's floating-point results can differ in
the last digits, so compare digests on one machine.

**Clean baselines.** `benchtop clinic generate --seed N --out baselines --clean` (left out of `--help`, since
a learner comparing a case with its clean variant would see the fault) writes each case's clean variant into
`case-N-clean`: the same seeds, without the fault. Train on each exactly as on its case to measure the baseline
a fix must come back to, then record it with `benchtop clinic deploy` (above) and give each learner the
`case-N-clean/deployment.json` files for their seed, to put in `outputs/clean/`. That is six trained
policies per seed in use (about 35&nbsp;minutes each on an 8-core CPU if P3's MLP time carries over;
provisional, not yet measured on the clinic). Clean variants of the
vision case film again (about 37 s an episode without a GPU).
