---
title: Grade a project
description: Grade your policy with benchtop grade on held-out exam seeds, compare two policies, run a quick practice grade, read the report card, and verify a results.json.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Grade a project

`benchtop grade` runs your policy on a project's exam suites, checks every Pass, Merit and Distinction
criterion in the project's `rubric.yaml`, and writes the outcome to `results.json` and a report card. The grade
is the same on any machine that runs the same seeds, and anyone can check it with `--verify`.
{ .lead }

Four terms carry this page:

- A **suite** is a set of episodes graded together: one task, one seed split, an optional perturbation and an
  episode count, as the rubric lists them.
- **Exam seeds** are the held-out seeds a project is graded on. They are derived from the project's *exam
  salt* (its `exam_salt`, or its name), so they never overlap the `train` seeds demonstrations use or the
  `val` seeds you tune on.
- A **criterion** is one requirement of a grade level, such as "the lower bound of the 95% interval of the
  success rate on `nominal` is at least 0.60", "the scaling plot exists" or "the reflection has 150 words".
- The **run folder** holds everything one grade produced: `results.json`, the report cards (`report.html`,
  `report.md`), the resume files and the episode videos. It defaults to `outputs/benchtop/grade/<project>/`.

## Grade one policy

Run from the repository root (prefix with `uv run` in a source install). On a Linux machine without a display,
set `MUJOCO_GL=egl` so the grader can film episodes; `benchtop doctor` checks this.

```bash
benchtop grade p3 --policy outputs/train/act/checkpoints/last/pretrained_model
```

`p3` is the project's short name; its folder name (`p3_first_policy`), the folder itself or the
`rubric.yaml` path work too. `--policy` takes:

| What you pass | What is graded |
| --- | --- |
| A `pretrained_model/` folder (or a checkpoint folder holding one) | A LeRobot checkpoint, run with its saved processors, on the inputs the rubric grants |
| `owner/name` | The same, downloaded from the Hugging Face Hub |
| `package.module:object` | Your own Python function or class (see `CallableAdapter`) |
| `episodes.npz` or a folder of `<seed>.npy` | Recorded joint targets, replayed per seed |
| `expert` | The task's scripted expert, a useful reference point |

The grader checks the checkpoint against the rubric before any episode runs: a policy that reads a camera or
object state the rubric does not grant is refused, with the input named. It then prints each suite as it
runs, and the grade at the end. Here is the end of a run on a small two-suite `reach` test project:

```text
Suites
Policy   Suite     Successes   Rate   95% interval
──────────────────────────────────────────────────
policy   nominal         4/4   1.00   [0.51, 1.00]
policy   light           3/3   1.00   [0.44, 1.00]

Criteria
Level         Criterion                        Status      Detail
Pass          success_rate on nominal          ✓ met       success rate: 1.00 ≥ 0.50 (nominal 4/4 successes)
Merit         reflection why                   ✓ met       8 words ≥ 5
Distinction   success_lb95 on nominal, light   ✕ not met   min lower bound of the 95% interval of the success
                                                           rate over 2 suites (nominal 0.51, light 0.44):
                                                           0.44 not ≥ 0.90 (nominal 4/4, light 3/3 successes)

Grade: ✓ Merit
```

Notice the Distinction row: every episode succeeded, yet the criterion is not met. Seven episodes cannot show a
success rate of at least 0.90 with 95% confidence; the lower bound of the interval is what counts (see
[The Wilson interval](../concepts/wilson-interval.md)). More episodes narrow the interval.

Grades are cumulative: Merit needs every Pass criterion too, and Distinction needs Merit.

### What else the rubric reads

Criteria that are not about episodes read files in the project folder (or the folder `--submission` names):

| File | Holds | Example |
| --- | --- | --- |
| `reflections.md` | One `## <id>` section per reflection; the first word of the heading is the reflection's id | `## scaling_explanation` then your answer |
| `checks.json` | One number per project check, written by the project's own tools | `{"fk_error_mm": 0.42}` |
| Artifact paths | The files the rubric's `artifacts` list, at those paths | `outputs/scaling.png` |

An artifact counts only if it is a real file of its type: an empty file, or a `.png` that is not a PNG, does not.

### Projects that grade no policy

P0 grades no policy: its rubric has no suites, only checks, files and reflections (a *checks-only* rubric).
Run `benchtop grade p0` (or `benchtop grade .` in its folder) without `--policy`. Its checker measures each
check from your files (the doctor report, the dataset and its recording log, the quiz answers, the replay
log) instead of reading a `checks.json` you wrote, prints what it measured and where from, saves the numbers
as `checks.json` in the run folder, and writes the usual report card without the episode sections.
`--policy`, `--suites` and `--episodes` are refused, since there is nothing to run; `--verify` checks the
rubric and the recorded criteria. The checker reads files you made, so it catches mistakes and makes
misreporting harder, but it cannot see who pressed the keys: P0 runs on the honour system, like every quiz key.

## Compare two policies

Projects 3 to 5 grade two policies on the same seeds. Name each one as the rubric does:

```bash
benchtop grade p3 --policy mlp_bc=outputs/train/mlp/checkpoints/last/pretrained_model \
                  --policy act_state=outputs/train/act/checkpoints/last/pretrained_model
```

The output adds a comparison per suite: the difference in success rate, A minus B, with its 95% Newcombe
interval. The policies differ only when that interval excludes zero; otherwise the run cannot tell them apart,
however the two rates look ([Comparing policies](../concepts/comparing-policies.md)).

## Practice runs

A full grade can take a while. Two options give a quicker answer, marked as practice, never as the official
grade:

```bash
benchtop grade p3 --policy act=... --episodes 20          # 20 episodes per suite
benchtop grade p3 --policy act=... --suites nominal        # only the nominal suite
```

`results.json` records `"official": false`, and the output says "practice run, not official". A practice run
goes to its own run folder (`outputs/benchtop/grade/<project>-practice/`) with its own resume files, so it never
overwrites or mixes with an official run.

## Interrupted runs

Press <kbd>Ctrl</kbd>+<kbd>C</kbd> at any time. Every finished episode is already saved, so rerunning the same
command continues where it stopped. The resume files are keyed by the policy's identity (its weights, code or
recording) and by the task's version: retrain a checkpoint in place, or update Benchtop Lab to a changed task,
and the next run starts those episodes over instead of mixing old and new ones.

## Read the report card

Every grade also writes two report cards beside `results.json`: `report.html`, a single page you can open
offline, print as a PDF or attach to a portfolio, and `report.md`, the same content as Markdown tables for
GitHub or a pull request. `benchtop grade` prints where the page is:

```text
Grade: ✓ Merit
Results: outputs/benchtop/grade/p0_demo/results.json
Report:  outputs/benchtop/grade/p0_demo/report.html
```

That run graded a small `reach` test project with two policies, the scripted `expert` and one that never
moves (`benchtop_grade.adapters:hold_position`), on six episodes per suite with videos on. The page has, in
order:

| Section | What it shows |
| --- | --- |
| Header and key numbers | The grade, the headline success rate with its 95% interval, criteria met, episodes, failures |
| Grade and criteria | Every rubric criterion with ✓ Met or ✕ Not met and the grader's sentence |
| Success by suite | Each rate as a point with its 95% Wilson interval as whiskers, the rubric's lower-bound thresholds, and how many episodes would narrow the interval to ±0.05 |
| Comparisons | For two policies: the difference on the same seeds with its 95% Newcombe interval |
| Robustness | How much each perturbation changed the rate against the unperturbed suite of the same task and split |
| Stage funnel | How many episodes reached each stage of the task, so you can see where episodes are lost |
| Failure taxonomy | What went wrong in the failed episodes (see [Failure taxonomy](../concepts/failure-taxonomy.md)) |
| Failure gallery | The first frame of each failed episode, with its thumbnail and full video when it was filmed |
| Reflections | Your answers from `reflections.md`, under the rubric's questions |
| Reproduce this run | The commands that re-run, verify and rebuild it, the policies' checkpoints, and the machine |

The Success section also says in plain words what a threshold needs. In that run it reads: "on `nominal`'s 6
episodes a lower bound of at least 0.50 needs all 6 successes; this run had 6." Six out of six is a rate of
1.00, yet the interval is still [0.61, 1.00], and about 35 episodes would narrow it to ±0.05.

The page fetches nothing from the network: its fonts, charts and gallery stills are inside the file. The
thumbnails and videos stay in the run folder and open from the links, so keep `report.html` next to
`artifacts/` when you share the folder.

To rebuild the report cards, for example after editing `reflections.md` or for a `results.json` someone sent
you, run:

```bash
benchtop report outputs/benchtop/grade/p0_demo
```

```text
✓ Report cards written.
HTML:     outputs/benchtop/grade/p0_demo/report.html
Markdown: outputs/benchtop/grade/p0_demo/report.md
```

`--out FOLDER` writes them somewhere else (the video links still point at the run folder), `--submission
FOLDER` reads `reflections.md` from another folder, and `--rubric` names the rubric when the project folder is
not here. The rubric's title and questions are shown only if the file is unchanged since the run; otherwise
the report says so and shows the ids.

## Verify a result

```bash
benchtop grade p3 --verify outputs/benchtop/grade/p3_first_policy/results.json
```

Verification reads the file, then:

1. flags a **stale** grade: a task whose `task_version` is newer in this install than in the run (the task's
   physics, randomization or success check changed, so the grade must be redone);
2. checks that the rubric file, the exam salt, every suite's seeds and the checkpoint weights are the ones the
   run used, and re-evaluates every metric criterion from the recorded episodes;
3. re-runs a random sample of each suite's seeds (`--sample 5` by default) and compares each outcome with its
   record. The sample is drawn from a fresh random seed that the output prints; pass `--sample-seed` with that
   number to repeat the same check.

A results file names the policies it graded. `--verify` reloads checkpoints, recordings and the expert from
those names, but it never runs Python code or downloads a model just because a results file says so: for a
`module:object` policy or a Hub id, pass it again with `--policy NAME=TARGET`.

On the machine type that recorded the run (same OS, architecture and MuJoCo version) episodes are
deterministic, so every re-run must match exactly. On another platform, contact physics can differ in the last
floating-point digits; there only success and the instruction are compared, and up to one in ten re-runs (at
least one) may differ in success. The instruction comes from the seed, not the physics, so a different
instruction always fails the check.
The command exits with status 0 only when the grade stands.

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `--policy`, `-p` | (required) | `NAME=PATH` or `PATH`; repeat for comparisons |
| `--submission DIR` | the project folder | Where artifacts, `reflections.md` and `checks.json` are read |
| `--suites a,b` | every suite | Practice run on some suites |
| `--episodes N` | the rubric's counts | Practice run with N episodes per suite |
| `--out DIR` | `outputs/benchtop/grade/<project>` | The run folder |
| `--workers N` | processors − 1 | Worker processes per suite; results are the same for any N |
| `--device` | `cpu` | `cuda`, `cuda:N`, `mps` or `auto` for checkpoints; a GPU runs one worker |
| `--rename-map JSON` | none | lerobot-eval's `--rename_map`, for a checkpoint trained with other camera names |
| `--videos/--no-videos` | on | Film failures and sampled successes for the report |
| `--verify FILE` | | Verify a `results.json` instead of grading |
| `--batch DIR` | | Grade a folder of submissions ([Batch grading](batch-grading.md)) |

Exit status: 0 when graded (or verified), 1 when something failed, 130 when interrupted.
