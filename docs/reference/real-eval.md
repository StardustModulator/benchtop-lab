---
title: Real evaluation
description: How benchtop real eval runs the real-arm evaluation protocol on the grid mat — the trial plan, the reset, what to enter after each trial, the Wilson interval, the zone heatmap and how the result reaches the report card.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Real evaluation

`benchtop real eval` is the logbook of a real-arm evaluation. It plans twenty trials on the 3 × 3 grid mat,
tells you where to put the object before each one, and asks how the trial ended. It saves the log after
every trial, then reports the success rate with its 95% interval and draws where on the mat the policy
succeeds and fails. It never moves or reads the arm: you run the policy with your own tools in between.
{ .lead }

Five terms carry this page:

- A **trial** is one run of the policy from the reset to the end: success, or a failure with its reason.
- The **grid mat** is a printed sheet divided into nine **zones**, `A1` to `C3`. Seen from above with the
  robot's base at the bottom edge, row `A` is nearest the robot and row `C` farthest; column `1` is on the
  robot's left and column `3` on its right. So `A1` is *near left* and `C3` *far right*.
- The **plan** is the zone of every trial, fixed before the first one from a seed.
- The **reset** is the fixed routine before every trial (below), so that trials differ only in the zone.
- The **95% Wilson interval** is the range of success rates that fits what you saw with 95% confidence;
  its **lower bound** is what P8's Pass is checked against
  ([ADR-006](../DECISIONS.md#adr-006-thresholds-use-the-wilson-95-lower-bound-and-are-calibrated-from-measurements)).

## The protocol

**Plan.** Twenty trials give every zone two trials, and two zones, drawn at random without replacement, a
third (PLAN §9's "about 2 per zone + 2 random"). The order is shuffled from the seed (`--seed`, default 0),
so slow drift during a session (a motor warming up, the daylight changing) spreads over the zones instead of
piling onto the last ones. The same seed always gives the same plan. `--trials` takes 9 to 200; every zone
gets `trials // 9` trials and `trials % 9` zones one more.

**Reset.** Before every trial (procedure `benchtop-reset-v1`):

1. Put the follower in the same start pose as every other trial.
2. Clear the mat: only the object, and the goal if the task has one, stay on it.
3. Place the object centred on the zone's cross, its edges parallel to the grid lines.
4. Check that the cameras and the lights have not moved.
5. Start the video, then the policy; nobody touches the arm or the object until the trial ends.

**Outcome.** A trial succeeds only when the task's full success condition holds at the end, without anyone
touching the arm or the object, within the time limit (`--time-limit`, default 60 s). Anything else is a
failure, and you choose why from the list below. A trial is never repeated or left out: if something went
wrong with the setup, record it as a failure (usually *Other*) and say what happened in the note.

**Failure categories.** The first ten are the simulator's
[failure taxonomy](../concepts/failure-taxonomy.md), with the same names, so a real run can be compared
with a simulated one category by category. The last two only happen on a real arm.

| # | Category | Choose it when |
| ---: | --- | --- |
| 1 | Never reached | The gripper never got to the object or the target. |
| 2 | Missed grasp | The gripper reached the object but never held it. |
| 3 | Dropped in transport | The object was grasped, then fell. |
| 4 | Misplaced | The object was moved but did not end at the goal. |
| 5 | Not released | The object reached the goal, but the gripper held on. |
| 6 | Wrong object | The arm moved an object other than the named one. |
| 7 | Collision | The arm or the object ran into the table, an obstacle or the bin. |
| 8 | Hesitation | The arm stopped moving and the time limit ran out. |
| 9 | Jitter | The arm shook instead of moving smoothly. |
| 10 | Unstable grasp | The object was held but kept slipping. |
| 11 | Safety stop | You stopped the arm or cut its power before the trial ended. |
| 12 | Other | None of the above; say what happened in the note (required). |

!!! warning "Safety"
    The policy, not this logger, moves the arm. Keep a hand near the follower's power switch: unplugging its
    power is the emergency stop. Run an untested policy slowly first, and stop it the moment it heads for the
    table edge, the camera or a person. A trial you stop is a *Safety stop* failure.

## Run an evaluation

Check the calibration first ([Calibration check](calib-check.md)); the log records the follower's id and the
SHA-256 of its calibration file from that report, so the result can be traced to the calibration it ran with:

```bash
benchtop real eval --task "pick_place: cube into the bin" \
  --policy outputs/train/act_so101/checkpoints/last/pretrained_model \
  --calib-check outputs/benchtop/real/calib-check/calib-check.json
```

Without a calibration-check report, `--robot-id` (and `--calibration-dir` if the file is not in LeRobot's
default folder) names the follower; the log then records the hash of `<robot-id>.json` directly. A report from
`benchtop real calib-check --rehearse` is refused: it checked two simulated arms, not yours.

Predict before you run it: with the default plan, how many trials does zone `C3` get, and how many
successes out of 20 does a lower bound of 40% take? Then run it. Each trial looks like this (answers typed
after the prompts):

```text
Trial 3 of 20 · zone C3 (far right) · 1 success so far
  Reset, place the object on the C3 cross, start the video, then run the policy (time limit 60 s).
  Outcome: s success, f failure (q stops and saves): f
  What went wrong?
   1 Never reached        The gripper never got to the object or the target.
   2 Missed grasp         The gripper reached the object but never held it.
   …
  12 Other                None of the above; say what happened in the note.
  Category (1–12): 2
  Note (optional, Enter to skip): Closed early; the cube was at the far edge.
  Video [videos/trial-03.mp4] (Enter accepts it, - for none, or a path relative to outputs/benchtop/real/eval):
  • No file at videos/trial-03.mp4 yet; copy the video there before you hand the log in.
```

Enter accepts the suggested video path, relative to the output folder (`--video-pattern` changes it;
`{index}` is the trial number). Record each trial's video there with your camera or with `lerobot-record`'s
videos. A path you type is also read from the output folder (`~` works); one outside it is stored in full,
with a warning, because the log would then show your home folder (and P8's grader does not count a video
outside the hand-in). The logger says at once when there is no
file at the path yet. An answer it cannot read is asked again; `q` at any prompt stops after the last saved
trial, without saving the trial you were entering.

The last trial ends with the summary. This is the output of a complete run in which zone `C3` failed both
times (the run on this page was driven by piping the answers in, so the trial prompts are not shown):

```text
✓ Real evaluation complete
15 of 20 trials succeeded (75%). With 95% confidence the true success rate is between 53% and 89%.
P8 Pass bar: lower bound 53% ≥ 40% ✓ met

Successes by zone (robot base below the near row):
          left  centre   right
far     C1 2/3  C2 2/2  C3 0/2
middle  B1 1/2  B2 2/2  B3 3/3
near    A1 1/2  A2 2/2  A3 2/2

Failures: Missed grasp 2, Dropped in transport 1, Collision 1, Unstable grasp 1
▲ No video file yet for trials 1–20: copy the videos to the paths in the log.
Wrote outputs/benchtop/real/eval/real-eval.json
Wrote outputs/benchtop/real/eval/real-eval.md
Wrote outputs/benchtop/real/eval/zone-heatmap.svg
```

Explain: `C3` got two trials (only `B3` and `C1` drew a third), and on 20 trials a lower bound of 40% needs
13 successes. Fifteen clear it, but the interval is still 36 percentage points wide: twenty trials say
"somewhere between about half and nine in ten", not "75%".

### Stop and resume

The log is saved after every trial. Type `q` (or press Ctrl-C, or close the input) to stop; continue later
with the same output folder:

```bash
benchtop real eval --resume
```

A resumed run keeps its plan, task, policy, time limit and arm; passing a different `--trials`, `--seed`,
`--task`, `--policy`, `--time-limit` or another arm or calibration is refused. `--resume` on a finished log
only rewrites the reports. An existing log is never overwritten: a new evaluation needs another `--out`. The exit status is 0 when
every planned trial is logged and 2 when the run stopped early or could not start.

## The zone heatmap

<figure markdown>
  ![Success by zone of the grid mat for the run above: 15 of 20 trials succeeded; zone C3, far right, failed both of its trials; every other zone succeeded at least once.](assets/real-eval-zone-heatmap.svg){ width="560" }
  <figcaption>The zone heatmap of the run above (<code>zone-heatmap.svg</code>). Each card is a
  zone of the mat seen from above, robot base at the bottom; the count and the rate are written on it,
  and the fill follows the colour-blind-safe cividis scale from light (0%) to dark (100%).</figcaption>
</figure>

A zone has only two or three trials, so one zone's rate is very uncertain: 0 of 2 is compatible with a true
rate up to about 66%. Read the map for *where* the policy fails — a whole far row, one corner, the side
away from the camera — and the overall interval for *how often*. A pattern like the one above (the far-right
corner fails, everything else mostly works) usually points at the data: were there demonstrations that
started in that corner?

## The report and the report card

The output folder holds:

| File | What it is |
| --- | --- |
| `real-eval.json` | The log (`RealEvalLog`, [schema](schemas/real-eval.schema.json)): the robot, the protocol with its plan, every trial and the summary. Loading it recomputes the summary and checks every trial against the plan, so an edited number does not load. |
| `real-eval.md` | The report: the headline with the interval, the P8 Pass bar (provisional until a complete run of 20 trials), the run's details, the zones (table and heatmap), the failures by category, every trial with its note and video, notes (missing videos, an unrecorded or failed calibration) and the protocol. |
| `zone-heatmap.svg` | Figure 1 for your run; it paints its own background and has a dark variant. |

`--checks PATH` also writes the summary numbers into a project's `checks.json` (keeping the numbers already
there), which is how a real evaluation reaches the [report card](../guides/grading.md#read-the-report-card): a
rubric's `check` criteria compare them, and an `image` artifact can require the heatmap.

| Check id | Value |
| --- | --- |
| `real_trials` | Trials run |
| `real_complete` | 1 when every planned trial has been run, else 0 |
| `real_successes` | Trials that succeeded |
| `real_success_rate` | Success rate (0–1), left out before the first trial |
| `real_success_lb95` | Lower bound of the 95% Wilson interval (0–1), left out before the first trial |
| `real_zones_tested` | Zones with at least one trial (of 9) |
| `real_zones_succeeded` | Zones with at least one success (of 9) |
| `real_videos` | Trials whose video file exists (relative paths read from the output folder) |

Each run replaces every `real_*` number from an earlier run, so a shorter run cannot leave an old lower
bound behind. A short or unfinished run has a lower bound too (three successes in three trials: 43%), so a
rubric must also ask for the trials and a finished run. For P8 this reads, for example, `{check: real_trials,
op: ">=", value: 20}`, `{check: real_complete, op: ">=", value: 1}` and `{check: real_success_lb95, op: ">=",
value: 0.40}` for Pass, and `{check: real_zones_tested, op:
">=", value: 9}` with the heatmap artifact for the success map of Merit (PLAN §5.3; see P8's
[`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p8_real_arm/rubric.yaml)). The terminal and `real-eval.md` call the P8 Pass bar *provisional* until a complete run
of at least 20 trials. For a project without a checker the grader reads `checks.json` from the project
folder ([What else the rubric reads](../guides/grading.md#what-else-the-rubric-reads)). P8 has one: its
checker recomputes these numbers from `real-eval.json` itself and ignores `checks.json`, and it counts a
video only when it is a non-empty file inside the hand-in that no other trial names, so `real_videos` in the
report card can be lower than the number `--checks` wrote.

## Options

```bash
benchtop real eval --help
```

| Option | Default | What it does |
| --- | --- | --- |
| `--task` | (required) | What the policy must do, in your words. |
| `--policy` | (required) | Which policy runs: its checkpoint path or Hub id. |
| `--calib-check` | — | The follower's `calib-check.json` (not a rehearsal): names the arm and its calibration. |
| `--robot-id`, `--calibration-dir` | — | Name the follower without a calibration-check report. |
| `--trials` | 20 | Trials to plan, 9–200. |
| `--seed` | 0 | Seed of the plan. |
| `--time-limit` | 60 | Seconds a trial may run. |
| `--video-pattern` | `videos/trial-{index:02d}.mp4` | Suggested video path per trial, relative to `--out`. |
| `--checks` | — | Also write the summary numbers into this `checks.json`. |
| `--resume` | off | Continue the log in `--out`, or rewrite its reports when it is complete. |
| `--out` | `outputs/benchtop/real/eval` | Folder of the log and the reports. |
