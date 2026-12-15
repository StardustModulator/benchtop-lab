---
title: Dataset doctor checks
description: What each dataset doctor check looks for, how serious each finding is, how the 0 to 100 score is computed, and how to fix what it finds.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Dataset doctor checks

The dataset doctor reads a LeRobot dataset, without changing it, and reports what would hurt a policy trained on
it: missing features, wrong units, badly timed frames, abandoned episodes, idle stretches, misaligned or jittery
actions, a chattering gripper, failed demonstrations, mixed strategies, objects that always start in the same
place or never in part of the workspace, identical start poses, a moved or stalling camera, changing
exposure, stale statistics, a recalibrated arm. Each problem is a
*finding* with a severity, the evidence, the episodes it affects and a fix. Every finding in a report links to
its check's section on this page.
{ .lead }

## Running the doctor

`diagnose` takes a dataset folder, a Hugging Face Hub id or a dataset already in memory. Here it examines a
synthetic SO-101 dataset (20 clean pick episodes from `benchtop_data.synthetic`), then the same dataset with six
frames dropped from episode 4:

```pycon
>>> from benchtop_data import diagnose
>>> from benchtop_data.synthetic import replace_episode, synthetic_dataset
>>> dataset = synthetic_dataset(20, seed=0)
>>> diagnose(dataset).score
100
>>> stamps = dataset.episodes[4].timestamp.copy()
>>> stamps[50:] += 0.2  # from frame 50 on, 0.2 s late: six frames are missing
>>> report = diagnose(replace_episode(dataset, 4, timestamp=stamps))
>>> report.score
97
>>> for finding in report.findings:
...     print(finding.check_id, finding.severity, finding.title, finding.episodes)
D2 warning Gaps between frames (dropped frames) (4,)
>>> print(report.findings[0].detail)
1 step longer than 1.5 frame periods in episode 4; the largest is 233.3 ms (expected 33.3 ms).

```

The report is a [`DoctorReport`](api/benchtop_data.md#benchtop_data.models.DoctorReport); its JSON form is
described by [`doctor-report.schema.json`](schemas/doctor-report.schema.json).

### On the command line

`benchtop data check` runs the same doctor on a dataset folder or a Hub id (`user/so101_pick`; add
`--revision` for a branch, tag or commit). It prints a table of the checks, with the points of the 100 each
one cost, the findings with their fixes, and a one-line verdict. Here it examines a dataset with two planted
problems (made by `benchtop data broken idle-start gripper-chatter --out bad_demo`; see
[Practise on broken datasets](#practise-on-broken-datasets)):

```console
$ benchtop data check bad_demo --out bad_demo-report
Dataset doctor  bad_demo
20 episodes · 2,287 frames · 30 fps · so_follower · LeRobotDataset v3.0

 Check   Name                      Status      Weight   Points lost
 ──────────────────────────────────────────────────────────────────
 D1      Schema and features       ✓ passed        20           0.0
 ⋮
 D4      Idle frames               ▲ warned        10           2.0
 ⋮
 D8      Gripper chatter           ▲ warned        10           1.5
 ⋮
 D11     Workspace coverage        – skipped       10             –
 ⋮
Findings
  ▲ warning  D4 · Idle frames at the start of episodes
    Episodes 2, 6, 9
    episodes 2, 6 and 9 are still for more than 1 s at the start (median 1.3 s, longest 1.4 s;
    5.3% of all frames). A policy trained on them learns to wait.
    Fix: trim the still frames at the start of each episode (keep about 1 s), or start and stop
    recording closer to the motion.
  ⋮
✓ Score 96/100: 0 errors, 2 warnings, 0 info. Passes --fail-on error.
Report:   bad_demo-report/doctor-report.md
JSON:     bad_demo-report/doctor-report.json
Figure:   bad_demo-report/doctor-points.svg
```

| Option | What it does |
| --- | --- |
| `--out DIR` | Save `doctor-report.json` (the `DoctorReport`), `doctor-report.md` (the same report as Markdown, for a pull request or a lesson hand-in) and `doctor-points.svg`, a bar chart of the points each check cost that the Markdown shows |
| `--json`, `--markdown` | Print the whole report in that format instead of the summary; nothing else goes to standard output, and the verdict (why the run fails) goes to standard error |
| `--fail-on LEVEL`, `--min-score N` | When the run fails (exit status 1): see [In continuous integration](#in-continuous-integration) |
| `--revision REV` | A branch, tag or commit of a Hub dataset |
| `--only D1,D2`, `--skip D13` | Choose the checks (repeatable) |
| `--annotations FILE` | Success labels (D9) and object start positions and area (D11) for a real dataset |
| `--calibration-reference FILE` | A fingerprint of the same arm to compare with (D17) |
| `--video` | Decode the camera videos so D13–D15 run (slower; a Hub dataset's videos are downloaded) |
| `--config FILE` | Thresholds as a JSON `DoctorConfig`, e.g. `{"idle": {"max_idle_s": 2.0}}` |

For a dataset recorded by `benchtop demo` or `benchtop teleop` in a task's demonstration region, the command
reads the task from `meta/benchtop/recording.json` and lets D11 judge coverage of that region's sector,
unless `--config` or the annotations file names an area.

### In continuous integration

The exit status makes the doctor a quality gate:

| Status | Meaning |
| --- | --- |
| 0 | The dataset passes: no finding at or above `--fail-on`, and the score is at least `--min-score` |
| 1 | The dataset fails the gate; the verdict says why (on standard error with `--json` or `--markdown`) |
| 2 | The dataset could not be checked: a missing folder, an unreadable file, a wrong option |

`--fail-on error` (the default) fails only on errors, `--fail-on warning` on warnings too, `--fail-on never`
only on `--min-score`. P2's bar, for example, is a score of at least 90 with no errors:

```console
$ benchtop data check data/pick_place_100 --min-score 90 --out doctor
```

### Practise on broken datasets

`benchtop_data.broken` plants known problems in a clean synthetic dataset, so the doctor (and a learner) has
something to find. Each problem is found by exactly one check, with a known severity, naming exactly the
episodes it was planted in; the tests hold every problem, and random combinations of three, to that. Several
problems go into separate episodes:

```pycon
>>> from benchtop_data import diagnose
>>> from benchtop_data.broken import broken_dataset
>>> broken = broken_dataset("idle-start", "gripper-chatter", seed=0)
>>> [(p.problem.check_id, p.episodes) for p in broken.planted]
[('D4', (2, 6, 9)), ('D8', (13,))]
>>> report = diagnose(broken.dataset, config=broken.config)
>>> [(f.check_id, f.episodes) for f in report.findings]
[('D4', (2, 6, 9)), ('D8', (13,))]

```

`benchtop data broken --list` shows all eighteen, one or more for every check. `benchtop data broken PROBLEM…
--out DIR` writes the dataset with LeRobot's own writer, so `benchtop data check DIR` (and LeRobot) can read
it; it prints the exact `check` command, with the annotations file or calibration reference it saved in
`meta/benchtop/` when a problem needs one. Camera problems (D13–D15) and dropped frames exist in memory only:
the writer stores no videos, and LeRobot stamps frame *k* at *k* / fps, which closes a gap.

A few combinations are refused, with the reason: two problems for one check (one cause per finding),
`renamed-joints` or `wrong-fps` with anything else (they change what every other check sees), a habit
reported in every episode (`flipped-gripper`, `lagging-actions`, `recalibrated-arm`) with a problem that cuts
or pads episodes, and `mixed-strategies` with a camera problem (filmed datasets sweep the arm, which hides
the two routes).

## Severities and the score

| Severity | Meaning | Cost |
| --- | --- | --- |
| **error** | The data are wrong or unusable as they are. Fix them before training. | Its check's whole share |
| **warning** | Likely to hurt training or evaluation. Look before training. | See below |
| **info** | Worth knowing. | Nothing |

Each check owns a share of the score proportional to its *weight* (D1 and D5: 20; D2, D6 and D9: 15; D3, D4, D7,
D8, D10, D11, D13, D14, D15, D16 and D17: 10; D12: 5), and its findings, taken together, decide what fraction of that
share it loses, its *penalty* $p_c$:

- any error: the whole share, $p_c = 1$;
- otherwise any warning: $p_c = 0.2 + 0.8 \times \text{extent}$, where *extent* is the fraction of episodes
  named by at least one of the check's warnings. One odd episode in a large dataset costs a fifth of the share,
  a habit in every episode costs all of it, and a dataset-wide warning (one that names no episodes) costs the
  fifth. Splitting one problem into several findings, or naming an episode twice, changes nothing;
- otherwise nothing.

Checks that did not run (*skipped*, with the reason in the report) are left out, and the result is rounded
down:

$$
\text{score} = \left\lfloor 100 \times \frac{\sum_c w_c\,(1 - p_c)}{\sum_c w_c} \right\rfloor
$$

where $w_c$ is a check's weight. Two rules keep the number honest:

- **100 means clean.** Rounding down means any warning, however small, keeps the score below 100.
- **An error caps the score at 50.** A dataset with an error is never "mostly fine".

In the example above D2 warned about 1 of 20 episodes, so it lost 0.2 + 0.8 × 1/20 = 0.24 of its share. D9
was skipped (the synthetic episodes carry no success labels), D11 too (no object positions), and so were
D13–D16 (no cameras, and no `meta/stats.json` in memory), so the checks that ran hold 135 units of weight;
D2's 15 of them cost 100 × 15 × 0.24 / 135 = 2.7 points: 97.3, shown as 97.

Every report records the thresholds it used. To change one, pass a
[`DoctorConfig`](api/benchtop_data.md#benchtop_data.config.DoctorConfig), for example
`DoctorConfig.model_validate({"idle": {"max_idle_s": 2.0}})`.

## D1 · Schema and features { #d1 }

The features a policy needs exist, have the right types and, for an SO-101, the right joint names in the right
order (`shoulder_pan.pos`, `shoulder_lift.pos`, `elbow_flex.pos`, `wrist_flex.pos`, `wrist_roll.pos`,
`gripper.pos`). The metadata must also agree with the data files. Always runs.

| Finding | Severity | Fix |
| --- | --- | --- |
| Missing `observation.state` or `action` | error | Record joint positions as `observation.state` and commands as `action` (`lerobot-record` does both) |
| A state, action or environment-state feature that is not a flat float vector | error | Store it as `float32` with shape `[n]` |
| SO-101 joint names missing, wrong, or in another order | warning if missing, error otherwise | Declare the six names above, in order |
| No `robot_type` in `meta/info.json` | warning | Set `"robot_type": "so_follower"`; without it the SO-101 checks cannot run |
| Another robot type | info | Nothing; the generic checks still run, D5 is skipped |
| Format older than LeRobotDataset v3 | error | Convert with `python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=<id>` |
| Missing `timestamp`, `frame_index` or `episode_index` | error | Re-export with LeRobot's dataset tools |
| Episode or frame counts in the metadata differ from the data | error | The copy is incomplete: download or export it again |
| An episode listed more than once in `meta/episodes` | error | The copy is incomplete or was edited by hand: download or export it again |
| `NaN` or infinite values in the timestamps, state, action or environment state | error | Drop those episodes, or find the sensor read that failed |

## D2 · FPS and timestamps { #d2 }

LeRobot steps through a dataset at the `fps` in `meta/info.json` and looks video frames up by timestamp, so a
policy trained on badly timed data acts at the wrong speed or sees the wrong image. Within each episode the doctor
expects `frame_index` to count 0, 1, 2, … and timestamps to start at 0 and advance by one frame period, 1/`fps`.

`lerobot-record` writes every timestamp as `frame_index / fps`, so a dataset it recorded passes D2 by
construction. Timing faults come from converters and custom recorders. A camera that stalls *during* a LeRobot
recording leaves correct timestamps on repeated images; the frozen-frames check (D15) will catch that.

| Finding | Severity | Threshold |
| --- | --- | --- |
| `fps` zero or negative | error | |
| `frame_index` skips, repeats or is shuffled | error | |
| Two frames with the same timestamp | error | Steps of at most 1 µs |
| Timestamps that go backwards | error | |
| Timestamps advance at another rate than the metadata says (reported once, instead of a gap in every step; timestamps in milliseconds, microseconds or nanoseconds are named as such) | error | Median step more than `timing.fps_tolerance` = 5% off |
| Gaps: steps longer than `timing.gap_factor` = 1.5 frame periods (dropped frames) | warning | |
| Jitter: the frame period's standard deviation over `timing.jitter_tolerance` = 10% of it | warning | Gaps excluded |
| An episode whose first timestamp is not 0 | warning | `timing.start_tolerance_s` = 0.001 s |
| An SO-101 dataset not recorded at 30 fps | info | Benchtop Lab's simulator and policies run at 30 fps |

## D3 · Episode length outliers { #d3 }

An episode much shorter than the rest was often abandoned; a much longer one often contains retries or a
forgotten stop. Lengths are compared on a log scale with the median and the *median absolute deviation* (MAD),
which, unlike the mean and standard deviation, a few outliers cannot drag along. An episode is flagged when both
hold:

- its robust z-score, $0.6745 \times |\log L - \operatorname{median}| / \text{MAD}$, exceeds `lengths.robust_z` =
  3.5, the cut-off recommended by Iglewicz and Hoaglin in *How to Detect and Handle Outliers* (ASQC Quality
  Press, 1993);
- its length differs from the median length by more than `lengths.min_relative_deviation` = 25%, so tightly
  clustered lengths do not flag an episode a few frames longer than the rest.

| Finding | Severity |
| --- | --- |
| Empty or single-frame episodes (no action has a following state) | error |
| Episodes shorter than `lengths.min_length_s` = 1 s | warning |
| Unusually short episodes (abandoned?) | warning |
| Unusually long episodes | warning |
| Fewer than `lengths.min_episodes` = 5 episodes, so outliers are not looked for | info |

## D4 · Idle frames { #d4 }

A recording that starts before the arm moves, or stops long after, teaches a policy that waiting is what an
expert does. A frame is *idle* while every joint of both the state and the action stays within
`idle.tolerance_deg` = 1° (gripper: 1 percentage point) of the episode's first frame (for the start) or last frame
(for the end). Comparing with that frame, rather than with the previous one, ignores sensor noise without missing
a slow creep. For robots other than the SO-101, whose units are unknown, the tolerance is
`idle.relative_tolerance` = 1% of each joint's range over the dataset.

| Finding | Severity |
| --- | --- |
| Idle stretches longer than `idle.max_idle_s` = 1 s at the start of episodes | warning |
| The same at the end of episodes | warning |
| Episodes where the arm never moves | warning |

The fix is to trim the still frames (keep about a second) or to start and stop recording closer to the motion.

## D5 · Joint limits and units { #d5 }

SO-101 values must be in LeRobot's units, degrees for the arm joints with zero at mid-range and percent for the
gripper with 0 closed and 100 open, and inside the arm's range. The ranges are the simulator's joint stops, with
the wrist roll widened to a full turn because LeRobot calibrates it over the motor's whole travel. Runs only for an
SO-101 (`robot_type` `so_follower`, `so101_follower` or `so101`) whose state and action carry the six joint
names.

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| Values outside the SO-101's range | error | More than `joints.margin_deg` = 5° past an arm joint's stop, or `joints.margin_percent` = 5 points outside 0–100 for the gripper |
| Arm joints in radians, not degrees | error | Every arm joint stays within ±(π + 0.2) although the arm moves |
| Gripper as a 0–1 fraction, not 0–100 | warning | The gripper never leaves 0 to 1, its 10th to 90th percentiles are at least 0.5 apart, and it moves smoothly (sensor noise or spikes on a closed gripper are not mistaken for this) |
| Action and state move in opposite directions | error | Correlation below `joints.flip_correlation` = −0.5 for a joint whose state and action both vary (standard deviation at least `joints.min_motion` = 1); one side has the wrong drive direction |
| The gripper may be the wrong way round | warning | See below |

**Flipped gripper.** A gripper that closes on an object stalls before reaching its command, so its measured
opening stays *above* the command. The doctor finds the stretches where the gripper is held still with
measurement and command at least `joints.grasp_gap_percent` = 5 points apart. If there are at least three and
four in five of them have the command *above* the measurement, the dataset probably records 0 as open. This is a
heuristic, so it is a warning: if the grasps really push outwards, ignore it.

**What D5 cannot see.** LeRobot releases before 0.7 recorded the SO-101's arm in a −100 to 100 range by
default instead of degrees (`--robot.use_degrees=true` is the default since 0.7). Those values fit inside every
degree range, so D5 cannot tell them apart from degrees; check how an older `so101_follower` dataset was recorded.

## D6 · Action–state lag { #d6 }

Under position control the arm moves the way it was told, a little later: the state trails the action by the
controller's delay, one to three frames for an SO-101 at 30 fps. LeRobot records a frame's state and action in
the same step, so a different delay almost always comes from a converter or a merge script that shifted one
column. A policy trained on shifted columns learns commands that take effect at the wrong time.

The doctor finds each episode's delay by sliding the measured joint *velocities* (frame-to-frame changes) against
the commanded ones, up to `lag.search_frames` = 15 frames either way, and keeping the shift where they correlate
best; velocities carry the timing far more sharply than positions. Both sides are first smoothed with the same
three-frame moving average, which damps sensor noise without moving the peak. Only the arm joints count (a gripper stalls on
the objects it holds), and only episodes whose command moves some joint by at least `lag.min_motion_deg` = 2°
(other robots, whose units are unknown: `lag.relative_motion` = 2% of each joint's range).

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| The state trails the action by more than `lag.max_lag_frames` = 5 frames | warning | The best delay is 6 frames or more |
| The state moves before the action | warning | The measured joints lead by about a frame or more (a refined delay of −0.75 frames or less): the arm moves before it is told to, so the action column is recorded late. A zero delay with noisy readings can peak at −1 frame by chance, refined to about −0.5, and is not reported |
| The state does not follow the action | warning | Even the best delay correlates below `lag.min_correlation` = 0.3, or the state never changes while the command moves: a frozen reading, or state and action from different takes |

## D7 · Action smoothness { #d7 }

A teleoperated arm copies its leader, glitches included, and so does a policy trained on the recording. D7 looks
at the arm joints of the action; the gripper's open and close steps belong to D8.

**Spikes and jumps.** The *midpoint residual* of a frame is how far it sits from the midpoint of its two
neighbours. A smooth motion keeps it to half the change in velocity over one frame, well under a degree even
for a fast hand; a one-frame spike of height $h$ gives $h$, a sudden jump $h/2$. A frame is a glitch when its
residual is at least `smoothness.spike_deg` = 10° (other robots: `smoothness.spike_relative` = 10% of the joint's
range) and at least `smoothness.spike_robust_z` = 8 robust standard deviations of the dataset's residuals. A
joint wrapping around ±180° shows up here too.

**Jitter.** The *jitter index* $J$ of an episode compares the frame-to-frame noise in its command with how fast
it moves:

$$
J = \sqrt{\frac{\sum_j \hat\sigma_j^2}{10 \sum_j \overline{(\Delta a_j)^2}}}
$$

where $\Delta a_j$ is joint $j$'s change from one frame to the next and $\hat\sigma_j$ is 1.4826 times the median
absolute deviation of its third differences, a robust noise estimate that a few isolated glitches do not move.
White noise gives $J = 1$ and a smooth motion nearly 0, whatever the units. A joint whose noise is below
`smoothness.min_noise_deg` = 0.1° (about one step of the SO-101's encoders, 0.088°; other robots:
`smoothness.relative_min_noise` = 0.05% of the range) counts as noise-free, so encoder flicker on a resting arm
is not jitter. $J$ is computed for episodes whose arm command spans at least `smoothness.min_motion_deg` = 2° (other
robots: `smoothness.relative_motion` = 2% of the range), so a still arm's sensor noise is not called jitter.

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| Spikes or jumps in the action | warning | As above; adjacent flagged frames, on any joints, are one glitch |
| Jittery actions | warning | $J$ above `smoothness.max_jitter` = 0.7: the noise is about half the typical motion per frame |
| Episodes jerkier than the rest | warning | With at least `smoothness.min_episodes` = 5 moving episodes: $J$ at least `smoothness.min_ratio` = 2 times the median, a robust z-score of $\log J$ above `smoothness.robust_z` = 3.5 (indices below a tenth of the next threshold count as that tenth), and $J$ at least `smoothness.min_outlier_jitter` = 0.05 |

## D8 · Gripper chatter { #d8 }

A pick closes the gripper once, a place opens it once and a regrasp adds a swing or two. *Chatter* is many
swings in quick succession, usually a worn or half-pressed trigger, or a leader gripper resting where it
switches. A *swing* is a move of at least `chatter.min_swing_percent` = 20 percentage points (other robots:
`chatter.relative_swing` = 20% of the gripper's range) before the gripper turns back. The swings are found with a
zigzag filter, which confirms a turning point only once the opening has moved back from it by a whole swing, so
sensor noise and the wobble of a stalled grip never count.

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| Gripper chatter in the action | warning | At least `chatter.min_swings` = 4 swings within `chatter.window_s` = 2 s of the command |
| Gripper chatter in the state | warning | The same in the measured opening, in episodes whose command is calm (a chattering command makes the state chatter too, and is reported once) |

The gripper is the SO-101's `gripper.pos`; for other robots, the first action component whose name contains
"gripper". Without one, D8 is skipped.

## D9 · Success labels { #d9 }

Imitation learning copies whatever the demonstrations do, failures included, so a demonstration dataset should
hold only episodes that achieved the task. D9 reads success labels from two places:

- **Simulation.** The per-frame column `success.feature` = `next.success`, which LeRobot's simulation datasets
  and the debugging clinic's cases fill (the clinic labels the last frame of each successful episode). An
  episode succeeded if it is true on at least one frame. `benchtop demo` and `benchtop teleop` write no such
  column, so D9 is skipped on their recordings unless you pass an annotations file.
- **Real robots.** A recording cannot tell by itself whether an episode succeeded, so the person who recorded it
  writes an *annotations file* ([`dataset-annotations.schema.json`](schemas/dataset-annotations.schema.json))
  and passes it to the doctor. Where both exist, the annotations win.

```json
{
  "schema_version": 1,
  "dataset": "mei/so101_pick_cube",
  "episodes": [
    {"episode_index": 0, "success": true},
    {"episode_index": 1, "success": false, "note": "dropped the cube"}
  ]
}
```

Episode indices refer to the dataset as it is now: deleting episodes with `lerobot-edit-dataset` renumbers the
rest, so update the file too. Here the synthetic dataset from the top of the page is labelled in Python, with
episode 7 marked as failed:

```pycon
>>> from benchtop_data import DatasetAnnotations, EpisodeAnnotation
>>> labels = DatasetAnnotations(episodes=[EpisodeAnnotation(episode_index=i, success=i != 7) for i in range(20)])
>>> report = diagnose(dataset, only=["D9"], annotations=labels)
>>> print(report.findings[0].title, report.findings[0].episodes)
Failed episodes included (7,)

```

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| Failed episodes included | warning | A labelled episode that never succeeded; the fix is the `lerobot-edit-dataset` command that deletes them |
| `next.success` is not true or false | warning | The column holds values other than 0 and 1 (a reward or progress measure), so it cannot be read as success |
| Annotations and `next.success` disagree | warning | The two sources give opposite outcomes for an episode |
| Annotations name episodes the dataset does not have | warning | The file belongs to another dataset, or episodes were deleted and the rest renumbered |
| Episodes without a success label | info | Neither source labels them |

Without the column and without annotations, D9 is skipped.

## D10 · Strategy consistency { #d10 }

When some demonstrations go round an obstacle on the left and others on the right, a policy that can represent
only one way of acting tends to average them, and the average of two good paths can be a bad one: straight into
the obstacle. D10 looks for groups of episodes that move in clearly different ways.

It compares the arm joints of the commanded action (the state when there is no action) in four steps:

1. **Resample.** Each episode with at least `strategy.min_frames` = 10 finite frames is resampled to
   `strategy.points` = 64 points over its own duration, so a slow and a fast demonstration line up.
2. **Keep the shape.** The straight line from the first to the last pose is subtracted. Where an episode starts
   (D12) and where the object was (D11) shift that line, not the bends between, so a dataset with objects
   placed all over the table still counts as one strategy.
3. **Warp.** *Dynamic time warping* (DTW) matches the points of two paths in the order that makes them closest,
   allowing shifts of up to `strategy.band` = 10% of the episode. The distance is the summed gap between
   matched points divided by 64: in degrees, roughly how far apart the paths bend at a typical moment.
4. **Look for a gap.** Each episode's distance to its nearest neighbour gives the typical spacing (the median).
   Episodes are linked when their distance is at most the larger of `strategy.separation` = 2.5 times that
   spacing and `strategy.min_gap_deg` = 5° (other robots, whose arm joints are first divided by their median
   range: `strategy.relative_min_gap` = 5% of it), so tiny differences between near-identical episodes never
   count. Exact duplicates are left out of the spacing. Groups that no link joins are separate strategies when each has at
   least `strategy.min_group` = 3 episodes and `strategy.min_group_fraction` = 10% of them; smaller groups are odd
   episodes, which D3, D4 and D7 judge.

D10 needs `strategy.min_episodes` = 6 such episodes, and compares at most `strategy.max_episodes` = 500, spread
evenly over a larger dataset (the work grows with the square of the number of episodes; 500 take about
4 s). Here every other episode of the synthetic dataset swings 60° to the left on its way to the object and
the rest 60° to the right:

```pycon
>>> mixed = synthetic_dataset(20, seed=0, detours={i: 60.0 if i % 2 else -60.0 for i in range(20)})
>>> finding = diagnose(mixed, only=["D10"]).findings[0]
>>> print(finding.title, finding.episodes)
Episodes follow 2 different strategies (1, 3, 5, 7, 9, 11, 13, 15, 17, 19)

```

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| Episodes follow *n* different strategies | warning, naming every episode outside the largest group | Two or more groups as above; the detail lists each group with its most typical episode, how far apart the groups are, and the joint whose paths differ most |

The thresholds were set from simulation: in 300 clean synthetic datasets of 8, 20 and 60 episodes, whose targets
vary by up to ±40° on every joint, D10 never fired; with the two routes above it fired in 100 of 100 datasets
(ADR-040). Swings of 10° either way stay inside the variation and are left alone. Watch the typical episodes
before deleting anything: two strategies may both be intended, in which case keep enough of each and train a
policy that can represent several modes, such as Diffusion Policy. Groups can also come from objects placed in a
few separate spots, which D11 shows.

## D11 · Workspace coverage { #d11 }

A policy learns where to reach from where the objects were in its demonstrations. If the cube always started in
the same spot, or never on the left of the table, it has no example of what to do there. D11 reads each object's
position at the start of every episode from one of two places:

- **Simulation.** The first finite frame of `observation.environment_state`, whose components Benchtop's
  recorder names `<object>.x`, `<object>.y`, `<object>.z` and the quaternion, in metres in the arm's frame
  (`+x` ahead of the arm, `+y` to its left).
- **Real robots.** A person measures the objects on each episode's first frame, in metres in a frame fixed to
  the table (a printed mat's corner, say), and writes them into the annotations file as `start_positions`,
  together with the `workspace` they should cover. The annotations win over the simulator.

```json
{
  "schema_version": 1,
  "dataset": "mei/so101_pick_cube",
  "workspace": {"kind": "rectangle", "x": [0.0, 0.3], "y": [0.0, 0.3]},
  "episodes": [
    {"episode_index": 0, "success": true, "start_positions": {"cube": [0.05, 0.25]}},
    {"episode_index": 1, "success": true, "start_positions": {"cube": [0.21, 0.12]}}
  ]
}
```

The area is a rectangle (`x` and `y` ranges) or a sector (`{"kind": "sector", "radius": [0.17, 0.27],
"yaw_deg": [-45, 45]}`, directions counter-clockwise from `+x` around an optional `origin`), the shape of every
simulated task's workspace. The configuration's `coverage.area` (unset by default) can name an area too; when set,
it overrides the file's workspace and applies to simulated positions as well
(`DoctorConfig.model_validate({"coverage": {"area": {"kind": "sector", ...}}})`). A grid of
`coverage.rows` = 3 by `coverage.cols` = 3 cells splits the first coordinate (`x`, or the radius) into rows and
the second (`y`, or the direction) into columns, like the 3×3 zones of the real-evaluation mat.

If the starts were spread evenly over the area, each cell, row and column would hold a share of them in
proportion to its area (a sector's outer rings are larger). D11 flags a row, column or cell that holds so few
that an even spread would do so with probability below `coverage.significance` = 0.01 for the whole grid (an
exact binomial test, divided among the 15 parts tested). A missing third of the area is found from 19
episodes on; a single empty cell of nine needs 63, because with fewer it could be chance. Starts up to
`coverage.margin_m` = 0.01 m outside the area count in the nearest cell. Here the cube is never put on the
left third of the mat:

```pycon
>>> import numpy as np
>>> from benchtop_data.coverage import Rectangle
>>> spots = np.random.default_rng(0).uniform(0.0, 0.3, (20, 2)) * [1.0, 2 / 3]
>>> labels = DatasetAnnotations(
...     workspace=Rectangle(x=(0.0, 0.3), y=(0.0, 0.3)),
...     episodes=[
...         EpisodeAnnotation(episode_index=i, start_positions={"cube": tuple(xy)}) for i, xy in enumerate(spots)
...     ],
... )
>>> finding = diagnose(dataset, only=["D11"], annotations=labels).findings[0]
>>> print(finding.title)
The cube never starts in part of the workspace

```

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| Every episode starts with the objects in the same place | warning (dataset-wide) | Every object's start position has a standard deviation across episodes below `coverage.same_place_m` = 0.005 m (5 mm) along both axes. An object that never moves while another does is a fixture, and is left out |
| The *object* never (or rarely) starts in part of the workspace | warning (dataset-wide) | A row, column or cell of the declared area holds improbably few starts, as above; the detail lists them with the counts an even spread would give |
| The *object* starts outside the workspace | warning, naming the episodes | A start more than the margin outside the declared area: a wrong frame, centimetres instead of metres, or an area drawn too small |
| Where the *object* starts | info | Without a declared area, the rectangle the starts span and how many of its cells they fall in. It cannot show that part of the intended area is missing |

D11 needs start positions in at least `coverage.min_episodes` = 3 episodes, and is skipped without them.
Benchtop's simulated tasks place every object at random on each reset, so a same-place warning on a simulated
dataset usually means one seed was reused for every episode.

## D12 · Start-pose diversity { #d12 }

A policy trained only on episodes that start from one pose has never seen any other, and may fail when an
evaluation reset or a nudge starts it a few degrees away. D12 takes each episode's first measured arm pose (the
commanded one when the dataset has no state) and needs at least `start_pose.min_episodes` = 3 episodes. The
gripper is left out: starting open every time is normal.

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| Every episode starts from the same pose | warning (dataset-wide, so it costs a fifth of D12's share) | Every arm joint's first value has a standard deviation across episodes below `start_pose.identical_deg` = 0.5° (other robots: `start_pose.relative_identical` = 0.5% of its range) |

Benchtop's simulator adds up to ±3° to every joint at reset (`EnvConfig.joint_noise`), which is enough. On a real
arm, move the leader to a slightly different pose before each recording.

## D13 · Camera stability { #d13 }

A policy learns where things are from the pixels, so a static camera that was bumped, sagged on a loose mount or
was put back slightly differently after a break shows it a different picture of the same scene. The vision checks
(D13–D15) need the camera frames, which are slow to decode, so they run only when you ask:
`diagnose(path, video=True)`. Each frame is reduced at once to a few numbers and a small *background plate* (the
picture with the moving arm mostly removed), so memory stays flat. An episode's video is found through its
row in `meta/episodes`; if that table does not list an episode exactly once (D1 reports it), its frames cannot
be read, and D13–D15 are skipped with the episodes named rather than judged on the others.

D13 matches each episode's background plate against a reference episode's (the first; if fewer than half the
episodes match it, the second or third) and fits the shift, rotation and zoom the background agrees on: at least
`camera.min_inliers` = 12 matching features, spread over at least `camera.min_spread` = 25% of a 4 × 4 grid
over the picture. Features that agree in one part of the picture only may sit on an object that was moved, so
such an episode is noted, not judged. Episodes whose camera sits farther than `camera.max_shift` = 2% of the
image width (13 px on a 640 px image) from where it is in most episodes are reported. Cameras with a word
in their name that starts with one of `camera.arm_mounted` = `wrist, gripper, hand` (any case, so `wristcam` but
not `secondhand`) ride on the arm, move by design and are left out.

In the tables, *name* stands for the camera's name, such as `front`.

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| The *name* camera moved | warning | Some episodes' background is shifted, turned or zoomed beyond the tolerance; the fix includes the command that deletes them |
| The *name* camera's view changed beyond recognition | warning | Too few background features match at all: the camera points somewhere else |
| Part of the *name* camera's view changed | info | Enough features match, but only in one part of the picture: an object moved, or the camera moved and little else is textured |
| Could not measure where the *name* camera points | info | Fewer than half of the episodes share enough features with the reference (a plain or dark background, or a camera on the arm) |

## D14 · Exposure and blur { #d14 }

Lighting and camera settings change what the policy sees as much as the scene does. Per camera, D14 compares
each episode's median brightness with most episodes' and looks inside episodes for steps and swings of the
exposure, measured as the median brightness ratio of each pixel to the previous frame, so an arm moving through
the picture barely moves it. Sharpness is normalised by brightness, so a darker picture is not mistaken for a
blurred one. Episodes are compared once there are `exposure.min_episodes` = 3.

A camera on the arm sees another part of the table in every frame, so its brightness and sharpness follow the
view. For it D14 does not look for jumps, hunting or blurred single frames, and reports brightness changes
between episodes and focus as info: they may be what the camera looked at rather than its settings.

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| The *name* camera's brightness changes between episodes | warning (info on the arm) | An episode's median brightness differs from most episodes' by more than a factor of `exposure.max_brightness_ratio` = 1.35 |
| The *name* camera is too dark / overexposed | warning | The typical frame has more than `exposure.max_clipped` = 50% of its pixels crushed to black or clipped to white |
| The *name* camera's brightness jumps | warning | The exposure changes by more than a factor of `exposure.jump_ratio` = 1.2 from one frame to the next |
| The *name* camera's exposure hunts | warning | At least `exposure.min_hunt_swings` = 4 swings of a factor of `exposure.hunt_ratio` = 1.1 within `exposure.hunt_window_s` = 2.0 s: an auto-exposure that never settles |
| The *name* camera's frames are blurred | warning | More than `exposure.max_blurred_fraction` = 10% of an episode's frames are less sharp than `exposure.blur_ratio` = 40% of the camera's median (motion blur) |
| The *name* camera is out of focus | warning (info on the arm) | An episode's median sharpness is below `exposure.focus_ratio` = 50% of most episodes' (focus or a dirty lens) |

## D15 · Frozen frames { #d15 }

A recording loop that reads a camera which has not produced a new frame stores the previous one again, and the
policy sees a still picture while the joints move. A still picture by itself is normal, so D15 calls a frame a
*copy* only when at most `frozen.max_change` = 0.1% of its pixels changed (by more than 12 of 255 luma levels)
**while the arm moved**: some joint of `frozen.joints` = `shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos`
moved at least `frozen.min_speed_deg` = 1.0° since the previous frame (other robots:
`frozen.relative_speed` = 1% of its range).

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| The *name* camera stalls | warning | At least `frozen.min_run_frames` = 3 copies in a row while some joint travels `frozen.min_travel_deg` = 2.0° (other robots: `frozen.relative_travel` = 2% of its range) |
| The *name* camera repeats frames | warning | More than `frozen.max_fraction` = 10% of the frames taken while the arm moves are copies: the camera delivers fewer frames than the dataset's fps (a 15 fps webcam in a 30 fps recording repeats every other frame) |
| The *name* camera does not seem to see the arm | info | Its picture changes in fewer than `frozen.min_response` = 20% of the moving frames, so a copy cannot be told from a still scene; D15 leaves it out |
| Too little arm motion to judge the *name* camera | info | The episodes with this camera's frames hold fewer than `frozen.min_moving_frames` = 30 moving frames |
| The *name* frames and the joint rows disagree | info | The camera has another number of frames than the episode has joint rows (see D1 and D2); those episodes are not judged |

D15 needs some motion to judge: when the arm moves in fewer than `frozen.min_moving_frames` frames in the
whole dataset, D15 is skipped and says so. On a camera that rides on the arm (see D13) a close, plain surface can
look still, so its stalls and repeated frames are info, not warnings.

## D16 · Statistics sanity { #d16 }

Policies normalise their inputs and outputs with the statistics in `meta/stats.json`, not with the data. D16
recomputes min, max, mean, standard deviation and count from the data and compares them with the stored ones; it
checks that the quantiles are present and in order (it does not recompute them). A stored min, max or mean may
differ by `stats.tolerance` = 0.1% of the component's range, a standard deviation by `stats.std_tolerance` = 1%
(plus that tolerance). D16 is skipped for a dataset in memory without statistics.

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| The statistics are malformed | error | A statistic has the wrong number of values for its feature, or contains NaN or infinity |
| The dataset has no statistics | warning | `meta/stats.json` is missing or empty |
| Statistics are missing for some features | warning | The state, action or environment state lacks min, max, mean or std |
| The statistics do not match the data | warning | Recomputed values disagree beyond the tolerances: episodes were deleted, added or edited afterwards |
| The statistics describe other data than the files hold | info | They disagree, but the data files hold other episode or frame counts than `meta/info.json` declares (D1): restore the data before recomputing anything |
| The quantiles are out of order | warning | q01 … q99 do not rise within min and max |
| The statistics have no quantiles | info | Only policies that normalise with quantiles (π0.5 and other recent VLAs) need them |
| Camera statistics are not on the 0 to 1 scale | info | LeRobot stores pixel statistics on 0 to 1; training replaces them with ImageNet's unless `--dataset.use_imagenet_stats false` |

The fix for stale, missing or quantile-less statistics is LeRobot 0.7's
`lerobot-edit-dataset … --operation.type recompute_stats --operation.overwrite true`, which also writes the
quantiles (for a local folder the doctor adds `--new_root`, so the folder itself is updated). For a Hub dataset
it rewrites only your local copy in LeRobot's cache; uploading it is a separate, deliberate step
(`--push_to_hub true`).

## D17 · Calibration fingerprint { #d17 }

Recalibrating an SO-101 moves each joint's zero by a few degrees, so data recorded before and after describe the
same pose with different numbers, and a policy trained on both learns a blur of the two. D17's signature of a
calibration is the *rest pose*: where the arm is before it first moves (the median over the frames before any
arm joint leaves its first value by `calibration.rest_deg` = 1.0°; other robots: `calibration.relative_rest` =
1% of its range). Operators start from the same pose out of habit, often the folded pose against the end stops.

Within one dataset, D17 looks for **one persistent shift**: the split of the episodes, in recording order, around
which they disagree most, with at least `calibration.min_episodes` = 5 episodes on each side (so a dataset needs
10 without a reference). It is reported only if a joint moved by more than `calibration.max_shift_deg` = 2.0°
(other robots: `calibration.relative_shift` = 2% of its range), 90% of the episodes on each side agree, and the
shift stands `calibration.min_z` = 5 standard errors clear of how much rest poses vary from episode to episode.
One odd start is not a recalibration, and starts that vary widely never look like one. The gripper is left out.

A recalibration is a sudden step. Rest poses that creep across the recording are something else (a starting
habit that changed slowly, or a servo horn slipping on its shaft), so D17 compares the step with a straight line
through the episodes (Theil–Sen): where the line fits at least as well, it reports a drift as info, provided the
line rises by more than the same limit and `calibration.min_z` standard errors. On simulated datasets without any
shift (starts varying ±3°), D17 claims a step or a drift in 0.4% of datasets of 10 episodes and 0.05% of
datasets of 20 (a seeded test re-checks this). These thresholds were set on synthetic data; S36 checks them on
real datasets.

| Finding | Severity | How it is recognised |
| --- | --- | --- |
| Some episodes start from a shifted rest pose | warning | A persistent shift as above; the smaller side is named, with the joints and their shifts |
| The rest pose drifts across the recording | info | A straight line through the episodes fits at least as well as any step, and rises by more than the limit |
| The rest pose differs from the reference arm's | warning | Given a reference fingerprint, the dataset's median rest pose differs from it beyond the tolerance and its standard error |
| The reference fingerprint is from another robot | info | Its `robot_type` differs from the dataset's, so the two are not compared |
| The reference fingerprint has no joints in common with this dataset | info | The reference names other joints |

To compare later recordings with a dataset you trust, save its fingerprint and pass it to the doctor:

```python
from pathlib import Path
from benchtop_data import diagnose, fingerprint, load_dataset

trusted = load_dataset("path/to/trusted_dataset")
Path("arm.json").write_text(fingerprint(trusted).model_dump_json())
report = diagnose("path/to/new_dataset", calibration_reference="arm.json")
```

The file's format is [`calibration-fingerprint.schema.json`](schemas/index.md#calibration-fingerprints).
Recalibrating the leader shows in the data; recalibrating only the follower does not (it reads the commanded
values while sitting elsewhere), so keep the calibration files in `~/.cache/huggingface/lerobot/calibration`
with the dataset.

## Comparing reports

A report lists only the checks that ran, so scores from different versions of the doctor are comparable only when
the same checks ran; the report's `generator` field says which version wrote it.
