---
title: Dataset doctor checks
description: What each dataset doctor check looks for, how serious each finding is, how the 0 to 100 score is computed, and how to fix what it finds.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Dataset doctor checks

The dataset doctor reads a LeRobot dataset, without changing it, and reports what would hurt a policy trained on
it: missing features, wrong units, badly timed frames, abandoned episodes, idle stretches. Each problem is a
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
95
>>> for finding in report.findings:
...     print(finding.check_id, finding.severity, finding.title, finding.episodes)
D2 warning Gaps between frames (dropped frames) (4,)
>>> print(report.findings[0].detail)
1 step longer than 1.5 frame periods in episode 4; the largest is 233.3 ms (expected 33.3 ms).

```

The report is a [`DoctorReport`](api/benchtop_data.md#benchtop_data.models.DoctorReport); its JSON form is
described by [`doctor-report.schema.json`](schemas/doctor-report.schema.json). The `benchtop data check`
command that prints and saves it arrives in session S35.

## Severities and the score

| Severity | Meaning | Cost |
| --- | --- | --- |
| **error** | The data are wrong or unusable as they are. Fix them before training. | Its check's whole share |
| **warning** | Likely to hurt training or evaluation. Look before training. | See below |
| **info** | Worth knowing. | Nothing |

Each check owns a share of the score proportional to its *weight* (D1 and D5: 20, D2: 15, D3 and D4: 10), and
its findings, taken together, decide what fraction of that share it loses, its *penalty* $p_c$:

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

In the example above D2 warned about 1 of 20 episodes, so it lost 0.2 + 0.8 × 1/20 = 0.24 of its share. Its
share is 15 of the 75 units of weight, so that costs 100 × 15 × 0.24 / 75 = 4.8 points: 95.2, shown as 95.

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

## Checks still to come

| Checks | What they catch | Session |
| --- | --- | --- |
| D6–D9, D12 | Action–state lag, jerky actions, gripper chatter, failed episodes, identical start poses | S32 |
| D10, D11 | Mixed strategies, workspace coverage | S33 |
| D13–D17 | Camera drift, exposure and blur, frozen frames, statistics, calibration fingerprint | S34 |

A report lists only the checks that ran, so scores from different versions of the doctor are comparable only when
the same checks ran; the report's `generator` field says which version wrote it.
