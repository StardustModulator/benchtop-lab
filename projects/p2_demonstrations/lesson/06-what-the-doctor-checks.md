---
title: "P2 · 6. What the doctor checks"
description: The dataset doctor's seventeen checks, what each failure would cost a policy, how the score is computed, and the report you hand in for your expert dataset.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P2 · Chapter 6 of 7
{ .eyebrow }

# What the doctor checks

The dataset doctor is a checklist of the ways demonstrations go wrong, each written down after it had
cost someone a policy. This chapter goes through the list once, then works out a score by hand, then writes
the report you hand in.
{ .lead }

## Seventeen checks, grouped by what they protect

Every check looks for one kind of problem and says what it would teach a policy. The
[reference](../../reference/dataset-doctor.md) has each check's exact rule and thresholds; these tables
are the short version.

### The file itself

| Check | Looks for | What it costs a policy |
| --- | --- | --- |
| D1 Schema and features | missing features, wrong types, wrong SO-101 joint names | training or evaluation fails, or maps joints wrongly |
| D2 FPS and timestamps | timestamps that disagree with the declared fps, dropped frames | actions paired with the wrong moment; video frames looked up wrongly |
| D16 Statistics sanity | `meta/stats.json` that does not match the data | inputs normalised wrongly: every prediction is scaled or shifted |

### The robot's numbers

| Check | Looks for | What it costs a policy |
| --- | --- | --- |
| D5 Joint limits and units | values outside the joints' ranges, radians, a flipped gripper | commands in the wrong units: radians read as degrees are 57 times too small, so the arm barely moves; a flipped gripper opens when it should close |
| D6 Action–state lag | actions logged late (or early) against the state | a policy that reacts to what happened a moment ago |
| D17 Calibration fingerprint | an arm recalibrated part-way through | two sets of zeros: the same command means two poses |

### The demonstrator

| Check | Looks for | What it costs a policy |
| --- | --- | --- |
| D3 Episode length outliers | abandoned episodes, retries | half-tasks, or a hesitate-and-retry habit |
| D4 Idle frames | stillness at the start or end | waiting (chapters 2 and 5) |
| D7 Action smoothness | jitter and jumps in the commands | a shaking arm |
| D8 Gripper chatter | the gripper opening and closing again and again | the same chatter, and dropped objects |
| D9 Success labels | failed episodes kept (needs labels) | the moves that led to failure |
| D10 Strategy consistency | two or more ways of doing the task | the average of the ways (chapter 4) |

### The situations shown

| Check | Looks for | What it costs a policy |
| --- | --- | --- |
| D11 Workspace coverage | parts of the region where objects never start | no idea what to do there |
| D12 Start-pose diversity | every episode starting from the same arm pose | failure from any other start pose |

### The cameras

| Check | Looks for | What it costs a policy |
| --- | --- | --- |
| D13 Camera stability | a camera that moved during or between episodes | positions learned in the wrong place in the image |
| D14 Exposure and blur | brightness jumps, blurred frames | sensitivity to light it should ignore |
| D15 Frozen frames | a camera that stalled and repeated frames | actions paired with an image from the past |

Your P2 datasets have no cameras, so D13–D15 are skipped; P4 records them. D9 is skipped too: a dataset
needs success labels for it (a `next.success` column, or an annotations file), and Benchtop's recorders
keep only successes instead.

## The score, worked by hand

Each check owns a share of the score in proportion to its **weight** (D1 and D5: 20; D2, D6 and D9: 15;
D12: 5; every other: 10). An error loses the check's whole share and caps the score at 50. A warning loses
a fifth of the share plus up to four fifths more, in proportion to the fraction of episodes it names; a
warning about the dataset as a whole, which names no episodes, loses only the fifth. Skipped checks are
left out, and the result is rounded down.

!!! question "Predict"

    Your teleoperated dataset had one warning: D4, naming 4 of its 10 episodes. Four checks were skipped
    (D9 and D13–D15). The doctor reported 3.4 points lost and a score of 96. Can you get both numbers
    from the rule above?

**Run** it with a pencil, or in Python:

```python
weights = {
    "D1": 20,
    "D2": 15,
    "D3": 10,
    "D4": 10,
    "D5": 20,
    "D6": 15,
    "D7": 10,
    "D8": 10,
    "D9": 15,
    "D10": 10,
    "D11": 10,
    "D12": 5,
    "D13": 10,
    "D14": 10,
    "D15": 10,
    "D16": 10,
    "D17": 10,
}
ran = sum(w for check, w in weights.items() if check not in {"D9", "D13", "D14", "D15"})
penalty = 0.2 + 0.8 * 4 / 10  # D4's warning names 4 of the 10 episodes
lost = 100 * weights["D4"] * penalty / ran
print(ran, round(penalty, 2), round(lost, 1), int(100 - lost))
```

```text
155 0.52 3.4 96
```

**Explain.** The checks that ran hold 155 units of weight. D4's warning cost 0.52 of its 10, which is
3.4 points of 100; 96.6 rounds down to 96. Three consequences are worth remembering:

- **One habit in every episode costs a whole check.** If all ten episodes had paused, D4 would have lost
  its entire share: 6.5 points, a score of 93. Gripper chatter in every episode on top would cost D8's
  share too, and the score would fall to 87. The first passes P2's bar of 90 and the second nearly does,
  which is why Distinction asks for no idle starts as well as a score (chapter 5).
- **A problem of the whole dataset costs little.** A warning that names no episodes, such as every cube
  starting in the same place, costs only the fifth: 1.3 points here. The score underweights such problems,
  so read the findings, not just the number (chapter 7 shows a dataset that scores 95 with three).
- **Splitting a problem into more findings costs nothing extra.** What counts is the fraction of episodes
  a check names, not how many times it complains. And **100 means clean**: any warning keeps the score
  below 100.

## The report you hand in

`--out` writes the report as Markdown and JSON, with a figure of where the points went:

```bash
uv run benchtop data check outputs/pick_place-expert --out outputs/pick_place-expert-doctor
```

```text
⋮
✓ Score 100/100: 0 errors, 0 warnings, 0 info. Passes --fail-on error.
Report:   outputs/pick_place-expert-doctor/doctor-report.md
JSON:     outputs/pick_place-expert-doctor/doctor-report.json
Figure:   outputs/pick_place-expert-doctor/doctor-points.svg
```

Hand in exactly this folder: it is the record of the check you ran. P2's checker (part of the starter code,
still to come) runs the doctor again on the dataset itself, so the grade never depends on an edited
report. Open
`doctor-report.md` to read the same report as a page; it lists the thresholds the doctor used, so a reader
can repeat your check.

!!! tip "In continuous integration"

    `--min-score 90` makes the command fail below the bar, the same gate P2 applies:
    `uv run benchtop data check outputs/pick_place-expert --min-score 90`. Put it in front of any training run
    you script.

**You keep:** `outputs/pick_place-expert-doctor/`. Next: [Find the planted problems](07-find-the-planted-problems.md).
