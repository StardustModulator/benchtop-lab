---
title: "P2 · 7. Find the planted problems"
description: Practise diagnosing a dataset with planted problems, write your diagnosis of the exam dataset in the answer format, and assemble the P2 hand-in with its two reflections.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P2 · Chapter 7 of 7
{ .eyebrow }

# Find the planted problems

Somebody hands you a dataset and asks you to train on it. Before you do, you find out what is wrong with it.
In this chapter you practise on a dataset whose problems you choose, then diagnose the exam dataset, whose
three problems you do not know.
{ .lead }

## Practise on problems you planted

`benchtop data broken` writes a synthetic SO-101 dataset (20 episodes by default, no cameras) with
known problems planted in it. `--list` shows the 18 it can plant:

```bash
uv run benchtop data broken --list
```

```text
Problem            Check  Severity  Where   What was done
renamed-joints     D1     error     folder  The joint names were replaced by joint_0 … joint_5.
wrong-fps          D2     error     folder  meta/info.json says 60 fps; the frames are 30 fps apart.
dropped-frames     D2     warning   memory  Six frames went missing halfway through.
abandoned-episode  D3     warning   folder  Recording stopped after 0.6 s.
idle-start         D4     warning   folder  The arm waits 1 s before it moves.
flipped-gripper    D5     warning   folder  The gripper reads 100 when closed and 0 when open.
lagging-actions    D6     warning   folder  Every action was logged 6 frames late.
jittery-actions    D7     warning   folder  The commands shake by about 1° from frame to frame.
gripper-chatter    D8     warning   folder  The gripper opens and closes every 0.1 s for a second.
failed-episodes    D9     warning   folder  Episodes that failed were kept.
mixed-strategies   D10    warning   folder  Most reaches swing 60° round one side, a few round the other.
same-place         D11    warning   folder  The cube starts in the same spot every time.
same-start-pose    D12    warning   folder  Every episode starts from exactly the same pose.
camera-moved       D13    warning   memory  The front camera was knocked sideways.
exposure-jump      D14    warning   memory  The front camera's exposure jumped up.
frozen-frames      D15    warning   memory  The front camera stalled for half a second.
stale-stats        D16    warning   folder  meta/stats.json was computed before the data changed.
recalibrated-arm   D17    warning   folder  The wrist was recalibrated: it reads 12° off.
folder: benchtop data broken can write it; memory: Python only (benchtop_data.broken.broken_dataset).
```

!!! question "Predict"

    Plant `gripper-chatter`, `same-place` and `mixed-strategies` together. Which checks will warn, and
    which episodes will each one name: all twenty, a few, or none in particular?

**Run.**

```bash
uv run benchtop data broken gripper-chatter same-place mixed-strategies --out outputs/practice
uv run benchtop data check outputs/practice --annotations outputs/practice/meta/benchtop/annotations.json
```

The second command is the one the first prints: the annotations file carries what a real dataset would
have from a person's labelling (success labels for D9, the area the objects should cover for D11).

```text
✓ Wrote 20 episodes to outputs/practice with 3 planted problems.
⋮
Findings
  ▲ warning  D8 · Gripper chatter in the action
    Episode 10
    The gripper command swings (opens or closes) at least 4 times within 2 s (by 20 points or more
    each time) in episode 10. The worst is episode 10: 8 swings in 0.8 s from frame 50.
    ⋮
  ▲ warning  D10 · Episodes follow 2 different strategies
    Episodes 2, 5, 9, 12, 18
    Compared by dynamic time warping, the shapes of the arm paths (action) of all 20 episodes fall
    into 2 well-separated groups of 15 and 5 episodes.
    ⋮
  ▲ warning  D11 · Every episode starts with the objects in the same place
    In 20 episodes, the start position of the cube varies by less than 5 mm (standard deviation,
    from observation.environment_state; the widest is cube at 0.6 mm). A policy trained on them has
    only seen this layout, and may fail as soon as an object is somewhere else.
    ⋮

✓ Score 95/100: 0 errors, 3 warnings, 0 info. Passes --fail-on error.
```

**Explain.** Three warnings, one per planted problem, and three different shapes:

- **D8 names one episode.** Chatter was planted in a single episode, so it costs D8 a little over a fifth
  of its share. It is the easiest to miss by watching and the easiest to fix: delete episode 10.
- **D10 names five.** The planted minority swings the other way; the doctor cannot know which way you
  intended, so it names the smaller group and says to watch the typical episode of each.
- **D11 names none.** The cube never moved, which is a property of the whole dataset: a *dataset-wide*
  warning. No episode is wrong on its own; together they teach one layout.

The score is 95, above P2's bar of 90, with three serious problems in it. **A passing score is not a clean
bill of health.** Read the findings, not just the number.

## Practise blind

Before the exam, practise once without knowing the answer: ask someone else to plant three problems for
you, or let a script draw them so that you never see their names. Save this as `outputs/blind.py`:

```python
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from benchtop_data.broken import PROBLEMS, BrokenDatasetError, broken_dataset

blind = Path("outputs/blind")
if blind.exists():
    sys.exit("outputs/blind already exists: delete it first (rm -r outputs/blind outputs/blind-*)")
rng = np.random.default_rng()  # no seed on purpose: a new draw every time, unknown to you
# same-place is left out: it is the only problem that adds object positions, so D11 running would name it
writable = [name for name, p in PROBLEMS.items() if p.writable and name != "same-place"]
while True:
    picked = [str(name) for name in rng.choice(writable, size=3, replace=False)]
    try:
        broken_dataset(*picked)  # some problems cannot be planted together: draw again
        break
    except BrokenDatasetError as error:
        if error.kind != "combination":
            raise
run = subprocess.run(
    ["benchtop", "data", "broken", *picked, "--out", str(blind)], capture_output=True, text=True
)
if run.returncode != 0:
    sys.exit(run.stdout + run.stderr)
Path("outputs/blind-answer.txt").write_text("\n".join(sorted(picked)) + "\n")

# Give every draw the same side files, so which ones exist does not give a problem away.
meta = blind / "meta" / "benchtop"
reference = meta / "calibration-reference.json"
if not reference.exists():  # the same reference for every draw: the clean arm's rest pose
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["benchtop", "data", "broken", "recalibrated-arm", "--out", f"{tmp}/ref"],
            capture_output=True,
            check=True,
        )
        shutil.copy(f"{tmp}/ref/meta/benchtop/calibration-reference.json", reference)
check = ["benchtop", "data", "check", str(blind), "--calibration-reference", str(reference)]
result = subprocess.run([*check, "--out", "outputs/blind-doctor"], check=False)
if result.returncode == 2:  # 1 only means the dataset fails the gate, which is the point
    sys.exit("The doctor could not check outputs/blind; see the message above.")
print("Three problems planted in outputs/blind; the report is in outputs/blind-doctor/.")
```

```bash
uv run python outputs/blind.py
```

It plants three problems it does not show you, then runs the doctor on them and saves the report in
`outputs/blind-doctor/`. Every draw gets the same side file (a calibration reference for D17), and the
draw leaves out `same-place`, the one problem that would change which checks can run, so nothing outside
the findings gives a problem away. Write your
diagnosis, then open `outputs/blind-answer.txt` and compare. Delete all three before the next draw
(`rm -r outputs/blind outputs/blind-*`); the script refuses to overwrite them.

## Diagnose the exam dataset

The exam dataset is like the practice one, except that you do not know which three problems were planted.
Write it from the project folder, then check it with the command it prints:

```bash
uv run python -m benchtop_lab.checkers.p2_exam
```

```text
✓ Wrote the exam dataset to outputs/exam: 20 episodes, three problems planted.
  Next: uv run benchtop data check outputs/exam --annotations outputs/exam/meta/benchtop/annotations.json --calibration-reference outputs/exam/meta/benchtop/calibration-reference.json --out outputs/exam-doctor
```

Run that `benchtop data check` command as printed (it is one line; here it is wrapped for the page):

```bash
uv run benchtop data check outputs/exam \
  --annotations outputs/exam/meta/benchtop/annotations.json \
  --calibration-reference outputs/exam/meta/benchtop/calibration-reference.json \
  --out outputs/exam-doctor
```

Its report, in `outputs/exam-doctor/`, is what you diagnose; this page does not show it, since that would
give the answer away.

How the exam is made, so you know what can and cannot help you:

- **The project's `exam.yaml` holds only a seed.** The three problems are drawn from it each time, from the
  problems a dataset folder can hold that can be planted together (all of `--list`'s *folder* problems
  except `renamed-joints` and `wrong-fps`, which must be planted alone). No file names them.
- **Every exam carries the same side files**: cube positions with the area they should cover (for D11)
  and a calibration reference (for D17). Which files exist, and which checks run, says nothing.
- **Some checks report several kinds of fault** (D4: an idle start, an idle end, an arm that never moves;
  D5: values out of range, the wrong units, a gripper the wrong way round). Read the finding's title and
  text, not only its check number.
- **The doctor finds each planted problem with its own check, and nothing else.** An exam is kept only if
  that holds, so every warning or error in the report is one of the three.

This is honest practice, not a secret. The code is open, so a determined learner could draw the answer,
and `solution/` names the problems. Do the diagnosis first; read the solution afterwards to compare
reasoning. In a course, reading `solution/` or drawing the answer before you hand in counts as copying,
and your instructor may use a private exam, which `solution/` does not answer.

!!! note "For instructors: a private exam"

    1. Write the exam with another seed, for example
       `uv run python -m benchtop_lab.checkers.p2_exam --seed 2027 --out p2-exam-2027`, and hand out
       that folder (as the learners' `outputs/exam/`), never the seed.
    2. Tell learners to skip the `p2_exam` command above, and that the diagnosis rows of their own
       `benchtop grade .` report do not count: those are graded against the public seed.
    3. Grade from a copy of the project folder whose `exam.yaml` says `seed: 2027`, for example
       `uv run benchtop grade path/to/p2-copy --batch submissions/`.

Write your diagnosis into `outputs/diagnosis.yaml` (start from `cp starter/diagnosis.yaml outputs/`), one
entry per problem:

```yaml
problems:
  - problem: gripper-chatter   # a name from `benchtop data broken --list`
    check: D8                  # the check that found it
    episodes: [10]             # the episodes it names; [] for a dataset-wide finding
  - problem: mixed-strategies
    check: D10
    episodes: [2, 5, 9, 12, 18]
  - problem: same-place
    check: D11
    episodes: []
```

(These are the practice dataset's problems, not the exam's.) Pass needs all three planted problems named
by their `problem` name, and nothing named that was not planted: listing all eighteen does not work, and
the report card says how many names were wrong, not which. One check can report different faults (D4
finds an idle start, which `idle-start` plants, but also idle ends), so read the
finding's text, not just its check number. Only the `problem` names are graded; `check` and `episodes`
are your evidence, and the `costs` reflection below builds on them.

## The reflections

Write `reflections.md` in the project folder (start from `cp starter/reflections.md reflections.md`), with
one section per reflection, headed by its id:

```markdown
## consistency
…at least 100 words…

## costs
…at least 150 words…
```

`consistency` (Merit)
:   Compare your teleoperated dataset with the expert's, using the dataset doctor's findings and the episode
    lengths of both. Which one is more consistent, where does the other vary, and what would a policy
    trained on each learn from that variation?

`costs` (Distinction)
:   For each of the three problems you found in the exam dataset, say what evidence in the doctor's report and
    in the data pointed to it, what a policy trained on that data would learn from it, and how you would fix
    the dataset.

Quote your own numbers: episode lengths, findings, scores. The grader checks only the word count; this is
what a reader (you, a teacher, a reviewer) should find in a strong answer:

- **`consistency`**: the lengths of both datasets (range or spread) and the findings that tell them apart;
  the difference named as speed or as strategy, with D10's verdict as evidence; and what a policy would
  copy from each: the expert's one timing, your pauses or detours, and the mean (or, for ACT, the median)
  of anything that contradicts itself.
- **`costs`**: for each problem, the finding (check, episodes, the number in its text) and what you looked
  at in the data to confirm it; the behaviour a policy would learn from it, concretely; and a fix that
  fits it: trim, filter, recompute, re-record or relabel, with what that fix costs.

For a teacher marking by hand, an answer does **not** meet the bar, whatever its length, if it quotes no
numbers from the learner's own runs, names a problem without the behaviour a policy would learn from it,
or proposes no fix (or a fix that would not remove the problem, such as filtering a dataset-wide one).

## What you hand in

```text
projects/p2_demonstrations/
  outputs/pick_place-expert/          # chapter 1: 100 expert episodes
  outputs/pick_place-teleop/          # chapters 3 and 5: at least 10 of yours, no idle starts
  outputs/trim.py                     # chapter 5, if you trimmed
  outputs/pick_place-expert-doctor/   # chapter 6: the doctor's report on the expert dataset
  outputs/diagnosis.yaml              # this chapter
  reflections.md                      # this chapter
```

| Grade | Criterion | Threshold | Read from |
| --- | --- | --- | --- |
| Pass | Episodes in the expert dataset | ≥ 100 | `outputs/pick_place-expert/` |
| | Error-level findings of `benchtop data check` on it | 0 | `outputs/pick_place-expert/` (doctor re-run) |
| | Its dataset doctor score | ≥ 90 / 100 | `outputs/pick_place-expert/` (doctor re-run) |
| | Doctor report on the expert dataset | present | `outputs/pick_place-expert-doctor/doctor-report.json` |
| | Workspace coverage: share of D11's 9 cells where the cube starts | ≥ 0.8 | `outputs/pick_place-expert/` |
| | Planted problems named | 3 of 3 | `outputs/diagnosis.yaml` |
| | Problems named that were not planted | 0 | `outputs/diagnosis.yaml` |
| Merit | Pass, plus successful teleoperated episodes | ≥ 10 | `outputs/pick_place-teleop/` |
| | Error-level findings on the teleoperated dataset | 0 | `outputs/pick_place-teleop/` |
| | Reflection `consistency` | ≥ 100&nbsp;words | `reflections.md` |
| Distinction | Merit, plus the teleoperated dataset's doctor score | ≥ 90 / 100 | `outputs/pick_place-teleop/` |
| | Teleoperated episodes D4 names as idle (still for more than 1&nbsp;s at the start or end, or never moving) | 0 | `outputs/pick_place-teleop/` |
| | Reflection `costs` | ≥ 150&nbsp;words | `reflections.md` |

The rubric behind this table is
[`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p2_demonstrations/rubric.yaml).

## Grade your hand-in

Run the grader in the project folder:

```bash
uv run benchtop grade .
```

P2's checker measures every check in the table from your files, prints each criterion with its value and
where it came from, and writes a report card. It runs the dataset doctor on both datasets itself: the
saved report is part of the hand-in, not the measurement. It refuses a dataset whose recording log does
not say it is a `pick_place` recording of the right kind (`benchtop demo` for the expert, `benchtop teleop`
for yours) in the training region, so hand in the folders the recorders and `outputs/trim.py` wrote, not
copies made by `lerobot-edit-dataset`. A criterion that is not met says what is missing and the command
that makes it. The checker trusts what the recording log says about the episodes (its kind and which
episodes succeeded), since it cannot replay them: like the rest of P2, grading runs on the honour system.

## What's next

P3, *Your first policy*, trains two policies on the dataset you made here: a plain network (MLP) and ACT.
You will see whether 100 clean demonstrations are enough, and what happens with 25 and 50.
