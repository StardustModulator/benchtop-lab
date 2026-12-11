---
title: "P6 · 6. Grade and hand in"
description: Grade the fine-tuned SmolVLA on 100 exam seeds with the training wordings and with held-out paraphrases, read the per-colour bars, the wrong-object rate and the two confusion matrices in the report card, and write the predictions and paraphrases reflections.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P6 · Chapter 6
{ .eyebrow }

# Grade and hand in

One command grades the policy on the same 100 scenes twice: once in the words it was trained on, once in
words it has never seen. The report card then shows, cube by cube, what it understood.
{ .lead }

## Reflections

Write `reflections.md` in the project folder with the two headings below exactly as shown: the grader finds
each answer by its heading. Quote your own numbers, with their intervals.

```markdown
## predictions

(Merit, at least 80 words. Written before grading, as numbers: success on each of the four colours with the
training wordings, the wrong-object rate, which colour (if any) it will confuse with which, and how much
success it will lose on the held-out paraphrases. After grading: read the confusion matrices and say which
predictions held and which did not.)

## architecture

(Merit, at least 100 words. Which parts of SmolVLA your fine-tune trained and which stayed frozen (chapters 3
and 4), and why starting from smolvla_base is expected to beat training from scratch on the same 200
demonstrations. Then what training the action expert through a rank-16 LoRA adapter instead would change: the
number of trained weights, the memory, and what the policy could still learn.)

## paraphrases

(Distinction, at least 250 words. Compare the nominal and held_out confusion matrices cell by cell; give
both success rates with their intervals and say whether the drop is real or could be noise. Quote the
instructions of at least three failed held-out episodes (all of them if fewer failed, and then say which
paraphrase came closest to failing) and say what the policy did instead: which cube, or nothing. Explain, from how SmolVLA turns words into tokens and how little wording variety the demonstrations
had, why the paraphrases cost what they did, and propose one change to the data or the fine-tuning that you
expect would shrink the gap.)
```

## The official grade

The exam runs 100 episodes of each of the two suites: 200 episodes, each rendering both cameras on every step
and running SmolVLA once per 50-step chunk. Run it where the GPU is, in the P6 notebook, once its last cell has
finished (no reference time is measured yet). Write your predictions first, then add a cell that puts your
`reflections.md` into the project folder of the copy of Benchtop Lab the notebook installed from:

```python
import tempfile
from pathlib import Path

reflections = """## predictions

(paste your reflections here, under the three headings above)
"""
project = Path(tempfile.gettempdir()) / "benchtop-lab" / "projects" / "p6_language_in_the_loop"
(project / "reflections.md").write_text(reflections, encoding="utf-8")
```

(`benchtop-lab` in the temporary folder is where the notebook's first cell clones the repository.) Then add
a cell that grades the checkpoint the notebook trained and copies the report card next to it for download:

```python
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

project = Path(tempfile.gettempdir()) / "benchtop-lab" / "projects" / "p6_language_in_the_loop"
checkpoint = Path(ROOT) / "train" / "checkpoints" / "last" / "pretrained_model"
shutil.copytree(checkpoint, project / "outputs" / "smolvla", dirs_exist_ok=True)
renames = {
    "observation.images.front": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}
subprocess.run(
    [
        sys.executable,
        "-m",
        "benchtop_lab",
        "grade",
        ".",
        "--policy",
        "smolvla=outputs/smolvla",
        "--device",
        "cuda",
        "--rename-map",
        json.dumps(renames),
    ],
    cwd=project,
    check=True,
)
shutil.copytree(project / "outputs" / "benchtop", Path(ROOT) / "benchtop", dirs_exist_ok=True)
shutil.copy(project / "reflections.md", Path(ROOT) / "reflections.md")
```

The `--rename-map` gives the checkpoint the camera names it was trained with (chapter&nbsp;3). The grade
writes `results.json` and the report card (`report.md` and a self-contained `report.html`) into
`outputs/benchtop/grade/p6_language_in_the_loop/`, which the last lines copy into the run folder; download it
with the checkpoint. On your own machine the same grade is one command from the project folder, once
LeRobot's `smolvla` extra is installed (chapter&nbsp;5):

```bash
uv run benchtop grade . --policy smolvla=outputs/smolvla --device auto \
  --rename-map '{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
```

An interrupted grade resumes when you run the same command again. Running it again after it has finished,
for example once you have written the "after grading" half of `predictions`, reuses every episode and only
scores again: on the warm-up of chapter&nbsp;1 that took about a second.

!!! note "Not yet run on a T4"

    No reference run of P6 exists yet (ADR-051), so these two cells have not been run on Kaggle or Colab by
    us. If one fails, [Common failures](common-failures.md#the-grader-cannot-import-transformers) and the
    notebook's own printed commands are the places to start.

## Reading the report card

**The grade table** lists every criterion of the [rubric](index.md#how-p6-is-graded) with the measured value.
The per-colour bar groups the nominal episodes by the cube the instruction named, whatever the wording, and
takes the *worst* colour's success rate: one colour at 30&nbsp;% fails Merit however good the other three
are. Its detail line lists all four colours' rates. The wrong-object rate is the share of episodes in which another cube
*entered* the box at any time (chapter&nbsp;1's note).

**Robustness** sets `held_out` against `nominal` as a "held-out wording" change, with a 95&nbsp;% interval
for the difference of the two success rates. Both suites use the same 100 scenes and name the same cubes,
so the wording is the only thing that changed. As in P4, the interval treats the two suites as independent,
which makes it cautious: if it excludes zero, the paraphrases really cost something.

**Per-instruction confusion** gives one matrix per suite. Read them side by side with chapter&nbsp;1's
figure in mind:

| You see | It suggests |
| --- | --- |
| a strong diagonal in both suites | the colour word is grounded, and survives new wording |
| a diagonal in `nominal`, one column in `held_out` | the parrot: the policy keys on the training sentences |
| a diagonal in `nominal`, more *Box empty* in `held_out` | unfamiliar words leave the expert unsure, and it does nothing useful |
| swapped cells in both suites | two colours are confused in the image or in the words, not in the phrasing |
| the same column in every row of both | the instruction is ignored: look at the training data and the rename map first |

**The failure gallery** lists failed episodes with their instructions. For the `paraphrases` reflection, pick
held-out failures and check them against chapter&nbsp;2's list of new words: do the failures cluster on one
paraphrase, such as "Find the blue one and set it inside the tray", which names neither a cube nor a box?

!!! tip "Look before you write"

    Open two or three failure videos from `held_out` before you write. Watch where the arm goes in the first
    1.7&nbsp;s, its first chunk: straight to the wrong cube, to the right one and then away, or nowhere in
    particular. Each is a different story about what the expert read from the backbone.

## Hand in

The hand-in is the project folder the grade ran in (graded in the notebook, its copies in the run folder
are what you download):

```text
projects/p6_language_in_the_loop/
  reflections.md              predictions, architecture and paraphrases
  outputs/smolvla/            the fine-tuned checkpoint
  outputs/benchtop/grade/p6_language_in_the_loop/   results.json and the report card
```

Your grade is in the report card. The run records the hash of the rubric, of the checkpoint and of the exam
seed list, so anyone can rerun the same command and check it.

## You keep

A language-conditioned policy measured cube by cube, and an honest answer to "does it understand the
instruction, or only the sentences it was shown?" Next, P7 hands you broken projects to diagnose.
