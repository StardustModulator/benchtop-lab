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

## paraphrases

(Distinction, at least 250 words. Compare the nominal and held_out confusion matrices cell by cell; give
both success rates with their intervals and say whether the drop is real or could be noise. Quote the
instructions of at least three failed held-out episodes and say what the policy did instead: which cube, or
nothing. Explain, from how SmolVLA turns words into tokens and how little wording variety the demonstrations
had, why the paraphrases cost what they did, and propose one change to the data or the fine-tuning that you
expect would shrink the gap.)
```

## The official grade

With the checkpoint in `outputs/smolvla/` (chapter&nbsp;5) and your predictions written:

```bash
uv run benchtop grade . --policy smolvla=outputs/smolvla --device auto \
  --rename-map '{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
```

The `--rename-map` gives the checkpoint the camera names it was trained with (chapter&nbsp;3). The command
runs 100 exam episodes of each of the two suites: 200 episodes, each rendering both cameras on every step
and running SmolVLA once per 50-step chunk, so run it on the notebook machine or let it run overnight
(no reference time is measured yet). An interrupted grade resumes when you run the same command again. It
writes `results.json` and the report card (`report.md` and a self-contained `report.html`) into
`outputs/benchtop/grade/p6_language_in_the_loop/`.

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

```text
projects/p6_language_in_the_loop/
  reflections.md              predictions and paraphrases
  outputs/smolvla/            the fine-tuned checkpoint
  outputs/benchtop/grade/p6_language_in_the_loop/   results.json and the report card
```

Your grade is in the report card. The run records the hash of the rubric, of the checkpoint and of the exam
seed list, so anyone can rerun the same command and check it.

## You keep

A language-conditioned policy measured cube by cube, and an honest answer to "does it understand the
instruction, or only the sentences it was shown?" Next, P7 hands you broken projects to diagnose.
