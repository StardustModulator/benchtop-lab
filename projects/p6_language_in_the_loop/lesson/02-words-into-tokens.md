---
title: "P6 · 2. Words into tokens"
description: How a LeRobot dataset stores the instruction of every episode, which wordings a sort dataset actually demonstrates, how SmolVLA turns a sentence into tokens, and which words of the held-out paraphrases it never saw.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P6 · Chapter 2
{ .eyebrow }

# Words into tokens

A policy can only ground the words its demonstrations used. This chapter records a small `sort` dataset,
counts the instructions in it, and follows one sentence into the numbers a model reads.
{ .lead }

## Where a dataset keeps its words

A LeRobot dataset stores each distinct instruction once, in a table of **tasks** (`meta/tasks.parquet`),
and gives every frame a `task_index` into it. Each episode's metadata lists its task too. When LeRobot
trains a policy, it looks the index up and hands the policy the sentence itself as `batch["task"]`, beside
the camera images and the joint state.

`sort` has four training templates, each filled with one of four colours: 16 different instructions. Each
episode draws its cube, and the wording, at random.

!!! question "Predict"

    Sixteen demonstrations are recorded below. If each of the 16 episodes draws one of the 16 instructions
    at random, how many different instructions do you expect the dataset to contain? And of
    the held-out paraphrases, "Drop the blue block into the container." and its three siblings, how many
    words does the policy never see in training?

**Run.** Record 16 demonstrations without cameras (a minute or two on a laptop, an estimate; chapter&nbsp;5
records 200 with cameras on the GPU machine), then count:

```bash
uv run benchtop demo sort --episodes 16 --cameras none --noise 1 --max-attempts 40 \
  --out outputs/recorded --repo-id local/p6_sort
uv run python instructions.py outputs/recorded
```

<!-- benchtop:output reference/demo.txt -->
```text
benchtop demo · sort
  Dataset   outputs/recorded (local/p6_sort)
  Episodes  16 · successful episodes only
⋮
✓ Saved 16 episodes (4,182 frames) to outputs/recorded
  Seeds tried  17
⋮
```

<!-- benchtop:output reference/instructions.txt -->
```text
Training wordings: 4 templates × 4 colours = 16
  Put the {colour} cube in the box.
  Place the {colour} cube in the box.
  Pick up the {colour} cube and put it in the box.
  Move the {colour} cube into the box.
  12 words besides the colour: and, box, cube, in, into, it, move, pick, place, put, the, up

Held-out paraphrases (never demonstrated)                 new words
  Drop the {colour} block into the container.             drop, block, container
  The {colour} cube belongs in the box, so put it there.  belongs, so, there
  Find the {colour} one and set it inside the tray.       find, one, set, inside, tray
  Could you sort the {colour} cube into the box?          could, you, sort

Colour words: red, green, blue, yellow. Every instruction names exactly one.

Dataset outputs/recorded: 16 episodes, 10 of the 16 training instructions
  colour   episodes    wordings
  red             6      3 of 4
  green           3      2 of 4
  blue            3      2 of 4
  yellow          4      3 of 4
  never demonstrated: 6
⋮
```

**Explain.** Sixteen random draws from 16 instructions gave only 10 different ones: draws repeat, so a
small dataset leaves gaps (on average a draw of 16 from 16 misses about 6). With chapter&nbsp;5's 200
episodes every instruction appears about 12 times; the chance that one of the 16 is missing altogether is
below one in ten thousand. Run `instructions.py` on that dataset too and check.

The words tell the more important story. Between them, the 16 training sentences use only 12 words besides
the colour, and in every one of them exactly one word decides which cube to move: the colour. The other words carry no information about the
answer, so whatever a fine-tuned policy learns, it has never been taught that they matter. The paraphrases
then change almost everything *except* the colour: 14 words the demonstrations never used, among them
"block", "container" and "tray" for the very objects of the task. "Find the blue one and set it inside the
tray" does not mention a cube or a box at all.

## From a sentence to numbers

A neural network cannot read letters. A **tokenizer** cuts the sentence into **tokens**, pieces from a fixed
vocabulary of tens of thousands: a common word is usually one token, a rare one is split into several, and
punctuation is a token of its own. Each token is a number, its index in the vocabulary. The model then
looks every index up in an **embedding table**, a learned list of hundreds of numbers per token, and from
there on works with those vectors.

SmolVLA's preprocessing in LeRobot&nbsp;0.7 does three things to `batch["task"]` (you will see the
settings in chapter&nbsp;3):

1. it makes sure the sentence ends with a newline, the format SmolVLA's own pretraining used;
2. it tokenizes it with the tokenizer of its backbone, SmolVLM2, cutting it off at 48&nbsp;tokens;
3. it pads the shorter sentences of a batch to the longest one, and passes an *attention mask* that tells
   the model which positions are padding.

The embedding table came pretrained: the backbone learned it from a large amount of text and images, so
"cube" and "block", or "box" and "container", probably already sit near each other in its space of vectors. That is
the hope behind fine-tuning a pretrained model rather than training from scratch: knowledge of words the
demonstrations never used. Whether that knowledge survives fine-tuning, and reaches the part of the model
that moves the arm, is exactly what the `held_out` suite measures.

!!! note "Grounding"

    *Grounding* a word means tying it to what it refers to in the world: "blue" to the blue cube in the
    camera image, "box" to the open box. A policy can produce the right sentence features and still fail to
    ground them, which is the `swapped` listener of chapter&nbsp;1. In P6 nothing in the image says which
    cube is wanted, so grounding the colour word is the whole task.

## You keep

`outputs/recorded`, a 16-episode `sort` dataset, and the list of 14 words the paraphrases add. Keep that
list: in chapter&nbsp;6 you will look at which held-out wordings your policy failed on.
