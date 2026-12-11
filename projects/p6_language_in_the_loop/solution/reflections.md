<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!--
P6 model answer. No reference SmolVLA has been fine-tuned and graded yet (ADR-051: the GPU run is pending),
so this answer analyses a policy whose report card *is* recorded: chapter 1's `parrot` listener on the
warm-up's 40 validation seeds per suite (reference/warmup.json and reference/warmup.txt). Every number below
comes from that record (or is computed from it, as the report card computes it), from baselines/gpu/memory.json or from reference/lora-by-hand.txt;
tests/test_p6_solution.py checks them. Your answer is about your own fine-tuned SmolVLA on the exam's 100
seeds per suite, so your numbers, and probably your story, will differ. What carries over is the shape: numbers
with intervals, cells of the matrices, quoted instructions, and a mechanism.
-->

## predictions

Written before grading (as a learner would, before running the grade), from reading `listeners.py`: the parrot acts on an instruction only if it is one of
the 16 training sentences word for word, and otherwise falls back to the red habit. With the training wordings
I predict 100% success for every colour (red, green, blue and yellow), a wrong-object rate of 0, and no
confusion at all: a clean diagonal. On the held-out paraphrases I predict that every episode naming red still
succeeds and every other one puts the red cube in the box instead, so success falls to the share of red
instructions, about 25%, and the wrong-object rate rises to about 75%.

After grading: every prediction held. Nominal was 40/40, 1.00 [0.91, 1.00], with all four colours at 1.00 and
no wrong object. Held out was 10/40, 0.25 [0.14, 0.40]: the 10 red episodes succeeded and the 30 others put
the red cube in the box, a wrong-object rate of 30/40 = 0.75. The only thing I could not predict exactly was
the mix of colours the seeds drew: blue 14, yellow 11, red 10 and green 5. Had a prediction failed, this is
where I would say by how much, whether the miss lies outside the interval, and which belief behind the
prediction it shows to be wrong.

## architecture

The P6 recipe is a partial fine-tune. The vision encoder and the language model of SmolVLA's backbone stay
frozen (`freeze_vision_encoder` and `train_expert_only` are both true by default); the action expert and the
state projection train. The CPU measurement in `baselines/gpu/memory.json` counted 99,880,992 trained
parameters of 450,046,176, 22%. So my fine-tune cannot change how SmolVLA reads words or images; it changes how
the expert reads the backbone's features for this arm, these cameras and this task.

Starting from `smolvla_base` should beat training from scratch on the same 200 demonstrations because the
demonstrations contain 16 sentences and 12 words besides the colours: far too little to learn what a word means
or what a cube looks like. The pretrained backbone already knows both, and `smolvla_base` was also pretrained to
produce actions for low-cost arms, so the 200 demonstrations only have to teach the mapping to this task.

A rank-16 LoRA adapter on the expert would train r × (d + k) weights per adapted matrix instead of d × k: 3.2%
of a 1,000 × 1,000 matrix, and LeRobot's default targets only the expert's query and value projections and a
few small projection layers. Fewer trained weights means less AdamW state (two extra numbers per trained
weight), so less memory, and a smaller checkpoint. The cost is what it can still learn: an adapter can change
each matrix in at most r directions. In my `lora_by_hand.py` run a rank-4 adapter left 0.159 of a rank-8 change
missing however long it trained, while rank 8 and 16 learned all of it.

## paraphrases

Cell by cell, the nominal matrix is a clean diagonal: blue 14 of 14, yellow 11 of 11, red 10 of 10 and green 5
of 5 ended with the named cube in the box, and every off-diagonal cell and the Box empty column are 0. The
held_out matrix is a single column: every row puts its whole count in the red column. Red 10 of 10 is still
correct, but blue 14, yellow 11 and green 5 all went to red, and Box empty stays at 0. Success fell from 40/40,
1.00 [0.91, 1.00], to 10/40, 0.25 [0.14, 0.40]. The intervals do not overlap, and Newcombe's 95% interval for
the change, the one the report card's robustness row gives, is −0.75 [−0.86, −0.57], far from zero: the drop
is real, not noise, even with only 40 episodes per suite.

Failed held-out episodes, with what the policy did instead: "Could you sort the blue cube into the box?" put
the red cube in the box; "Drop the yellow block into the container." put the red cube in the box; "Find the
blue one and set it inside the tray." put the red cube in the box; "The green cube belongs in the box, so put
it there." also put the red cube in the box. All four paraphrases failed for every colour except red, and every
red success is the habit, not understanding: "Find the red one and set it inside the tray." succeeded only
because red is what the parrot always moves.

Why: the parrot compares the whole sentence with the 16 it saw. A paraphrase never matches, however familiar
its colour word is, so the colour is never read at all. A fine-tuned SmolVLA cannot fail in quite this way,
because its frozen language model turns any sentence into tokens it has seen in pretraining, including the
new words drop, block, container and tray, even if the sentence as a whole is new to the expert. But its action expert learned from four templates,
and an expert that keyed on the whole token pattern of those templates, rather than on the colour token, would
drift towards this picture: success holding on the familiar wordings and collapsing towards one habit on new
ones. That is exactly what to check in my own matrices.

One change I expect would shrink the gap: record the 200 demonstrations with many more wordings, for example
ten templates per colour instead of four, mixing synonyms for cube and box and putting the colour at different
positions in the sentence, while keeping the four held-out paraphrases out of the data. With more variety, the
only thing that predicts the right cube across all the sentences is the colour word, so the expert is pushed to
read that and not the template.
