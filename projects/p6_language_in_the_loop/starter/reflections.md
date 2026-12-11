<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!--
P6 reflections. Copy this file to the project folder (projects/p6_language_in_the_loop/reflections.md), or
paste it into the REFLECTIONS cell of the P6 notebook, replace each comment below with your answer, and keep
the three headings exactly as they are: the grader finds each answer by its heading. Quote your own numbers
from your report card, with their 95% intervals.

Write the first half of predictions before you grade (chapter 5), and do not edit it afterwards.
-->

## predictions

<!--
Merit, at least 80 words. Before grading, as numbers: your policy's success on each of the four colours
with the training wordings, its wrong-object rate, which colour (if any) it will confuse with which, and how
much success it will lose on the held-out paraphrases. After grading: read the two confusion matrices and
say which predictions held and which did not.
-->

## architecture

<!--
Merit, at least 100 words (chapters 3 and 4). Which parts of SmolVLA your fine-tune trained and which stayed
frozen, and why starting from smolvla_base is expected to beat training from scratch on the same 200
demonstrations. Then what training the action expert through a rank-16 LoRA adapter instead would change:
the number of trained weights, the memory, and what the policy could still learn (your lora_by_hand.py
table is evidence for the last part).
-->

## paraphrases

<!--
Distinction, at least 250 words (chapter 6). Compare the nominal and held_out confusion matrices cell by
cell; give both success rates with their intervals and say whether the drop is real or could be noise.
Quote the instructions of at least three failed held-out episodes (all of them if fewer failed, and then
say which paraphrase came closest to failing) and say what the policy did instead: which cube, or nothing.
Explain, from how SmolVLA turns words into tokens and how little wording variety the demonstrations had,
why the paraphrases cost what they did, and propose one change to the data or the fine-tuning that you
expect would shrink the gap.
-->
