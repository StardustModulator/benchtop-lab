<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!--
P5 reflections. Copy this file to the project folder (projects/p5_when_averaging_fails/reflections.md),
replace each comment below with your answer, and keep the two headings exactly as they are: the grader finds
each answer by its heading. Quote your own numbers from your report card and mode_coverage.py, with their
intervals.

Write the first part of predictions in chapter 5, before the notebook prints any grade, and do not change it
afterwards; add the second part after the exam (chapter 6).
-->

## predictions

<!--
Merit, at least 80 words. Before grading, as numbers: each policy's exam success; the share of each policy's
successes that go left; the share of each policy's episodes that touch the wall; and why you expect ACT and
Diffusion Policy to differ, or not (chapters 2 to 4). After grading: which predictions held and which did
not, and what surprised you.
-->

## collisions

<!--
Distinction, at least 250 words (chapter 6). Which path both policies took: the GPU path from the cameras,
or the CPU path from the object poses (both must take the same one). Both policies' rate of touching the
wall with its interval, Newcombe's interval of the difference (the last line of mode_coverage.py), and
whether the difference is real or could be noise. Then why the policy that touches the wall more does so,
from how each turns an observation into actions (regression with a latent fixed at zero, against sampling
by denoising); where along the path it happens (watch the failure videos); what you would change to reduce
it; and what each policy costs when it acts (network passes per episode, chapter 4) and whether the cheaper
one paid for it in collisions.
-->
