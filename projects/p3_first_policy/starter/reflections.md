<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!--
P3 reflections. Copy this file to the project folder (projects/p3_first_policy/reflections.md), replace each
comment below with your answer, and keep the three headings exactly as they are: the grader finds each
answer by its heading. Quote your own numbers from your report cards and outputs/scaling.json.

Write scaling_prediction first, before any scaling run (chapter 7), and do not edit it afterwards.
-->

## exam_comparison

<!--
Merit, at least 80 words (chapter 6). Compare your two policies on the exam: their successes and 95%
intervals, whether the interval of their difference excludes zero, and where their stage funnels and
failure categories differ. Name one cause in the training setup (the data, the chunking or the input
normalization) that could explain the difference, and say how you would test it.
-->

## scaling_prediction

<!--
Merit, at least 40 words (chapter 7). Replace each ? with the number of the 30 practice seeds you expect
the MLP to complete at that size, then say why. The scaling script reads these three lines and refuses to
start a size whose line still has a ?.
-->

- 25 demonstrations: ? of 30
- 50 demonstrations: ? of 30
- 100 demonstrations: ? of 30

Why:

## scaling_explanation

<!--
Distinction, at least 200 words (chapter 7). Explain your scaling result. Compare it with your prediction,
say which differences between sizes the 95% intervals can and cannot support, and relate what you see to
compounding error and covariate shift: would more clean demonstrations, noise-injected demonstrations or a
different policy help most, and what experiment would show it?
-->
