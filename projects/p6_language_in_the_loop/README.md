<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P6 · Language in the loop

Fine-tune LeRobot's SmolVLA, a small pretrained vision-language-action model, to put the cube an instruction
names in the box; measure success colour by colour with a per-instruction confusion matrix; and test the
policy on paraphrased instructions it never saw.

| Budget | |
| --- | --- |
| Time | 5–7&nbsp;hours of your attention, plus a day of unattended runs (a fine-tune of up to 6&nbsp;hours and the exam grade; estimates, provisional) |
| Compute | A free GPU notebook (Kaggle or Colab, T4) for training and the exam; chapters 1–3 run on any laptop |
| Prerequisites | P4 (cameras, ACT, robustness suites); P5 helps but is not required |
| Graded on | Success, success for every colour, the wrong-object rate, an analysis of held-out paraphrases |

## Learning objectives

1. Measure a language-conditioned policy instruction by instruction, and read a confusion matrix.
2. Explain how a vision-language-action model turns an instruction into tokens, and what its pretrained
   backbone and its action expert each contribute.
3. Fine-tune SmolVLA on 200 demonstrations on a free GPU, and explain why that is expected to beat training
   from scratch.
4. Diagnose language-grounding failures from a report card, and test generalisation with held-out paraphrases.
5. Explain what LoRA changes when you fine-tune, and what it costs in parameters.

## The lesson

Read it on the docs site (Projects › P6) or here:

1. [Who is listening?](lesson/01-who-is-listening.md)
2. [Words into tokens](lesson/02-words-into-tokens.md)
3. [Inside a VLA](lesson/03-inside-a-vla.md)
4. [Fine-tune, don't start from scratch](lesson/04-fine-tuning-and-lora.md)
5. [Train on a free GPU](lesson/05-train-on-a-gpu.md)
6. [Grade and hand in](lesson/06-grade-and-hand-in.md)

and [Common failures](lesson/common-failures.md). Links between lesson pages and the rest of the docs work
on the site; on GitHub, use the list above.

## Deliverables

| What | Where | Graded at |
| --- | --- | --- |
| `smolvla`: SmolVLA fine-tuned from `lerobot/smolvla_base` | `outputs/smolvla/` | Pass, Merit |
| Per-colour success, wrong-object rate, two confusion matrices | the report card of `benchtop grade .` | Merit, Distinction |
| Predictions and the paraphrases analysis | `reflections.md` | Merit, Distinction |

The success bars (nominal lower bound ≥ 50&nbsp;%; every colour's rate ≥ 40&nbsp;%; wrong-object rate
≤ 10&nbsp;%) are **provisional** until a reference run on a T4 is measured (ADR-051).

**What has and has not been run.** Nobody has fine-tuned and graded SmolVLA for this project yet: no GPU
reference run exists. So it is *not* known whether the recipe's policy reaches Pass, Merit or Distinction.
What is tested: the notebook's CPU dry run trains an untrained SmolVLA for two steps and grades the hand-in
on one exam seed per suite (CI's *Notebooks* job), and `tests/test_p6_end_to_end.py` grades a hand-in built
the same way with the scripted expert standing in for the policy, on the first 26 exam seeds per suite: with
the model answer in `solution/reflections.md` it earns Distinction, with the empty template Pass. The model
answer analyses chapter 1's `parrot` listener, whose report card is recorded, not a SmolVLA.

## Files

| Path | What it is |
| --- | --- |
| `rubric.yaml` | The exam: `nominal` and `held_out` suites of 100 exam seeds, one policy, the criteria |
| `practice.yaml` | Practice on 30 validation seeds per suite, under the exam's conditions |
| `warmup.yaml` | Chapter 1: the scripted listeners and the expert on 40 validation seeds |
| `listeners.py` | Chapter 1: three scripted policies that move perfectly but hear the instruction badly |
| `instructions.py` | Chapter 2: the training and held-out wordings, and which instructions a dataset demonstrates |
| `smolvla_parts.py` | Chapters 3 and 4: SmolVLA's configuration in the installed LeRobot, and the LoRA arithmetic |
| `starter/` | Your files: `lora_by_hand.py` (chapter 4, four TODOs) and the `reflections.md` template (chapter 6) |
| `solution/` | The reference solution of `lora_by_hand.py`, and a model `reflections.md` written on the warm-up's `parrot` (no reference SmolVLA run exists yet) |
| `lesson/` | The chapters, with the figure made by `tools/p6_lesson_figures.py` |
| `reference/` | Recorded outputs of every command the lesson quotes, and the warm-up record (`warmup.json`) |
| `tests/` | Checks that the lesson, rubrics, scripts and recorded outputs agree |

The training notebook is `notebooks/p6_smolvla.ipynb` at the repository root. Lesson text is CC BY 4.0;
code is Apache-2.0.
