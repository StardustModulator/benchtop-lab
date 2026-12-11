---
title: "P6 · Language in the loop"
description: Fine-tune the pretrained SmolVLA vision-language-action model to put the cube an instruction names in the box, measure success per instruction with a confusion matrix, and test it on paraphrases it never saw.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Project P6 · GPU path
{ .eyebrow }

# Language in the loop

Four cubes lie on the table and a sentence says which one goes in the box. Your policy has to read it.
You will fine-tune SmolVLA, a pretrained model that sees, reads and acts, find out cube by cube whether it
does what it is told, and then speak to it in words it has never heard.
{ .lead }

<dl class="spec">
<dt>Time</dt><dd>5–7&nbsp;hours of your attention, plus a day of unattended runs (a fine-tune of up to 6&nbsp;hours and the exam grade; estimates, provisional)</dd>
<dt>Compute</dt><dd>A free GPU notebook (Kaggle or Colab, T4) for training and the exam; chapters 1–3 run on any laptop</dd>
<dt>Prerequisites</dt><dd>P4 (cameras, ACT, robustness suites); P5 helps but is not required</dd>
<dt>You hand in</dt><dd>One fine-tuned checkpoint (graded, not uploaded) · reflections.md</dd>
<dt>Graded on</dt><dd>Success, success for every colour, the wrong-object rate, an analysis of held-out paraphrases</dd>
</dl>

## What you will be able to do

1. **Measure** a language-conditioned policy instruction by instruction, and read a *confusion matrix*: which
   cube ended in the box for each cube the instruction named.
2. **Explain** how a vision-language-action model turns an instruction into tokens, and what its pretrained
   backbone and its *action expert* each contribute.
3. **Fine-tune** SmolVLA on 200 demonstrations on a free GPU, and **explain** why that is expected to beat
   training a language-conditioned policy from scratch on the same data.
4. **Diagnose** language-grounding failures (ignoring the words, confusing two colours, memorising the
   wording) from a report card, and **test** generalisation with paraphrases held out of training.
5. **Explain** what LoRA changes when you fine-tune, and what it costs in parameters.

## The chapters

Work through them in order; each one ends with something you keep for the hand-in.

| # | Chapter | You keep |
| ---: | --- | --- |
| 1 | [Who is listening?](01-who-is-listening.md) | a report card of three scripted listeners |
| 2 | [Words into tokens](02-words-into-tokens.md) | a small `sort` dataset and its instruction count |
| 3 | [Inside a VLA](03-inside-a-vla.md) | a map of SmolVLA's parts |
| 4 | [Fine-tune, don't start from scratch](04-fine-tuning-and-lora.md) | the LoRA arithmetic, and an adapter trained by hand (`starter/lora_by_hand.py`, about 40&nbsp;minutes) |
| 5 | [Train on a free GPU](05-train-on-a-gpu.md) | the `smolvla` checkpoint and your written predictions |
| 6 | [Grade and hand in](06-grade-and-hand-in.md) | the report card and `reflections.md` |

When something does not work, see [Common failures](common-failures.md).

## Where you work

Every command in this project runs from the project folder, `projects/p6_language_in_the_loop/` in your copy
of the repository, and writes into its `outputs/` folder; your written answers go in `reflections.md` beside
it. Git ignores both, so nothing you record, train or write is committed by accident. Training happens in a
notebook on a GPU machine (chapter&nbsp;5); you bring the checkpoint back into `outputs/` to grade it.

```bash
cd projects/p6_language_in_the_loop
mkdir -p outputs
```

## How P6 is graded

The policy is graded on **exam seeds**: 100 held-out episodes of `sort` per suite, which neither you nor the
training data has seen. The `nominal` suite words each instruction with one of the four training templates;
the `held_out` suite replays the same 100 scenes, naming the same cubes, with four paraphrases that never
appear in a demonstration. An episode *succeeds* when the named cube ends inside the box, at rest and not
touched by the arm, with every other cube outside it. The Pass bar uses the lower end of the success rate's
95&nbsp;% Wilson interval (the [Wilson score interval](../../concepts/wilson-interval.md) primer explains
why), so a lucky small sample cannot pass. Grades are cumulative: Merit needs Pass, Distinction needs Merit.

| Grade | You need | Measured by |
| --- | --- | --- |
| Pass | `smolvla` succeeds with a lower bound ≥ 50&nbsp;% on the nominal suite | `benchtop grade` |
| Merit | Pass, plus a success rate ≥ 40&nbsp;% for every colour named, red, green, blue and yellow (nominal suite) | `benchtop grade` |
| | and a wrong-object rate ≤ 10&nbsp;%: another cube entered the box in at most 1 episode in 10 | `benchtop grade` |
| | Predictions written before grading, and checked after (≥ 80&nbsp;words) | `reflections.md`, section `predictions` |
| | What your fine-tune changed and froze, why it beats starting from scratch, and what LoRA would change (≥ 100&nbsp;words) | `reflections.md`, section `architecture` |
| Distinction | Merit, plus an analysis of the held-out paraphrases from the two confusion matrices (≥ 250&nbsp;words) | `reflections.md`, section `paraphrases` |

The per-colour bar is a rate, not a lower bound: about 25 episodes name each colour, too few for a lower
bound to say anything firm (ADR-051). The exact rules are in
[`rubric.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p6_language_in_the_loop/rubric.yaml).

!!! warning "The three success bars are provisional"

    The 50&nbsp;%, 40&nbsp;% and 10&nbsp;% bars are the plan's values, not yet measured: they stand until a
    reference run of the P6 recipe on a T4 GPU is recorded (ADR-051). If that run shows a bar is out of
    reach, it moves, and this page says so. The reflections do not depend on it.

## Further reading

- [Vision-language-action models](../../concepts/vision-language-action.md) and
  [Fine-tuning and LoRA](../../concepts/fine-tuning-and-lora.md), the two concept primers this project adds.
- Shukor et al., [*SmolVLA: A Vision-Language-Action Model for Affordable and Efficient
  Robotics*](https://arxiv.org/abs/2506.01844) (2025), the model you fine-tune; section&nbsp;3 describes its
  architecture.
- Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) (2021).
- LeRobot's [SmolVLA guide](https://huggingface.co/docs/lerobot/smolvla), for fine-tuning it on your own data.
- The [GPU notebooks guide](../../guides/gpu-notebooks.md), for Kaggle and Colab step by step.
