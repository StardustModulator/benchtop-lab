---
title: Vision-language-action models
description: What a vision-language-action model (VLA) is, how it turns camera images, an instruction and the joint state into tokens and then into actions, what an action expert and flow matching are, and why grounding the words is the hard part.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Vision-language-action models

A policy that takes orders in plain words has to connect three things: what it sees, what it is told and how
to move. A vision-language-action model does this by borrowing a model that already connects the first two.
{ .lead }

## Terms

Token
:   One element of a transformer's input sequence: a vector of numbers standing for a piece of a sentence, a
    patch of an image or a robot's joint state.

Tokenizer
:   The fixed procedure that cuts text into tokens from a vocabulary of tens of thousands of word pieces and
    gives each its index. Common words are usually one token; rare ones are split into several.

Embedding
:   The learned vector a model looks up for each token index. Training places tokens used in similar ways,
    such as "cube" and "block", near each other.

Vision-language model (VLM)
:   A transformer trained on images paired with text. A vision encoder turns each image into image tokens;
    a language model reads them together with the text tokens and writes text.

Vision-language-action model (VLA)
:   A VLM whose output is robot actions instead of text: the same input side, a different head.

Action expert
:   In SmolVLA and π0, a separate, smaller transformer that reads the VLM's features and produces actions,
    rather than making the VLM itself output action tokens.

Flow matching
:   A way to generate a sample, here a chunk of actions, by starting from random noise and moving it, in a
    few steps, along directions a network has learned to point from noise towards real data. It is a close
    relative of diffusion.

Grounding
:   Tying a word to what it refers to in the world: "blue" to the blue cube in the image.

## Worked example: one SmolVLA decision

SmolVLA (Shukor et al., 2025) has about 450&nbsp;million parameters. LeRobot&nbsp;0.7 configures it as
[P6's chapter&nbsp;3](../projects/p6_language_in_the_loop/03-inside-a-vla.md) prints. Follow one decision on
the `sort` task:

1. **Images.** The `front` and `wrist` images, 128&nbsp;×&nbsp;128, are padded and scaled to
   512&nbsp;×&nbsp;512, and the vision encoder (SigLIP) turns each into image tokens.
2. **Words.** "Put the blue cube in the box." gets a newline appended, and the tokenizer of the backbone,
   SmolVLM2, cuts it into at most 48 tokens.
3. **State.** The six joint positions are padded with zeros to 32 numbers and projected to one token.
4. **Backbone.** The first 16 layers of SmolVLM2's language model process these tokens together. Image and
   word tokens attend to each other, so an image token can be influenced by the word "blue" and a word token
   by the image. The state token is in the same sequence, but an *attention mask* (a table of which token
   may read which) makes it one-way: the state token reads the image and word tokens, and they never read
   it.
5. **Action expert.** A transformer three quarters as wide reads the backbone's features through
   cross-attention. Starting from noise shaped like 50 actions, it takes 10 flow-matching steps to a chunk of
   50 joint targets: 1.7&nbsp;s of motion at 30&nbsp;fps, executed before the policy looks again.

The instruction never reaches the action expert directly. It shapes the backbone's features, and the expert
learns, during fine-tuning, to read the colour from them.

## Why it matters for robot learning

- **Pretraining buys words you never demonstrated.** Two hundred demonstrations use a dozen words. The
  backbone has seen far more, which is the only reason to hope a policy can follow an instruction worded in a
  way it was never shown. Measure it rather than assume it: P6's `held_out` suite does exactly that.
- **Grounding fails in recognisable ways.** A policy can ignore the words (one cube for every instruction),
  confuse two of them (swapped cells in a confusion matrix) or key on the whole sentence instead of the
  colour word (fine on the training wordings, lost on paraphrases). A single success rate hides all three; a
  per-instruction confusion matrix shows them.
- **Chunks commit.** A VLA that plans 50 actions at a time cannot change its mind about which cube to fetch
  until the chunk ends.

## Further reading

- Shukor et al., [*SmolVLA: A Vision-Language-Action Model for Affordable and Efficient
  Robotics*](https://arxiv.org/abs/2506.01844) (2025).
- Black et al., [*π0: A Vision-Language-Action Flow Model for General Robot
  Control*](https://arxiv.org/abs/2410.24164) (2024), the action-expert design SmolVLA follows.
- Brohan et al., [*RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic
  Control*](https://arxiv.org/abs/2307.15818) (2023), an earlier VLA that outputs actions as text tokens.
- Lipman et al., [*Flow Matching for Generative Modeling*](https://arxiv.org/abs/2210.02747) (2022).
- Used in [P6 · Language in the loop](../projects/p6_language_in_the_loop/index.md).
