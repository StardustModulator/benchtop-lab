---
title: "P6 · 3. Inside a VLA"
description: What a vision-language-action model is, and SmolVLA's parts as LeRobot 0.7 configures them - a pretrained vision-language backbone cut to 16 layers, image, language and state tokens, and an action expert that turns noise into 50-step action chunks by flow matching.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P6 · Chapter 3
{ .eyebrow }

# Inside a VLA

ACT in P4 started only its image encoder from ImageNet weights; its transformer learned everything else from
your demonstrations. SmolVLA starts from a model that has already read and looked at a great deal. This chapter opens it up.
{ .lead }

## From VLM to VLA

A **vision-language model** (VLM) reads images and text together and answers in text: "What colour is the
cube on the left?" It is a language model (a transformer that predicts the next token) whose input sequence
also holds image tokens, made by a vision encoder. A **vision-language-action model** (VLA) keeps that
input side and replaces the text answer with robot actions.

SmolVLA (Shukor et al., 2025) is a small VLA: about 450&nbsp;million parameters, estimated to fit a
fine-tune on one T4 (chapter&nbsp;5). It has two halves:

- a **backbone**, SmolVLM2, a pretrained VLM. Its vision encoder (SigLIP) turns each camera image into image
  tokens; its language model reads those, the instruction's tokens and one token for the joint state, all in
  one sequence (an attention mask, below, decides which of them may read which);
- an **action expert**, a second, narrower transformer that reads the backbone's features at every layer and
  produces a *chunk* of future joint targets.

```mermaid
flowchart LR
  accTitle: SmolVLA's data flow
  accDescr: The front and wrist camera images go through the SigLIP vision encoder and become image tokens. The instruction goes through the tokenizer and becomes language tokens. The six-number joint state goes through the state projection and becomes one state token. All three enter the first 16 layers of the SmolVLM2 language model as one sequence, where an attention mask lets the state token read the image and language tokens but hides it from them. The action expert reads the backbone's features at every layer and, starting from noise, produces a chunk of 50 joint targets by flow matching.
  F["front camera"] --> V["vision encoder<br/>(SigLIP)"]
  W["wrist camera"] --> V
  T["instruction<br/>'Put the blue cube in the box.'"] --> K["tokenizer"]
  S["joint state<br/>6 numbers"] --> P["state projection"]
  V -- "image tokens" --> B["SmolVLM2 language model<br/>first 16 layers"]
  K -- "language tokens" --> B
  P -- "one state token" --> B
  B -- "features, every layer" --> E["action expert<br/>flow matching"]
  N["noise"] --> E
  E --> A["50 joint targets<br/>(an action chunk)"]
```

The expert does not predict an action in one shot. Like the Diffusion Policy of P5, it starts from random
noise shaped like an action chunk and refines it in a few steps. SmolVLA uses **flow matching**: during
training it learns, for a mixture of noise and a real chunk, the direction that leads to the real chunk;
at run time it follows those directions from pure noise to a chunk in a fixed number of steps. The
[vision-language-action primer](../../concepts/vision-language-action.md) says a little more.

!!! question "Predict"

    Before you print the configuration: our cameras give 128&nbsp;×&nbsp;128 images and the SO-101 has
    6&nbsp;joints. SmolVLA was pretrained on other arms and other cameras. What do you think it does with
    an image of the wrong size, and with a state of the wrong length? How many of the 50 actions in a chunk
    do you expect it to execute before it looks again?

**Run.** `smolvla_parts.py` prints the defaults of LeRobot's `SmolVLAConfig` (the `--policy.*` flags of
`lerobot-train`). It builds nothing and downloads nothing, so it runs on any laptop:

```bash
uv run python smolvla_parts.py
```

<!-- benchtop:output reference/smolvla-parts.txt -->
```text
SmolVLA in LeRobot 0.7.0 (SmolVLAConfig defaults; nothing downloaded)
  backbone                HuggingFaceTB/SmolVLM2-500M-Video-Instruct, first 16 layers
  images                  resized with padding to 512 × 512 pixels
  language                at most 48 tokens, padded to the longest in the batch
  state                   padded to 32 numbers, projected to one token
  action expert           0.75 × the backbone's width; cross-attention, self-attention every 2 layers
  actions                 chunks of 50, 50 executed; 10 flow-matching steps per chunk
  trained                 vision encoder frozen: True · expert only: True · state projection: True
  optimiser               AdamW, learning rate 0.0001, warm-up 1,000 steps, cosine decay over 30,000
⋮
```

**Explain.** Every input is bent to fit the pretrained shapes rather than the other way round:

- **Images** are scaled up and padded to 512&nbsp;×&nbsp;512, the size the vision encoder was trained on.
  Our 128-pixel images gain no detail by it; the encoder simply sees them large.
- **The state** is padded with zeros to 32&nbsp;numbers, so one projection layer fits any arm with up to 32
  joints; the SO-101 fills 6.
- **Cameras.** `smolvla_base` expects three cameras, named `camera1` to `camera3` in its configuration. The P6 recipe
  renames `front` to `camera1` and `wrist` to `camera2` (`--rename_map`), and `--policy.empty_cameras=1`
  stands a blank, masked-out image in for the third.
- **Only 16 layers** of the backbone's language model are kept. The SmolVLA paper reports that features
  from about halfway up the VLM work well for actions, and skipping the rest halves the cost.
- **The action expert** is three quarters as wide as the backbone. Its *cross-attention* layers let the
  action tokens look at the backbone's features; every second layer is *self-attention*, where the action
  tokens look at each other, so the 50 steps of a chunk come out consistent.
- **Chunks of 50, all executed.** At 30&nbsp;fps, 50&nbsp;actions are 1.7&nbsp;s: the policy looks, plans
  1.7&nbsp;s of motion, carries it out, and only then looks again. This is ACT's chunking from P3 and P4,
  and it matters for `sort`: once a chunk heads for the wrong cube, nothing corrects it for 1.7&nbsp;s.

The *trained* line is the subject of chapter&nbsp;4: by default almost the whole backbone is frozen.

!!! note "Where the instruction acts"

    The instruction enters the backbone, never the action expert directly. Whatever the expert knows about
    which cube was named, it reads from the backbone's features. In them, image and word tokens attend to
    each other at every layer. The state token sits in the same sequence, but SmolVLA's attention mask is
    one-way: the state token reads the image and word tokens, and they never read it, so the same picture
    and sentence give the same image and word features whatever the arm's pose. A wording the backbone
    represents differently, such as "block" for "cube", reaches the expert as different features, and an
    expert fine-tuned on only 12 words besides the colour may not know what to make of them.

## You keep

A map of SmolVLA: which part sees, which part reads, which part acts, and which defaults decide what
fine-tuning will change.
