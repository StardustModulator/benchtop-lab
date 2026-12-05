---
title: "P4 · 2. How a policy sees"
description: How ACT turns two 128-pixel camera images into tokens with a ResNet-18 visual encoder, why images are normalised with ImageNet's mean and standard deviation, and what pretrained weights buy you.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P4 · Chapter 2
{ .eyebrow }

# How a policy sees

A neural network cannot use 49,152 raw numbers per image directly; it first compresses each image into a
handful of feature vectors. This chapter opens ACT up and counts what goes in.
{ .lead }

## From an image to tokens

A **visual encoder** is the part of a policy that turns an image into features: vectors of numbers that
describe what is where in the image, in a form the rest of the network can use. ACT's encoder is
**ResNet-18**, a convolutional network with 18 layers originally trained to classify photographs. Its first
layers shrink the image fourfold and each later stage halves it again, while each position's description
grows longer, so a 128&nbsp;×&nbsp;128 image with 3&nbsp;colour channels leaves it as a 4&nbsp;×&nbsp;4 grid
of 512-number vectors: a coarse map with one cell for every 32&nbsp;×&nbsp;32 block of pixels, although each
cell's features draw on a much wider area of the image.

ACT then treats every cell of that map as a **token**, one input element of its transformer, the same way a
language model treats a word. Added to the image tokens are one token for the joint state and one for the
*style* latent of ACT's training objective (P3). The transformer attends over all of them together and decodes
a chunk of 50 future joint targets.

```mermaid
flowchart LR
  accTitle: How ACT reads two cameras and the joint state
  accDescr: Each camera image goes through the same ResNet-18 and becomes 16 tokens; with one state token and one latent token, 34 tokens enter the transformer, which outputs a chunk of 50 actions.
  F["front image<br/>128 × 128 × 3"] --> R["ResNet-18<br/>(shared)"]
  W["wrist image<br/>128 × 128 × 3"] --> R
  R --> T1["16 front tokens"]
  R --> T2["16 wrist tokens"]
  S["joint state<br/>6 numbers"] --> T3["1 state token"]
  L["style latent"] --> T4["1 latent token"]
  T1 & T2 & T3 & T4 --> X["transformer<br/>34 tokens"]
  X --> A["50 actions<br/>(1.7 s)"]
```

!!! question "Predict"

    ACT has one ResNet-18 for both cameras, plus its transformer. Roughly how many of its parameters (the
    numbers training adjusts) do you think are in the encoder that sees, and how many in the transformer that
    decides? And how many tokens does one 128-pixel image become?

**Run.** `act_size.py` in the project folder builds LeRobot's ACT exactly as chapter&nbsp;4 trains it (two
128-pixel cameras, chunks of 50) without training or downloading anything, and counts:

```bash
uv run python act_size.py
```

<!-- benchtop:output reference/act-size.txt -->
```text
whole policy      51.6 M parameters
ResNet-18 trunk   11.2 M
one 128x128 image -> feature map (512, 4, 4) = 16 tokens of 512 numbers after projection
```

**Explain.** The encoder is a fifth of the policy: 11.2&nbsp;M of 51.6&nbsp;M parameters. Most of the rest is
the transformer and ACT's training-time encoder for the style latent. One image becomes 16 tokens, so the two
cameras give 32 and, with the state and latent tokens, the transformer reads 34. The 4&nbsp;×&nbsp;4 grid is
coarse: where the cube sits *inside* a 32-pixel block has to be carried in the 512 numbers of that cell, not
in its position on the grid. That is one reason a close-up wrist view helps: the cube spans several cells
instead of part of one.

## Why images are normalised with ImageNet's numbers

**Normalisation** rescales an input so that it has roughly zero mean and unit spread, which keeps training
stable. LeRobot first turns pixels from 0–255 into 0–1, then, for cameras, subtracts a mean and divides by a
standard deviation per colour channel. By default (`--dataset.use_imagenet_stats=true`) those are not your
dataset's statistics but ImageNet's:

| Channel | Mean | Standard deviation |
| --- | ---: | ---: |
| red | 0.485 | 0.229 |
| green | 0.456 | 0.224 |
| blue | 0.406 | 0.225 |

The reason is the **pretrained weights**. Chapter&nbsp;4 starts ResNet-18 from weights learned on ImageNet,
1.28&nbsp;million labelled photographs; its first layers already detect edges, corners and colour blobs.
Those weights expect inputs normalised the way they were trained. Feed them a different scaling and every
early filter fires at the wrong strength, wasting the head start. Joint states and actions, which no
pretrained network has seen, are normalised with your own dataset's statistics instead.

!!! note "Pretrained is not the same as frozen"

    LeRobot keeps training the encoder's convolution weights along with the rest of ACT, at the same
    small learning rate (`optimizer_lr_backbone`, 1e-5); its batch-normalisation layers stay frozen. The ImageNet weights are a starting point that the cube-and-box world
    gradually overwrites. They help most when demonstrations are few: 200 episodes are not enough to learn
    edge detectors from scratch.

## You keep

The picture above, and three numbers for the rest of the project: 16 tokens per camera, 34 in all, and an
encoder of 11.2&nbsp;M parameters. Chapter&nbsp;5 asks which of those 34 tokens a policy can lean on too much.
For more, read the primer on [visual encoders and image normalisation](../../concepts/visual-encoders.md).
