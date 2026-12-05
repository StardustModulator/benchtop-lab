---
title: Visual encoders and image normalisation
description: How a policy turns a camera image into a few feature vectors with a convolutional encoder such as ResNet-18, what pretrained weights are, and why camera images are normalised with ImageNet's mean and standard deviation.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Visual encoders and image normalisation

A camera image is tens of thousands of numbers. A policy cannot reason over them one by one; it first
compresses each image into a few vectors that say what is where. The network that does this is the policy's
visual encoder.
{ .lead }

## Terms

Visual encoder
:   The part of a policy that maps an image to **features**: vectors of numbers that describe the image's
    content in a form the rest of the network can use.

Convolutional network
:   A network that slides small learned filters over the image, so the same detector (an edge, a corner, a
    patch of colour) is applied everywhere. Stacking layers builds detectors of larger and more abstract
    patterns from smaller ones.

Feature map
:   The output of a convolutional encoder: a grid of feature vectors, one per region of the image. Going down
    the network, the grid shrinks and each vector lengthens.

Token
:   One element of a transformer's input. A policy such as ACT turns every cell of a feature map into a token,
    as a language model turns every word into one.

Pretrained weights
:   Parameters learned on another, larger task (for ResNet-18, classifying the 1.28&nbsp;million photographs of
    ImageNet) and used as the starting point instead of random numbers.

Normalisation
:   Rescaling an input to roughly zero mean and unit spread before the network sees it:
    `x_norm = (x − mean) / std`, per colour channel for images.

## Worked example: ACT's view of a 128-pixel image

LeRobot's ACT encodes every camera with **ResNet-18**, an 18-layer convolutional network. ResNet-18's trunk
reduces the image by a factor of 32 in each direction, so:

| Stage | Shape (channels × height × width) |
| --- | --- |
| camera image | 3 × 128 × 128 (49,152 numbers) |
| after ResNet-18's trunk | 512 × 4 × 4 (16 vectors of 512) |
| after ACT's projection | 16 tokens of 512 numbers |

There is one token for every 32&nbsp;×&nbsp;32 block of pixels, though each token's features draw on a much
wider area of the image. Two cameras give 32 image tokens; with one
token for the joint state and one for ACT's latent, the transformer attends over 34. The trunk holds
11.2&nbsp;M of the policy's 51.6&nbsp;M parameters; both numbers were measured in
[P4, chapter&nbsp;2](../projects/p4_seeing_is_believing/02-how-a-policy-sees.md).

Before the image enters ResNet-18, its pixels go from 0–255 to 0–1 and are normalised with **ImageNet's**
statistics, not the dataset's own:

| Channel | Mean | Std |
| --- | ---: | ---: |
| red | 0.485 | 0.229 |
| green | 0.456 | 0.224 |
| blue | 0.406 | 0.225 |

So a mid-grey pixel of value 128, which is 0.502, becomes `(0.502 − 0.485) / 0.229 = 0.07` in the red channel.
The reason is the pretrained weights: they were learned on inputs normalised exactly this way, and their
first filters respond correctly only to inputs on the same scale. LeRobot does this by default
(`--dataset.use_imagenet_stats=true`); the joint state and actions, which no pretrained network has seen, are
normalised with the dataset's own statistics.

## Why it matters for robot learning

- **Resolution is a budget.** At 128 pixels, P4's cube seen from the fixed front camera is about 8 pixels
  across, inside a single token. A camera close to the object (a wrist camera) spends more tokens on
  what matters.
- **Pretraining is a head start, not a guarantee.** ImageNet's photographs are not robot scenes; the encoder
  keeps training. Its early filters (edges, colours) transfer well; what a cube-in-a-box task needs it still
  learns from your demonstrations.
- **Normalise the way the weights expect.** Changing the image statistics without retraining (a different
  normalisation, a different image size) quietly breaks a trained policy.

## Further reading

- He et al., [*Deep Residual Learning for Image Recognition*](https://arxiv.org/abs/1512.03385) (2015), the
  ResNet paper.
- Zhao et al., [*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*](https://arxiv.org/abs/2304.13705)
  (2023), the ACT paper.
- Used in [P4 · Seeing is believing](../projects/p4_seeing_is_believing/index.md).
