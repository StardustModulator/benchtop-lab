---
title: Normalization statistics
description: Why a policy sees its inputs and actions rescaled by the dataset's mean and standard deviation, where LeRobot stores those statistics, and what goes wrong when they do not match the robot.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Normalization statistics

A policy normally never sees "−8.99 degrees" or "0.2 metres". Before every forward pass LeRobot rescales
each input and target with statistics measured on the training dataset, and after it scales the predicted
actions back; only feature types the policy's configuration leaves out are passed through raw (LeRobot's ACT
leaves out
object poses, the `ENV` type, by default; P3 adds them, see below). Those few numbers are part of the trained
policy: get them wrong and a perfect network drives the arm
somewhere else.
{ .lead }

## Why rescale at all

The inputs of a `pick_place` policy mix units and scales. Joint positions are degrees that swing by tens of
degrees; the cube's position is metres that move by a few centimetres; its orientation is a unit quaternion.
These are the statistics of the 400 demonstrations P3 trains on, as recorded in the dataset's
`meta/stats.json` (the commands are in [P3, chapter 1](../projects/p3_first_policy/01-demonstrations.md)):

| Feature | Mean | Standard deviation |
| --- | ---: | ---: |
| `shoulder_pan.pos` (degrees) | 0.652 | 29.934 |
| `wrist_flex.pos` (degrees) | 73.906 | 13.046 |
| `gripper.pos` (0 closed, 100 open) | 29.086 | 14.447 |
| `cube.x` (metres) | 0.200 | 0.033 |
| `cube.y` (metres) | −0.002 | 0.097 |
| `box.z` (metres) | 0.015 | 0.000 |

Fed in raw, a change of one standard deviation in `cube.x` (3&nbsp;cm) is a change of 0.033 in the input,
while one standard deviation of `shoulder_pan` is 30. The first layer of a network would have to learn
weights that differ by a factor of a thousand just to treat them alike, and gradient descent with one
learning rate does that badly.

## Mean–std normalization

**Normalization** maps every feature to a common scale. With **mean–std** normalization (LeRobot's
`MEAN_STD` mode, which P3's MLP and ACT use for the state, the object poses and the actions) each value
$x$ of a feature becomes

$$
z = \frac{x - \mu}{\sigma + \varepsilon}
$$

where $\mu$ and $\sigma$ are the feature's mean and standard deviation over every frame of the dataset and
$\varepsilon = 10^{-8}$ guards against division by zero. Most normalized values then fall between about
−3 and 3. The alternative `MIN_MAX` mode maps the dataset's range to $[-1, 1]$.

The same applies to the **actions**: the policy is trained to predict normalized actions, and an
**unnormalizer** turns its output back into degrees, $x = z\,\sigma + \mu$. Normalizing the targets also
balances the loss: an error of one standard deviation costs the same on every joint, so the gripper's
0–100 scale does not drown out the wrist.

## Where the statistics live

- `lerobot-record` and `benchtop demo` write them to the dataset's `meta/stats.json` (mean, standard
  deviation, minimum, maximum and quantiles per feature).
- `lerobot-train` copies them into the checkpoint, in the policy's preprocessor and postprocessor files
  (`policy_preprocessor_step_*_normalizer_processor.safetensors` and the matching unnormalizer). Evaluation
  and `benchtop grade` load them from there, never from the dataset.

So a checkpoint carries the scale of the data it was trained on. Fine-tuning on a new dataset without
recomputing the statistics, or editing a dataset after training, leaves the policy reading its inputs on
the wrong scale.

## The feature that never moves

In P3's demonstrations the box always sits on the table: `box.z` is 0.015&nbsp;m in every frame, so its
standard deviation is exactly 0 (so are those of `box.qx` and `box.qy`). Its normalized value is $0 / 10^{-8} = 0$ in every
training frame, and the network learns to ignore it.

!!! question "Predict"

    At test time the box rests 1&nbsp;mm higher than in every demonstration. What value does the policy see
    for `box.z` after normalization?

??? example "Explain"

    $(0.016 - 0.015) / (0 + 10^{-8}) = 100{,}000$. A feature that was always zero arrives as a hundred
    thousand, and the network's output is anything at all. Constant features are harmless only while they
    stay constant; a careful recipe drops them, or normalizes with a floor on $\sigma$. In Benchtop Lab's tasks the box's height never changes, so P3's policies are safe; the
    [debugging clinic](../projects/p7_debugging_clinic/index.md) (P7) shows what wrong statistics do to a
    policy that is.

## Where to go next

- [Behaviour cloning and compounding error](behaviour-cloning.md), the training objective the statistics
  feed.
- [LeRobotDataset v3](lerobot-dataset.md), for the rest of the `meta/` folder.
- [P3 · Your first policy](../projects/p3_first_policy/index.md), where you read these numbers from your own
  dataset.
