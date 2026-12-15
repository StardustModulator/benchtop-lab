---
title: Frequently asked questions
description: Short answers about cost, hardware, GPUs, time, grading, LeRobot versions, privacy, licensing and using Benchtop Lab in a course.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Start here
{ .eyebrow }

# Frequently asked questions

Short answers, each linking to the page that covers the topic in full. If your question is about an error
message, go to [Troubleshooting](../guides/troubleshooting.md) instead.
{ .lead }

## Cost and requirements

### Is it really free?

Yes, and it will stay free. There is no paid tier, no licence key and no account to create
([ADR-001](../DECISIONS.md#adr-001-fully-open-source-no-paid-tier)). The code is
Apache-2.0 and the lessons are CC BY 4.0, so you can also copy and adapt them.

### Do I need a robot?

No. Projects P0–P7 run entirely in a MuJoCo simulation of the SO-101, a low-cost six-joint arm. Only the
optional capstone, [P8 · Real arm capstone](../projects/p8_real_arm/index.md), needs a real SO-101 follower
arm and its leader arm.

### Do I need a GPU?

No for P0–P3 and P7: they are sized for an ordinary laptop CPU. P4–P6 train vision and language policies,
which need a GPU for a few hours (P5 also has a CPU path from object poses, graded the same way; P4 runs on a
CPU, very slowly). The [free cloud GPUs guide](../guides/gpu-notebooks.md) shows how to do that
on a free Kaggle or Colab T4 and come back to your laptop to grade. P8 also needs about 4 GPU hours per policy
(an estimate, provisional).
`uv run benchtop doctor` reports `device: CPU` on a machine without a GPU, and that is a pass.

### What machine do I need?

Linux or macOS with Python 3.12 or 3.13 (uv installs it for you if it is missing; Windows works through
WSL 2), about 10 GiB of free disk space, and
preferably 8 GB of memory and 4 CPU cores. [Install from source](install.md) has the steps, and
`uv run benchtop doctor` checks all of this for you.

### How much robotics or machine learning do I need to know?

Python and basic PyTorch: you should be able to read a training loop. No robotics is assumed. Each term is
defined where it first appears, and the [Concepts](../concepts/index.md) pages explain the ideas behind the
lessons in a few minutes each.

## Time and order

### How long does it take?

Each project's first page gives its own estimate. As a guide: P0 takes 2–3 hours, P1 10–14 hours, P2 4–6
hours and P3 6–9 hours. P4–P6 each need 5–8 hours of your attention plus a day or two of unattended training,
P7 6–10 hours, and P8 15–25 hours over several sessions. The estimates for P4–P8 are provisional.

### Do I have to do the projects in order?

Each project's first page lists its prerequisites. P0 comes first. P1, P2 and P3 each need only P0 (P1 helps
with P2). P4 and P5 need P3, P6 needs P4, P7 needs P0 and P3, and P8 needs P3 and P4. If you only want one
topic, read its
prerequisites' lessons without doing their hand-ins.

## Grading

### How is a project graded?

`benchtop grade` runs your policy on the project's *exam seeds*: held-out starting positions that your
training data never contains. It then checks every criterion of the project's rubric and writes a report card.
There are four grades: Fail, Pass, Merit and Distinction. The [grading guide](../guides/grading.md) walks
through it.

### Why is my grade lower than my success rate?

A grade threshold is compared with the *lower bound* of the 95% [Wilson score
interval](../concepts/wilson-interval.md), not with the raw success rate. A policy that succeeds in 70 of 100
episodes has a lower bound of about 60%. This protects you from a lucky run: ten successes in ten episodes do
not prove a policy works, and the lower bound says so.

### Why did a practice run and the exam disagree?

A practice run uses fewer episodes, so its interval is wider: around 70% success, a practice run of, say, 30
episodes leaves about
±16 points of uncertainty and the exam's 100 about ±9. Seeing 55% on the exam after 70% in practice is
usually that, not a bug. See [Practice runs](../guides/grading.md#practice-runs).

### Can someone check my grade?

Yes. `benchtop grade <project> --verify results.json` checks that the rubric, the seeds and the checkpoint are
the ones the run used, recomputes every criterion, and re-runs a random sample of episodes. See
[Verify a result](../guides/grading.md#verify-a-result).

### Can I grade my own policy, not one trained with LeRobot?

Yes, outside batch grading. `benchtop grade` also accepts a Python policy given as `module:object`;
P1's scripted expert is graded this way. The observations and actions must follow the
[SO-101 conventions](conventions.md): joint positions in degrees, the gripper from 0 (closed) to 100 (open),
30 steps a second.

## LeRobot and the SO-101

### Which LeRobot version?

LeRobot 0.7.x. `uv run benchtop doctor` fails if the installed version is outside that range. Benchtop Lab is
built on LeRobot, not a fork of it: datasets are standard LeRobotDataset v3, training uses `lerobot-train`,
and
your checkpoints work with the rest of the LeRobot ecosystem.

### Is the simulator the same as LeRobot's official SO-101 Space?

It shares the SO-101 model, the joint names, units and the 30 fps control rate, so datasets and policies move
between them. Tasks, cameras and success checks differ.
[The official SO-101 Space](../guides/official-space.md)
lists what is shared, what differs, and the options that match it.

### Will a policy trained in simulation work on my real arm?

Not directly. That gap is what [P8](../projects/p8_real_arm/index.md) is about: you check your calibration,
record real demonstrations, train on them, and evaluate on a printed grid mat. The simulator teaches the
methods; a real arm needs real data.

## Privacy and safety

### Does Benchtop Lab collect any data?

No. There is no telemetry, analytics, tracking or cookies, in the tools or on this site. Nothing is uploaded
unless you run a command that uploads. One to know: LeRobot's `lerobot-record` pushes the dataset to the
Hugging Face Hub by default, so every Benchtop lesson passes `--dataset.push_to_hub=false`.

### Do I need a Hugging Face account?

No. Public datasets and models download without one. You need to log in (`hf auth login`) only for private or
gated repositories, or to upload your own.

### Can the tools move my real arm by accident?

Benchtop's own commands never move an arm unless you pass `--allow-motion`, and `benchtop real
calib-check` is the only one that can. LeRobot's `lerobot-teleoperate`, `lerobot-record` and
`lerobot-rollout`, which P8 uses, move the follower as soon as they start. Read [Safety with a real
arm](../guides/real-arm-safety.md) first, and keep the follower's power plug within reach.

## Teaching and contributing

### Can I use it in a course?

Yes, at no cost. The lessons are CC BY 4.0, so you may adapt them with attribution.
[Batch grading](../guides/batch-grading.md) grades a whole class's submissions in a locked-down container and
writes a `grades.csv` for your spreadsheet.

### How do I report a mistake or contribute?

Open an [issue](https://github.com/StardustModulator/benchtop-lab/issues) with the page or the command and
what
you saw. Every page has an edit link that takes you to its source on GitHub.
[Contributing](../contributing/index.md) explains how to set up and check a change.
