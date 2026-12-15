---
title: "P0 · 1. Install and check your machine"
description: Install Benchtop Lab, LeRobot, MuJoCo and PyTorch from source with uv, then check the machine with benchtop doctor and save its report for the hand-in.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P0 · Chapter 1 of 7
{ .eyebrow }

# Install and check your machine

Robot learning has more moving parts than most Python projects: a physics simulator, a renderer that draws
camera images without a screen, a deep-learning library and LeRobot on top. This chapter installs them all
and checks that they work together.
{ .lead }

## Install

Follow [Install from source](../../start/install.md). In short, with [uv](https://docs.astral.sh/uv/) and
git installed:

```bash
git clone https://github.com/StardustModulator/benchtop-lab.git
cd benchtop-lab
uv sync --all-packages --all-groups --extra cpu
export UV_NO_SYNC=1
```

`--extra cpu` installs the CPU-only build of PyTorch, a download of a few hundred megabytes instead of
several gigabytes. `UV_NO_SYNC=1` stops `uv run` from re-installing the default (GPU) build on its own; it
lasts only for this terminal, so put the `export` line in your shell's start-up file (`~/.bashrc` or
`~/.zshrc`) or type it again in every new terminal.

Three words you will meet from here on:

- **MuJoCo** is the physics simulator. It computes, in small time steps, how the arm's joints, the table and
  objects move and collide; the environment built on it takes a new action 30 times per simulated second.
- **Offscreen rendering** means drawing camera images into memory rather than into a window, so the
  simulator can make images on a laptop with no display attached, or on a server.
- **LeRobot** is Hugging Face's open-source library for robot learning: it defines how robots, datasets and
  policies talk to each other, and ships the commands (`lerobot-record`, `lerobot-replay`, `lerobot-train`)
  you will use in every project.

## Check your machine

`benchtop doctor` checks everything the projects need and says how to fix what is missing.

!!! question "Predict"

    The laptop path needs no GPU. On a machine without one, which checks do you expect to fail?

**Run.** From the project folder:

```bash
cd projects/p0_setup
mkdir -p outputs
uv run benchtop doctor
```

On the machine this lesson was written on (8 CPUs, no GPU), it printed:

<!-- benchtop:output reference/doctor.txt -->
```text

Benchtop Lab doctor

 Status   Check                 Result
 ────────────────────────────────────────────────────────────────────────────────────────────────────────────
 ✓ pass   Python                3.12.16
 ✓ pass   Operating system      Linux 6.12.115+ (x86_64)
 ✓ pass   CPU                   8 logical CPUs
 ✓ pass   Memory                15.6 GiB
 ✓ pass   Disk space            59.1 GiB free in the current folder
 ✓ pass   MuJoCo                4.0.1
 ✓ pass   Offscreen rendering   MUJOCO_GL unset (platform default); 64×64 test scene rendered
 ✓ pass   LeRobot               0.7.0 (supported: >=0.7,<0.8)
 ✓ pass   PyTorch               2.15.0+cu132; device: CPU (no GPU found; the core projects are sized for CPU)
 ✓ pass   ffmpeg                available
 • skip   Hugging Face login    not logged in; optional, public datasets and models need no account

✓ Ready: 10 passed, 1 skipped.
```

That machine had PyTorch's default build installed (`+cu132`, built for NVIDIA GPUs, falling back to the
CPU); with `--extra cpu` you will see a version ending in `+cpu`. Both pass.

**Explain.** None fail. PyTorch passes with "device: CPU" because P0–P3 and P7 are sized for a CPU. Six of the
checks are **required**: Python, disk space, MuJoCo, offscreen rendering, LeRobot and PyTorch. If any of those
fails, the command exits with status 1 and prints a fix under the table. The others (CPU, memory, ffmpeg,
your operating system, the Hugging Face login) only inform: a missing `ffmpeg`, for example, is a warning,
because LeRobot can encode video without it.

## Save the report

The grader reads the machine-readable version of the same report:

```bash
uv run benchtop doctor --json > outputs/doctor.json
```

It holds one entry per check (`id`, `title`, `status`, `required`, `summary`, `fix`), an overall `ok`, and a
**fingerprint** of your environment: package versions, operating system and hardware, the details someone
needs to reproduce your results. It contains no user name, token or file from your home folder; open it and
check before you share it.

!!! tip "One rule for `MUJOCO_GL`"

    On Linux without a display, rendering needs `MUJOCO_GL=egl` (or `osmesa`); the commands in this lesson set
    it on the line that needs it. If the doctor's fix line suggests a value, `export` it once in your
    terminal instead. On macOS, leave `MUJOCO_GL` unset and drop it from the commands.

!!! note "On your own computer"

    If a required check fails, fix it before going on: every later chapter needs all six. The doctor's fix
    line names the next command to run, and [Common failures](common-failures.md#the-doctor-says-offscreen-rendering-failed)
    covers the usual rendering problem.

**Keep:** `outputs/doctor.json`. Next: [Meet the SO-101](02-meet-the-so101.md).
