---
title: Install from source
description: Clone the repository, create the environment with uv, and run the benchtop command.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Install from source

Until the first release, Benchtop Lab is installed from a clone of the repository. This takes a few minutes and
needs no GPU: the steps below install the CPU build of PyTorch, which every project can use.
{ .lead }

## Requirements

- Linux or macOS (Windows through WSL2).
- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 for you if it is missing.
- git.
- On Linux, the offscreen OpenGL libraries MuJoCo renders camera images with. Ubuntu and Debian:

    ```bash
    sudo apt-get install -y libegl1 libegl-mesa0 libgl1-mesa-dri libopengl0 libosmesa6
    ```

    macOS needs nothing extra: it renders with its own OpenGL.

## Steps

```bash
git clone https://github.com/StardustModulator/benchtop-lab.git
cd benchtop-lab
uv sync --all-packages --all-groups --extra cpu
export UV_NO_SYNC=1    # keep `uv run` from re-syncing to the default PyTorch build
uv run benchtop --version
```

The last command prints the installed version:

```text
benchtop 0.1.0.dev0
```

??? question "What did `uv sync` just do?"

    It created a virtual environment in `.venv/`, installed the six `benchtop-*` packages in editable mode,
    LeRobot, MuJoCo and the CPU build of PyTorch, and the developer tools (tests, linters, this docs site), all
    at the exact versions recorded in `uv.lock`. Nothing was installed outside the repository folder.

## Choosing a PyTorch build

LeRobot needs PyTorch, so one build is always installed. Pick it with an extra when you sync:

=== "CPU only (recommended)"

    ```bash
    uv sync --all-packages --all-groups --extra cpu
    ```

    A small download that runs everywhere. Projects P0–P3 and P7 are designed for it.

=== "NVIDIA GPU (CUDA 12.6)"

    ```bash
    uv sync --all-packages --all-groups --extra cu
    ```

    Needed only for the vision and language projects (P4–P6), which also fit free Colab and Kaggle GPUs.

The two builds conflict, so uv refuses to install both.

!!! warning "A plain `uv sync` or `uv run` switches the build"

    Without an extra, uv installs the default PyTorch from PyPI, which on Linux is the CUDA build (several
    gigabytes). `uv run` syncs before it runs, so it would undo `--extra cpu`. Set `UV_NO_SYNC=1` as above, or
    pass the same extra every time (`uv run --extra cpu …`). Making the CPU build the default is an open
    decision, tracked in [Progress](../PROGRESS.md#ideas-and-follow-ups-not-in-the-current-plan).

## Your first graded result

Two commands take a fresh install to a graded result with a report card. On Linux without a display (a server,
a container, WSL without a desktop), first tell MuJoCo to render offscreen:

```bash
export MUJOCO_GL=egl   # Linux without a display only
```

Then check the machine and grade the built-in scripted expert on P1's practice exam:

```bash
uv run benchtop doctor
uv run benchtop grade projects/p1_kinematics/practice.yaml -p expert --suites nominal --no-videos --out outputs/quickstart
```

The grade ends with `Grade: ✓ Pass (practice run, not official)` and the paths of `results.json` and
`report.html`; open the report in a browser. Thirty episodes on validation seeds took 3–4&nbsp;seconds on 3- and 4-core CI machines; `--no-videos`
skips filming, which renders every frame in software on most laptops and takes minutes. In P1 you write
this expert yourself and earn the official grade.

??? info "How long this takes on a machine that has never seen Benchtop Lab"

    A nightly job does exactly what this page says on a clean Ubuntu 24.04 container and on a macOS runner
    with nothing cached, then works through P0 to P3 end to end. The budget from the end of the downloads to
    this first graded result is 10&nbsp;minutes; the [fresh-machine guide](../guides/fresh-machine.md) records the
    measured times.

## Check your work

```bash
uv run pytest -q
```

Every test should pass. If one fails on a fresh clone, that is a bug:
[open an issue](https://github.com/StardustModulator/benchtop-lab/issues/new/choose) and include the output.

## Check your machine

```bash
uv run benchtop doctor
```

`benchtop doctor` checks Python, disk space, MuJoCo, offscreen rendering, LeRobot and PyTorch, and prints how to
fix anything that fails. It exits with status 1 when a required check fails; warnings and optional checks never
change the exit status. Add `--json` for the full report, including an environment fingerprint to paste into a
bug report.

If a check fails and its fix line does not help, see [Troubleshooting](../guides/troubleshooting.md).
