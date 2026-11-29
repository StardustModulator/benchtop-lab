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
