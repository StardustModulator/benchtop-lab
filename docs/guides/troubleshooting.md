---
title: Troubleshooting
description: Read the benchtop doctor report, then fix the problems that come up across every project, such as offscreen rendering, the PyTorch build, memory, slow training and downloads.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

Guides
{ .eyebrow }

# Troubleshooting

Start with `benchtop doctor`. It checks the machine and prints one line for each problem saying how to fix
it. This page explains that report, then covers the problems that come up in more than one project. Each entry
links to the project page that has the full story.
{ .lead }

## Read the doctor's report

```bash
uv run benchtop doctor
```

This is the report on the machine this page was written on (Linux, no GPU):

```text
 Status   Check                 Result
 ✓ pass   Python                3.12.16
 ✓ pass   Operating system      Linux 6.12.115+ (x86_64)
 ✓ pass   CPU                   8 logical CPUs
 ✓ pass   Memory                15.6 GiB
 ✓ pass   Disk space            33.5 GiB free in the current folder
 ✓ pass   MuJoCo                4.0.1
 ✓ pass   Offscreen rendering   MUJOCO_GL unset (platform default); 64×64 test scene rendered
 ✓ pass   LeRobot               0.7.0 (supported: >=0.7,<0.8)
 ✓ pass   PyTorch               2.15.0+cu132; device: CPU (no GPU found; the core projects are sized for CPU)
 ✓ pass   ffmpeg                available
 • skip   Hugging Face login    not logged in; optional, public datasets and models need no account

✓ Ready: 10 passed, 1 skipped.
```

That machine has the CUDA build of PyTorch (`+cu132`) but no GPU, which works but wastes several gigabytes;
`--extra cpu` would have installed the smaller CPU build.

Each row has one of four statuses. The symbol and the word always appear together, so the meaning never
depends on colour alone:

| Status | Meaning | Changes the exit status? |
| --- | --- | --- |
| `✓ pass` | The check succeeded. | No |
| `▲ warn` | It works, but something is untested or tight (an untested Python version, little memory, no `ffmpeg`). | No |
| `✕ fail` | A *required* check failed: Python, disk space, MuJoCo, offscreen rendering, LeRobot or PyTorch. | Yes: exit status 1 |
| `• skip` | An optional check that does not apply to you (for example, no Hugging Face login). | No |

Every warn or fail row gets a fix, a command you can copy, in the *How to fix* list under the table. Run
the fix, then run `uv run benchtop doctor` again until it says *Ready*.

!!! warning "Add your PyTorch extra to every `uv sync`"

    The doctor's fix lines, and the table below, write `uv sync --all-packages --all-groups` without an
    extra. Add the one you installed with, `--extra cpu` or `--extra cu`, every time: without it, uv
    installs the default PyTorch, which on Linux is the multi-gigabyte CUDA build. See
    [The wrong PyTorch build](#the-wrong-pytorch-build).

Use the locked LeRobot 0.7.0 even if the doctor accepts another 0.7.x version. LeRobot 0.7.1 changes the
EnvHub interface. If `make_env` rejects `trust_remote_code`, run `uv sync` with your usual options to
restore the locked version.

!!! tip "Asking for help"

    `uv run benchtop doctor --json` prints the full report, including an environment fingerprint: the
    operating system, CPU and memory, the `MUJOCO_GL` backend and the versions of Python, MuJoCo, LeRobot and
    PyTorch. Paste it into a [GitHub issue](https://github.com/StardustModulator/benchtop-lab/issues). It
    never contains your Hugging Face token or the path of your current folder.

## What each check means

| Check | Required | When it is not a pass | Fix |
| --- | --- | --- | --- |
| Python | Yes | Older than 3.12 fails; versions other than 3.12 and 3.13 warn (untested) | `uv python install 3.12`, then `uv sync --all-packages --all-groups --extra cpu` |
| Operating system | No | Native Windows or another untested platform warns | Use [WSL 2](https://learn.microsoft.com/windows/wsl/install) (`wsl --install`) and install inside it |
| CPU | No | Fewer than 4 logical CPUs warns | CPU training (P3, P7) will be slow; close other programs while it runs |
| Memory | No | Less than 7 GiB warns (a machine sold as "8 GB" reports about 7.6 GiB) | Close other programs while training, or train in a notebook |
| Disk space | Yes | Less than 2 GiB free fails; less than 10 GiB warns | Free space: delete old runs in `outputs/`, or run `uv cache clean` |
| MuJoCo | Yes | Missing or cannot be imported fails; a version other than 4.x warns | `uv sync --all-packages --all-groups --extra cpu` (add `--reinstall-package mujoco` if it is installed but broken) |
| Offscreen rendering | Yes | The 64×64 test scene does not render | See [Offscreen rendering fails](#offscreen-rendering-fails) |
| LeRobot | Yes | Missing, outside the supported range (0.7.x) or cannot be imported | `uv sync --all-packages --all-groups --extra cpu` (add `--reinstall-package lerobot` if it is broken) |
| PyTorch | Yes | Cannot be imported | `uv sync --all-packages --all-groups --extra cpu --reinstall-package torch` (`--extra cu` on a CUDA machine); see [The wrong PyTorch build](#the-wrong-pytorch-build) |
| ffmpeg | No | The `ffmpeg` command is missing | `sudo apt-get install -y ffmpeg` or `brew install ffmpeg`. Datasets still work without it: LeRobot encodes video with its bundled PyAV |
| Hugging Face login | No | Not logged in (skipped) | Only for private or gated repositories: `hf auth login` |

A PyTorch row that says `device: CPU` is a pass, not a problem. P0–P3 are sized for a CPU. P4–P6 train on a
free cloud GPU through the [notebooks](gpu-notebooks.md).

## Offscreen rendering fails { #offscreen-rendering-fails }

The doctor shows `✕ fail  Offscreen rendering`, or a command stops with an OpenGL, EGL or `gladLoadGL` error,
`Could not create an offscreen OpenGL context`, or exit status 139.

**Cause.** MuJoCo draws camera images with OpenGL. On a machine without a display (a server, a container, WSL,
a notebook) it needs an *offscreen backend*, chosen with the `MUJOCO_GL` environment variable, and the system
libraries for that backend. `egl` uses the GPU or Mesa's EGL. `osmesa` renders on the CPU and is slower, but
it works almost everywhere.

**Fix.** Use the doctor's fix line. When the current backend fails, the doctor tries `egl` and `osmesa`
itself and names one that works on your machine:

```bash
export MUJOCO_GL=egl          # or the backend the doctor names
uv run benchtop doctor
```

- **Debian or Ubuntu with no working backend:** install the libraries first with
  `sudo apt-get install -y libegl1 libegl-mesa0 libgl1-mesa-dri libopengl0 libosmesa6`.
- **macOS:** `unset MUJOCO_GL`. macOS uses its own OpenGL and needs no extra packages.
- **The error mentions `PYOPENGL_PLATFORM`:** `unset PYOPENGL_PLATFORM`. It conflicts with `MUJOCO_GL`, and
  MuJoCo sets it itself.

Add the `export` line to your shell profile (`~/.bashrc` or `~/.zshrc`) so that new terminals keep it.

Project pages: [P0](../projects/p0_setup/common-failures.md#the-doctor-says-offscreen-rendering-failed),
[P5](../projects/p5_when_averaging_fails/common-failures.md#could-not-create-an-offscreen-opengl-context),
[P6](../projects/p6_language_in_the_loop/common-failures.md#offscreen-rendering-is-not-available).

## The wrong PyTorch build { #the-wrong-pytorch-build }

`uv sync` downloads several gigabytes on a machine without a GPU. Or a CPU install turns into the CUDA build
the next time you use `uv run`.

**Cause.** Without an extra, uv installs the default PyTorch from PyPI, which on Linux is the CUDA build.
Also,
`uv run` syncs the environment before it runs, so it undoes `--extra cpu`.

**Fix.** Install with the extra that matches your machine, and stop `uv run` from re-syncing:

```bash
uv sync --all-packages --all-groups --extra cpu
export UV_NO_SYNC=1
```

[Install from source](../start/install.md#choosing-a-pytorch-build) explains the two builds.

## A script fails with `cannot import name 'HfApi'` { #a-script-shadows-a-library }

A script that imports LeRobot fails before its first line runs, with a "partially initialized module" or
"circular import" message.

**Cause.** The script's file name matches a standard-library module (`inspect.py`, `json.py`, `random.py`,
`logging.py`, `copy.py`). Python loads your file in its place.

**Fix.** Rename the script and delete the matching `__pycache__/<name>.*.pyc` beside it. Details:
[P0 common failures](../projects/p0_setup/common-failures.md#importerror-cannot-import-name-hfapi).

## A run stops with exit status 137 or −9 { #out-of-memory }

A recording or `lerobot-train` stops without a Python traceback. The shell reports exit status 137
(`echo $?`), or a tool reports `exit -9`.

**Cause.** Both numbers mean the process was killed with `SIGKILL`. That is almost always the operating
system's
out-of-memory killer: the machine ran out of memory, often because of other programs, a second training run
or a browser.

**Fix.** Run one heavy job at a time and close other programs. For `lerobot-train`, pass `--num_workers=2`
(or 1): each data-loader worker is a separate process with its own copy of the dataset index. For
`benchtop demo`
and `benchtop teleop` recordings, skip cameras when the project does not need them (`--cameras none`) and
add `--checkpoint-every 1`; rerunning the same command then resumes from the last saved episode. A killed
`lerobot-train` run cannot be rerun into the same output folder: delete that folder and start again, or
pass `--resume=true` with the run's `train_config.json` if it had already saved a checkpoint. Details: [P2](../projects/p2_demonstrations/common-failures.md#exit-status-137),
[P3](../projects/p3_first_policy/common-failures.md#lerobot-train-stops-with-exit-code-9).

## Training on a CPU is much slower than the lesson says { #slow-cpu-training }

The progress bar estimates hours more than the lesson's time box.

**Cause.** PyTorch splits each step across `OMP_NUM_THREADS` threads and waits for the slowest. On a busy
machine (check the load average with `uptime`) one thread is usually waiting for a core, so every step waits.

**Fix.** Set `OMP_NUM_THREADS=1` or `2` for the small P3 policies and stop other heavy jobs. Details:
[P3 common failures](../projects/p3_first_policy/common-failures.md#training-is-much-slower-than-the-estimate).

## Notebook problems (P4–P6) { #notebook-problems }

| You see | Cause | Fix |
| --- | --- | --- |
| `No accelerated backend detected. Using default cpu` | The notebook has no GPU | Kaggle: *Settings → Accelerator → GPU T4 x2*. Colab: *Runtime → Change runtime type → T4 GPU*. Then restart and run all ([P4](../projects/p4_seeing_is_believing/common-failures.md#no-accelerated-backend-detected)) |
| A download from `download.pytorch.org` or the Hub fails at the start | The notebook has no Internet access (on Kaggle, *Internet* is off or the account is not phone-verified) | Turn *Settings → Internet* on ([P4](../projects/p4_seeing_is_believing/common-failures.md#the-pretrained-weights-do-not-download)) |
| `torch.OutOfMemoryError: CUDA out of memory` | The batch does not fit on the GPU next to whatever else holds its memory | Restart the session, keep `--accelerator.mixed_precision=fp16`, then halve the batch and double the steps ([P6](../projects/p6_language_in_the_loop/common-failures.md#cuda-out-of-memory-during-training)) |
| Training is far slower than the notebook's estimate | The GPU waits for video decoding and augmentation on the CPU | See [P4](../projects/p4_seeing_is_believing/common-failures.md#training-is-much-slower-than-4-hours) |

The [free cloud GPUs guide](gpu-notebooks.md) covers fp16 on a T4, the 16 GB check and the CPU dry run.

## Still stuck?

1. Read the [frequently asked questions](../start/faq.md).
2. Look at the **Common failures** page of the project you are working on. Each project has one, listed
   last in its chapter list.
3. Search the [issue tracker](https://github.com/StardustModulator/benchtop-lab/issues), including closed
   issues.
4. Open a new issue with the command you ran, its full output, and `uv run benchtop doctor --json`.
