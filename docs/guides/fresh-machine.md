---
title: Fresh-machine check
description: How Benchtop Lab proves, every night, that a machine that has never seen it gets from git clone to a graded result in under ten minutes, and to P0–P3 graded end to end.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Fresh-machine check

Every night, two machines that have never seen Benchtop Lab follow the [install guide](../start/install.md) word
for word, with nobody at the keyboard. They time the quickstart to the first graded result, then work through
projects P0 to P3 end to end. If a step in the guide is missing, wrong or slow, this job fails before a learner
runs into it.
{ .lead }

## What runs

The two machines
{ .eyebrow }

| Machine | What “fresh” means |
| --- | --- |
| Ubuntu 24.04, clean Docker image ([`docker/fresh-machine/Dockerfile`](https://github.com/StardustModulator/benchtop-lab/blob/main/docker/fresh-machine/Dockerfile)) | Stock `ubuntu:24.04` plus only what the install guide asks for: git, uv and the four offscreen OpenGL packages. No Python (uv downloads it), no compilers, no ffmpeg. Runs as an ordinary user and clones the repository into a new folder. |
| macOS on Apple silicon (GitHub's `macos-latest`) | The checkout is the clone; uv is installed with its cache turned off, so every package downloads as it would for a learner. |

The driver, `tools/fresh_machine.py`, runs three phases and records each step's command, status and
wall-clock time:

1. **Setup** (downloads, not counted against the budget): the clone and `uv sync --all-packages --all-groups --extra cpu`.
2. **Quickstart** (budget: 10&nbsp;minutes): `benchtop --version`, `benchtop doctor`, and the first graded result
   of the install guide, the built-in scripted expert graded on P1's practice exam with a report card. The run
   fails if the grade is not Pass or the three steps together take longer than 10&nbsp;minutes.
3. **Projects**: the end-to-end test of each of P0–P3. Each runs the lesson's own commands in a fresh hand-in
   folder and grades the reference hand-in: P0 types five keyboard episodes into `benchtop teleop` through a
   pseudo-terminal, P1 re-measures the solution's kinematics and re-runs a sample of its recorded Distinction,
   P2 records and trims demonstrations, P3 records, trains and grades its scaling experiment at a tiny size.

Every command after `uv sync` runs with `UV_NO_SYNC=1`, as the install guide tells learners to export. On Linux
the container sets `MUJOCO_GL=egl`, as the guide says for machines without a display.

!!! note "macOS runners cannot render offscreen"

    GitHub's macOS virtual machines give MuJoCo's OpenGL no pixel format, so nothing renders there; a learner's
    Mac does. The macOS job passes `--allow-no-render`: when offscreen rendering is the doctor's only failing
    check, the run goes on state-only and skips P0, which records camera images. The record says so, and any
    other doctor failure still fails the run.

## Measured runs

Wall-clock seconds, from the run's `fresh-machine.json`
{ .eyebrow }

| Machine | Clone and install (downloads) | Quickstart (budget 600) | P0 | P1 | P2 | P3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ubuntu 24.04, Docker, 4 CPUs | 6.6 | 13 | 225.7 | 11.0 | 62.6 | 69.5 |
| macOS arm64, 3 CPUs | 9.9 | 24 | skipped (no rendering) | 16.7 | 99.6 | 151.7 |

Both rows are run [49467538239](https://github.com/StardustModulator/benchtop-lab/actions/runs/49467538239) of
15&nbsp;December 2026, on the pull request that added the check. The quickstart is `benchtop --version`,
`benchtop doctor` and the first graded result together; the grade itself took 2.9&nbsp;seconds on Ubuntu and
4.2&nbsp;seconds on macOS. uv's download of Python happens before the driver starts, so it is not in the table. Downloads were fast on GitHub's network; on a home connection they take
longer, which is why they are kept out of the budget. The nightly run's artifact (kept for 30&nbsp;days) has the
latest numbers.

## Run it yourself

With Docker, from the repository root:

```bash
docker build --pull --tag benchtop-fresh docker/fresh-machine
mkdir -p outputs/fresh-machine && chmod 0777 outputs/fresh-machine
docker run --rm --volume "$PWD:/src:ro" --volume "$PWD/outputs/fresh-machine:/record" benchtop-fresh
```

The container clones the committed state of your checkout (`git clone file:///src`), so commit first;
uncommitted changes are not part of the run. On a machine of your own, in a fresh clone:

```bash
uv run --no-project --python 3.12 tools/fresh_machine.py --record outputs/fresh-machine
```

Either way, `outputs/fresh-machine/` holds `fresh-machine.json`, a Markdown summary `fresh-machine.md` and one
log per step in `logs/` (written by the container's user: `sudo rm -r outputs/fresh-machine` removes them if your
own user cannot). The exit status is 0 only if every step that ran passed and the quickstart fit the
budget.
