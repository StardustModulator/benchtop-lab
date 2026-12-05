---
title: "P0 · Common failures"
description: What goes wrong in P0 (installing, rendering, teleoperating, reading the dataset and replaying with LeRobot), why, and the command that fixes it.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P0 · Troubleshooting
{ .eyebrow }

# Common failures

Each entry is a symptom you can see, its usual cause and the fix. The ones marked *seen while writing this
lesson* happened on the reference run; the rest come from the guides' tested error messages.
{ .lead }

## `ImportError: cannot import name 'HfApi'` { #importerror-cannot-import-name-hfapi }

*Seen while writing this lesson.* Running a script that imports LeRobot fails before your first line does
anything:

```text
Error importing huggingface_hub.hf_api: partially initialized module 'inspect' has no attribute 'getsource' (most likely due to a circular import)
ImportError: cannot import name 'HfApi' from 'huggingface_hub'
```

**Cause.** The script was saved as `inspect.py`. Python looks in the script's own folder before the standard
library, so a library's `import inspect` loaded the script instead of Python's `inspect` module. The same
happens with `json.py`, `random.py`, `logging.py`, `copy.py` and other standard-library names.

**Fix.** Rename the script (`tour_dataset.py`) and delete any `__pycache__/inspect.*.pyc` beside it.

## The doctor says offscreen rendering failed { #the-doctor-says-offscreen-rendering-failed }

`benchtop doctor` shows `✕ fail  Offscreen rendering`, or a command stops with an OpenGL, EGL or
`gladLoadGL` error, or exits with status 139.

**Cause.** MuJoCo draws camera images with OpenGL. Without a display it needs an offscreen backend, chosen
with the `MUJOCO_GL` environment variable, and the system libraries for it.

**Fix.** Do what the doctor's fix line says. It tries the backends itself and suggests one that works, for
example `export MUJOCO_GL=egl`; on Debian or Ubuntu it may first ask for
`sudo apt-get install -y libegl1 libegl-mesa0 libgl1-mesa-dri libosmesa6`. On macOS, `unset MUJOCO_GL`.
Then run `uv run benchtop doctor` again.

## `benchtop teleop` ignores the keys

| You see | Cause | Fix |
| --- | --- | --- |
| `benchtop teleop needs an interactive terminal` | The input is piped or redirected (a notebook, some remote shells) | Run it in a terminal window, or record with `--keys-from` (chapter 4) |
| Keys do nothing | The viewer window has the focus | Click the terminal: keys are read there |
| `▲ At a limit` | A joint limit, a tilt the wrist cannot hold, or the edge of the workspace | Move back, or tilt with T / G |
| `▲ Stopped with 2 of 5 episodes` | You quit early | Run the same command again: it continues from the next seed |

## The dataset has fewer than five episodes

**Cause.** Only successful episodes are saved. An attempt that ran out of time, or that you ended with Enter
or Backspace, is left out, and quitting with Esc or Ctrl-C keeps only what was saved.

**Fix.** Run the same `benchtop teleop` command again: it adds episodes to the same folder, starting at the
next unused seed, until five are saved. Check with `uv run benchtop data check outputs/reach-teleop`, whose
second line counts the episodes.

## The dataset doctor reports an error

An error (✕) fails P0's Pass criterion; a warning (▲) only costs points.

**Cause.** Errors are about structure: a missing feature, wrong frame rate, joint values outside the arm's
range or in the wrong unit. A dataset recorded with `benchtop teleop` should never have one; a dataset that
was edited, copied in part, or recorded with other settings can.

**Fix.** Read the finding's *Fix* line and the linked check page in the
[dataset doctor reference](../../reference/dataset-doctor.md). If the folder was edited, delete it and record
again: five episodes take a few minutes.

## `lerobot-replay` cannot find the robot or the dataset

| You see | Cause | Fix |
| --- | --- | --- |
| `Repo id must be in the form 'repo_name' or 'namespace/repo_name': './outputs/envhub/reach'` | The exported folder is not where the command runs | Run from `projects/p0_setup`, or export the task first (chapter 3) |
| `Refusing to execute remote code` | `--robot.env.trust_remote_code=true` is missing | Add it, for a folder you exported yourself |
| `benchtop_export.json is missing` | `env.py` was copied without the rest of the folder | Export again; copy whole folders only |

## `lerobot-replay` prints a warning at every step

*Seen while writing this lesson.* Ninety-one lines of `Control loop is running slower (3.8&nbsp;Hz) than the
target FPS (30&nbsp;Hz)`.

**Cause.** Drawing two camera images per step without a GPU takes about a quarter of a second (chapter 6).

**Not a failure.** The simulation waits for every step, so the replayed motion is unchanged. To make it
faster, try smaller images, for example `--robot.env.make_env_kwargs='{"image_size": [64, 64]}'` (not
measured here; drawing cost grows with the number of pixels).

## The replayed arm misses the target

*Seen while writing this lesson*, and expected: replay is open loop, and the simulated robot starts an
unseeded episode, so the target is somewhere else. Chapter 6 explains why; your `replay` reflection is where
you say it in your own words.
