---
title: "P0 · 4. Record five demonstrations"
description: Teleoperate the simulated SO-101 with the keyboard (or a repeatable key script) to record five successful episodes of the reach task as a LeRobotDataset v3.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P0 · Chapter 4 of 7
{ .eyebrow }

# Record five demonstrations

A **demonstration** is one episode of a person doing the task, recorded so a policy can learn from it later.
In this chapter you drive the simulated arm to the red target five times and keep every frame.
{ .lead }

## The task: `reach`

`reach` is the simplest Benchtop task: a red sphere appears in front of the arm, and the episode succeeds
when the gripper tip has stayed within 2&nbsp;cm of its centre for 0.5&nbsp;s (15&nbsp;steps). Each episode gets a
**seed**, a number that decides where the target appears and the arm's small starting offset; the same seed
always gives the same scene. Each control step is saved as one **frame** of the dataset. The [task card](../../reference/tasks/reach.md) has the details.

## Why not LeRobot's keyboard teleoperator?

LeRobot ships a `keyboard` teleoperator, but it reports which keys are pressed, not six joint targets, and its
end-effector variant (the end-effector is the gripper end of the arm), `keyboard_ee`, emits gripper moves that a joint-space SO-101 simulation cannot take
directly. To turn "move the gripper 5&nbsp;mm left" into joint angles, something has to solve the arm's
**inverse kinematics** (the inverse of "joint angles → gripper position"; you will write one in P1).
`benchtop teleop` does that: the keys move a target for the gripper, and a solver finds the joint targets
that put the tip there, at 30&nbsp;fps.

There are two ways to record. **Drive it yourself with the keyboard**: that is the deliverable, and
Distinction asks for five episodes you drove. If your terminal cannot pass keys through (a notebook, some
remote shells), **replay a key script** instead: it earns Pass and Merit. Use one or the other, because each
writes its own folder and the hand-in is `outputs/reach-teleop/`.

## Drive with the keyboard

```bash
MUJOCO_GL=egl uv run benchtop teleop reach --out outputs/reach-teleop --repo-id local/p0-reach
```

The command reads the keys of the terminal it runs in (keep that window focused) and opens MuJoCo's viewer
window when there is a display. Each episode waits, **ready**, until you press Enter; then it records until
the target is held, the 60&nbsp;s limit runs out, or you stop it.

| Keys | What they do |
| --- | --- |
| W / S or ↑ / ↓ | gripper forward / back |
| A / D or ← / → | gripper left / right (as the robot sees it) |
| R / F | gripper up / down |
| T / G | tilt the tip down / up |
| Q / E | roll the wrist |
| O / C | open / close the gripper |
| H | back to the pose the episode started in |
| - / = | finer / coarser steps |
| Enter or Space | start an episode; end it early |
| Backspace or X | discard the episode |
| Esc | quit (saved episodes stay) |

The [teleoperation guide](../../guides/teleop.md) has the details. Two habits make better data: move in
smooth bursts rather than tapping, and come to rest inside the target rather than sweeping through it, because
the hold only counts while the tip stays inside. Expect a few attempts per episode at first; failed attempts
are not saved.

On a computer without a GPU, rendering both cameras is the slow part of every step (chapter 6 measures it at
about a quarter of a second), so the arm answers a few times a second rather than 30. That is expected: press,
watch it move, then press again, rather than holding a key down. For smoother driving, render smaller
images with `--height 64 --width 64`; the dataset then holds 64 × 64 frames.

## Or replay a key script

A key script is a text file of key presses, read one line per control step: `d` presses D once, an empty line
lets one step pass with no key, `wait 90` lets 90&nbsp;steps pass, and `#` starts a comment. Benchtop can write the presses a careful
person would type for each seed:

```python
from pathlib import Path

from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask
from benchtop_sim.teleop.script import reach_key_script

env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
lines = reach_key_script(env, seeds=range(5))
env.close()
Path("outputs/reach-keys.txt").write_text("\n".join(lines) + "\n")
print(len(lines), "lines")
```

It prints `418 lines`, which stand for 863 control steps once the `wait` lines are counted out (the
recording below reports the 863).

!!! question "Predict"

    Every episode ends with the arm resting in the target, and the success condition needs 15&nbsp;steps of
    holding. Will the five episodes have the same number of frames?

**Run.** The script records into its own folder, so it never mixes with your keyboard episodes:

```bash
MUJOCO_GL=egl uv run benchtop teleop reach --keys-from outputs/reach-keys.txt \
  --out outputs/reach-script --repo-id local/p0-reach
```

<!-- benchtop:output reference/teleop-script.txt -->
```text
benchtop teleop · reach
  Dataset   outputs/reach-script (local/p0-reach)
  Episodes  5 · successful episodes only · 60 s limit each
  Seeds     train, from 0 · region in_distribution
  Cameras   front, wrist · 128×128 px · MP4 video
  Input     key script outputs/reach-keys.txt (863 steps)
  seed      0  succeeded          92 frames  saved
  seed      1  succeeded         126 frames  saved
  seed      2  succeeded          70 frames  saved
  seed      3  succeeded         103 frames  saved
  seed      4  succeeded          50 frames  saved
✓ Saved 5 episodes (441 frames) to outputs/reach-script
  Seeds used  5
  Successful  5 of the saved episodes
  Left out    none
  Train       lerobot-train --policy.type=act ... --output_dir=outputs/train/reach-script-teleop-act
```

It took 2½ minutes on the reference machine (8 CPUs, no GPU). `region in_distribution` names the part of the
table the seeds' targets are drawn from; later projects also test outside it. The last line, cut short
here, is a `lerobot-train` command for this dataset: ignore it until P3.

If this is your hand-in (no keyboard), move it into place: `mv outputs/reach-script outputs/reach-teleop`.
The outputs shown in chapters 5 and 6 come from this scripted recording; with episodes you drove yourself,
the lengths, statistics and score will differ, and that is expected.

**Explain.** No: each episode lasts as long as it takes to get there plus the 15-step hold, from 50&nbsp;frames
(1.7&nbsp;s) for a target close to the start to 126 (4.2&nbsp;s) for a far one. The episode **ends itself** on the first
step the hold is complete, so a dataset never contains seconds of the arm idling after success.

## What was saved

- Only **successful** episodes are saved unless you pass `--keep-failures`. A failed or discarded attempt
  still uses up its seed, so the next attempt is a new scene, and the dataset is the same whenever the same
  keys are pressed.
- The dataset carries a **recording log**, `meta/benchtop/recording.json`, with each episode's seed,
  starting pose, target position, outcome, why it ended (`success`, `time_limit`, `operator` or
  `discarded`) and the input used (`keyboard`, `gamepad`, `keyboard+gamepad` when both are open, or
  `script`).
- If you stop half-way (Esc or Ctrl-C), run the same command again: it continues from the next seed.

**Keep:** `outputs/reach-teleop/`. **Answer now:** quiz questions 6 and 7. Next:
[Look inside the dataset](05-look-inside-the-dataset.md).
