---
title: "P2 · 3. Demonstrations by hand"
description: Teleoperate the simulated SO-101 through ten successful pick-and-place episodes with the keyboard, and compare your demonstrations with the scripted expert's.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P2 · Chapter 3 of 7
{ .eyebrow }

# Demonstrations by hand

Most real robot datasets are recorded by people, not scripts. In this chapter you become the demonstrator:
ten successful `pick_place` episodes driven from the keyboard, the dataset you hand in for Merit.
{ .lead }

## Driving the arm

You used `benchtop teleop` in P0 to touch a sphere. `pick_place` needs every key of it. The keys move a
**target** for the gripper tip, and the arm follows it smoothly:

| Keys | What they do |
| --- | --- |
| W / S, A / D | tip forward / back, left / right |
| R / F | tip up / down |
| T / G | tilt the tip down / up |
| Q / E | roll the wrist |
| O / C | open / close the gripper |
| Enter | start an episode (it ends by itself on success) |
| Backspace | discard the running episode |
| H | send the tip back to where the episode started |
| Esc | quit (saved episodes stay) |
| - / = | finer / coarser steps |

The full table, the gamepad mapping and every option are in the [teleoperation guide](../../guides/teleop.md).

A pick-and-place that works, in order:

1. **Open** the gripper fully (O, about seven presses) and **tilt** the tip down (T, about nine presses), so
   the jaws come down onto the cube from above rather than from the side.
2. Move the tip about 6&nbsp;cm **above the cube** (W/S/A/D, then R/F).
3. **Roll** the wrist (Q/E) until the jaws are square to two faces of the cube. The cube is turned at a
   random angle; jaws that meet it on a corner slip off.
4. Go **down** until the tip is level with the cube's middle, **close** (C), wait for the jaws to grip,
   then lift (R).
5. Move over the **box**, lower the cube a little, and **open**. Lift the gripper clear: the episode
   succeeds once the cube has rested inside the box for a third of a second and the arm no longer touches
   it.

When an attempt goes wrong, press Backspace: the episode is left out and the next seed starts. Only
successful episodes are saved, as with the expert.

## Record ten episodes

!!! question "Predict"

    The expert's 100 episodes were all 259 or 260 frames long. Yours are driven by a person. Will they be
    longer or shorter, and how much will they vary? How many attempts will you discard?

**Run.**

```bash
uv run benchtop teleop pick_place --episodes 10 --cameras none --out outputs/pick_place-teleop
```

`--cameras none` records state only, like the expert's dataset; MuJoCo's viewer window still shows you the
arm. Keys are read in the **terminal**, not the viewer: if the keys do nothing, click the terminal window.
On macOS the viewer needs `mjpython` (see [Teleoperate the arm](../../guides/teleop.md)). Budget 30–60
minutes the first time (an estimate, not a measurement): squaring the jaws to the cube takes practice.

The run below was recorded without a person at the keyboard, by a **key script** (a file of key presses,
one line per control step, given with `--keys-from`) that imitates one: it holds still for 1.5&nbsp;s after
Enter on every third seed, as you might while you find the cube on screen. The script comes from
`benchtop_sim.teleop.script.pick_place_key_script(env, 10, pause_every=3)`, and the run's numbers are
recorded in `projects/p2_demonstrations/reference/runs.json`, which a test re-records. Its command adds
`--keys-from outputs/pick_place-keys.txt`, hence the `Input` line. A script moves faster and more evenly
than a person: expect your episodes to be longer (often 15–40&nbsp;s rather than 6–10&nbsp;s, again an
estimate), your discards more frequent, and perhaps findings the script never triggers, such as D8 if you
tap O and C back and forth, or D7 for jerky jogging.

```text
benchtop teleop · pick_place
  Dataset   outputs/pick_place-teleop (local/pick_place-teleop)
  Episodes  10 · successful episodes only · 60 s limit each
  Seeds     train, from 0 · region in_distribution
  Cameras   none (state-only dataset)
  Input     key script outputs/pick_place-keys.txt (4,045 steps)
  seed      0  succeeded         249 frames  saved
  seed      1  discarded         288 frames  left out
  seed      2  succeeded         203 frames  saved
  seed      3  succeeded         231 frames  saved
  seed      4  succeeded         229 frames  saved
  seed      5  discarded         308 frames  left out
  seed      6  succeeded         267 frames  saved
  seed      7  succeeded         257 frames  saved
  seed      8  succeeded         187 frames  saved
  seed      9  discarded         314 frames  left out
  seed     10  discarded         262 frames  left out
  seed     11  succeeded         229 frames  saved
  seed     12  succeeded         285 frames  saved
  seed     13  succeeded         227 frames  saved
✓ Saved 10 episodes (2,364 frames) to outputs/pick_place-teleop
  Seeds used  14
  Successful  10 of the saved episodes
  Left out    4 discarded
```

**Explain.**

- **Four of fourteen attempts failed** and were discarded: three times the jaws reached the cube without
  getting hold of it, once they never got within 3&nbsp;cm. The expert failed none of a hundred. A person (or
  a script that moves like one) aligns the jaws by eye, and a few degrees off is enough to slip.
- **The lengths vary from 187 to 285 frames** (6.2 to 9.5&nbsp;s), against the expert's 259–260. Part of
  that is the layout (a box far from the cube is a longer carry) and part is the demonstrator: the
  episodes of seeds 0, 3, 6 and 12 include the 1.5&nbsp;s pause. The expert times every stage the same way,
  so its lengths do not depend on either.
- **The seeds are the expert's.** Teleoperation also starts from train seed 0, so seed 2 puts the cube and
  the box exactly where they were in the expert's episode 2. Comparing the two on the same seed is a fair
  comparison of demonstrators.

## Ask the doctor

```bash
uv run benchtop data check outputs/pick_place-teleop
```

```text
Dataset doctor  outputs/pick_place-teleop
10 episodes · 2,364 frames · 30 fps · so_follower · LeRobotDataset v3.0
D11 judges coverage of the pick_place task's in_distribution region (from meta/benchtop/recording.json).

 Check   Name                      Status      Weight   Points lost
 ──────────────────────────────────────────────────────────────────
⋮
 D4      Idle frames               ▲ warned        10           3.4
⋮
Findings
  ▲ warning  D4 · Idle frames at the start of episodes
    Episodes 0, 2, 4, 8
    episodes 0, 2, 4 and 8 are still for more than 1 s at the start (median 1.5 s, longest 1.5 s;
    7.8% of all frames). A policy trained on them learns to wait.
    Fix: trim the still frames at the start of each episode (keep about 1 s), or start and stop
    recording closer to the motion.
    https://stardustmodulator.github.io/benchtop-lab/reference/dataset-doctor/#d4

✓ Score 96/100: 0 errors, 1 warning, 0 info. Passes --fail-on error.
```

The doctor numbers episodes in the dataset, not seeds: episodes 0, 2, 4 and 8 are seeds 0, 3, 6 and 12,
the four with a pause. Everything else passed, including D10: the demonstrator varied in speed, not in
strategy. No errors, at least 10 episodes: that is Merit's dataset. A score of 96 clears Distinction's
score bar of 90, but Distinction also asks for no idle starts, and this run has four; chapter 5 is about
what to do with them.

**You keep:** `outputs/pick_place-teleop/`. Next: [Coverage and consistency](04-coverage-and-consistency.md).
