<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!--
Reference answers to P0's reflections, written against the reference run shown in the lesson (the key-script
dataset of chapter 4: five episodes of 92, 126, 70, 103 and 50 frames). Your own numbers will differ; the
reasoning should not. Benchtop Lab runs on the honour system: write your own before reading these.
-->

## replay

I predicted that the gripper would touch the red sphere again, because the 92 actions were the ones that
succeeded when I recorded episode 0. It did not. `replay.log` shows all 92 actions sent (the cadence summary
counts 92 ticks) and no "Sim episode ended" line, so the hold never completed. The sim robot starts a fresh
episode without my seed, so the sphere was most likely somewhere else (no file shows where), and replay is
open loop: it sends the recorded joint targets whatever the cameras and joint readings say. Replaying a motion does not replay an outcome;
only a policy that looks at each observation can correct course.

## contract

Take frame 0 of episode 0. In the simulator, the environment returns `agent_pos`, six float32 joint
positions in the order shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper: the five
arm joints in degrees with zero at mid-range ("new calibration"), and the gripper from 0 (closed) to 100
(open). The recorder stores it as `observation.state`, float32 of shape (6,), with names such as
`shoulder_pan.pos`. The `action` feature is the same six names and units, float32 (6,): the absolute joint
targets sent at that step, at 30 frames per second. The two cameras arrive as 128 × 128 × 3 uint8 images
(height, width, RGB) and are stored as `observation.images.front` and `observation.images.wrist`, dtype
`video`, encoded into MP4 files. Reading the frame back through LeRobotDataset gives float32 tensors of shape
(3, 128, 128) scaled to 0–1, channels first: same picture, different layout. A real SO-101 follower driven
by LeRobot produces `observation.state` and accepts `action` in exactly this form, because the sim robot
mirrors the `so_follower` names, units and calibration. The camera features keep their names and video
encoding, but the pictures differ: a real camera has its own resolution, exposure, lens distortion, lighting
and noise, and the real state is measured by servos with their own offsets, backlash and delay. The
`observation.environment_state` feature (the target's pose, float32 (7,)) exists only in simulation: a real
arm has no sensor that knows where the sphere is.
