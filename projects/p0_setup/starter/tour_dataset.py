# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P0 chapter 5: open your dataset with LeRobot and print what it holds.

Copy this file to outputs/tour_dataset.py, complete the three TODOs, and run it from the project folder:

    uv run python outputs/tour_dataset.py

The finished script is solution/tour_dataset.py; try it yourself first.
"""

from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset("local/p0-reach", root="outputs/reach-teleop")
meta = dataset.meta
print("episodes:", meta.total_episodes, "| frames:", meta.total_frames, "| fps:", meta.fps)
print("robot_type:", meta.robot_type)

# TODO 1: print one line per feature: its name, dtype and shape.
#   Hint: meta.features is a dict of name -> {"dtype": ..., "shape": ..., "names": ...}.

print("action names:", meta.features["action"]["names"])

# TODO 2: print the length of every episode.
#   Hint: meta.episodes["length"] holds one number per episode.

stats = meta.stats["observation.state"]
print("state min:", stats["min"].round(1).tolist())
print("state max:", stats["max"].round(1).tolist())

frame = dataset[0]
print("frame 0 keys:", sorted(frame))

# TODO 3: print the front camera image of frame 0: its shape, its dtype and its smallest and largest value.
#   Predict first (chapter 5): the simulator gave 128 x 128 x 3 bytes. What will LeRobot give you?
#   Hint: frame["observation.images.front"] is a PyTorch tensor; it has .shape and .dtype, and
#   float(image.min()) and float(image.max()) turn its smallest and largest value into plain numbers.

print("task:", frame["task"])
print("video files:", sorted(str(p.relative_to(meta.root)) for p in meta.root.glob("videos/**/*.mp4")))
