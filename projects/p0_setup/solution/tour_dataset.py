# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P0 chapter 5, finished: open your dataset with LeRobot and print what it holds.

Run it from the project folder: uv run python solution/tour_dataset.py
"""

from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset("local/p0-reach", root="outputs/reach-teleop")
meta = dataset.meta
print("episodes:", meta.total_episodes, "| frames:", meta.total_frames, "| fps:", meta.fps)
print("robot_type:", meta.robot_type)
for name, feature in meta.features.items():
    print(f"  {name:<30} {feature['dtype']:<8} {tuple(feature['shape'])}")
print("action names:", meta.features["action"]["names"])
print("episode lengths:", [int(n) for n in meta.episodes["length"]])
stats = meta.stats["observation.state"]
print("state min:", stats["min"].round(1).tolist())
print("state max:", stats["max"].round(1).tolist())
frame = dataset[0]
print("frame 0 keys:", sorted(frame))
image = frame["observation.images.front"]
print(
    "front image:",
    tuple(image.shape),
    image.dtype,
    "values",
    round(float(image.min()), 2),
    "to",
    round(float(image.max()), 2),
)
print("task:", frame["task"])
print("video files:", sorted(str(p.relative_to(meta.root)) for p in meta.root.glob("videos/**/*.mp4")))
