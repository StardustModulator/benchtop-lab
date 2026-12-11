# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P4 chapters 2, 3 and 5 by hand: one camera frame on its way into ACT, and how much a change moves it.

The program renders the first frame of one `pick_place` episode with the P4 cameras (128 × 128) and follows
it through five steps that LeRobot and torchvision do for you during training:

1. turn the uint8 image (height × width × colour) into floats from 0 to 1, colour first (chapter 2);
2. normalise each colour channel with ImageNet's mean and standard deviation (chapter 2);
3. work out how big ResNet-18's feature map is, and so how many tokens one image becomes (chapter 2);
4. change the contrast as LeRobot's augmentation does (chapter 3);
5. measure how many pixels a lighting change at severity 2 visibly moves (chapter 5).

Run it from the project folder (on a machine without a display, put `MUJOCO_GL=egl` in front):

    uv run python starter/see_by_hand.py
    uv run python starter/see_by_hand.py --seed 3 --camera wrist      # another episode, the other camera

Fill in the five TODOs in order; each is one to four lines of numpy. Until a TODO is done the program stops
there and prints its hint. To check your functions without rendering anything, run from the project folder:

    P4_CHECK=starter uv run pytest tests/test_p4_see.py -q
"""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Sequence

Image = npt.NDArray[np.float32]
"""A float image, colour first: (3, height, width)."""
Frame = npt.NDArray[np.uint8]
"""A camera frame as the simulator returns it: (height, width, 3), levels 0–255."""

IMAGENET_MEAN: Final = (0.485, 0.456, 0.406)
"""ImageNet's per-channel mean (red, green, blue), on the 0–1 scale (chapter 2's table)."""
IMAGENET_STD: Final = (0.229, 0.224, 0.225)
"""ImageNet's per-channel standard deviation."""
LUMA: Final = (0.2989, 0.587, 0.114)
"""How much red, green and blue count towards brightness: torchvision's grey-scale weights."""
VISIBLE: Final = 32
"""A pixel visibly changes when any channel moves by more than this many levels of 255 (chapter 5)."""
RESNET18_DOWNSAMPLING: Final = (
    ("stem convolution", 7, 2, 3),
    ("max pool", 3, 2, 1),
    ("layer2", 3, 2, 1),
    ("layer3", 3, 2, 1),
    ("layer4", 3, 2, 1),
)
"""ResNet-18's five shrinking layers: (name, kernel, stride, padding). Its other layers keep the size."""
TASK: Final = "pick_place"
IMAGE_SIZE: Final = (128, 128)


# TODO 1 ---------------------------------------------------------------------------------------------------
def to_unit(frame: Frame) -> Image:
    """A uint8 frame (height, width, 3) as float32 from 0 to 1, colour first: (3, height, width)."""
    raise NotImplementedError(
        "TODO 1 (to_unit): the frame's axes are (row, column, colour) and the result's are (colour, row, "
        "column): reorder the axes, do not reshape. Then make it float32 so that level 0 becomes 0.0 and "
        "level 255 becomes 1.0."
    )


# TODO 2 ---------------------------------------------------------------------------------------------------
def normalise(image: Image, mean: Sequence[float], std: Sequence[float]) -> Image:
    """Subtract each colour channel's `mean` and divide by its `std`; the image is (3, height, width)."""
    raise NotImplementedError(
        "TODO 2 (normalise): make `mean` and `std` arrays of shape (3, 1, 1) with `.reshape(-1, 1, 1)`, so "
        "that numpy broadcasts one number per colour channel over every pixel; then (image - mean) / std."
    )


# TODO 3 ---------------------------------------------------------------------------------------------------
def conv_output_size(size: int, kernel: int, stride: int, padding: int) -> int:
    """How many positions a convolution or pooling window takes along one side of `size` pixels.

    The window is `kernel` pixels wide, moves `stride` pixels at a time and the side is padded with `padding`
    pixels at each end; a window that would run past the padded edge is not used.
    """
    raise NotImplementedError(
        "TODO 3 (conv_output_size): the padded side is size + 2 × padding pixels; the first window starts at "
        "0 and each further one `stride` later, as long as all `kernel` pixels still fit. Count the windows "
        "(integer division, `//`). Check: 128 pixels, kernel 7, stride 2, padding 3 gives 64."
    )


# TODO 4 ---------------------------------------------------------------------------------------------------
def adjust_contrast(image: Image, factor: float) -> Image:
    """Torchvision's contrast change, which LeRobot's augmentation uses: blend towards the image's mean grey.

    The grey level is the mean over the whole image of `LUMA`-weighted brightness. The result is
    `factor × image + (1 − factor) × grey`, clipped to 0–1: factor 1 changes nothing, 0 gives flat grey.
    """
    raise NotImplementedError(
        "TODO 4 (adjust_contrast): first one number, the image's mean grey: each pixel's brightness is "
        "LUMA's weighted sum of red, green and blue; average that over the image. Then move every value "
        "towards that grey by the factor, keep the result between 0 and 1, and return float32."
    )


# TODO 5 ---------------------------------------------------------------------------------------------------
def pixel_change(before: Frame, after: Frame) -> tuple[float, float]:
    """Chapter 5's two numbers for two uint8 frames of the same camera.

    Returns:
        The mean absolute change over every pixel and channel, in levels of 255, and the share (0–1) of
        pixels where any channel moved by more than `VISIBLE` levels.
    """
    raise NotImplementedError(
        "TODO 5 (pixel_change): uint8 arithmetic wraps round (3 - 5 is 254 in uint8), so convert to a signed "
        "integer type before subtracting. The first number averages every absolute difference; for the "
        "second, a pixel counts once when its largest channel change is above VISIBLE. Return Python floats."
    )


# Given ------------------------------------------------------------------------------------------------------
def feature_grid(size: int) -> list[int]:
    """The side of the image after each of ResNet-18's shrinking layers, starting with `size` itself."""
    sides = [size]
    for _name, kernel, stride, padding in RESNET18_DOWNSAMPLING:
        sides.append(conv_output_size(sides[-1], kernel, stride, padding))
    return sides


def render(seed: int, camera: str, perturbation: str | None = None) -> Frame:
    """The first frame of episode `seed` of `pick_place` from `camera`, optionally under a perturbation."""
    from benchtop_sim import BenchtopEnv, EnvConfig  # noqa: PLC0415  (only rendering needs the simulator)
    from benchtop_sim.perturbations import make_perturbation  # noqa: PLC0415
    from benchtop_sim.tasks import make_task  # noqa: PLC0415

    config = EnvConfig(cameras=("front", "wrist"), image_size=IMAGE_SIZE)
    change = make_perturbation(perturbation) if perturbation else None
    env = BenchtopEnv(make_task(TASK), config, perturbation=change)
    try:
        obs, _info = env.reset(seed=seed)
        return np.asarray(obs["pixels"][camera], dtype=np.uint8).copy()
    finally:
        env.close()


def _channels(values: npt.NDArray[np.float32], sign: str = "+") -> str:
    names = ("red", "green", "blue")
    return ", ".join(f"{name} {float(value):{sign}.2f}" for name, value in zip(names, values, strict=True))


def report(seed: int, camera: str) -> list[str]:
    """Chapter 2–5's walk for one frame, as the lines the program prints."""
    frame = render(seed, camera)
    height, width, _ = frame.shape
    lines = [f"seed {seed}, {camera} camera, {height} x {width} pixels"]

    image = to_unit(frame)
    low, high = float(image.min()), float(image.max())
    shapes = f"{frame.shape} {frame.dtype} -> {image.shape} {image.dtype}"
    lines.append(f"step 1  to_unit    {shapes}, {low:.3f} to {high:.3f}")

    normalised = normalise(image, IMAGENET_MEAN, IMAGENET_STD)
    lines.append(f"step 2  normalise  channel means {_channels(normalised.mean(axis=(1, 2)))}")
    lines.append(f"                   channel spreads {_channels(normalised.std(axis=(1, 2)), sign='')}")

    sides = feature_grid(height)
    cells = sides[-1] * sides[-1]
    path = " -> ".join(str(side) for side in sides)
    lines.append(f"step 3  ResNet-18  {path}: a {sides[-1]} x {sides[-1]} grid = {cells} tokens per camera")
    others = ", ".join(f"{size} px -> {feature_grid(size)[-1] ** 2}" for size in (96, 224))
    lines.append(f"                   ({others} tokens)")

    for factor in (0.8, 1.2):
        changed = adjust_contrast(image, factor)
        shown = np.rint(changed.transpose(1, 2, 0) * 255.0).astype(np.uint8)
        mean_abs, visible = pixel_change(frame, shown)
        moved = f"mean change {mean_abs:4.1f} levels, visibly changed {visible * 100:5.1f} %"
        lines.append(f"step 4  contrast x{factor:.1f}  {moved}")

    lit = render(seed, camera, "lighting:2")
    mean_abs, visible = pixel_change(frame, lit)
    lines.append(
        f"step 5  lighting:2     mean change {mean_abs:4.1f} levels, visibly changed {visible * 100:5.1f} %"
    )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Print chapter 2–5's walk for one camera frame."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--seed", type=int, default=0, help="the episode to render (default 0)")
    parser.add_argument("--camera", choices=("front", "wrist"), default="front", help="default front")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be 0 or more")
    try:
        lines = report(args.seed, args.camera)
    except NotImplementedError as todo:
        print(f"Not done yet: {todo}", file=sys.stderr)
        print(
            "Check your functions with: P4_CHECK=starter uv run pytest tests/test_p4_see.py -q",
            file=sys.stderr,
        )
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
