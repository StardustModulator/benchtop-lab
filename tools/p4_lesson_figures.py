# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Figures and measurements for the P4 lesson (S49): what the two cameras see, and how far each visual
perturbation and LeRobot's own image augmentation move those pixels.

```bash
MUJOCO_GL=egl uv run python tools/p4_lesson_figures.py             # rewrite the lesson's figures and JSON
MUJOCO_GL=egl uv run python tools/p4_lesson_figures.py --seeds 2 --out /tmp/p4   # a quick look elsewhere
```

It writes, under `--out` (default `projects/p4_seeing_is_believing/`):

- `lesson/figures/cameras.png`: the `front` and `wrist` images of one `pick_place` episode at its first frame
  and once the scripted expert has reached the cube (2 × 2);
- `lesson/figures/perturbations.png`: that moment again, nominal and under each visual family at severity 2,
  front on top and wrist below (2 × 5);
- `lesson/figures/augmentation.png`: one front frame and five draws of LeRobot 0.7's default augmentation;
- `reference/pixel-change.json`: for each camera, the mean absolute pixel change (0–255) and the share of
  pixels that visibly change (any channel by more than `VISIBLE`) against the nominal first frame of the same
  seed, for every visual family and severity, for LeRobot's augmentation, and for simply another episode.

Images are rendered at the policy's own 128 × 128 and enlarged ×2 by repeating pixels, so what you see is
what the policy sees. LeRobot's augmentation draws from torch's global generator, which this tool seeds
inside `torch.random.fork_rng` so nothing outside it is touched.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from PIL import Image

from benchtop_sim import BenchtopEnv, EnvConfig, make_expert
from benchtop_sim.perturbations import VISUAL_FAMILIES as _VISUAL
from benchtop_sim.perturbations import make_perturbation
from benchtop_sim.tasks import make_task

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

    Frame = npt.NDArray[np.uint8]

__all__ = ["DEFAULT_OUT", "VISIBLE", "Change", "changes", "main", "measure", "tile"]

ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_OUT: Final = ROOT / "projects" / "p4_seeing_is_believing"
TASK: Final = "pick_place"
CAMERAS: Final = ("front", "wrist")
IMAGE_SIZE: Final = (128, 128)
VISUAL: Final = tuple(family.family for family in _VISUAL)
"""`lighting`, `camera_pose`, `distractors`, `textures`."""
FIGURE_SEED: Final = 7
"""The episode the figures show (an ordinary one: cube and goal both in plain view)."""
REACH_STEPS: Final = 55
"""Expert steps until the gripper is over the cube in `FIGURE_SEED` (1.8 s at 30 fps)."""
VISIBLE: Final = 32
"""A pixel visibly changes when any channel moves by more than this many levels of 255."""
AUGMENT_DRAWS: Final = 4
"""Augmentation draws per frame for the measurement."""
GUTTER: Final = 6
SCALE: Final = 2


@dataclass(frozen=True)
class Change:
    """How much one change moves one camera's pixels, averaged over frames.

    Attributes:
        mean_abs: Mean absolute change per channel, in levels of 255.
        visible_share: Share of pixels with a channel change above `VISIBLE`, 0–1.
    """

    mean_abs: float
    visible_share: float


def changes(before: Frame, after: Frame) -> tuple[float, float]:
    """Mean absolute change (levels of 255) and visibly changed share between two HWC uint8 frames."""
    delta = np.abs(before.astype(np.int16) - after.astype(np.int16))
    return float(delta.mean()), float((delta.max(axis=-1) > VISIBLE).mean())


def _env(spec: str | None) -> BenchtopEnv:
    config = EnvConfig(cameras=CAMERAS, image_size=IMAGE_SIZE, environment_state=True)
    perturbation = make_perturbation(spec) if spec else None
    return BenchtopEnv(make_task(TASK), config, perturbation=perturbation)


def _frames(env: BenchtopEnv, seed: int, steps: int = 0) -> dict[str, Frame]:
    """The camera frames of `seed` after `steps` scripted-expert steps (0: the first frame)."""
    obs, info = env.reset(seed=seed)
    if steps:
        expert = make_expert(env)
        expert.reset(obs, info)
        for _ in range(steps):
            obs, _reward, _terminated, _truncated, info = env.step(expert.act(obs, info))
    pixels: dict[str, Frame] = obs["pixels"]
    return {camera: np.asarray(pixels[camera]).copy() for camera in CAMERAS}


def _augmenter(seed: int) -> Callable[[Frame], Frame]:
    """LeRobot 0.7's default training augmentation (`--dataset.image_transforms.enable=true`), seeded."""
    import torch  # noqa: PLC0415  (only this tool's augmentation needs torch)
    from lerobot.transforms.transforms import ImageTransforms, ImageTransformsConfig  # noqa: PLC0415

    transforms = ImageTransforms(ImageTransformsConfig(enable=True))
    generator_state = torch.Generator().manual_seed(seed).get_state()

    def augment(frame: Frame) -> Frame:
        nonlocal generator_state
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(generator_state)
            image = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            out = transforms(image)
            generator_state = torch.get_rng_state()
        array: Frame = (out.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
        return array

    return augment


def measure(seeds: Sequence[int]) -> dict[str, Any]:
    """Pixel change against the nominal first frame of the same seed, per camera (module docstring)."""
    nominal_env = _env(None)
    nominal = {seed: _frames(nominal_env, seed) for seed in seeds}
    others = {seed: _frames(nominal_env, seed + 10_000) for seed in seeds}
    nominal_env.close()
    rows: dict[str, dict[str, list[tuple[float, float]]]] = {}

    def add(row: str, seed: int, frames: dict[str, Frame]) -> None:
        for camera in CAMERAS:
            change = changes(nominal[seed][camera], frames[camera])
            rows.setdefault(row, {}).setdefault(camera, []).append(change)

    for seed in seeds:
        add("another_episode", seed, others[seed])
    augment = _augmenter(seed=0)
    for seed in seeds:
        for _ in range(AUGMENT_DRAWS):
            add("augmentation", seed, {camera: augment(nominal[seed][camera]) for camera in CAMERAS})
    for family in VISUAL:
        for severity in (1, 2, 3):
            env = _env(f"{family}:{severity}")
            for seed in seeds:
                add(f"{family}:{severity}", seed, _frames(env, seed))
            env.close()
    return {
        "task": TASK,
        "image_size": list(IMAGE_SIZE),
        "seeds": list(seeds),
        "visible_threshold": VISIBLE,
        "augmentation_draws_per_frame": AUGMENT_DRAWS,
        "changes": {
            row: {
                camera: {
                    "mean_abs": round(float(np.mean([m for m, _ in values])), 1),
                    "visible_share": round(float(np.mean([v for _, v in values])), 3),
                }
                for camera, values in cameras.items()
            }
            for row, cameras in rows.items()
        },
    }


def tile(rows: Sequence[Sequence[Frame]]) -> Image.Image:
    """Lay frames out in a grid, each enlarged ×`SCALE`, with transparent gutters (no text in the image)."""
    height, width = rows[0][0].shape[:2]
    cell_h, cell_w = height * SCALE, width * SCALE
    columns = max(len(row) for row in rows)
    canvas = Image.new(
        "RGBA", (columns * cell_w + (columns - 1) * GUTTER, len(rows) * cell_h + (len(rows) - 1) * GUTTER)
    )
    for r, row in enumerate(rows):
        for c, frame in enumerate(row):
            big = Image.fromarray(frame).resize((cell_w, cell_h), Image.Resampling.NEAREST)
            canvas.paste(big, (c * (cell_w + GUTTER), r * (cell_h + GUTTER)))
    return canvas


def figures(out: Path) -> list[Path]:
    """Render the three lesson figures into `out/lesson/figures/`."""
    folder = out / "lesson" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    nominal_env = _env(None)
    start = _frames(nominal_env, FIGURE_SEED)
    reached = _frames(nominal_env, FIGURE_SEED, REACH_STEPS)
    nominal_env.close()
    columns = [reached]
    for family in VISUAL:
        env = _env(f"{family}:2")
        columns.append(_frames(env, FIGURE_SEED, REACH_STEPS))
        env.close()
    augment = _augmenter(seed=1)
    written = {
        "cameras.png": tile([[start["front"], reached["front"]], [start["wrist"], reached["wrist"]]]),
        "perturbations.png": tile([[frames[camera] for frames in columns] for camera in CAMERAS]),
        "augmentation.png": tile([[reached["front"], *(augment(reached["front"]) for _ in range(5))]]),
    }
    paths = []
    for name, image in written.items():
        path = folder / name
        image.save(path, optimize=True)
        paths.append(path)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    """Write the figures and `reference/pixel-change.json`; print where."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="project folder to write into")
    parser.add_argument("--seeds", type=int, default=20, help="episodes to measure (seeds 0..N-1)")
    parser.add_argument("--no-figures", action="store_true", help="only measure")
    args = parser.parse_args(argv)
    paths = [] if args.no_figures else figures(args.out)
    result = measure(range(args.seeds))
    reference = args.out / "reference"
    reference.mkdir(parents=True, exist_ok=True)
    path = reference / "pixel-change.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for written in [*paths, path]:
        print(written)
    return 0


if __name__ == "__main__":
    sys.exit(main())
