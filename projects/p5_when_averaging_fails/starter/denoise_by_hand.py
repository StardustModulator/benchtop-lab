# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P5 chapter 4: denoising by hand, on one number per demonstration.

Each demonstration is reduced to the one number that matters at the wall: how far to the side the cube
passes it, about -1 on the left route and +1 on the right (with a little jitter); anything between -0.5
and +0.5 drives into the wall. The program answers chapter 4's question three ways: the answer a policy
trained by squared error gives, a denoiser that cleans the noise up in one step, and the same denoiser in
ten small steps. Run it from the project folder:

    uv run python starter/denoise_by_hand.py
    uv run python starter/denoise_by_hand.py --steps 1 --samples 20      # try your own settings

Fill in the four TODOs in order; each is one to five lines of numpy. Until a TODO is done the program stops
there and prints its hint. `uv run pytest tests/test_p5_starter.py -q` checks your answers' behaviour.

The denoiser here is the *ideal* one for these demonstrations: given a noisy number, it returns the average
of the demonstrations weighted by how likely each was to produce that noisy number. Diffusion Policy's
network learns to approximate that same average from data, for whole action sequences and with the
observation as input; here it is computed exactly, so nothing is trained.
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

NUM_TRAIN_TIMESTEPS = 100
"""Noise levels in training: LeRobot 0.7's Diffusion Policy default (chapter 4)."""
WALL = 0.5
"""A sample with |a| < WALL passes through the wall."""
JITTER = 0.1
"""The spread of each route's demonstrations."""


def demonstrations(rng: np.random.Generator, count: int) -> Array:
    """`count` demonstrations: a fair coin picks the route (-1 left, +1 right), plus a little jitter."""
    route = np.where(rng.integers(0, 2, size=count) == 0, -1.0, 1.0)
    return route + rng.normal(0.0, JITTER, size=count)


def alpha_bars(num_train_timesteps: int = NUM_TRAIN_TIMESTEPS) -> Array:
    """How much of the clean signal is left at each noise level: LeRobot's `squaredcos_cap_v2` schedule."""

    def kept(t: float) -> float:
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = [
        min(1 - kept((i + 1) / num_train_timesteps) / kept(i / num_train_timesteps), 0.999)
        for i in range(num_train_timesteps)
    ]
    kept_fraction: Array = np.cumprod(1.0 - np.array(betas, dtype=np.float64), dtype=np.float64)
    return kept_fraction


# TODO 1 ---------------------------------------------------------------------------------------------------
def regression_answer(demos: Array) -> float:
    """The single action that minimises the mean squared error to every demonstration (chapter 2)."""
    raise NotImplementedError(
        "TODO 1 (regression_answer): which single number has the smallest mean squared error to all the "
        "demonstrations? Chapter 2 derived it; numpy has a one-word function for it."
    )


# TODO 2 ---------------------------------------------------------------------------------------------------
def add_noise(clean: Array, alpha_bar: float, noise: Array) -> Array:
    """Training's noising: sqrt(alpha_bar) of the clean value plus sqrt(1 - alpha_bar) of the noise."""
    raise NotImplementedError(
        "TODO 2 (add_noise): scale `clean` by sqrt(alpha_bar) and `noise` by sqrt(1 - alpha_bar), then add "
        "them (math.sqrt works on the float; numpy broadcasts it over the arrays)."
    )


# TODO 3 ---------------------------------------------------------------------------------------------------
def ideal_denoiser(noisy: Array, alpha_bar: float, demos: Array) -> Array:
    """For each noisy value, the average of the demonstrations that could have produced it.

    Demonstration i produces noisy value x with a likelihood proportional to
    exp(-(x - sqrt(alpha_bar) * d_i)^2 / (2 * (1 - alpha_bar))). The weights are those likelihoods,
    normalised to sum to one for each noisy value.
    """
    raise NotImplementedError(
        "TODO 3 (ideal_denoiser): build a (noisy, demos) table of logits with noisy[:, None] and "
        "demos[None, :], subtract each row's max before np.exp so nothing overflows, divide each row by its "
        "sum, then return weights @ demos."
    )


# TODO 4 ---------------------------------------------------------------------------------------------------
def ddim_step(noisy: Array, clean_guess: Array, alpha_bar: float, alpha_bar_next: float) -> Array:
    """One DDIM step: re-noise the clean guess to the next, weaker level with the noise it implies."""
    raise NotImplementedError(
        "TODO 4 (ddim_step): first undo add_noise to find the noise the guess implies: "
        "(noisy - sqrt(alpha_bar) * clean_guess) / sqrt(1 - alpha_bar). Then call add_noise on the clean "
        "guess with that noise at alpha_bar_next."
    )


def sample(rng: np.random.Generator, demos: Array, *, samples: int, steps: int) -> Array:
    """Draw `samples` actions by denoising pure noise in `steps` DDIM steps, strongest noise first."""
    schedule = alpha_bars()
    levels = [NUM_TRAIN_TIMESTEPS - 1 - (i * NUM_TRAIN_TIMESTEPS) // steps for i in range(steps)]
    x = rng.normal(0.0, 1.0, size=samples)
    for i, level in enumerate(levels):
        alpha_bar = float(schedule[level])
        alpha_bar_next = float(schedule[levels[i + 1]]) if i + 1 < steps else 1.0
        x = ddim_step(x, ideal_denoiser(x, alpha_bar, demos), alpha_bar, alpha_bar_next)
    return x


def shares(actions: Array) -> tuple[float, float, float]:
    """The shares of `actions` on the left route, on the right route and in the wall."""
    left = float(np.mean(actions <= -WALL))
    right = float(np.mean(actions >= WALL))
    return left, right, 1.0 - left - right


def report(*, seed: int, demos_count: int, samples: int, steps: int) -> str:
    """Chapter 4's three answers as text."""
    rng = np.random.default_rng(seed)
    demos = demonstrations(rng, demos_count)
    left = int(np.sum(demos < 0))
    answer = regression_answer(demos)
    where = "in the wall" if abs(answer) < WALL else "on a route"
    lines = [
        f"Denoising by hand: {demos_count} demonstrations, {left} left (about -1), "
        f"{demos_count - left} right (about +1); the wall is -{WALL:g} < a < {WALL:g}",
        f"  regression (squared error)  one answer: {answer:+.2f}, {where}",
    ]
    for count in sorted({1, steps}):
        drawn = sample(rng, demos, samples=samples, steps=count)
        share_left, share_right, share_wall = shares(drawn)
        label = f"denoise in {count} step{'s' if count > 1 else ''}"
        lines.append(
            f"  {label:<27} {samples} samples: left {share_left:6.1%}  right {share_right:6.1%}  "
            f"wall {share_wall:6.1%}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print the report; a TODO left undone says which one and how to start it."""
    parser = argparse.ArgumentParser(description="P5 chapter 4: denoising by hand, on one number.")
    parser.add_argument("--seed", type=int, default=0, help="seed of every random draw (default 0)")
    parser.add_argument("--demos", type=int, default=200, help="demonstrations (default 200)")
    parser.add_argument("--samples", type=int, default=1000, help="actions to draw (default 1000)")
    parser.add_argument("--steps", type=int, default=10, help="denoising steps (default 10, at most 100)")
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= NUM_TRAIN_TIMESTEPS or args.demos < 1 or args.samples < 1:
        parser.error(f"--steps must be 1 to {NUM_TRAIN_TIMESTEPS}, and --demos and --samples at least 1")
    try:
        print(report(seed=args.seed, demos_count=args.demos, samples=args.samples, steps=args.steps))
    except NotImplementedError as todo:
        print(f"Not finished yet. {todo}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
