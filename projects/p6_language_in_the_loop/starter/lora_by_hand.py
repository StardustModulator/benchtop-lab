# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P6 chapter 4: a LoRA adapter by hand, on one layer.

A "pretrained" layer computes y = W x with a frozen W of 256 × 192 weights. The task you fine-tune it for
needs W to change by a matrix ΔW whose rank is 8: it moves the layer's outputs in 8 directions, some a lot,
some a little. A LoRA adapter of rank r learns that change as (alpha / r) · B A, with W frozen. The program
trains adapters of rank 1, 2, 4, 8 and 16 and prints, for each, the weights it trains, how much of ΔW is
still missing before and after training, and the least any rank-r adapter could leave missing.
Run it from the project folder:

    uv run python starter/lora_by_hand.py
    uv run python starter/lora_by_hand.py --ranks 3 6 --steps 500     # try your own settings

Fill in the four TODOs in order; each is one to three lines of numpy. Until a TODO is done the program stops
there and prints its hint. To check your functions, run from the project folder:

    P6_CHECK=starter uv run pytest tests/test_p6_lora.py -q

Training here is plain gradient descent, written out by hand in `train_adapter` (no autograd), on the same
kind of objective `lerobot-train` minimises through a whole network: the squared error of the layer's
outputs. One layer is small enough to see everything.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

D_OUT = 256
"""Rows of W: the layer's output size."""
K_IN = 192
"""Columns of W: the layer's input size."""
SAMPLES = 64
"""Inputs on which the merged matrix is checked against the adapter."""
CHANGE = (3.0, 2.0, 1.2, 0.8, 0.5, 0.3, 0.2, 0.1)
"""The singular values of ΔW, the change the task needs: its rank is their count, 8."""
RANKS = (1, 2, 4, 8, 16)
STEPS = 5000
LEARNING_RATE = 0.2
SEED = 0
MAX_STEPS = 100_000
SAME = 1e-9
"""Outputs closer than this count as the same."""


# TODO 1 ---------------------------------------------------------------------------------------------------
def lora_parameters(d: int, k: int, r: int) -> int:
    """The weights a rank-`r` LoRA adapter trains for a `d` × `k` matrix (B is d × r, A is r × k)."""
    raise NotImplementedError(
        "TODO 1 (lora_parameters): B has d rows and r columns, A has r rows and k columns. "
        "Count their entries; chapter 4's table shows 1,000 × 1,000 at r = 16 gives 32,000."
    )


# TODO 2 ---------------------------------------------------------------------------------------------------
def init_adapter(rng: np.random.Generator, d: int, k: int, r: int) -> tuple[Array, Array]:
    """A fresh adapter `(A, B)`: A small and random (normal, standard deviation 1 / sqrt(k)), B all zeros."""
    raise NotImplementedError(
        "TODO 2 (init_adapter): the docstring gives the shapes and A's spread; draw A from rng. For B, ask: "
        "what must B A be at step 0 for the adapted layer to be exactly the pretrained one?"
    )


# TODO 3 ---------------------------------------------------------------------------------------------------
def merge(w: Array, a: Array, b: Array, alpha: float) -> Array:
    """One matrix that computes the adapted layer: W + (alpha / r) · B A. W itself is left unchanged."""
    raise NotImplementedError(
        "TODO 3 (merge): return a new matrix, W plus (alpha / r) times B A, with r = A's number of rows. "
        "Do not change w in place (no +=): the frozen layer must stay as it was."
    )


# TODO 4 ---------------------------------------------------------------------------------------------------
def adapted(w: Array, a: Array, b: Array, x: Array, alpha: float) -> Array:
    """The adapted layer's outputs for inputs `x` (one per column): W x + (alpha / r) · B A x."""
    raise NotImplementedError(
        "TODO 4 (adapted): the rank r is A's number of rows. Compute W x plus (alpha / r) times B (A x); "
        "multiplying A x first keeps every product thin."
    )


# -----------------------------------------------------------------------------------------------------------
# Given: the layer, the task, training and the best possible adapter. Nothing to fill in below this line.


def orthonormal(rng: np.random.Generator, rows: int, cols: int) -> Array:
    """`cols` random orthonormal columns of length `rows` (cols <= rows)."""
    q, r = np.linalg.qr(rng.normal(size=(rows, cols)))
    signs: Array = np.sign(np.diag(r))
    return q * signs


def make_layer(rng: np.random.Generator, d: int, k: int, change: tuple[float, ...]) -> tuple[Array, Array]:
    """A pretrained `W` and the change `ΔW` the task needs, with singular values `change`."""
    w = rng.normal(0.0, 1.0 / np.sqrt(k), size=(d, k))
    u, v = orthonormal(rng, d, len(change)), orthonormal(rng, k, len(change))
    delta: Array = (u * np.asarray(change)) @ v.T
    return w, delta


def make_inputs(rng: np.random.Generator, k: int, n: int) -> Array:
    """`n` random inputs of size `k`, one per column (normal, standard deviation 1)."""
    return rng.normal(size=(k, n))


def relative_error(learned: Array, delta: Array) -> float:
    """How much of the needed change is still missing: ‖learned − ΔW‖ / ‖ΔW‖ (Frobenius norms)."""
    return float(np.linalg.norm(learned - delta) / np.linalg.norm(delta))


def best_error(delta: Array, r: int) -> float:
    """The smallest relative error any rank-`r` matrix reaches (the Eckart–Young theorem).

    The best rank-r matrix keeps the r largest singular values of ΔW; what is left is the norm of the others.
    """
    s = np.linalg.svd(delta, compute_uv=False)
    return float(np.sqrt(np.sum(s[r:] ** 2)) / np.sqrt(np.sum(s**2)))


def train_adapter(
    delta: Array, a: Array, b: Array, *, alpha: float, steps: int, learning_rate: float
) -> tuple[Array, Array]:
    """Gradient descent that fits the adapter's change (alpha / r) · B A to the needed change ΔW.

    Fine-tuning minimises the mean squared error between the adapted layer's outputs and the outputs the
    task wants, over inputs that point in every direction equally often. For such inputs that error is
    proportional to the squared distance between (alpha / r) · B A and ΔW (W cancels: it is frozen and in
    both), so this descends that distance directly. Only A and B change. Returns the trained `(A, B)`.
    """
    scale = alpha / a.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):  # too large a step diverges; the caller reports it
        for _ in range(steps):
            residual = scale * (b @ a) - delta  # d × k: what the adapter still gets wrong
            grad_a, grad_b = scale * b.T @ residual, scale * residual @ a.T
            a, b = a - learning_rate * grad_a, b - learning_rate * grad_b
            if not np.isfinite(residual).all():
                break
    return a, b


def _check_sizes(ranks: list[int], steps: int) -> None:
    if not ranks or any(not 1 <= r <= min(D_OUT, K_IN) for r in ranks):
        raise SystemExit(
            f"error: every rank must be between 1 and {min(D_OUT, K_IN)}; "
            f"try --ranks {' '.join(map(str, RANKS))}"
        )
    if not 0 <= steps <= MAX_STEPS:
        raise SystemExit(f"error: --steps must be between 0 and {MAX_STEPS}; try --steps {STEPS}")


def main(argv: list[str] | None = None) -> int:
    """Train one adapter per rank and print what each learned."""
    parser = argparse.ArgumentParser(description="P6 chapter 4: LoRA adapters of several ranks, by hand.")
    parser.add_argument("--ranks", type=int, nargs="+", default=list(RANKS), metavar="R")
    parser.add_argument("--steps", type=int, default=STEPS, help=f"gradient steps (default {STEPS})")
    parser.add_argument("--alpha", type=float, default=None, help="the scale alpha (default: alpha = r)")
    parser.add_argument("--seed", type=int, default=SEED, help=f"the random seed (default {SEED})")
    args = parser.parse_args(argv)
    _check_sizes(args.ranks, args.steps)
    try:
        return _report(sorted(set(args.ranks)), args.steps, args.alpha, args.seed)
    except NotImplementedError as todo:
        print(f"Stopped at a TODO. {todo}", file=sys.stderr)
        return 1


def _report(ranks: list[int], steps: int, alpha_arg: float | None, seed: int) -> int:
    rng = np.random.default_rng(seed)
    w, delta = make_layer(rng, D_OUT, K_IN, CHANGE)
    x = make_inputs(rng, K_IN, SAMPLES)
    full = D_OUT * K_IN
    print(
        f"A frozen {D_OUT} × {K_IN} layer ({full:,} weights); the task needs a change of rank {len(CHANGE)}"
    )
    print(f"singular values of the change: {', '.join(f'{s:g}' for s in CHANGE)}")
    print(f"{steps:,} gradient steps, seed {seed}\n")
    print("missing: the share of the change not yet learned, ‖learned − ΔW‖ / ‖ΔW‖ (1 = none of it)\n")
    print(f"{'rank':>4}  {'trained':>9}  {'share':>6}  {'missing before':>14}  {'after':>8}  {'best':>6}")
    worst_merge, compared = 0.0, 0
    for r in ranks:
        trained = lora_parameters(D_OUT, K_IN, r)  # the TODOs run in their order: 1, 2, 3, 4
        alpha = float(r) if alpha_arg is None else alpha_arg
        a, b = init_adapter(np.random.default_rng([seed, r]), D_OUT, K_IN, r)
        start = relative_error(merge(w, a, b, alpha) - w, delta)
        a, b = train_adapter(delta, a, b, alpha=alpha, steps=steps, learning_rate=LEARNING_RATE)
        merged = merge(w, a, b, alpha)
        with np.errstate(over="ignore", invalid="ignore"):
            gap = float(np.max(np.abs(merged @ x - adapted(w, a, b, x, alpha))))
            after = relative_error(merged - w, delta)
        if np.isfinite(after):  # a diverged adapter has nothing to merge
            worst_merge, compared = max(worst_merge, gap), compared + 1
        shown = f"{after:>8.3f}" if np.isfinite(after) else f"{'diverged':>8}"
        print(
            f"{r:>4}  {trained:>9,}  {trained / full:>6.1%}  {start:>14.3f}  {shown}  "
            f"{best_error(delta, r):>6.3f}"
        )
    if compared < len(ranks):
        print("\ndiverged: the steps were too large for this alpha; try a smaller --alpha")
    if compared == 0:
        print("\nevery adapter diverged: nothing to merge")
        return 0
    same = "yes" if worst_merge < SAME else f"no (largest difference {worst_merge:.1e})"
    print(f"\nmerged W + (alpha/r)·B A gives the adapter's outputs on {SAMPLES} random inputs: {same}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
