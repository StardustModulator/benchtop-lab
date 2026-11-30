# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Where can the SO-101 reach? A voxel map of the tool-centre point's workspace, and reachable IK targets.

`reachability_map` draws joint configurations uniformly inside the limits from a seeded generator, runs the
batched forward kinematics of a `KinematicChain` and counts tool-centre points per voxel. Points below
`min_height` (the table top is `z = 0`) are dropped, since the gripper cannot go there; no other collision is
checked, so a voxel counts as reachable when *some* configuration puts the tool there, perhaps with the
forearm through the table. Use it to place task objects and IK targets inside the workspace.

`sample_reachable_targets` draws configurations whose tool-centre point lies above `min_height` and returns
their forward kinematics: targets that are reachable by construction, for IK tests and graders.

Run it as a tool (the command lives in `benchtop_sim.reachability_cli`):

```bash
uv run python -m benchtop_sim.reachability --samples 200000 --voxel-size 0.01 --out workspace.npz
```

Examples:
    >>> from benchtop_sim.kinematics import so101_chain
    >>> workspace = reachability_map(so101_chain(), samples=20_000, voxel_size=0.02, seed=0)
    >>> bool(workspace.contains([[0.25, 0.0, 0.10]])[0]), bool(workspace.contains([[1.0, 0.0, 0.10]])[0])
    (True, False)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from benchtop_sim.geometry import FloatArray
    from benchtop_sim.kinematics import KinematicChain

__all__ = [
    "MAX_CELLS",
    "VOXEL_SIZE_RANGE",
    "ReachabilityMap",
    "ReachableTargets",
    "reachability_map",
    "sample_reachable_targets",
    "voxelise",
]

IntArray = npt.NDArray[np.int64]

_BATCH: Final[int] = 20_000
_MAX_DRAWS: Final[int] = 200  # batches sample_reachable_targets may draw before it gives up
_MAX_EMPTY_DRAWS: Final[int] = 5  # ... or this many batches without a single kept configuration
MAX_CELLS: Final[int] = 50_000_000
"""Largest voxel grid `voxelise` builds (about 800 MB at peak while counting)."""
VOXEL_SIZE_RANGE: Final[tuple[float, float]] = (0.001, 0.1)
"""Smallest and largest voxel edge `reachability_map` accepts, metres."""

_FORMAT_VERSION: Final[int] = 1


@dataclass(frozen=True, slots=True, eq=False)
class ReachabilityMap:
    """Counts of sampled tool-centre points on a regular voxel grid (world frame).

    Attributes:
        origin: World position of the lower corner of voxel `(0, 0, 0)`, metres.
        voxel_size: Edge length of a voxel, metres.
        counts: Samples per voxel, shape `(nx, ny, nz)`.
        base: World position of the arm's base frame, metres (horizontal reach is measured from it).
        samples: Configurations drawn.
        kept: Configurations whose tool-centre point was at or above `min_height`.
        seed: Seed of the generator the configurations came from.
        min_height: Lowest tool-centre-point height kept, metres.
    """

    origin: FloatArray
    voxel_size: float
    counts: IntArray
    base: FloatArray
    samples: int
    kept: int
    seed: int
    min_height: float

    @property
    def occupied(self) -> npt.NDArray[np.bool_]:
        """Boolean grid: `True` where at least one sample landed."""
        return np.asarray(self.counts > 0)

    @property
    def volume(self) -> float:
        """Volume of the reachable voxels, cubic metres."""
        return float(np.count_nonzero(self.counts)) * self.voxel_size**3

    def bounds(self) -> tuple[FloatArray, FloatArray]:
        """Return the lower and upper world corners of the box around every reachable voxel.

        Raises:
            ValueError: If no voxel is reachable.
        """
        cells = np.argwhere(self.counts > 0)
        if cells.size == 0:
            raise ValueError("The map is empty: no sampled tool position was above `min_height`.")
        lower = self.origin + cells.min(axis=0) * self.voxel_size
        upper = self.origin + (cells.max(axis=0) + 1) * self.voxel_size
        return lower, upper

    def contains(self, points: npt.ArrayLike) -> npt.NDArray[np.bool_]:
        """Return, for each point, whether its voxel is reachable.

        Args:
            points: World positions in metres, shape `(n, 3)`.

        Returns:
            Shape `(n,)`; points outside the grid are not reachable.
        """
        array = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        cells = np.floor((array - self.origin) / self.voxel_size).astype(np.int64)
        inside = np.all((cells >= 0) & (cells < np.array(self.counts.shape)), axis=1)
        result = np.zeros(len(array), dtype=bool)
        valid = cells[inside]
        result[inside] = self.counts[valid[:, 0], valid[:, 1], valid[:, 2]] > 0
        return result

    def horizontal_reach(self, height: float) -> tuple[float, float] | None:
        """Return the nearest and farthest horizontal distance from the base reachable at a height.

        Distances are measured to voxel centres in the layer that contains `height`.

        Args:
            height: World `z` in metres.

        Returns:
            `(nearest, farthest)` in metres, or `None` if nothing is reachable at that height.
        """
        layer = math.floor((height - self.origin[2]) / self.voxel_size)
        if not 0 <= layer < self.counts.shape[2]:
            return None
        cells = np.argwhere(self.counts[:, :, layer] > 0)
        if cells.size == 0:
            return None
        centres = self.origin[:2] + (cells + 0.5) * self.voxel_size
        distance = np.linalg.norm(centres - self.base[:2], axis=1)
        return float(distance.min()), float(distance.max())

    def save(self, path: str | Path) -> Path:
        """Write the map to a compressed `.npz` file.

        Args:
            path: Destination file; its directory must exist.

        Returns:
            The path written.
        """
        target = Path(path)
        with target.open("wb") as handle:
            np.savez_compressed(
                handle,
                format_version=np.int64(_FORMAT_VERSION),
                origin=self.origin,
                voxel_size=np.float64(self.voxel_size),
                counts=self.counts,
                base=self.base,
                samples=np.int64(self.samples),
                kept=np.int64(self.kept),
                seed=np.int64(self.seed),
                min_height=np.float64(self.min_height),
            )
        return target

    @classmethod
    def load(cls, path: str | Path) -> ReachabilityMap:
        """Read a map written by `save`.

        Args:
            path: A `.npz` file written by `ReachabilityMap.save`.

        Returns:
            The map.

        Raises:
            ValueError: If the file is not a valid reachability map of a supported version.
        """
        hint = f"Regenerate it with `python -m benchtop_sim.reachability --out {path}`."
        with np.load(Path(path), allow_pickle=False) as data:
            try:
                version = int(data["format_version"]) if "format_version" in data else None
            except (TypeError, ValueError):
                version = None
            if version != _FORMAT_VERSION:
                raise ValueError(
                    f"{path} is not a reachability map this version can read (format {version}, expected "
                    f"{_FORMAT_VERSION}). {hint}"
                )
            try:
                workspace = cls(
                    origin=np.array(data["origin"], dtype=np.float64),
                    voxel_size=float(data["voxel_size"]),
                    counts=np.array(data["counts"], dtype=np.int64),
                    base=np.array(data["base"], dtype=np.float64),
                    samples=int(data["samples"]),
                    kept=int(data["kept"]),
                    seed=int(data["seed"]),
                    min_height=float(data["min_height"]),
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path} is a damaged reachability map ({error}). {hint}") from error
        problems = []
        if workspace.origin.shape != (3,) or workspace.base.shape != (3,):
            problems.append("`origin` and `base` must be 3-vectors")
        if workspace.counts.ndim != 3 or np.any(workspace.counts < 0):  # noqa: PLR2004 - a 3-D grid
            problems.append("`counts` must be a 3-D grid of non-negative counts")
        if not (math.isfinite(workspace.voxel_size) and workspace.voxel_size > 0.0):
            problems.append("`voxel_size` must be positive")
        if not 0 <= workspace.kept <= workspace.samples or workspace.samples < 1:
            problems.append("`samples` must be at least 1 and `kept` between 0 and `samples`")
        if problems:
            raise ValueError(f"{path} is a damaged reachability map: {'; '.join(problems)}. {hint}")
        return workspace


def _check_positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"`{name}` must be a positive number, got {value!r}.")


def _check_voxel_size(voxel_size: float) -> None:
    if not (math.isfinite(voxel_size) and VOXEL_SIZE_RANGE[0] <= voxel_size <= VOXEL_SIZE_RANGE[1]):
        raise ValueError(
            f"`voxel_size` must be between {VOXEL_SIZE_RANGE[0]} and {VOXEL_SIZE_RANGE[1]} m, got "
            f"{voxel_size!r}; 0.01 (1 cm) is a good default."
        )


def voxelise(points: FloatArray, voxel_size: float) -> tuple[FloatArray, IntArray]:
    """Count points per voxel on the smallest grid aligned to multiples of `voxel_size` that holds them all.

    Args:
        points: Shape `(n, 3)` with `n >= 1`, metres.
        voxel_size: Voxel edge, metres (positive).

    Returns:
        The grid origin (lower corner of voxel `(0, 0, 0)`) and the counts, shape `(nx, ny, nz)`.

    Raises:
        ValueError: If the grid would have more than `MAX_CELLS` voxels.
    """
    origin = np.floor(points.min(axis=0) / voxel_size) * voxel_size
    # Rounding can put `origin` a hair above the lowest point; that point still belongs in cell 0.
    cells = np.clip(np.floor((points - origin) / voxel_size).astype(np.int64), 0, None)
    shape = tuple(int(n) for n in cells.max(axis=0) + 1)
    if math.prod(shape) > MAX_CELLS:
        raise ValueError(
            f"A {voxel_size} m voxel grid over these points would have {math.prod(shape):,} cells "
            f"(more than {MAX_CELLS:,}). Use a larger `voxel_size`."
        )
    counts = np.bincount(np.ravel_multi_index(cells.T, shape), minlength=math.prod(shape)).reshape(shape)
    return origin, counts.astype(np.int64, copy=False)


def reachability_map(
    chain: KinematicChain,
    *,
    samples: int = 200_000,
    voxel_size: float = 0.01,
    seed: int = 0,
    min_height: float = 0.0,
) -> ReachabilityMap:
    """Sample the chain's workspace into a voxel map.

    Args:
        chain: The arm chain, for example `so101_chain(env_model)`.
        samples: Configurations to draw uniformly inside the joint limits.
        voxel_size: Voxel edge length, metres.
        seed: Seed of the configuration generator; the same seed gives the same map.
        min_height: Tool positions below this world height (the table top is 0) are dropped.

    Returns:
        The map. Its grid just covers the kept tool positions.

    Raises:
        ValueError: If `samples` is not positive, `voxel_size` is outside `VOXEL_SIZE_RANGE`, `min_height` is
            not finite, or no sampled tool position is at or above `min_height`.
    """
    _check_positive("samples", samples)
    _check_voxel_size(voxel_size)
    if not math.isfinite(min_height):
        raise ValueError(f"`min_height` must be a finite height in metres, got {min_height!r}.")
    rng = np.random.default_rng(seed)
    chunks: list[FloatArray] = []
    for start in range(0, samples, _BATCH):
        positions, _ = chain.fk_batch(chain.random_configurations(rng, min(_BATCH, samples - start)))
        chunks.append(positions[positions[:, 2] >= min_height])
    points = np.concatenate(chunks)
    if len(points) == 0:
        raise ValueError(
            f"No sampled tool position is at or above min_height={min_height} m; the arm cannot reach that "
            "high. Lower `min_height`."
        )
    origin, counts = voxelise(points, voxel_size)
    return ReachabilityMap(
        origin=origin,
        voxel_size=float(voxel_size),
        counts=counts,
        base=chain.base_position.copy(),
        samples=int(samples),
        kept=len(points),
        seed=int(seed),
        min_height=float(min_height),
    )


@dataclass(frozen=True, slots=True, eq=False)
class ReachableTargets:
    """Configurations and the tool poses they produce: IK targets that are reachable by construction.

    Attributes:
        q: Joint angles in radians, shape `(n, dof)`.
        positions: Tool-centre-point positions, metres, shape `(n, 3)`.
        rotations: Tool rotation matrices, shape `(n, 3, 3)`.
    """

    q: FloatArray
    positions: FloatArray
    rotations: FloatArray

    def __len__(self) -> int:
        return len(self.q)


def sample_reachable_targets(
    chain: KinematicChain, count: int, rng: np.random.Generator, *, min_height: float = 0.0
) -> ReachableTargets:
    """Draw `count` configurations whose tool-centre point is at or above `min_height`, with their poses.

    Args:
        chain: The arm chain.
        count: Number of targets.
        rng: Generator to draw from (derive it from an explicit seed).
        min_height: Lowest allowed tool height, metres (the table top is 0).

    Returns:
        The targets, in the order drawn.

    Raises:
        ValueError: If `count` is negative, or almost no configuration reaches `min_height`.
    """
    if count < 0:
        raise ValueError(f"`count` must be zero or more, got {count}.")
    kept_q: list[FloatArray] = []
    total = 0
    for draw in range(_MAX_DRAWS):
        if total >= count or (total == 0 and draw >= _MAX_EMPTY_DRAWS):
            break
        q = chain.random_configurations(rng, _BATCH)
        positions, _ = chain.fk_batch(q)
        keep = q[positions[:, 2] >= min_height][: count - total]
        kept_q.append(keep)
        total += len(keep)
    if total < count:
        raise ValueError(
            f"Only {total} of {count} sampled tool positions were at or above min_height={min_height} m. "
            "Lower `min_height`."
        )
    q = np.concatenate(kept_q) if kept_q else np.zeros((0, chain.dof))
    positions, rotations = chain.fk_batch(q)
    return ReachableTargets(q=q, positions=positions, rotations=rotations)


if (
    __name__ == "__main__"
):  # pragma: no cover - `python -m benchtop_sim.reachability` runs the command-line tool
    from benchtop_sim.reachability_cli import main

    raise SystemExit(main())
