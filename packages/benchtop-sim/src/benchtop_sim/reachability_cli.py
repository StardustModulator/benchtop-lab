# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The `python -m benchtop_sim.reachability` command: print a workspace summary and optionally save the map.

Output is plain text (no colour, no spinner, at most 72 columns), so it reads the same in any terminal, under
`NO_COLOR` and in a log file. It uses a typographic minus and `≥` when the output encoding has them and ASCII
otherwise. Invalid arguments exit with status 2, a usage line and a message that names the flag to change.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

import numpy as np

from benchtop_sim.kinematics import so101_chain
from benchtop_sim.reachability import ReachabilityMap, reachability_map

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["main", "summary"]

_SUMMARY_HEIGHTS: Final[tuple[float, ...]] = (0.0, 0.05, 0.10, 0.20, 0.30)


def _metres(value: float, *, ascii_only: bool = False) -> str:
    text = f"{value:.3f}"
    if text == "-0.000":
        return "0.000"
    return text if ascii_only else text.replace("-", "\N{MINUS SIGN}")


def summary(workspace: ReachabilityMap, site: str, *, ascii_only: bool = False) -> list[str]:
    """Return the plain-text summary the command prints, one line per item (no colour, at most 72 columns).

    Args:
        workspace: The map to describe.
        site: Name of the tool site, for the heading.
        ascii_only: Use `-` and `>=` instead of the typographic minus and `≥` (for terminals and files whose
            encoding lacks them).

    Returns:
        The lines, without trailing newlines.
    """

    def metres(value: float) -> str:
        return _metres(value, ascii_only=ascii_only)

    at_least = ">=" if ascii_only else "\N{GREATER-THAN OR EQUAL TO}"
    lower, upper = workspace.bounds()
    kept_share = 100.0 * workspace.kept / workspace.samples
    rows = [
        (
            "Configurations sampled",
            f"{workspace.samples:,}",
            f"uniform in joint limits, seed {workspace.seed}",
        ),
        (
            "Tool above min height",
            f"{workspace.kept:,}",
            f"{kept_share:.1f} %, z {at_least} {metres(workspace.min_height)} m",
        ),
        ("Voxel size", f"{workspace.voxel_size * 1000:g}", "mm"),
        ("Reachable voxels", f"{np.count_nonzero(workspace.counts):,}", ""),
        ("Reachable volume", f"{workspace.volume * 1000:.1f}", "litres"),
    ]
    lines = [f"Workspace of the tool-centre point ({site})", ""]
    lines += [f"  {label:<24}{value:>10}  {note}".rstrip() for label, value, note in rows]
    lines += ["", "  Extent (world frame, metres)"]
    for axis, low, high in zip("xyz", lower, upper, strict=True):
        lines.append(f"    {axis}  {metres(low):>7} to {metres(high):>7}")
    lines += ["", "  Horizontal reach from the base, by height (metres)", "    height  nearest  farthest"]
    for height in _SUMMARY_HEIGHTS:
        reach = workspace.horizontal_reach(height)
        if reach is None:
            lines.append(f"    {metres(height):>6}  {'none':>7}  {'none':>8}")
        else:
            lines.append(f"    {metres(height):>6}  {metres(reach[0]):>7}  {metres(reach[1]):>8}")
    return lines


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchtop_sim.reachability",
        description="Map where the SO-101 tool-centre point can reach in the default scene.",
    )
    parser.add_argument(
        "--samples", type=int, default=200_000, help="configurations to sample (default 200000)"
    )
    parser.add_argument("--voxel-size", type=float, default=0.01, help="voxel edge in metres (default 0.01)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the configuration sampler (default 0)")
    parser.add_argument(
        "--min-height",
        type=float,
        default=0.0,
        help="drop tool positions below this height in metres (default 0)",
    )
    parser.add_argument("--out", type=Path, default=None, help="write the map to this .npz file")
    return parser


_FLAGS: Final[dict[str, str]] = {
    "samples": "--samples",
    "voxel_size": "--voxel-size",
    "min_height": "--min-height",
}
_TYPOGRAPHY: Final[str] = "\N{MINUS SIGN}\N{GREATER-THAN OR EQUAL TO}"


def _usage_error(parser: argparse.ArgumentParser, message: str) -> int:
    parser.print_usage(sys.stderr)
    print(f"{parser.prog}: error: {message}", file=sys.stderr)
    return 2


def _can_encode(stream: TextIO, text: str) -> bool:
    try:
        text.encode(stream.encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """Run the reachability tool: print a summary and optionally save the map.

    Args:
        argv: Command-line arguments without the program name; `None` reads `sys.argv`.

    Returns:
        The process exit code: 0 on success, 2 for invalid arguments.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.out is not None and args.out.is_dir():
        return _usage_error(
            parser, f"--out {args.out} is a directory; give a file name such as {args.out / 'map.npz'}."
        )
    if args.out is not None and not args.out.parent.is_dir():
        return _usage_error(
            parser,
            f"the directory of --out, {args.out.parent}, does not exist; create it with "
            f"`mkdir -p {shlex.quote(str(args.out.parent))}` or choose another path.",
        )
    chain = so101_chain()
    try:
        workspace = reachability_map(
            chain,
            samples=args.samples,
            voxel_size=args.voxel_size,
            seed=args.seed,
            min_height=args.min_height,
        )
    except ValueError as error:
        message = str(error)
        for name, flag in _FLAGS.items():
            message = message.replace(f"`{name}`", f"`{flag}`")
        return _usage_error(parser, message)
    print("\n".join(summary(workspace, chain.site, ascii_only=not _can_encode(sys.stdout, _TYPOGRAPHY))))
    if args.out is not None:
        path = workspace.save(args.out)
        print(f"\nSaved the map to {path}; load it with ReachabilityMap.load({str(path)!r}).")
    return 0
