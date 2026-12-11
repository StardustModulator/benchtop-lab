# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Build, check and run the GPU notebooks in `notebooks/` (S39, ADR-050).

    uv run python tools/notebooks.py build                    # notebooks/src/*.py -> notebooks/*.ipynb
    uv run python tools/notebooks.py check                    # the committed notebooks equal their sources
    BENCHTOP_DRY_RUN=1 uv run python tools/notebooks.py run p4_act_vision   # execute top to bottom

A notebook's source is its header (`notebooks/src/<name>.py`) followed by the shared body
(`notebooks/src/_body.py`) and, for a notebook with sections of its own after the body, its
`notebooks/src/<name>_after.py` (P5's comparison training, ADR-059), all in the "percent" format: `# %%`
starts a code cell, `# %% [markdown]` a Markdown cell whose lines are comments. Sources are plain Python, so
ruff lints them and diffs stay readable; the `.ipynb` files are generated, carry no outputs, and are what
Kaggle and Colab open.

`run` executes the code cells in order in one namespace, as a kernel would, in a fresh interpreter. Notebook
cells use no IPython syntax (no `!` or `%` lines, checked here), so this is the notebook's own behaviour.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

REPO: Final = Path(__file__).resolve().parent.parent
NOTEBOOKS: Final = REPO / "notebooks"
SOURCES: Final = NOTEBOOKS / "src"
BODY: Final = SOURCES / "_body.py"
NAMES: Final = ("p4_act_vision", "p5_diffusion", "p6_smolvla")
_MARKDOWN: Final = "# %% [markdown]"
_CODE: Final = "# %%"


@dataclass(frozen=True)
class Cell:
    """One notebook cell: its kind and its source text (no trailing newline)."""

    kind: Literal["code", "markdown"]
    text: str


def parse_cells(source: str) -> list[Cell]:
    """Split a percent-format source into cells; lines before the first marker (the file header) are dropped.

    Raises:
        ValueError: On a Markdown line that is not a comment, or IPython syntax in a code cell.
    """
    cells: list[Cell] = []
    kind: Literal["code", "markdown"] | None = None
    lines: list[str] = []

    def close() -> None:
        if kind is None:
            return
        while lines and not lines[-1].strip():
            lines.pop()
        if kind == "markdown":
            for line in lines:
                if line and not line.startswith("#"):
                    raise ValueError(f"Markdown cell line is not a comment: {line!r}")
            text = "\n".join(line[2:] if line.startswith("# ") else line[1:] for line in lines)
        else:
            for line in lines:
                if line.lstrip().startswith(("!", "%")):
                    raise ValueError(f"IPython syntax in a code cell (use subprocess or Python): {line!r}")
            text = "\n".join(lines)
        cells.append(Cell(kind, text))

    for line in source.splitlines():
        if line.strip() in {_MARKDOWN, _CODE}:
            close()
            kind, lines = ("markdown" if line.strip() == _MARKDOWN else "code"), []
        elif kind is not None and (lines or line.strip()):
            lines.append(line)
    close()
    return cells


def notebook_cells(name: str) -> list[Cell]:
    """The cells of notebook `name`: its header's, the shared body's, then its `<name>_after.py`'s, if any."""
    header = (SOURCES / f"{name}.py").read_text(encoding="utf-8")
    after = SOURCES / f"{name}_after.py"
    tail = parse_cells(after.read_text(encoding="utf-8")) if after.is_file() else []
    return parse_cells(header) + parse_cells(BODY.read_text(encoding="utf-8")) + tail


def to_notebook(cells: list[Cell], name: str) -> dict[str, Any]:
    """An nbformat 4.5 notebook of `cells`, without outputs, with stable cell ids.

    The metadata asks Colab for a T4 GPU; Kaggle takes its accelerator and Internet settings from the
    session's Settings panel (the notebook's first cell says so).
    """

    def source(text: str) -> list[str]:
        parts = text.split("\n")
        return [line + "\n" for line in parts[:-1]] + [parts[-1]]

    def cell(index: int, item: Cell) -> dict[str, Any]:
        base: dict[str, Any] = {
            "cell_type": item.kind,
            "id": f"{name.replace('_', '-')}-{index:02d}",
            "metadata": {},
            "source": source(item.text),
        }
        if item.kind == "code":
            base |= {"execution_count": None, "outputs": []}
        return base

    return {
        "cells": [cell(index, item) for index, item in enumerate(cells)],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "name": f"{name}.ipynb", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(name: str) -> str:
    """Notebook `name` as the exact text committed to `notebooks/<name>.ipynb`."""
    return json.dumps(to_notebook(notebook_cells(name), name), indent=1, ensure_ascii=False) + "\n"


def build() -> list[Path]:
    """Write every notebook from its sources; returns the files written."""
    written = []
    for name in NAMES:
        path = NOTEBOOKS / f"{name}.ipynb"
        path.write_text(render(name), encoding="utf-8")
        written.append(path)
    return written


def stale() -> list[str]:
    """Notebooks whose committed `.ipynb` differs from their sources."""
    out = []
    for name in NAMES:
        path = NOTEBOOKS / f"{name}.ipynb"
        if not path.is_file() or path.read_text(encoding="utf-8") != render(name):
            out.append(name)
    return out


_RUNNER: Final = """
import json, sys, time
cells = json.load(open(sys.argv[1], encoding="utf-8"))["cells"]
namespace = {"__name__": "__main__"}
for index, cell in enumerate(cells):
    if cell["cell_type"] != "code":
        continue
    started = time.monotonic()
    print(f"[notebook] cell {index} starts", file=sys.stderr, flush=True)
    exec(compile("".join(cell["source"]), f"<cell {index}>", "exec"), namespace)
    print(f"[notebook] cell {index} done in {time.monotonic() - started:.1f} s", file=sys.stderr, flush=True)
print("[notebook] every cell ran", file=sys.stderr, flush=True)
"""


def run(
    name: str, *, cwd: Path, env: dict[str, str] | None = None, timeout: float = 3600.0
) -> subprocess.CompletedProcess[str]:
    """Execute notebook `name`'s committed `.ipynb` top to bottom in a fresh interpreter in `cwd`.

    Returns:
        The finished process (stdout and stderr captured as text).
    """
    path = NOTEBOOKS / f"{name}.ipynb"
    return subprocess.run(
        [sys.executable, "-c", _RUNNER, str(path)],
        cwd=cwd,
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="write notebooks/*.ipynb from notebooks/src")
    commands.add_parser("check", help="fail when a notebook differs from its sources")
    runner = commands.add_parser(
        "run", help="execute a notebook top to bottom (set BENCHTOP_DRY_RUN=1 on a CPU)"
    )
    runner.add_argument("name", choices=NAMES)
    args = parser.parse_args(argv)
    if args.command == "build":
        for path in build():
            print(f"wrote {path.relative_to(REPO)}")
        return 0
    if args.command == "check":
        names = stale()
        for name in names:
            print(
                f"notebooks/{name}.ipynb is out of date: uv run python tools/notebooks.py build",
                file=sys.stderr,
            )
        return 1 if names else 0
    done = subprocess.run([sys.executable, "-c", _RUNNER, str(NOTEBOOKS / f"{args.name}.ipynb")], check=False)
    return done.returncode


if __name__ == "__main__":
    raise SystemExit(main())
