# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch assets (S69): demo GIFs of the scripted experts and report-card screenshots, with a manifest.

```bash
MUJOCO_GL=egl uv run python tools/launch_assets.py gifs     # the demo GIFs (a few minutes on a CPU)
uv run python tools/launch_assets.py cards                  # report-card screenshots (needs Chrome)
uv run python tools/launch_assets.py check                  # sizes, checksums and sources vs the manifest
```

Everything is written to `docs/launch/assets/` (excluded from the docs site with the rest of `docs/launch/`)
together with `manifest.json`: for every file its size, SHA-256, alt text and where it came from (task, seed,
steps and success of the rendered episode; the `results.json` and its SHA-256 for a report card). Nothing is
invented: the GIFs are the scripted expert run live in the simulator on a training seed, and the report cards
are `benchtop report` re-rendered from a reference run recorded in the repository.

Budgets (`tools/launch_media.py`, ADR-074): each GIF at most 1 MB (the pre-commit large-file guard), each PNG
at most 300 KB (the UI skill's limit), the folder at most 3 MB. A file over budget is an error, never silently
kept. `check` (and `tests/test_launch_assets.py`) also fails when a report card's source `results.json`
changed since the screenshot was taken, which is the cue to rerun `cards`.

Screenshots use Chrome's default profile: on the build machine, headless Chrome 157 hung with a fresh
`--user-data-dir`. Close other Chrome windows first if a screenshot comes out wrong or never arrives.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from PIL import Image

from launch_media import MANIFEST, compose, encode_gif, frame_ms, manifest_problems, sample, sha256

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    Frame = npt.NDArray[np.uint8]

__all__ = [
    "CARDS",
    "DEFAULT_OUT",
    "GIFS",
    "CardSpec",
    "GifSpec",
    "chrome_args",
    "find_chrome",
    "main",
    "screenshot",
]

ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_OUT: Final = ROOT / "docs" / "launch" / "assets"
HOLD_S: Final = 1.0
"""Seconds each episode's last frame is held, so a viewer sees the finished task."""
SCREENSHOT_TIMEOUT_S: Final = 120
CHROME_NAMES: Final = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")


@dataclass(frozen=True)
class GifSpec:
    """One demo GIF: scripted-expert episodes of `tasks`, one after the other, on `seed`."""

    file: str
    tasks: tuple[str, ...]
    cameras: tuple[str, ...]
    seed: int
    stride: int
    colors: int
    alt: str
    image_size: tuple[int, int] = (240, 320)
    fps: int = 30


@dataclass(frozen=True)
class CardSpec:
    """One report-card screenshot: `benchtop report` of `results`, at `width` × `height` CSS px."""

    file: str
    results: str
    rubric: str
    submission: str
    width: int
    height: int
    dark: bool
    alt: str


GIFS: Final = (
    GifSpec(
        file="demo-pick-place.gif",
        tasks=("pick_place",),
        cameras=("front", "wrist"),
        seed=7,
        stride=2,
        colors=96,
        alt=(
            "The simulated SO-101 arm picks up a cube and places it in a box, seen from the front "
            "camera (left) and the wrist camera (right): one scripted-expert episode of pick_place."
        ),
    ),
    GifSpec(
        file="demo-tour.gif",
        tasks=("reach", "pick_place", "sort", "stack"),
        cameras=("front",),
        seed=7,
        stride=3,
        colors=64,
        image_size=(216, 288),
        alt=(
            "Four Benchtop Lab tasks in turn, seen from the front camera: reach, pick_place, "
            "sort (put the named cube of four in the box) and stack, each solved by its scripted expert."
        ),
    ),
)

_P3: Final = "projects/p3_first_policy"
CARDS: Final = (
    CardSpec(
        file="report-card-p3-light.png",
        results=f"{_P3}/reference/results.json",
        rubric="p3_first_policy",
        submission=f"{_P3}/solution",
        width=1280,
        height=1400,
        dark=False,
        alt=(
            "A Benchtop Lab report card, light theme: P3 Your first policy, grade Distinction; the MLP "
            "succeeded on 54 of 100 graded episodes, 95% interval [0.44, 0.63]; all nine criteria met."
        ),
    ),
    CardSpec(
        file="report-card-p3-dark-mobile.png",
        results=f"{_P3}/reference/results.json",
        rubric="p3_first_policy",
        submission=f"{_P3}/solution",
        width=390,
        height=1500,
        dark=True,
        alt=(
            "The same P3 report card on a phone in the dark theme: grade Distinction, success 0.54 with its "
            "95% interval and the lower bound 0.44 that thresholds are checked against."
        ),
    ),
)


# Chrome -----------------------------------------------------------------------------------------------------


def chrome_args(chrome: str, page: Path, png: Path, *, width: int, height: int, dark: bool) -> list[str]:
    """The headless-Chrome command line that screenshots `page` into `png` (a local file, no network).

    No `--user-data-dir`: a fresh profile made headless Chrome 157 hang on the build machine.
    """
    args = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--no-first-run",
        "--no-default-browser-check",
        f"--window-size={width},{height}",
        f"--screenshot={png}",
    ]
    if dark:
        args.append("--force-dark-mode")
    return [*args, page.resolve().as_uri()]


def find_chrome(explicit: str | None = None) -> str:
    """The Chrome or Chromium executable, from `--chrome` or the usual names on `PATH`."""
    if explicit:
        if shutil.which(explicit) is None and not Path(explicit).is_file():
            raise SystemExit(
                f"✕ Chrome not found at {explicit}\nCause: the --chrome path does not exist.\n"
                "Next: uv run python tools/launch_assets.py cards --chrome $(command -v google-chrome)"
            )
        return explicit
    for name in CHROME_NAMES:
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit(
        "✕ No Chrome or Chromium found\nCause: report-card screenshots are taken with headless Chrome, "
        f"and none of {', '.join(CHROME_NAMES)} is on PATH.\n"
        "Next: install Chrome or Chromium, or pass --chrome /path/to/chrome"
    )


def screenshot(args: Sequence[str], png: Path, *, timeout_s: float = SCREENSHOT_TIMEOUT_S) -> None:
    """Run the Chrome command from `chrome_args`; raise `SystemExit` with a cause and next step on failure."""
    rerun = "Next: close other Chrome windows, then rerun uv run python tools/launch_assets.py cards"
    try:
        result = subprocess.run(list(args), check=False, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        raise SystemExit(
            f"✕ Chrome took over {timeout_s:g} s to screenshot the report card\n"
            "Cause: headless Chrome hung (on the build machine it hangs with a fresh profile).\n" + rerun
        ) from None
    except OSError as error:
        raise SystemExit(
            f"✕ Chrome could not start: {error}\nCause: the executable is missing or not runnable.\n"
            "Next: pass --chrome /path/to/chrome"
        ) from None
    if result.returncode != 0 or not png.is_file():
        last = (result.stderr.strip().splitlines() or ["(no output)"])[-1]
        raise SystemExit(
            f"✕ Chrome wrote no screenshot (exit status {result.returncode}; last line: {last})\n"
            "Cause: Chrome failed, or handed the job to a Chrome already running on the same profile.\n"
            + rerun
        )


# Side effects -----------------------------------------------------------------------------------------------


def _episode(spec: GifSpec, task_name: str) -> tuple[list[Frame], dict[str, Any]]:
    """Run the scripted expert on one episode; the composed frames and what happened."""
    from benchtop_sim import BenchtopEnv, EnvConfig, make_expert  # noqa: PLC0415 (only `gifs` needs the sim)
    from benchtop_sim.tasks import make_task  # noqa: PLC0415

    config = EnvConfig(cameras=spec.cameras, image_size=spec.image_size, environment_state=True)
    env = BenchtopEnv(make_task(task_name), config)
    try:
        obs, info = env.reset(seed=spec.seed)
        expert = make_expert(env)
        expert.reset(obs, info)
        frames = [compose([np.asarray(obs["pixels"][c]).copy() for c in spec.cameras])]
        steps, success = 0, False
        terminated = truncated = False
        while not (terminated or truncated):
            obs, _reward, terminated, truncated, info = env.step(expert.act(obs, info))
            steps += 1
            success = bool(info["is_success"])
            frames.append(compose([np.asarray(obs["pixels"][c]).copy() for c in spec.cameras]))
    finally:
        env.close()
    record: dict[str, Any] = {"task": task_name, "seed": spec.seed, "split": "train", "steps": steps}
    record["success"] = success
    record["instruction"] = env.task_description
    return frames, record


def make_gif(spec: GifSpec, out: Path) -> dict[str, Any]:
    """Render, encode and write one GIF; its manifest entry."""
    frames: list[Frame] = []
    episodes = []
    hold = round(HOLD_S * spec.fps / spec.stride)
    for task_name in spec.tasks:
        episode, record = _episode(spec, task_name)
        if not record["success"]:
            raise SystemExit(
                f"✕ The {task_name} expert failed on seed {spec.seed}\n"
                "Cause: a demo GIF shows a solved task, and this episode did not succeed.\n"
                "Next: pick another training seed in GifSpec and rerun"
            )
        frames += sample(episode, spec.stride) + [episode[-1]] * hold
        episodes.append(record)
    delay = frame_ms(spec.stride, spec.fps)
    data = encode_gif(frames, delay_ms=delay, colors=spec.colors)
    (out / spec.file).write_bytes(data)
    source = {"episodes": episodes, "cameras": list(spec.cameras), "image_size": list(spec.image_size)}
    source |= {
        "frames": len(frames),
        "frame_ms": delay,
        "duration_s": round(len(frames) * delay / 1000, 1),
    }
    source |= {"stride": spec.stride, "colors": spec.colors}
    return {"kind": "gif", "alt": spec.alt, "source": source, "command": "tools/launch_assets.py gifs"}


def make_card(spec: CardSpec, out: Path, chrome: str) -> dict[str, Any]:
    """Re-render the report card from its `results.json` and screenshot it; its manifest entry."""
    from benchtop_grade.documents import load_results  # noqa: PLC0415 (only `cards` needs the grader)
    from benchtop_grade.report import write_reports  # noqa: PLC0415

    results_path = ROOT / spec.results
    rubric_path = ROOT / "projects" / f"{spec.rubric}" / "rubric.yaml"
    with tempfile.TemporaryDirectory(prefix="benchtop-launch-") as tmp:
        work = Path(tmp)
        files = write_reports(
            load_results(results_path),
            results_path,
            out_dir=work,
            rubric_path=rubric_path,
            submission=ROOT / spec.submission,
        )
        png = work / "shot.png"
        args = chrome_args(chrome, files.html, png, width=spec.width, height=spec.height, dark=spec.dark)
        screenshot(args, png)
        image = Image.open(png).convert("RGB")
        image.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
            out / spec.file, optimize=True
        )
    version = subprocess.run(
        [chrome, "--version"], check=False, capture_output=True, text=True
    ).stdout.strip()
    source: dict[str, Any] = {
        "results": spec.results,
        "results_sha256": sha256(results_path),
        "rubric": spec.rubric,
        "viewport": [spec.width, spec.height],
        "theme": "dark" if spec.dark else "light",
        "browser": version,
    }
    return {"kind": "png", "alt": spec.alt, "source": source, "command": "tools/launch_assets.py cards"}


def _write_manifest(out: Path, updates: dict[str, dict[str, Any]]) -> None:
    path = out / MANIFEST
    assets: dict[str, dict[str, Any]] = {}
    if path.is_file():
        assets = json.loads(path.read_text(encoding="utf-8"))["assets"]
    for name, entry in updates.items():
        file = out / name
        assets[name] = {"bytes": file.stat().st_size, "sha256": sha256(file), **entry}
    document = {"schema_version": 1, "assets": dict(sorted(assets.items()))}
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Make the GIFs, the screenshots, or check the folder; print what was written or what is wrong."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("what", choices=("gifs", "cards", "check"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the assets and manifest")
    parser.add_argument("--chrome", help="Chrome or Chromium executable (default: found on PATH)")
    args = parser.parse_args(argv)
    out: Path = args.out
    if args.what != "check":
        out.mkdir(parents=True, exist_ok=True)
        if args.what == "gifs":
            updates = {spec.file: make_gif(spec, out) for spec in GIFS}
        else:
            chrome = find_chrome(args.chrome)
            updates = {spec.file: make_card(spec, out, chrome) for spec in CARDS}
        _write_manifest(out, updates)
        for name in updates:
            print(f"{out / name}  {(out / name).stat().st_size:,} bytes")
    problems = manifest_problems(out, ROOT)
    for problem in problems:
        print(f"✕ {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
