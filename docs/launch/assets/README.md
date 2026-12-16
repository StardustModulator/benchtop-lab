<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Launch assets

Images for the launch drafts in [`../drafts/`](../drafts/README.md). Like the drafts, they are not on the docs
site (`exclude_docs: /launch/` in `mkdocs.yml`) and nothing here is posted anywhere without the owner's approval.

| File | What it shows | Use |
| --- | --- | --- |
| `demo-pick-place.gif` | One scripted-expert `pick_place` episode, `front` camera left and `wrist` camera right, about 10 s | Lead image: X post 1, r/robotics, Discord, HF blog |
| `demo-tour.gif` | `reach`, `pick_place`, `sort` and `stack` in turn, `front` camera, about 30 s (PLAN §16's demo GIF) | X post 5, README or landing page |
| `report-card-p3-light.png` | The top of P3's reference report card (grade, headline interval, criteria), light theme, 1280 px wide | X post 2, HF blog, Show HN comments |
| `report-card-p3-dark-mobile.png` | The same card on a 390 px phone screen, dark theme | Where a dark or mobile image fits better |

`manifest.json` records each file's size, SHA-256, **alt text** (use it wherever the image is posted) and source:
the task, seed (a training seed), steps and success of every rendered episode, or the `results.json` and its
SHA-256 for a report card, with the browser that took the screenshot.

## Where they come from

Nothing is staged or edited. The GIFs are the scripted experts running live in `benchtop-sim` (MuJoCo,
rendered with EGL), keeping every second (pick-place, 70 ms a frame) or third (tour, 100 ms) of the 30 fps
frames, and reduced to a shared palette of 96 or 64 colours. The jagged shadow edge in the wrist view is
MuJoCo's shadow map at this resolution, not the palette (it looks the same at 192 colours). The report cards are `benchtop report` re-rendered from
`projects/p3_first_policy/reference/results.json`, the recorded P3 reference run (CPU; every number is explained
in P3 chapter 6 and listed in [`../fact-sheet.md`](../fact-sheet.md)), and screenshotted with headless Chrome.

```bash
MUJOCO_GL=egl uv run python tools/launch_assets.py gifs    # both GIFs, a few minutes on a CPU
uv run python tools/launch_assets.py cards                 # both screenshots, needs Chrome or Chromium
uv run python tools/launch_assets.py check                 # sizes, checksums, alt text and freshness
```

`tests/test_launch_assets.py` runs the same check on every pull request. It fails when a file changes without
its manifest, when an image is over budget (each GIF ≤ 1 MB, the pre-commit large-file limit, by ADR-074's
exception to the 300 KB image rule; each PNG ≤ 300 KB; all ≤ 3 MB), when the manifest is malformed, or when P3's `results.json` changes after the screenshots were taken: then rerun `cards`.

## Licence

CC BY 4.0, like the rest of `docs/` (`REUSE.toml`), © 2026 Benchtop Lab contributors. The renders show the SO-101
model from MuJoCo Menagerie (Apache-2.0; see `NOTICE`), and the report cards are set in Instrument Serif, Geist
and Geist Mono (SIL OFL 1.1). Neither licence restricts sharing these images.
