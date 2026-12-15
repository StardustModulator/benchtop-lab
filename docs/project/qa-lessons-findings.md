---
title: QA audit of the lessons and notebooks
description: What a second QA pass over the P0–P6 lessons, their runnable code, starters, solutions and the GPU notebooks found, and what was fixed.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# QA audit of the lessons and notebooks

A second QA pass (15 December 2026) over what the package-source and docs-site audits did not cover: the
P0–P6 lesson pages and the files they link, every command and code block in them, the project starters and
solutions, and the three GPU notebooks in `notebooks/`. P7 and P8 were out of scope.

**How it was checked.** Every `benchtop`, `lerobot-*` and helper-script command and flag in a lesson was
checked against `--help` or the source. Cheap programs whose output a lesson pastes were run again on the CPU
and compared with their `reference/` record, and so were the quoted error messages. Every number was compared
with its `reference/` or `evidence/` file, and every relative link and anchor was resolved. The P4 and P5
notebooks ran top to bottom in their CPU dry-run mode (`BENCHTOP_DRY_RUN=1`). The notebooks equal their
sources (`tools/notebooks.py check`), carry no outputs or execution counts, and contain no absolute home
paths or tokens.

| Finding | Severity | Fixed? |
| --- | --- | --- |
| P4 and P6 GPU chapters named the run folder `ROOT`, which is empty unless `BENCHTOP_NOTEBOOK_ROOT` is set; the notebook keeps it in `plan.root` | medium | yes |
| P5 and P6 said the shortened training command differs only in precision, eval and upload flags; the notebook also sets `--log_freq=100 --save_freq=<steps>` (LeRobot's default logs every 200 steps) | medium | yes |
| P3 chapter 6 and the comparison primer quoted the report card's verdict as "has the higher success rate"; the report card says "`mlp` is better" or "No detectable difference" | medium | yes |
| P6 chapter 4 installed the `peft` extra with plain `pip`, outside the uv environment | low | yes |
| P6 chapter 4's LoRA output dropped the first lines of its record without an elision mark | low | yes |
| P5 chapter 2 listed three stand-ins, but its output has a fourth row, "right only" (`Blend(0)`) | low | yes |
| P1 starter README said 13 of 16 learner tests fail on the starter; 12 fail or error and one is skipped | low | yes |
| P1 common failures quoted the import error without its `Cause:` and `Next:` lines | low | yes |
| P2 common failures quoted three CLI errors without their `Cause:` labels | low | yes |
| P2 chapter 5 said chapter 3 cut the D11 line from its excerpt; chapter 3 keeps it | low | yes |
| The report card's verdict ("`A` is better") and `benchtop_core.stats.describe_difference`'s headline ("A has the higher success rate") phrase the same result two ways | low | no: both are correct; unifying them changes grader output |
| The P6 notebook's dry run needs LeRobot's `smolvla` extra and the Hub, so it was not run here; the nightly workflow runs it | info | n/a |
