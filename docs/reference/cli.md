---
title: Command line
description: Reference for the benchtop command, generated from the installed command-line interface.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Command line

Everything in Benchtop Lab is driven by one command, `benchtop`. This page is generated from the command
itself each time the site is built, so it lists exactly what the code on `main` provides.
{ .lead }

Inside a clone of the repository, prefix commands with `uv run` (for example `uv run benchtop --version`).

## Output and colour

- Output is styled only when it goes to a terminal. Piped or redirected output is plain text.
- Setting `NO_COLOR` to any non-empty value removes all styling ([no-color.org](https://no-color.org)).
- `FORCE_COLOR=1` forces styling, for example in CI logs. `FORCE_COLOR=0` turns it off.

## Shell completion

`benchtop` completes commands, options and their values (task names, projects, regions, cameras, dataset-doctor
checks and more) in bash, zsh, fish and PowerShell. Install it once for the shell you are using, then open a new
terminal:

```bash
benchtop --install-completion
```

`benchtop --show-completion` prints that script instead of installing it, for example to add it to your own
dotfiles. Both detect the shell you run them from. To get the script for another shell, name it in an
environment variable:

```bash
_BENCHTOP_COMPLETE=source_zsh benchtop   # or source_bash, source_fish, source_powershell
```

Completing a task name loads the simulator, so it takes about half a second. Where a project name or a path
is accepted (`benchtop grade`), bash and zsh complete paths with their own file completion once no project
name matches.

## When something goes wrong

Every error says what happened, the likely cause and the next step to take, on standard error:

```text
✕ Unknown --region 'middle'.
  Cause: Episodes start in one of two regions: in_distribution or extrapolation.
  Next: benchtop demo reach --region in_distribution
```

A mistyped option or a missing argument prints the command's usage line and points at its `--help`. Each
command's `--help` ends with worked examples you can paste into a terminal (80 columns or wider): the `#`
lines are comments.

If `benchtop` stops on something it did not expect, it says so and asks you to run `benchtop doctor`. When the
doctor passes, run the same command again with `BENCHTOP_DEBUG=1` in front to see the full traceback, and
include it in a [bug report](https://github.com/StardustModulator/benchtop-lab/issues).

| Exit status | Meaning |
| ---: | --- |
| 0 | Done: the command did what it was asked (a grade was written, a dataset passed). |
| 1 | It ran and the answer is “no” (a dataset failed the doctor, a results file did not verify), or it stopped on an error you can fix. |
| 2 | It could not run as asked: an unknown option or task name, a value outside the choices, or a file it cannot read or write. |
| 70 | An unexpected error, probably a bug in Benchtop Lab: see above. |
| 130 | Interrupted with Ctrl-C while grading or recording (`grade`, `demo`, `teleop`); run the same command again to resume. |

Ctrl-C stops other commands with status 1; `benchtop real calib-check` and `benchtop real eval` (which saves its
log first) exit with 2. Each command's
`--help` lists the statuses it uses.

## Commands

<!-- benchtop:cli-reference -->
