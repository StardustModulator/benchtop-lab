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

To see the script instead of installing it, for example to add it to your own dotfiles, run
`benchtop --show-completion bash` (or `zsh`, `fish`, `powershell`). Completing a task name loads the simulator,
so the first Tab after `benchtop demo` takes about a second.

## When something goes wrong

Every error says what happened, the likely cause and the next step to take, on standard error:

```text
✕ Unknown task 'pik_lift'.
  Cause: The name is misspelled or not a task in this version. Did you mean 'pick_lift'? Available tasks:
  obstacle_place, pick_lift, pick_place, push, reach, sort, stack.
  Next: benchtop envs show pick_lift
```

A mistyped option or a missing argument prints the command's usage line and points at its `--help`. Each
command's `--help` ends with worked examples you can paste into a terminal: the `#` lines are comments.

If `benchtop` stops on something it did not expect, it says so and asks you to run `benchtop doctor`. When the
doctor passes, run the same command again with `BENCHTOP_DEBUG=1` in front to see the full traceback, and
include it in a [bug report](https://github.com/StardustModulator/benchtop-lab/issues).

| Exit status | Meaning |
| ---: | --- |
| 0 | Done: the command did what it was asked (a grade was written, a dataset passed). |
| 1 | It ran and the answer is “no” (a dataset failed the doctor, a results file did not verify), or it stopped on an error you can fix. |
| 2 | It could not run as asked: an unknown option, a bad value, or a file it cannot read or write. |
| 70 | An unexpected error, probably a bug in Benchtop Lab: see above. |
| 130 | Interrupted with Ctrl-C (`benchtop grade` resumes when run again). |

Each command's `--help` lists the statuses it uses.

## Commands

<!-- benchtop:cli-reference -->
