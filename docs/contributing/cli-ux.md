---
title: Command-line UX checklist
description: What every benchtop command must do for the person typing it, and the test that checks each rule.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Command-line UX checklist

Learners meet Benchtop Lab through the `benchtop` command long before they read its code. Each rule below is
checked by a test, so a new command cannot quietly break it. Run the checks with
`uv run pytest packages/benchtop-lab/tests/test_cli_ux.py -q`.
{ .lead }

## Errors

- **Every error says what happened, the likely cause and the next step.** Call `benchtop_lab.errors.fail(what, cause=..., fix=...)`, or raise `BenchtopError(what, cause=..., fix=...)`. Both arguments are required; mypy rejects a call without them.
  *Test:* `test_every_error_in_the_code_names_a_cause_and_a_next_step`, which reads every `fail`, `print_error`
  and `BenchtopError` call in `packages/*/src` and refuses an empty cause or fix.
- **The next step is a command that exists.** Name real commands; prefer a complete command line the learner can paste.
  *Test:* `test_every_benchtop_command_named_in_the_code_exists`, which resolves every `benchtop …` named in a
  string in the source.
- **No traceback for an error a learner can fix.** The root group prints a `BenchtopError` that escapes a command as three lines on standard error, exit status 1.
  *Test:* `test_root_group_prints_a_benchtop_error_without_a_traceback`.
- **An unexpected error still gets a next step.** `main` prints the exception's type and message, asks for `benchtop doctor`, and exits with 70; `BENCHTOP_DEBUG=1` shows the traceback.
  *Tests:* `test_unexpected_errors_*`, `test_main_turns_a_crash_into_exit_70`.
- **One way to print an error.** Never write a local `_fail`; import `fail` from `benchtop_lab.errors`.
  *Test:* `test_commands_print_errors_through_one_helper`.
- **A bad value exits with status 2.** Check choices before printing or recording anything and pass `code=2`; a mistyped option gets Click's usage error (also 2), which points at `--help`.
  *Tests:* `test_a_bad_value_exits_with_status_2_and_a_next_step`, `test_usage_errors_point_at_help`.

Write the three parts for a learner who has never seen the code. *What* is one sentence about their command,
not about a function. *Cause* is the most likely reason, in their words (“the name is misspelled”), not a
restatement of the rule. *Next* is the command to run, or the one thing to change.

## Help screens

- **Every command and group has worked examples.** Add them to `EXAMPLES` in `benchtop_lab/helptext.py`: a short summary without a final full stop, and the full command line.
  *Tests:* `test_every_command_has_examples_on_its_help_screen`, `test_example_summaries_are_short_sentences_without_full_stops`.
- **Every example still runs.** Examples are parsed against the real command: options exist, values convert, required arguments are present.
  *Test:* `test_every_example_parses_against_its_command`.
- **Examples paste into a shell.** Summaries render as `#` comments; commands longer than 76 characters continue with a trailing backslash, so they paste on terminals 80 columns or wider.
  *Test:* `test_wrap_command_keeps_short_lines_and_continues_long_ones`.
- **Prose wraps to the terminal.** Write docstrings as normal paragraphs; the root group joins their hard line breaks. Indented blocks and lists keep theirs.
  *Tests:* `test_help_prose_has_no_hard_line_breaks`, `test_help_wraps_to_a_narrow_terminal`.
- **Help and completion stay fast.** Import heavy modules (MuJoCo, PyTorch, LeRobot, the other `benchtop_*` packages) inside the command function, never at module level.
  *Test:* `test_help_does_not_import_the_simulator_or_torch`.

## Completion and output

- **Completion for every shell.** `benchtop --install-completion` (or `--show-completion`) for the current shell; `_BENCHTOP_COMPLETE=source_<shell> benchtop` for another.
  *Test:* `test_completion_script_for_every_shell`.
- **Values complete, not only option names.** Pass `autocompletion=` one of the functions in `benchtop_lab/completion.py` to a new task, region, camera or similar option. Completers never raise.
  *Tests:* `test_values_complete`, `test_completion_never_raises`, `test_completion_values_match_their_sources`.
- **`NO_COLOR`, pipes and narrow terminals give plain, readable text.** Print through `make_console()` with the semantic styles, and pair every status colour with a glyph and a word.
  *Tests:* `test_print_error_without_colour_has_no_ansi`, the colour tests in `test_cli.py`.
