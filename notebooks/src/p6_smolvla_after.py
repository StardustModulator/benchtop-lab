# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F821
# The sections notebooks/p6_smolvla.ipynb adds after the shared body; edit here, then:
# uv run python tools/notebooks.py build

# %% [markdown]
# ## 10 · Your reflections
#
# P6's hand-in is the checkpoint, the report card and `reflections.md` (lesson chapter 6). Replace each
# comment below with your answer and keep the three headings exactly as they are: the grader finds each
# answer by its heading. Write the first half of `predictions` **before** you run section 11, then come back,
# finish it and run section 11 again: a second grade reuses every episode and only scores again. Your
# reflections are saved with the hand-in, so download them with it.

# %%
REFLECTIONS = """\
## predictions

<!--
Merit, at least 80 words. Before grading, as numbers: your policy's success on each of the four colours
with the training wordings, its wrong-object rate, which colour (if any) it will confuse with which, and how
much success it will lose on the held-out paraphrases. After grading: read the two confusion matrices and
say which predictions held and which did not.
-->

## architecture

<!--
Merit, at least 100 words (chapters 3 and 4). Which parts of SmolVLA your fine-tune trained and which stayed
frozen, and why starting from smolvla_base is expected to beat training from scratch on the same 200
demonstrations. Then what training the action expert through a rank-16 LoRA adapter instead would change:
the number of trained weights, the memory, and what the policy could still learn (your lora_by_hand.py
table is evidence for the last part).
-->

## paraphrases

<!--
Distinction, at least 250 words (chapter 6). Compare the nominal and held_out confusion matrices cell by
cell; give both success rates with their intervals and say whether the drop is real or could be noise.
Quote the instructions of at least three failed held-out episodes (all of them if fewer failed, and then
say which paraphrase came closest to failing) and say what the policy did instead: which cube, or nothing.
Explain, from how SmolVLA turns words into tokens and how little wording variety the demonstrations had,
why the paraphrases cost what they did, and propose one change to the data or the fine-tuning that you
expect would shrink the gap.
-->
"""

# %% [markdown]
# ## 11 · Official grade
#
# With `OFFICIAL_GRADE = True` in the first code cell (off by default: practice runs do not need the exam),
# this cell grades the checkpoint the way P6 is graded: the project's own `rubric.yaml`, 100 **exam** seeds
# with the training wordings (`nominal`) and the same 100 scenes with held-out paraphrases (`held_out`), 200
# episodes that render both cameras. It builds the hand-in folder `hand-in/p6_language_in_the_loop/` in the
# run folder (rubric, your reflections and a copy of the checkpoint), grades it there with `benchtop grade`
# and the camera renames of section 7, and leaves `results.json` and the report card (`report.md` and a
# self-contained `report.html`) in its `outputs/benchtop/grade/`. Nobody has timed it on a T4 yet: no
# reference run exists (ADR-051). If it stops part way, run this cell again: finished episodes are kept. If
# the session itself ends, download the checkpoint and grade on your own machine (chapter 6). The dry run
# grades one episode per suite at 64 pixels: practice, never official.

# %%
if not OFFICIAL_GRADE:
    print(
        "OFFICIAL_GRADE is off: no official grade. To grade the hand-in, set OFFICIAL_GRADE = True in the "
        "first code cell, run that cell, then sections 10 and 11."
    )
else:
    from benchtop_lab.notebooks.official import (
        find_project,
        has_answers,
        plan_official_grade,
        prepare_official_grade,
    )

    reflections_file = os.environ.get("BENCHTOP_REFLECTIONS", "")  # instead of the cell above (CI's dry run)
    reflections = Path(reflections_file).read_text(encoding="utf-8") if reflections_file else REFLECTIONS
    if not has_answers(reflections):
        print("Your reflections are still empty: the grade runs, and the reflection criteria will be unmet.")
    official = plan_official_grade(plan, source=find_project(recipe.project), policy="smolvla")
    prepare_official_grade(official, plan, reflections=reflections)  # again: new reflections, same episodes
    try:
        run_step("official", official.command, log_dir=logs, display=display_command(official.command))
    except BenchtopError as error:
        print(f"The official grade did not finish: {error.what}\n{error.cause}\n{error.fix}")
        print("If it was cut off, run this cell again: finished episodes are kept.")
    else:
        official_grade = grade_summary(official.report)
        rows = [
            (suite, f"{row['successes']} of {row['episodes']}, lower bound {row['lb95']:.2f}")
            for suite, row in official_grade["suites"].items()
        ]
        scored = official_grade["grade"] or {"criteria": [], "level": "not scored (see the grade's log)"}
        rows += [
            (criterion["level"].title(), ("met: " if criterion["met"] else "not met: ") + criterion["detail"])
            for criterion in scored["criteria"]
        ]
        rows.append(("Grade", str(scored["level"])))
        rows.append(("Report card", str(official.report / "report.html")))
        print(spec_rows(rows))
