---
title: "P7 · 5. Write up and hand in"
description: Fill in the diagnosis sheet with your evidence and fixes, write how you cracked your hardest case, contribute a clinic case of your own for Distinction, and grade your hand-in with benchtop grade.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P7 · Chapter 5
{ .eyebrow }

# Write up and hand in

Your sheet is the record a colleague would read: what is wrong with each case, how you know, and what you did
about it. This chapter finishes it, adds the written reflection, and grades the result.
{ .lead }

## Finish the sheet

For every case, `outputs/diagnoses.yaml` needs three things:

- **`diagnosis`**: a fault id from `benchtop clinic list` (or its number).
- **`evidence`**: at least 30 words. Name the tool, the measurement and its value, and how it compares with
  the other cases; then the second observation that confirms it (chapter&nbsp;3). "The doctor said so" is not
  evidence; "D6: the joints move 5.3 frames before their commands, in all 50 episodes" is.
- **`fix`**: at least 20 words. What you changed, in which copy, and the observation that shows the symptom
  is gone (chapter&nbsp;4).

The worked example's sheet, written from the evidence in chapters 2–4, is
[`reference/worked-sheet-seed0.yaml`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p7_debugging_clinic/reference/worked-sheet-seed0.yaml).
Here is one of its entries:

```yaml
  case-5:
    diagnosis: action-lag
    evidence: >-
      D6 warns that in all 50 episodes the measured joints move 5.3 frames before the commands that should
      cause them. A real arm cannot anticipate its commands, so the action column was recorded late against
      the state by about five or six frames. Second observation: D6 passes on the other five cases, recorded
      by the same expert in the same simulator, so the lead belongs to this recording, not to the arm.
    fix: >-
      Shift the action column earlier by the lag, so frame t gets the action logged at frame t plus the lag,
      and drop the last frames of each episode that have no action left; D6 should then pass.
```

## Write your reflection

`reflections.md`, in the project folder, holds your written answers under `##` headings. Start from the
template: `cp starter/reflections.md reflections.md`.

- **`## method`** (Merit, at least 150 words). Pick the case that took you longest. Say what you suspected
  first, which evidence ruled it out, what finally pinned the fault, and which check (the dataset doctor, a plot,
  a replay or a probe, or a trained policy) you would run first next time, and why.
- **`## new_case`** (Distinction, at least 200 words), below.

## Distinction: contribute a case

The clinic has nine faults; real projects have more. For Distinction you add a tenth: a mistake you have seen
or can imagine on a real SO-101 (a camera's exposure changing between sessions, a joint's sign flipped in one
episode, two tasks recorded under one instruction, …). A case is three pieces of code in
`packages/benchtop-lab/src/benchtop_lab/clinic/`:

1. a `Fault` in `faults.py`: its id, the option a learner reads, and what was done, for the answer key,
   with `assigned=False` (a new fault in the draw would change most seeds' six cases and answer keys, your
   own included; a release adds it to the draw on purpose);
2. how it is planted, in `build.py`, on the clean recording (follow how `action-lag` or `idle-start` do it);
3. a test in `packages/benchtop-lab/tests/` that shows the fault is planted, and the doctor's verdict on it.

Commit it on a branch of your copy of the repository and save it as a patch, from the project folder:

```bash
git format-patch main --stdout > outputs/new-case.patch
```

Then write `## new_case` in `reflections.md`: the mistake and where it happens on a real arm, how a learner can
find it (and why the doctor can or cannot), how it is fixed, and the test that shows your generator plants it.
If you open a pull request with it on the project's repository, link it there: that is how the clinic grows.

## Grade your hand-in

!!! question "Predict"

    The worked example's sheet names all six faults correctly, with evidence and fixes, and its reflections
    (`reference/worked-reflections-seed0.md`) have a 178-word `method` section and no `new_case`. Which criteria will it meet, and what grade will it
    get?

**Run.** From the project folder:

```bash
uv run benchtop grade .
```

<!-- benchtop:output reference/grade-seed0.txt -->
```text
Grading p7_debugging_clinic · Debugging clinic
hand-in     .
run folder  outputs/benchtop/grade/p7_debugging_clinic

Measured from your hand-in
Check                  Value   From
────────────────────────────────────────────────────────────────────────────────────────────────────
diagnoses_correct        6/6   6 of 6 diagnoses in outputs/diagnoses.yaml match the answer key for
                               seed 0 (which ones is not shown)
diagnoses_explained      6/6   6 of 6 diagnoses have at least 30 words of evidence
fixes_described          6/6   6 of 6 cases describe a fix in at least 20 words
fixes_restored        ▲ none   no deployment records yet: deploy each fixed policy with benchtop
⋮
Criteria
Level         Criterion                   Status      Detail
────────────────────────────────────────────────────────────────────────────────────────────────────
Pass          artifact diagnoses          ✓ met       found outputs/diagnoses.yaml
Pass          check diagnoses_correct     ✓ met       6/6 ≥ 5/6
Pass          check diagnoses_explained   ✓ met       6/6 ≥ 6/6
Merit         check fixes_restored        ✕ not met   not measured: no deployment records yet:
⋮
Merit         check fixes_described       ✓ met       6/6 ≥ 4/6
Merit         reflection method           ✓ met       178 words ≥ 150
Distinction   artifact new_case           ✕ not met   outputs/new-case.patch does not exist
Distinction   reflection new_case         ✕ not met   no answer to new_case (a ## new_case section
                                                      in reflections.md)

Grade: ✓ Pass
⋮
```

**Explain.** Pass, with every Pass criterion met. Merit has everything but `fixes_restored`, which has no
value because the worked example deployed no fixed policy: nobody has trained one on the clinic's cases yet
(chapter&nbsp;4). With your deployment records in `outputs/fixes/` and your instructor's baselines in
`outputs/clean/`, the same line lists both success rates per case. Distinction needs the new case. The report
never says which diagnoses are right, only how many: with a wrong one you
would see `5/6` and have to find it from your evidence. (You could find it by changing one answer at a time
and grading again; that would teach you nothing, and P7, like the open solutions, runs on the honour system.)

`benchtop grade` also checks your sheet against `outputs/cases/`: if your sheet's `seed` or `vision` is not
what your cases were generated with, it refuses to mark the sheet and says what differs.

## Hand in

Hand in the project folder's `outputs/diagnoses.yaml`, `reflections.md`, the report card
(`outputs/benchtop/grade/p7_debugging_clinic/report.html`), for Merit each case's
`outputs/fixes/case-N/deployment.json` (your instructor supplies `outputs/clean/`) and, for Distinction,
`outputs/new-case.patch`.
Your instructor re-grades the same files with `benchtop grade`; the answer key comes from your seed, so it is
the same on their machine.

## You keep

- A graded hand-in, and a method you can use on the next robot that does not do what its data says.
