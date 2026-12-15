---
title: "P7 · Common failures"
description: What goes wrong while generating clinic cases, probing them, fixing them and grading the diagnosis sheet, with the likely cause and the command that fixes it.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P7 · Reference
{ .eyebrow }

# Common failures

Each entry is a symptom you can see, its likely cause and the fix. Run every command from the project folder,
`projects/p7_debugging_clinic/`, unless the entry says otherwise.
{ .lead }

## Generating and reading cases

### "Cannot read the calibration fingerprint"

**Cause.** The command in each brief is relative to the case's folder, and you ran it from the project folder.

**Fix.** `cd outputs/cases/case-N` first, or give both paths from the project folder:
`uv run benchtop data check outputs/cases/case-N/dataset --calibration-reference outputs/cases/case-N/dataset/meta/benchtop/calibration-reference.json`.

### You edited a case by mistake

**Cause.** A fix was made in `outputs/cases/` instead of a copy (for example `lerobot-edit-dataset ... --operation.overwrite true` in the wrong folder).

**Fix.** Generate that case again: the same seed gives the same bytes. Delete the folder, then
`uv run benchtop clinic generate --seed N --out outputs/cases --case case-N`. Make fixes in `outputs/fixes/` from now on.

### Generating the vision case stops with an OpenGL error

**Cause.** The `--vision` case films a camera, which needs an offscreen OpenGL context; on Linux without a
display MuJoCo needs to be told which one.

**Fix.** On Linux, `MUJOCO_GL=egl uv run benchtop clinic generate --seed N --out outputs/cases --vision`
(`MUJOCO_GL=osmesa` if EGL is missing). On macOS and Windows, leave `MUJOCO_GL` unset.

### The probes print "No case folders with a dataset/"

**Cause.** The folder you gave holds no `case-N/dataset/` folders: a typo, or the cases were generated
somewhere else.

**Fix.** Give the folder you passed to `--out`: `uv run python lesson/code/probes.py outputs/cases`, or one
case's folder.

## Diagnosing

### Two cases look wrong on the same probe

**Cause.** A probe can respond to more than one fault (idle starts and a wrong frame rate both change how long
episodes are), or to the task itself (a few wide grasps are normal when the box stands beside the cube).

**Fix.** Look for the second observation that separates them (chapter&nbsp;3): idle starts make episodes
longer *without* making joints faster; a wrong frame rate makes them shorter *and* faster. Your six cases
carry six different faults, so two cases with the same symptom have different causes.

### Every case looks fine

**Cause.** You are reading each case on its own. A score of 100 or a "normal-looking" plot means nothing
until you compare it with the other five.

**Fix.** Put the six cases side by side: the doctor's frame counts and info findings (chapter&nbsp;2), the
probe table (chapter&nbsp;3). Then ask, for each fault you have not ruled out, what it would change.

## Fixing

### `fix_case.py` stops with "TODO N (…)"

**Cause.** That fix's function in `starter/fix_case.py` is not written yet; the message is its hint.

**Fix.** Fill in the TODO, then check it on small made-up episodes from the project folder:
`P7_CHECK=starter uv run pytest tests/test_p7_fix.py -q`.

### "This checkpoint cannot be deployed in case-N"

**Cause.** The policy was trained on fewer inputs than the deployment gives: the deployment always sends the
joint state and every environment-state number, the tracker included.

**Fix.** Train on the full columns of your fixed copy. To take a shortcut input away, change its values in
the data (`fix_case.py --fix leader-in-view` parks the tracker), not the columns.

### `benchtop_mlp` refuses image inputs

**Cause.** A vision case (`--vision`) gives camera pictures, and P3's MLP reads only numbers.

**Fix.** Train an image policy with camera-pose augmentation, as in P4; that training needs P4's GPU notebook.

## Grading

### "no `outputs/diagnoses.yaml`"

**Cause.** The sheet was never written, or it is in another folder.

**Fix.** `uv run benchtop clinic sheet --seed N --out outputs/diagnoses.yaml` (add `--vision` if you generated
your cases with it), fill it in, and grade from the project folder.

### "`'…'` is not one of the options"

**Cause.** A diagnosis that is not a fault id (`lag` instead of `action-lag`) or an option number outside 1–9.

**Fix.** Use an id exactly as `uv run benchtop clinic list` prints it, or its number. The error lists them.

### "says seed N, but outputs/cases/case-K was generated from seed M"

**Cause.** The sheet's `seed` or `vision` does not match the cases you generated, so it would be marked
against someone else's answer key.

**Fix.** Set `seed:` and `vision:` in the sheet to the values you passed to `benchtop clinic generate`.

### `fixes_restored` shows "none" and Merit is not met

**Cause.** No fixed policy has a deployment record yet: `outputs/fixes/case-N/deployment.json` is written
by `benchtop clinic deploy`, not by training.

**Fix.** Train on each fixed copy, then run `uv run benchtop clinic deploy outputs/fixes/case-N --policy
<its pretrained_model folder>` (chapter&nbsp;4), and put your instructor's clean baselines in
`outputs/clean/`.

### A case says "not compared"

**Cause.** The grade compares a fixed policy with its clean baseline only when the two records are of the
same case, deployed the same way on the same 50 or more seeds, by two different trained checkpoints, and when
the baseline succeeds in more than 10&nbsp;% of its episodes. The line says which condition failed.

**Fix.** Deploy again as the line says: with the default `--episodes 50`, the checkpoint you trained on your
fixed copy (not `expert`, not the baseline's), in your own seed's case folder. A baseline that rarely succeeds
is your instructor's to retrain.

### The report says 5/6 but not which one is wrong

**Cause.** By design: the grader never names a wrong diagnosis, so it cannot be used to guess the answer key.

**Fix.** Go back to your evidence. A diagnosis that rests on one observation is the likeliest to be wrong;
find its second observation (chapter&nbsp;3).
