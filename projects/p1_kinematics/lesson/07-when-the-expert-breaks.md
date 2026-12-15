---
title: "P1 · 7. When the expert breaks"
description: Sweep action noise and latency over three severities, see an expert that is perfect on the nominal task miss half its grasps, explain the mechanism in millimetres, write the failure analysis and hand in P1.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P1 · Chapter 7 of 7
{ .eyebrow }

# When the expert breaks

The built-in expert scored 100 of 100 on three suites. A perfect score says less than it seems: it is
perfect on the conditions it was written for. In this chapter you change the conditions and watch it
break, then explain why, in numbers. That explanation is your Distinction.
{ .lead }

## Two kinds of trouble

The noise sweep in `evidence/noise-sweep.yaml` runs a `pick_lift` expert on the same 100 exam seeds as the
rubric, under two perturbations, each at severities 1 to 3. It exists to reproduce the recorded run below
with Benchtop Lab's built-in expert; your expert gets its own sweep on validation seeds later in this chapter.

- **`action_noise`** adds random noise to every joint target, every step: a standard deviation of
  0.25–0.5° at severity 1, 0.5–1° at 2 and 1–2° at 3. Severity 1 is about how far a hobby servo settles
  off its command.
- **`latency`** delivers every action a fixed number of control steps late, like a slow USB link between
  the computer and the servos.

!!! question "Predict"

    The built-in expert plans the whole grasp from the first observation and then plays it back, step by
    step, without looking again. Write down a success count out of 100 for each of the six suites before
    you run it. Which hurts it more, noise or latency?

**Run.** From the project folder:

```bash
uv run benchtop grade evidence/noise-sweep.yaml -p expert --no-videos --out outputs/noise-sweep
```

```text
…
Suites
Policy   Suite      Successes   Rate   95% interval
───────────────────────────────────────────────────
policy   noise1        93/100   0.93   [0.86, 0.97]
policy   noise2        84/100   0.84   [0.76, 0.90]
policy   noise3        48/100   0.48   [0.38, 0.58]
policy   latency1     100/100   1.00   [0.96, 1.00]
policy   latency2     100/100   1.00   [0.96, 1.00]
policy   latency3     100/100   1.00   [0.96, 1.00]
…
```

The run's summary, with the stage funnels and failure categories below, is recorded in
[`evidence/noise-sweep.json`](https://github.com/StardustModulator/benchtop-lab/blob/main/projects/p1_kinematics/evidence/noise-sweep.json).

<figure markdown class="scroll-figure">
  ![The built-in expert's success rate with 95% intervals: 100 of 100 with no perturbation; under action noise 93, 84 and 48 of 100 at severities 1, 2 and 3; under latency 100 of 100 at every severity.](figures/noise-sweep.svg){ width="720" }
  <figcaption>The recorded sweep (<code>evidence/noise-sweep.json</code>, with the nominal suite from
  <code>evidence/reference-expert.json</code>). Each mark is a suite's success rate over 100 exam
  episodes; the whisker is its 95&nbsp;% Wilson interval. Noise pulls the rate down with severity;
  latency leaves it untouched.</figcaption>
</figure>

**Explain.**

Latency does nothing to it, and noise takes it from 93 to 48. Look at *where* the noisy episodes failed:

| Suite | reach | grasp | lift | hold (success) | Failure categories |
| --- | ---: | ---: | ---: | ---: | --- |
| `noise1` | 100 | 93 | 93 | 93 | missed grasp 7 |
| `noise2` | 100 | 85 | 85 | 84 | missed grasp 15, dropped in transport 1 |
| `noise3` | 100 | 60 | 56 | 48 | missed grasp 40, unstable grasp 7, hesitation 3, dropped in transport 2 |

Every episode reached the cube, and most losses happen at the pinch: all 7 at severity 1, 15 of the 16 at
severity 2, and 40 of the 52 at severity 3, where a further 12 cubes were grasped and then lost. A **missed grasp**
means the gripper reached the cube but never held it: the jaws closed on nothing, or never closed at all
([failure taxonomy](../../concepts/failure-taxonomy.md)). Now connect it to chapter&nbsp;3: one degree at a
shoulder or elbow joint moves the TCP by 2–7&nbsp;mm. An *estimate*, not a measurement: noise of about a
degree on four joints at once could put the jaws a few millimetres from where the plan says, a fresh error
every step, although the servos smooth some of it out before it reaches the fingertips. Measuring how much
is part of your analysis below. Two mechanisms fit these numbers: a fingertip lands on the cube's top edge
instead of beside it, or a jaw nudges the cube out of the pinch as the jaws close. The failure videos tell
you which (you will film your own below). Either way, the plan cannot notice: it closes on schedule whether
the cube is there or not, and lifts whether it holds the cube or not.

Latency, by contrast, is the same plan played back one to three steps (33–100&nbsp;ms) later. Nothing in an
open-loop plan depends on *when* it sees the world, because after the first step it never looks again.

## Why hand-written experts break

A hand-written expert is a bundle of assumptions: the servos go where they are told, the cube stays where it
was first seen, one attempt is enough. Each assumption holds in the nominal simulator, so the expert looks
perfect there. Each perturbation breaks one assumption, and the expert has no way to notice. This is the
heart of P1, and of why robot learning exists: the world keeps violating the assumptions you wrote down.

Your state machine from chapter&nbsp;5 can do better than the built-in expert, because it can *look*:

- **Check before you close.** Wait until the TCP is within a few millimetres of the grasp point (your `fk()`
  of the measured joints tells you), not just until a timer runs out.
- **Check after you close.** A gripper reading near 0 means the jaws met on air (chapter&nbsp;5): open, re-read
  the cube's pose, and go round again while time remains.

But feedback has its own price. A controller that reacts to what it sees can be confused by a world it sees
late. When you run the sweep on your own expert, look at the latency suites again: does reacting help, or
does it now overshoot? That is a measurement, not a foregone conclusion.

## Run the sweep on your expert

`practice.yaml` (chapter&nbsp;5) runs the same sweep, action noise and latency at severities 1 to 3, on
30 **validation** seeds per suite, so the exam seeds stay unseen by your tuning:

```bash
PYTHONPATH=starter uv run benchtop grade practice.yaml -p p1.expert:PickLiftFSM --out outputs/practice
```

The sweep counts for nothing in the grade. It gives you evidence for the analysis below, and the failure
videos in `outputs/practice/report.html` show you what each failure looked like. Thirty episodes give wide
intervals (30 of 30 still leaves the lower bound near 0.89), so read differences of a few episodes as
noise.

## The Distinction analysis

Distinction asks for a written analysis of your expert's failures under action noise, the rubric's `noise`
suite (severity 2), in at least 200&nbsp;words. Write it in `reflections.md` under a heading
`## failure_modes`. A strong analysis:

1. **Starts from your evidence.** Quote your `noise` suite's success count and interval, its stage funnel
   and its failure categories from your report card.
2. **Names the two most common failure modes**, the stage each began in, and what you saw in two or three of
   their videos (or, if you graded with `--no-videos`, in a replay or trace of those seeds).
3. **Explains the mechanism in numbers**: how many degrees of noise, how many millimetres at the TCP, how
   much margin your grasp has.
4. **Proposes one change** to your state machine that would recover from the most common failure, the
   measurement that would show it works (a suite of `practice.yaml`, and what count would convince you,
   given the interval), and what the change could break.

If your expert already recovers from most noise failures, analyse the ones that remain, and the latency
suites from the sweep.

!!! note "For instructors: marking the analysis"

    The grader only counts words. The four points above are the marking guide: an analysis earns
    Distinction when it does all four, with point&nbsp;1's numbers matching the submitted report card and
    point&nbsp;3's millimetres derived from the learner's own `jacobian()` or `fk()`, not quoted from this
    page.

## Hand in

| What | Where | Graded for |
| --- | --- | --- |
| `fk()`, `jacobian()`, `ik()` and `PickLiftFSM` | `starter/p1/` | everything below |
| Your kinematics measured | `checks.json`, from `uv run python tools/check_kinematics.py` (chapter&nbsp;6) | Pass |
| A graded run of your expert, with videos | `outputs/grade/` (`results.json`, `report.html`, videos), from `PYTHONPATH=starter uv run benchtop grade rubric.yaml -p p1.expert:PickLiftFSM --out outputs/grade` | Pass, Merit |
| Your failure analysis | `reflections.md`, section `failure_modes` | Distinction |

`outputs/` is ignored by git, so hand in the folder itself (a zip of `starter/p1/`, `checks.json`,
`reflections.md` and `outputs/grade/`), not just a commit. An instructor can check a hand-in in four
commands: `PYTHONPATH=starter uv run benchtop grade rubric.yaml --verify outputs/grade/results.json -p p1.expert:PickLiftFSM`
checks the task versions, the seeds and the grade and re-runs a sample of episodes with the handed-in expert;
`uv run python tools/check_kinematics.py --out outputs/checks-again.json` measures the handed-in `fk()` and
`ik()` again, to compare with the `checks.json` handed in; `grep -rnE "benchtop_sim[. ].*\b(kinematics|ik|experts)\b"
starter/p1/` and `grep -rnE "^[^#]*\bmj_(kinematics|forward|fwdPosition|comPos|jac[A-Za-z]*)\b" starter/p1/` should
print nothing (chapter&nbsp;5's honour rule: no built-in kinematics, IK or experts, and no MuJoCo function that
computes the frames or Jacobians for you; the first also catches `from benchtop_sim import ik`).

`reflections.md` is plain Markdown; each answer is a second-level heading with the reflection's id, then
your text:

```markdown
## failure_modes

My expert succeeded on N of 100 noise episodes (95 % interval from … to …). …
```

The grader counts the words under the heading and checks the rest of the criteria; whether the analysis is
right is for you, or your instructor, to judge. Then regrade, open the report card, and check that every
criterion you aimed for says ✓ met.

## What's next

P2, *Demonstrations that teach*, turns an expert like yours into a teacher: you will record its episodes as
a LeRobot dataset and find out which properties of those demonstrations make a policy learn well, and which
quietly ruin it.
