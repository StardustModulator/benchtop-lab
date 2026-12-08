---
title: "P6 · 1. Who is listening?"
description: The sort task, where only the instruction says which cube to move; the per-instruction confusion matrix; and three scripted listeners with perfect motor skills and bad hearing, graded on 40 validation seeds.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

P6 · Chapter 1
{ .eyebrow }

# Who is listening?

A policy that succeeds half the time might be clumsy, or it might be deaf. Before training anything, this
chapter builds the instrument that tells the two apart, and tries it on policies whose faults you know.
{ .lead }

## The task: `sort`

Every `sort` episode puts four 3&nbsp;cm cubes, red, green, blue and yellow, and an open box at random spots
on the table, and draws one cube to name. The policy is told which one only in words: the episode's
**instruction**, such as "Put the blue cube in the box." There is nothing else to go on; the scene looks the
same whichever cube is named.

The episode **succeeds** when the named cube is inside the box, at rest and not touched by the arm, *and every
other cube is outside it*. It ends on the first step where that holds, or after 450&nbsp;steps (15&nbsp;s at
30&nbsp;fps). A second cube in the box fails the episode until it is taken out again.

In P4 the rubric listed `policy_inputs: [state, front, wrist]`. P6 adds one: `language`. In LeRobot the
instruction travels with every observation as a string called the **task** (`batch["task"]`), and a
policy that understands language, like SmolVLA, reads it there.

## The confusion matrix

One success rate cannot say *why* a `sort` policy fails. A **confusion matrix** can. It has one row for each
cube an instruction can name and one column for each cube that can end up in the box, plus a column for an
empty box. Each episode adds one to the cell of (cube named, cube in the box when it ended). A policy that
follows the words fills the *diagonal*, the cells where the two agree; anything off the diagonal is a cube
moved that nobody asked for.

The report card of every `sort` grade has this matrix, one per suite, under *Per-instruction confusion*.
An episode that ends with two cubes in the box counts in both columns, so a row can add up to more than its
episodes.

## Three listeners with bad hearing

To see what the matrix shows, `listeners.py` builds three policies whose faults are known. Each drives the arm
with P1-style scripted control: the `sort` expert, which reads the cube positions from the simulator and
grasps and places reliably. They differ only in what they *hear*: a method `hear(instruction)` returns the
sentence the expert then acts on.

```python
class Swapped(Listener):
    """Hears green as blue and blue as green; red and yellow are right."""

    _SWAP: ClassVar[dict[str, str]] = {"green": "blue", "blue": "green"}

    def hear(self, instruction: str) -> str:
        """The instruction with green and blue exchanged."""
        return re.sub(r"\b(green|blue)\b", lambda word: self._SWAP[word.group(1)], instruction)
```

| Listener | What it hears | The real failure it stands for |
| --- | --- | --- |
| `expert` | every instruction, exactly | none: the ceiling |
| `deaf` | "Put the red cube in the box.", whatever was said | a policy that ignores its language input and settles on one habit |
| `swapped` | green as blue and blue as green | a colour word tied to the wrong cube |
| `parrot` | the 16 training sentences word for word; anything else becomes the red habit | a policy that memorised the wording instead of the colour |

`warmup.yaml` grades all four on 40 **validation seeds** (practice seeds you may use as often as you like,
never the exam), once with the training wordings (suite `nominal`) and once with the held-out paraphrases
(suite `held_out`): the same 40 scenes, naming the same cubes, in words like "Drop the blue block into the
container."

!!! question "Predict"

    Write down, for each listener, how many of the 40 `nominal` episodes you expect it to win, and what its
    confusion matrix will look like: which cells fill? Then the same for `held_out`. Which two listeners do
    you think the success rates alone will fail to tell apart?

**Run.** The listeners read the cube positions, so they need no camera, and the grade takes a few minutes
on a laptop (an estimate: it depends on how many processor cores yours has):

```bash
PYTHONPATH=. uv run benchtop grade warmup.yaml -p deaf=listeners:Deaf -p swapped=listeners:Swapped \
  -p parrot=listeners:Parrot -p expert=expert --no-videos --out outputs/warmup
```

`PYTHONPATH=.` lets the grader import `listeners.py` from the project folder; `-p name=module:Class` names
each policy. The output ends with the summary tables:

<!-- benchtop:output reference/warmup.txt -->
```text
Grading p6_language_in_the_loop · Language in the loop: warm-up with scripted listeners
⋮
Suites
Policy    Suite      Successes   Rate   95% interval
────────────────────────────────────────────────────
expert    nominal        40/40   1.00   [0.91, 1.00]
expert    held_out       40/40   1.00   [0.91, 1.00]
deaf      nominal        10/40   0.25   [0.14, 0.40]
deaf      held_out       10/40   0.25   [0.14, 0.40]
swapped   nominal        21/40   0.53   [0.37, 0.67]
swapped   held_out       21/40   0.53   [0.37, 0.67]
parrot    nominal        40/40   1.00   [0.91, 1.00]
parrot    held_out       10/40   0.25   [0.14, 0.40]

Comparisons
Suite      Difference         A − B     95% interval   Verdict
⋮
nominal    expert − parrot    +0.00   [−0.09, +0.09]   • cannot tell apart
held_out   expert − parrot    +0.75   [+0.57, +0.86]   ✓ expert is better
⋮
held_out   deaf − parrot      +0.00   [−0.19, +0.19]   • cannot tell apart
⋮
Report:  outputs/warmup/report.html
```

<figure class="chart-figure">
<div class="chart-scroll" tabindex="0" role="region" aria-labelledby="fig-p6-warmup-confusion">
--8<-- "projects/p6_language_in_the_loop/lesson/figures/warmup-confusion.svg"
</div>
<figcaption id="fig-p6-warmup-confusion">Confusion matrices of the warm-up for <code>deaf</code>, <code>swapped</code> and <code>parrot</code> on the training wordings, and <code>parrot</code> on the paraphrases (the expert's are a clean diagonal). Rows: the cube the instruction named; columns: the cube in the box when the episode ended, or an empty box; the named cube's cell is outlined and the tint grows with the cell's share of its row. Drawn by <code>tools/p6_lesson_figures.py</code> from <code>reference/warmup.json</code>, kept from the run above.</figcaption>
</figure>

**Explain.** Every listener moves *some* cube into the box in all 40 episodes; their motor skill is perfect.
Everything that differs is hearing, and each fault leaves its own shape in the matrix:

- **`deaf`** fills one column. It wins exactly the 10 episodes whose instruction named red, and in the other
  30 the wrong cube ends in the box. Its success rate measures nothing but how often red happened to be
  named.
- **`swapped`** fills the diagonal for red and yellow and swaps the green and blue cells: 21/40, the 10 red
  and 11 yellow episodes. As a single number, 53&nbsp;% looks like a mediocre policy that might improve with
  practice. The matrix shows a policy that is perfect on two colours and never right on the other two, which
  is why P6's Merit bar asks for at least 40&nbsp;% on *every* colour, not on average.
- **`parrot`** is indistinguishable from the expert on the training wordings (+0.00, "cannot tell apart"),
  then collapses to the deaf listener's 10/40 on the paraphrases. Only the second suite exposes it. That is
  the point of `held_out`, and of P6's Distinction question.

Two more things the run shows. First, a rate per colour rests on few episodes: in these 40 seeds green was
named 5 times and blue 14, because each episode draws its cube at random. The exam's 100 seeds give about 25
per colour, still too few for a lower bound to be firm, which is why the per-colour bar is a plain rate.
Second, look at `outputs/warmup/report.html`: its *Robustness* section lists `held_out` against `nominal`
as a "held-out wording" change, with an interval for the drop, just as P4 listed lighting.

!!! note "Two ways of counting a wrong cube"

    The confusion matrix counts what is in the box *when the episode ends*. The `wrong_object` metric, and
    the wrong-object rate of the Merit bar, count an episode as soon as another cube *enters* the box, even if
    it is taken out again. A policy that fixes its own mistakes can therefore have a clean matrix and a
    worse wrong-object rate.

## You keep

The warm-up's report card, `outputs/warmup/report.html`: three reference shapes (one column, swapped cells,
a diagonal that holds only for the training words) to compare your own policy's matrices against in
chapter&nbsp;6.
