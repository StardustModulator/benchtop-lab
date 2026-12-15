---
title: Comparing two policies
description: How Benchtop Lab decides whether one policy really succeeds more often than another, with Newcombe's interval for a difference of two success rates.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Comparing two policies

Projects P3 to P5 ask whether one policy succeeds more often than another. Benchtop Lab answers with an interval
for the *difference* of the two success rates and names a better policy only when that interval excludes zero.
{ .lead }

This page builds on the [Wilson score interval](wilson-interval.md); read that first if the terms *point
estimate* and *confidence interval* are new.

## The overlap trap

The tempting shortcut is to put the two Wilson intervals side by side and call it a tie whenever they overlap.
That shortcut errs one way: overlapping intervals do not mean the rates are equal, and the overlap test misses
real differences because it is far stricter than a 95% test of the difference.

!!! question "Predict"

    Policy A succeeds in 56 of 70 episodes (80%) and policy B in 48 of 80 (60%). Their 95% Wilson intervals
    overlap. Can you conclude that A succeeds more often than B?

| Policy | Successes | Episodes | Point estimate | 95% Wilson interval |
| --- | ---: | ---: | ---: | ---: |
| A | 56 | 70 | 0.80 | <span class="interval">[0.692, 0.877]</span> |
| B | 48 | 80 | 0.60 | <span class="interval">[0.490, 0.700]</span> |

The intervals share the stretch from 0.692 to 0.700, yet the interval for the difference, below, runs from
$+0.05$ to $+0.33$: the data do support A having the higher success rate. These counts are the first worked
example in Newcombe (1998), not results from a Benchtop Lab run.

## Newcombe's interval for a difference

Write $\hat{p}_A$ and $\hat{p}_B$ for the two observed rates, $d = \hat{p}_A - \hat{p}_B$ for their difference,
and $[l_A, u_A]$ and $[l_B, u_B]$ for their Wilson intervals. Newcombe's hybrid score interval (method 10 of his
1998 comparison of eleven methods) combines the two Wilson intervals:

$$
\begin{aligned}
\text{lower} &= d - \sqrt{(\hat{p}_A - l_A)^2 + (u_B - \hat{p}_B)^2} \\
\text{upper} &= d + \sqrt{(u_A - \hat{p}_A)^2 + (\hat{p}_B - l_B)^2}
\end{aligned}
$$

Each square root adds the distance from a rate to the end of its own interval that pulls the difference
furthest in that direction. The interval inherits the Wilson interval's good behaviour: it stays between
$-1$ and $+1$ and keeps a sensible width with few episodes and with rates near 0 or 1.

Run it (`uv run python`, then type the lines after `>>>`; long output lines are
wrapped here to fit the page):

```pycon
>>> from benchtop_core.stats import describe_difference, newcombe_interval
>>> interval = newcombe_interval(56, 70, 48, 80)
>>> round(interval.low, 4), round(interval.high, 4)
(0.0524, 0.3339)
>>> print(describe_difference(56, 70, 48, 80).headline)
A has the higher success rate: A − B is +20 percentage points (95% interval +5
to +33), and the interval excludes zero.
```

??? example "Explain: where the square roots come from"

    From the table, $\hat{p}_A - l_A = 0.800 - 0.692 = 0.108$ and $u_B - \hat{p}_B = 0.700 - 0.600 = 0.100$,
    so the lower bound is $0.200 - \sqrt{0.108^2 + 0.100^2} = 0.200 - 0.147 = 0.053$. The other side gives
    $0.200 + \sqrt{0.077^2 + 0.110^2} = 0.334$. The printed bounds differ in the last digit only because the
    table rounds the Wilson bounds to three places.

## When the answer is "not yet"

With few episodes, even a sizeable gap can stay unresolved:

```pycon
>>> result = describe_difference(9, 10, 8, 10)
>>> print(result.headline)
These episodes cannot tell A and B apart: A − B is +10 percentage points, but
the 95% interval (−24 to +42) includes zero.
>>> for sentence in result.details:
...     print(sentence)
A succeeded in 9 of 10 episodes (90%), B in 8 of 10 (80%).
An interval that includes zero is not evidence that the two are equal; the
difference is too small to resolve with this many episodes.
If the rates held at 90% and 80%, about 100 episodes per policy would resolve
a difference this size.
```

The last sentence comes from `episodes_to_separate`, a planning estimate in the same spirit as the ones on the
Wilson page: it assumes both observed rates hold exactly, so a real comparison should plan for more.

## How Benchtop Lab uses it

- A comparison run grades both policies on the same suites and seeds and reports the Newcombe interval for each
  suite ([PLAN §7.5](../PLAN.md#75-comparisons)).
- Report cards say "`A` is better" only when the interval excludes zero, and otherwise "No detectable
  difference". They never call a winner from overlapping intervals.
- The module behind the interval and `describe_difference`, `benchtop_core.stats`, is tested against every
  method-10 (hybrid score) value in Newcombe's Table II.

## Limits to keep in mind

The interval assumes the two sets of episodes are independent. A comparison run uses the same seeds for both
policies, and a scene that is hard for one policy is usually hard for the other; ignoring that pairing makes the
interval wider than it needs to be, so it errs towards "cannot tell apart" rather than towards a false winner.
Like the Wilson interval, it covers evaluation sampling only: two training runs of the same recipe can differ by
more than the interval suggests, which only training more than once can measure.

## Where it is used

- [P3 chapter 6](../projects/p3_first_policy/06-compare-on-the-exam.md): the MLP and ACT on the same exam.
- [P4 chapter 6](../projects/p4_seeing_is_believing/06-grade-and-hand-in.md): the wrist-camera ablation.
- [P5 chapter 3](../projects/p5_when_averaging_fails/03-measure-mode-coverage.md) and
  [chapter 6](../projects/p5_when_averaging_fails/06-grade-and-hand-in.md): Diffusion Policy against ACT.

## Reference

Newcombe, R. G. (1998). Interval estimation for the difference between independent proportions: comparison of
eleven methods. *Statistics in Medicine*, 17(8), 873–890.
