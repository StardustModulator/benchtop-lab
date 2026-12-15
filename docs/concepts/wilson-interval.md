---
title: Wilson score interval
description: Why Benchtop Lab reports a success rate with a 95% Wilson interval and grades on its lower bound.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Wilson score interval

A success rate measured on a handful of episodes is an estimate, not a fact. The Wilson score interval says how
far the true rate could plausibly be from what you measured. Benchtop Lab reports it with every success rate and
grades on its lower bound.
{ .lead }

## The problem

You run a policy for 10 episodes and it succeeds 7 times. Is the policy "70% good"?

!!! question "Predict"

    Before reading on, write down the lowest true success rate you think is still consistent with seeing 7
    successes in 10 episodes.

Each episode either succeeds or fails, so the number of successes in $n$ independent episodes follows a binomial
distribution with an unknown true success rate $p$. The **point estimate** is the fraction you observed,
$\hat{p} = k / n$ for $k$ successes. A **confidence interval** is a range computed from the data that, over many
repetitions of the experiment, contains the true $p$ a stated fraction of the time (here 95%).

## The formula

For $k$ successes in $n$ episodes, with $\hat{p} = k/n$ and $z = 1.96$ for a 95% interval:

$$
\frac{\hat{p} + \dfrac{z^2}{2n}}{1 + \dfrac{z^2}{n}}
\;\pm\;
\frac{z}{1 + \dfrac{z^2}{n}} \sqrt{\frac{\hat{p}\,(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}
$$

The first term is the centre of the interval. It is pulled from $\hat{p}$ towards one half, strongly when $n$ is
small and hardly at all when $n$ is large. The second term is the half-width, which shrinks roughly as
$1/\sqrt{n}$.

## A worked example

The same 70% point estimate, measured on more and more episodes:

| Successes | Episodes | Point estimate | 95% Wilson interval | Lower bound |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 10 | 0.70 | <span class="interval">[0.40, 0.89]</span> | 0.40 |
| 35 | 50 | 0.70 | <span class="interval">[0.56, 0.81]</span> | 0.56 |
| 70 | 100 | 0.70 | <span class="interval">[0.60, 0.78]</span> | 0.60 |
| 140 | 200 | 0.70 | <span class="interval">[0.63, 0.76]</span> | 0.63 |

Seven out of ten is consistent with a policy that fails more often than it succeeds. To claim "at least 60%"
with this method you need about 100 episodes at a 70% observed rate.

??? example "Explain: check the first row by hand"

    With $k = 7$, $n = 10$ and $z = 1.96$: $z^2 = 3.8416$, so $1 + z^2/n = 1.38416$.

    Centre: $(0.7 + 0.19208) / 1.38416 = 0.6445$.

    Half-width: $(1.96 / 1.38416) \times \sqrt{0.021 + 0.009604} = 1.4160 \times 0.17494 = 0.2477$.

    Interval: $0.6445 \pm 0.2477$, which is $[0.397,\ 0.892]$.

## Why not the textbook interval?

The interval most courses teach first, $\hat{p} \pm z\sqrt{\hat{p}(1-\hat{p})/n}$ (the Wald interval), breaks in
exactly the situations robot evaluation produces: few episodes and success rates near 0 or 1.

| Result | Wald interval | Wilson interval |
| --- | ---: | ---: |
| 10 of 10 | <span class="interval">[1.00, 1.00]</span> | <span class="interval">[0.72, 1.00]</span> |
| 0 of 10 | <span class="interval">[0.00, 0.00]</span> | <span class="interval">[0.00, 0.28]</span> |
| 7 of 10 | <span class="interval">[0.42, 0.98]</span> | <span class="interval">[0.40, 0.89]</span> |

Ten successes out of ten do not prove a policy never fails, yet the Wald interval has zero width there. The
Wilson interval stays inside 0 to 1 and keeps a sensible width at the extremes.

## How Benchtop Lab uses it

- Every success rate in a report card is shown with its 95% Wilson interval.
- Grade thresholds are compared with the **lower bound**, so more evaluation episodes can only help a policy
  that deserves the grade ([ADR-006](../DECISIONS.md#adr-006-thresholds-use-the-wilson-95-lower-bound-and-are-calibrated-from-measurements)).
- LeRobot's own evaluation reports the same interval, so numbers from the two tools are comparable.

## Planning an evaluation

Because grades use the lower bound, two planning questions come up before every evaluation: how many successes
does a criterion need, and how many episodes would give a useful answer?

!!! question "Predict"

    A policy succeeds in 12 of 20 episodes (60%) and the criterion asks for a lower bound of at least 40%.
    Does it pass? If not, how many episodes at the same rate would it take?

Run it with the statistics module that the grader uses (`uv run python`, then type the lines after `>>>`; long output lines are
wrapped here to fit the page):

```pycon
>>> from benchtop_core.stats import describe_threshold, episodes_for_width, min_successes
>>> min_successes(20, 0.40)
13
>>> result = describe_threshold(12, 20, threshold=0.40)
>>> print(result.headline)
Does not meet the criterion yet: the lower bound of the 95% interval is 38%,
below the required 40%.
>>> for sentence in result.details:
...     print(sentence)
The criterion uses the lower bound rather than the observed rate (60%), so a
lucky streak cannot pass.
With 20 episodes, a lower bound of at least 40% needs at least 13 successes.
If the rate held at 60%, about 24 episodes in total would lift the lower bound
to 40%; new episodes vary, so plan for more.
>>> episodes_for_width(0.70, 0.10)
320
```

Sentences and report cards round a lower bound *down* and an upper bound *up*, so a printed interval never
looks better than it is: 12 of 20 has a lower bound of 0.387, shown as 38%, not 39%.

??? example "Explain: why 13, why 24 and why 320"

    `min_successes` is exact: with 20 episodes the Wilson lower bound is $0.387$ for 12 successes and $0.433$
    for 13, so 13 is the fewest that clears $0.40$.

    `episodes_to_clear` (used for the last sentence) and `episodes_for_width` are *planning estimates*. They
    assume the observed rate stays exactly the same as more episodes are run. A fresh sample will wander around
    the true rate, so a policy that really succeeds 60% of the time has only about an even chance of clearing
    the bar after 24 episodes. Treat the answer as the least you should plan for.

    The interval narrows roughly as $1/\sqrt{n}$, so halving its width takes about four times as many
    episodes: at a 70% rate, a 10-point-wide interval needs 320 episodes.

The numbers on this page are checked by the test suite against the module, and the module is checked against
LeRobot's `wilson_interval` and against the published values in Newcombe (1998).

## Limits to keep in mind

The interval assumes episodes are independent and drawn from the conditions you care about. It says nothing
about scenes the evaluation never sampled, which is why the grader also runs held-out seeds and perturbation
suites.

## Where it is used

- Every graded project: each report card shows success rates with this interval, and Pass, Merit and
  Distinction compare its lower bound with the rubric's bar.
  [P1 chapter 6](../projects/p1_kinematics/06-grade-your-expert.md)
  and [P3 chapter 3](../projects/p3_first_policy/03-grade-and-read-the-report.md) read it step by step.
- [P8's real evaluation](../reference/real-eval.md), where 20 filmed trials make the interval wide.
- [Comparing two policies](comparing-policies.md), the primer after this one.
