<!-- SPDX-License-Identifier: CC-BY-4.0 -->

## failure_modes

My expert succeeded on 88 of 100 `noise` episodes (action noise at severity 2), a rate of 0.88 with a 95 %
interval from 0.80 to 0.93, against 100 of 100 on `nominal`, `mass` and `friction`. The stage funnel shows
where the twelve failures began: all 100 episodes reached `reach`, 93 reached `grasp`, 89 `lift` and 88
`hold`. The report card puts 7 failures in `missed_grasp`, 3 in `dropped_in_transport`, 1 in
`unstable_grasp` and 1 in `timeout_hesitation`.

I graded without videos, so instead of watching I replayed all twelve failed seeds outside the grader with
the same noise, sending float32 actions as the grader does. Every replay ended at the same stage and step
as its graded episode, so the traces below are those episodes (`reference/failure-evidence.txt`).

The most common failure, `missed_grasp`, began in `reach`: the jaws never pinched the cube. In seed
6171956578112714468 the cube had moved 0.1 mm when the descent began and 26.6 mm when the jaws began to
close, although the TCP was 1.3 mm from the grasp point: the jaws closed where the cube had been. The
reading settled at 0.0, so my grasp check reopened and re-planned, and each descent pushed the cube again
until the third close at step 288 ran out of time. The second most common, `dropped_in_transport`, began
in `grasp`. In seed 5384452776497663855 the jaws closed on a cube already pushed 4.6 mm, read 14.9 and
lifted, but nine steps later the reading fell to 3.9 with the cube back on the table. The
`timeout_hesitation` episode is the same story: a pinch that slipped out seven steps into the lift, after
which my expert held an empty gripper until step 300, because it never reads the gripper after `lift`.

The mechanism is the grasp's lopsided margin. Without noise, as the jaws start to close, the fixed jaw is
4.5 mm from the cube and the moving jaw 29.6 mm. Severity 2 draws a standard deviation of 0.5 to 1.0
degrees per joint, every step. My `jacobian()` at a grasp 22 cm in front of the base gives 3.2, 3.2, 4.5
and 2.8 mm at the TCP per degree of the first four joints: 7.0 mm root-sum-square when each joint is off by
an independent degree. A one-sigma error is therefore 3.5 to 7.0 mm, about the fixed jaw's whole margin,
and in 11 of the 12 failures the cube had been pushed at least 9.9 mm before the first close.

The change I propose is to centre the cube between the jaws: move the grasp point 12.6 mm (half of 29.6
minus 4.5) along the jaw axis towards the moving jaw, which leaves about 17 mm on each side, more than
twice the 7.0 mm. The evidence would be `practice.yaml`: today the expert scores 28 and 16 of 30 under
noise severities 2 and 3 (`reference/practice.txt`, recorded in `reference/practice-results.json`). Since 16 of 30 has an interval up to 0.70, I would want severity 3 at 25 of 30
or more (interval from 0.66) before believing it, with `nominal` still at 30 of 30. The change could
break the pinch itself: the moving jaw would now slide the cube about 12 mm towards the fixed jaw before it
is held, which can turn it, and a turned cube is pinched on its edges and slips. A wrong sign on the offset
would put the fixed jaw on top of the cube every time, which `nominal` would show at once.
