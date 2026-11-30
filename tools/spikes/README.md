<!-- SPDX-FileCopyrightText: 2026 Benchtop Lab contributors -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Risk spikes

Small experiments kept in the repository (session S09). Each one answers a single go/no-go question
with measured numbers before the work that depends on it starts. A spike is a script, not a library:
it only *reads* the packages and never changes their defaults. Its results are committed as JSON under
`results/`, and its unit tests live in `tests/test_spike_*.py`.

## Spike A · Grasp physics

**Question.** Can a hand-written joint-space trajectory grasp a 3 cm cube with the vendored Menagerie
SO-101 and lift it, in at least 9 of 10 seeds? This de-risks `pick_lift` (PLAN §6.2): lift 5 cm, hold
1 s, 300 steps at 30 fps.

**Method.** Each seed resets a `BenchtopEnv` without cameras. The cube is placed by the episode's
`objects` stream: x 0.18–0.26 m and y ±0.06 m (inside the reach workspace), with any yaw. The
damped-least-squares IK solves three top-down tool poses (pre-grasp, grasp, lift), with the jaw axis
turned to the cube face nearest the radial direction. A min-jerk joint-space trajectory then runs
through `env.step` in LeRobot units: it opens the gripper to 50, descends, closes to 0, lifts 7 cm and
holds (203 steps). A seed succeeds when the cube is at least 5 cm above its resting height *and*
`benchtop_sim.grasp.grasp_check` reports it grasped, for 30 consecutive steps.

The variants change only spike parameters: the cube region and yaw, the approach, and physics values
written into the compiled model (cube mass, contact friction, gripper force). Two controls must fail: one
never closes the gripper, the other never lifts.

```bash
uv run python tools/spikes/spike_a_grasp.py                   # baseline + variants, seeds 0-9
uv run python tools/spikes/spike_a_grasp.py --baseline-only --seeds 200 --out /tmp/a200.json
uv run pytest tests/test_spike_a_grasp.py -m "slow or not slow" -q
```

Results: `results/spike_a_grasp.json` holds the machine info, the per-seed metrics (lift, slip in the
tool frame, final contacts, grip force, jaw and table penetration, IK error) and n/N with the verdict
for each variant. The content is deterministic, with no timestamps.

**Outcome (MuJoCo 4.0.1).** Baseline: **10/10, GO**. A separate 200-seed baseline run also scored 200/200.
Every harder placement and every physics-margin variant scored 10/10. The exception is the deliberate
stress case (100 g cube, friction 0.2, gripper limited to 0.2 N·m), which scored 0/10. Both controls
scored 0/10, as they should.

## Spike B · CPU training budget

**Question.** Can P3's ACT policy (state + `environment_state`, no images) train on an 8-core CPU inside
the provisional budget of PLAN §5 (under 45 minutes)? This de-risks P3 and the M6 reference baselines.

**Method.** The script writes a P3-sized synthetic dataset with LeRobot's own writer: 50 episodes of
about 300 frames at 30 fps (14,807 frames), with a 6-value state, a 14-value `environment_state` (cube
and box poses) and smooth pick-and-place-like joint trajectories. It then runs the real `lerobot-train`
CLI for 200 ACT steps per variant on the CPU (batch 8, LeRobot's default; no evaluation, checkpoints,
tracking or uploads; `HF_HUB_OFFLINE=1`). The steady time per step is the median of LeRobot's own
`step_s` log windows after a 50-step warm-up, and the P3 recipe (20,000 steps × batch 8, about seven
passes over the data) is extrapolated as start-up overhead plus steps × step time.

```bash
uv run --with 'accelerate>=1.14,<2' python tools/spikes/spike_b_cpu_training.py
uv run pytest tests/test_spike_b_cpu_training.py -q        # parsing, statistics and the decision rule
```

`lerobot-train` needs `accelerate` (the `lerobot[training]` extra), which the workspace does not
install, so the command adds it to a temporary overlay environment.

**Outcome (8-core Intel Xeon, torch 2.15 with 8 threads, LeRobot 0.7.0, 1 Dec 2026).**

| Variant | Changes from ACT's defaults | Parameters | s/step | 20k steps |
| --- | --- | ---: | ---: | ---: |
| `act_default` | none (dim_model 512, feed-forward 3200, 4 encoder layers, chunk 100) | 40.2 M | 0.421 | 141 min |
| `act_small` | dim_model 256, feed-forward 1024, 2 VAE-encoder layers | 5.9 M | 0.184 | 62 min |
| `act_tiny` | `act_small` plus 2 encoder layers and chunk 50 | 4.3 M | 0.109 | 36 min |

Data loading is under 1% of a step (`data_s` 0.002–0.003 s), so the time is the model's forward and
backward passes. Verdict: **GO with a smaller ACT**. Default ACT fits only about 6,400 steps in 45
minutes; `act_tiny` fits about 24,700. ADR-022 records the decision; M6 confirms the step count with a
real learning curve and the success rate.
