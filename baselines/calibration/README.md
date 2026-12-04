# Threshold calibration evidence

Measured references behind the grading thresholds of P1–P3 and P7 (S38, [ADR-047 and ADR-048](../../docs/DECISIONS.md)).
Every threshold in [`thresholds.json`](thresholds.json) points at the reference values it was set against;
`calibrated` thresholds must be met by each of them with the stated margin and must reject the known-bad values
listed, `provisional` ones say what blocks them.

```bash
uv run python tools/calibration_evidence.py check          # every threshold against its evidence
```

| File | What it measures | How to reproduce |
| --- | --- | --- |
| `p1-kinematics.json` | Reference FK vs MuJoCo (1,000 configurations), DLS and mink IK on 200 targets, and two learner bugs | `uv run python tools/calibrate_kinematics.py` |
| `p1-expert.json` | The scripted `pick_lift` expert on 100 exam seeds: nominal, `object_mass` and `friction` at severities 1–3 | `benchtop grade baselines/calibration/rubrics/p1-expert.yaml -p expert --no-videos`, then `tools/calibration_evidence.py summarise` |
| `p2-dataset.json` | Doctor score and D11 grid coverage of the expert's 100 state-only `pick_place` demonstrations (and of its first 3, 25 and 50) | `uv run python tools/train_baselines.py data`, then `uv run python tools/calibrate_dataset.py` |
| `p3-tuning.json` | 10 practice grades (30 `val` seeds) of 7 trained CPU checkpoints, the best runs and the findings | `benchtop grade baselines/calibration/rubrics/p3-val30.yaml -p CHECKPOINT --no-videos` per run |
| `p3-resume.json` | The resumed S38's practice grades (30 `val` seeds): state-relative actions (`benchtop_mlp`, `benchtop_act`) and noise-injected demonstrations (`benchtop demo --noise`) | as `p3-tuning.json`; demonstrations with `benchtop demo pick_place --cameras none --episodes 400 --noise 1.0 --max-attempts 1000` |
| `p3-exam.json` | The candidate CPU policies on P3's 100 exam seeds; the best (MLP, 30-step chunks, 400 noise-injected demonstrations) sets P3's CPU Pass bar | `benchtop grade baselines/calibration/rubrics/p3-exam100.yaml -p CHECKPOINT --no-videos` per run |
| `golden/outcomes.json` | Per-episode outcomes of tiny CI checkpoints and the expert, pinned by `tests/test_calibration_golden.py` | `BENCHTOP_UPDATE_GOLDEN=1 uv run pytest tests/test_calibration_golden.py -m slow` |

Status (S38): P1 and P2 are calibrated and keep PLAN §5.3's values. P3's CPU Pass bar is calibrated from the
exam (ADR-048): the better of a learner's two CPU policies needs a Wilson lower bound of 0.30 (39 of 100); the
reference, an MLP trained once on 400 noise-injected demonstrations, succeeds 54 times (0.44), and the same
recipe on clean demonstrations 19 times (400) or 35 times (1,000); training-seed variance is not measured yet. PLAN's ACT-state bars (0.60, 0.80) move to the GPU
notebook path (ADR-022's fallback) and stay provisional, as does P7's fix-restores-success criterion until the
clinic's cases are measured with the reference.

Measured with MuJoCo 4.0.1, LeRobot 0.7.0 and torch 2.15 on the shared 8-core build machine (Linux x86-64).
Outcomes are deterministic per seed on one platform; MuJoCo may differ in the last bits on another, which can
move an episode's length by a step.
