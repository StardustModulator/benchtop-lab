<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P1 starter: your package `p1`

Everything you write for P1 goes in `p1/`. Run every command from the project folder,
`projects/p1_kinematics/`.

| File | What you complete | TODO | Chapter |
| --- | --- | --- | --- |
| `p1/kinematics.py` | `fk(q_deg)`: the TCP position, metres, from five angles in degrees | 1 | 2 |
| `p1/kinematics.py` | `jacobian(q_deg)`: the 3 × 5 position Jacobian, metres per radian | 2 | 3 |
| `p1/ik.py` | `ik(target_m, start_deg, rotation=None)`: five angles in degrees, inside the limits | 3 | 4 |
| `p1/kinematics.py` | `frames(q_deg)`: the TCP transform and each joint's frame (`fk()` then uses it) | 4 | 5 |
| `p1/ik.py` | the optional `rotation` target in `ik()` | 5 | 5 |
| `p1/expert.py` | the class `PickLiftFSM` (`bind`, `reset`, `act`) | 6 | 5 |

The rest is given: the model and its joint limits, `transform()` and `rot_z()` (chapter 2), the solver's
constants, and the expert's helpers `cube_pose()`, `jaw_heading()`, `top_down_rotation()` and `min_jerk()`.
Until you finish a TODO its function raises an error that names the chapter, and the unfinished expert
holds the arm still.

Use only `obs["agent_pos"]`, `obs["environment_state"]` and your own `fk()`, `jacobian()` and `ik()`, not
Benchtop Lab's `benchtop_sim.kinematics`, `benchtop_sim.ik` or `benchtop_sim.experts` (chapter 5's honour
rule).

## Test, measure, grade

```bash
uv run pytest starter/tests -q                  # 16 tests; 12 fail or error until every TODO is done
uv run python tools/check_kinematics.py         # measures fk() and ik(), writes checks.json (chapter 6)
PYTHONPATH=starter uv run benchtop grade practice.yaml -p p1.expert:PickLiftFSM --out outputs/practice
PYTHONPATH=starter uv run benchtop grade rubric.yaml -p p1.expert:PickLiftFSM --out outputs/grade
```

Run a single file of tests while you work on one function, for example
`uv run pytest starter/tests/test_kinematics.py -q -k fk`. The tests use validation seeds only; the
grade's exam seeds stay unseen until chapter 6.
