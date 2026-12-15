<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# P7 recorded runs

Every command output the P7 lesson quotes is one of these files, included into the lesson verbatim (trailing
spaces stripped), so the lesson cannot drift from what was run. They were recorded on 9 December 2026 (S56)
on the 8-core build machine without a GPU, shared with four other build lanes (load average 11 to 14), from
`projects/p7_debugging_clinic/` with `NO_COLOR=1 COLUMNS=100`.

The worked example is **seed 0**: its answer key is printed in the lesson, so a learner must use another seed.

| File | Command |
| --- | --- |
| `clinic-list.txt` | `uv run benchtop clinic list` |
| `generate-seed0.txt` | `time uv run benchtop clinic generate --seed 0 --out outputs/cases` (the table and the time) |
| `doctor-seed0-case-N.txt` | from `outputs/cases/case-N`: `uv run benchtop data check dataset --calibration-reference dataset/meta/benchtop/calibration-reference.json` |
| `probes-seed0.txt` | `uv run python lesson/code/probes.py outputs/cases` |
| `fix-stats-case-6.txt` | a copy of case-6 in `outputs/fixes/case-6`, from that folder: `time uv run lerobot-edit-dataset --repo_id local/dataset --root dataset --new_repo_id local/dataset --new_root dataset --operation.type recompute_stats --operation.overwrite true` (absolute paths shortened to `./`, progress bars removed) |
| `doctor-seed0-case-6-fixed.txt` | the doctor's command above, on the fixed copy |
| `probes-seed0-fixed.txt` | the solution's `fix_case.py` on every case into `outputs/fixes/` (chapter 4's commands; `--lag 5`, `--offset −15`, the 20 episodes `probes.py --episodes` lists dropped from case-3), then `uv run python lesson/code/probes.py outputs/fixes` (S57) |
| `doctor-seed0-fixed.txt` | the doctor's command above in `outputs/fixes/case-4`, `case-5` and `case-6`, lines D6, D16, D17 and the score (S57) |
| `grade-seed0.txt` | `uv run benchtop grade .` with the worked example's sheet (`worked-sheet-seed0.yaml`) and reflections (re-recorded 15 December 2026, S57, when `fixes_restored` gained its value) |

`tests/test_p7_reference.py` checks the facts the lesson states against these files, and that the answer key
the lesson prints is `benchtop_lab.clinic.assign(0)`.
