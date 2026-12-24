<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Reference datasets

Scripted-expert demonstrations of every Benchtop Lab task on a simulated SO-101 arm, each checked by the
dataset doctor (every check, cameras included; each must score at least 95). This folder holds what describes
them: one card (`README.md`, licence CC BY 4.0) and one doctor report (`doctor-report.md`, `.json`) per task,
and `manifest.json`, which records each dataset's size, score and data digest. The datasets themselves are
built on your machine (they are not committed and not on the Hugging Face Hub):

```bash
uv run python tools/reference_datasets.py build    # all seven tasks, in parallel; resumes if interrupted
uv run python tools/reference_datasets.py verify   # do your datasets hold the same data as the manifest?
```

<!-- reference-datasets:start -->
| Task | Episodes | Frames | Time | Seeds left out | Doctor score | Card |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `reach` | 30 | 1,387 | 0.8 min | 0 | 100/100 | [card](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/reach/README.md) · [report](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/reach/doctor-report.md) |
| `push` | 30 | 4,861 | 2.7 min | 0 | 95/100 | [card](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/push/README.md) · [report](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/push/doctor-report.md) |
| `pick_lift` | 30 | 5,180 | 2.9 min | 0 | 100/100 | [card](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/pick_lift/README.md) · [report](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/pick_lift/doctor-report.md) |
| `pick_place` | 30 | 7,796 | 4.3 min | 0 | 100/100 | [card](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/pick_place/README.md) · [report](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/pick_place/doctor-report.md) |
| `sort` | 30 | 7,796 | 4.3 min | 0 | 100/100 | [card](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/sort/README.md) · [report](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/sort/doctor-report.md) |
| `stack` | 30 | 8,014 | 4.5 min | 0 | 100/100 | [card](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/stack/README.md) · [report](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/stack/doctor-report.md) |
| `obstacle_place` | 30 | 8,716 | 4.8 min | 0 | 97/100 | [card](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/obstacle_place/README.md) · [report](https://github.com/StardustModulator/benchtop-lab/blob/main/baselines/datasets/obstacle_place/doctor-report.md) |
| **All** | **210** | **43,750** | **24.3 min** | | | |
<!-- reference-datasets:end -->

The full guide, with what is in each dataset, how long a build takes and how to use one, is the
[Reference datasets](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/reference-datasets.md) page.
