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
<!-- reference-datasets:end -->

The full guide, with what is in each dataset, how long a build takes and how to use one, is the
[Reference datasets](https://stardustmodulator.github.io/benchtop-lab/reference/reference-datasets/) page.
