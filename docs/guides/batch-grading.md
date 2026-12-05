---
title: Batch grading
description: Grade a class's submissions with benchtop grade --batch inside a Docker container with no network, read-only submissions and pickled checkpoints refused.
---

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Batch grading

`benchtop grade PROJECT --batch SUBMISSIONS` grades every student's submission for a project and writes one
`results.json` per student plus a `grades.csv` for your spreadsheet. Run it inside the grader container, so
code you did not write runs with no network and cannot change the submissions.
{ .lead }

Grading executes what students hand in: LeRobot checkpoints are loaded through PyTorch, and checkpoints are a
common way to smuggle code (a pickled file runs whatever it carries when loaded). The batch flow narrows that
down in layers:

- **Only safetensors checkpoints.** Each submission is graded from its `policy/` folder (or
  `policies/<name>/` when the rubric grades several named policies), which must hold a LeRobot
  `pretrained_model/` (`config.json`, `model.safetensors`, processor files). A submission that contains any
  file only `pickle` can load (`.pt`, `.pth`, `.bin`, `.pkl`, `.pickle`, `.ckpt`, `.joblib`, `.dill`) is
  refused, as is one that is, or contains, a symbolic link out of its folder. Processor files may only name
  LeRobot's registered steps: a step given by Python class path (which LeRobot would import and call) is
  refused. Python policies (`module:object`) and Hub downloads are not accepted in batch mode.
- **These checks narrow the risk; the container is the boundary.** Loading a model still runs PyTorch and
  LeRobot code on student-controlled data, so run batches inside the grader container.
- **Read-only submissions.** The grader never writes into the submissions folder; outputs go to `--out`, which
  must be outside it.
- **The container** adds no network, a read-only root file system, no Linux capabilities and an unprivileged
  user.

## Lay out the submissions

One folder per student, each a copy of the files the rubric asks for:

```text
submissions/
  ada/
    policy/                  # the pretrained_model/ folder lerobot-train wrote
    reflections.md           # one "## <reflection id>" section per answer
    checks.json              # if the project has checks
    outputs/scaling.png      # artifacts at the paths the rubric gives
  grace/
    ...
```

Folder names become the rows of `grades.csv`; folders whose name starts with `.` are skipped. For a project
that grades no policy (P0) there is no `policy/` folder: each submission holds the project's `outputs/` and
`reflections.md`, and the project's checker measures the checks from those files (each submission's own
`checks.json` is ignored); the measured values are saved in `OUT/<student>/checks.json`.

## Build the image

From the repository root (the image holds the locked dependencies, CPU PyTorch and every project's rubric):

```bash
docker build -f docker/grader/Dockerfile -t benchtop-grader .
```

## Grade

```bash
mkdir -p grades
docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL --user "$(id -u):$(id -g)" \
  --security-opt no-new-privileges --pids-limit 512 \
  -v "$PWD/submissions:/submissions:ro" -v "$PWD/grades:/grades" \
  benchtop-grader p3_first_policy --batch /submissions --out /grades
```

What each flag does:

| Flag | Why |
| --- | --- |
| `--network none` | Nothing a submission runs can reach the network |
| `--read-only --tmpfs /tmp` | The image cannot be modified; scratch files live in memory |
| `-v …:/submissions:ro` | Submissions are mounted read-only |
| `--cap-drop ALL`, `no-new-privileges` | No Linux capabilities, no privilege escalation |
| `--user "$(id -u):$(id -g)"` | Results in `grades/` belong to you, not to root |
| `--pids-limit 512` | A runaway submission cannot fork without bound |

Episodes render with OSMesa (software OpenGL), so no GPU or display is needed, and image checkpoints load
without fetching torchvision's ImageNet weights (the checkpoint's own weights replace them anyway). Add `--no-videos` to skip the
failure videos and finish faster, `--episodes 20` for a quick practice pass, and `--workers N` to set the
processes per suite (the default uses every processor but one).

The output lists each submission and its grade, and ends with the summary:

```text
Submissions
Submission   Grade          Note
ada          ✓ Merit
bob          ✕ not graded   Submission bob has no checkpoint at policy/. Put the folder lerobot-train
                            writes (pretrained_model/) at policy/.
eve          ✕ not graded   Submission eve contains files batch grading refuses: policy/model.pt. Submit
                            safetensors checkpoints (pretrained_model/) and plain files only.
Graded 1 of 3. Summary: /grades/grades.csv
```

One submission's problem never stops the batch; it is recorded in its row and the next one starts. The exit
status is 0 only when every submission was graded.

## What you get

```text
grades/
  grades.csv                 # submission, grade, official, results, error
  ada/results.json           # the full results, as benchtop grade writes them
  ada/report.html            # the student's report card (and report.md), with their reflections
  ada/artifacts/videos/...   # failure videos, when filmed
  ada/episodes/...           # resume files
```

Rerunning the same command after an interruption resumes each submission where it stopped. To check a single
result later, verify it against the same submission folder, inside the container too:

```bash
docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL --user "$(id -u):$(id -g)" \
  -v "$PWD/submissions:/submissions:ro" -v "$PWD/grades:/grades:ro" \
  benchtop-grader p3_first_policy --verify /grades/ada/results.json --submission /submissions/ada
```

Verification never runs Python code or downloads a model because a results file names it.

Batch grading guards against *accidents and casual tampering*. The exam seeds come from the project's exam salt,
which is public in an open-source course; set a private `exam_salt` in your copy of the rubric if students
should not be able to compute the exam seeds in advance.
