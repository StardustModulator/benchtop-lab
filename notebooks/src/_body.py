# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
# The cells every GPU notebook shares, after its own header (tools/notebooks.py joins them; ADR-050).
# The header defines RECIPE, EXTRAS, REPO, REF, ROOT, DRY_RUN and MEASURE, and COMPARE when its recipe trains
# a comparison policy (P5; read with globals().get, so the other headers need not define it).

# %% [markdown]
# ## 1 · Install Benchtop Lab
#
# On Kaggle and Colab this cell clones the repository and installs its six packages with `pip`, plus any
# LeRobot extra the recipe needs. It takes a few minutes and is skipped when Benchtop Lab is already
# installed (on your own machine, or on a second run in the same session). Rendering uses the GPU's EGL
# driver, so `MUJOCO_GL` is set to `egl` before anything imports MuJoCo.

# %%
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
PACKAGES = (
    "benchtop-core",
    "benchtop-sim",
    "benchtop-grade",
    "benchtop-data",
    "benchtop-real",
    "benchtop-lab",
)
EXTRA_MODULES = {"smolvla": "transformers"}

# The same rule as benchtop_lab.notebooks.detect_platform, which is not importable until the install below.
hosted = any(os.environ.get(name) for name in ("KAGGLE_KERNEL_RUN_TYPE", "COLAB_RELEASE_TAG", "COLAB_GPU"))
if importlib.util.find_spec("benchtop_lab") is None:
    if not hosted:
        raise RuntimeError(
            "Benchtop Lab is not installed in this Python. On your own machine, from the repository: "
            "uv sync --all-packages --all-groups, then uv run python tools/notebooks.py run " + RECIPE
        )
    source = Path(tempfile.gettempdir()) / "benchtop-lab"  # not in /kaggle/working: keep it out of the output
    if not source.exists():
        git = shutil.which("git") or "/usr/bin/git"
        subprocess.run([git, "clone", "--depth", "1", "--branch", REF, REPO, str(source)], check=True)
    folders = [str(source / "packages" / name) for name in PACKAGES]
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *folders], check=True)
missing = [extra for extra in EXTRAS if importlib.util.find_spec(EXTRA_MODULES[extra]) is None]
if missing:
    if not hosted:
        raise RuntimeError(
            f"This recipe needs LeRobot's {', '.join(missing)} extra. Install it into this environment: "
            f"uv pip install 'lerobot[{','.join(missing)}]>=0.7,<0.8'"
        )
    spec = f"lerobot[{','.join(missing)}]>=0.7,<0.8"
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", spec], check=True)
importlib.invalidate_caches()
print("Benchtop Lab is installed.")

# %% [markdown]
# ## 2 · Check the GPU
#
# The recipe was sized for one 16 GB NVIDIA T4, the GPU Kaggle and Colab give for free. The T4 (compute
# capability 7.5) has no native **bfloat16**, so training uses **fp16 mixed precision**: weights stay in fp32,
# most maths runs in fp16, and a gradient scaler keeps small gradients from rounding to zero. Newer GPUs
# (compute capability 8.0 or more) get bf16 instead. The dry run always uses the CPU and full fp32.

# %%
from benchtop_core.compat import choose_precision, describe_accelerator, lerobot_version
from benchtop_core.errors import BenchtopError
from benchtop_lab import __version__ as benchtop_version
from benchtop_lab.notebooks import (
    default_root,
    detect_platform,
    display_command,
    get_recipe,
    plan_run,
    practice_rubric,
    run_step,
    spec_rows,
)

platform = detect_platform(os.environ)
accelerator = describe_accelerator()
if accelerator.device != "cuda" and not DRY_RUN:
    raise BenchtopError(
        f"This notebook trains on a CUDA GPU, and this session has {accelerator.name}.",
        cause="no GPU accelerator is switched on for the session.",
        fix="Kaggle: Settings, Accelerator, GPU T4 x2. Colab: Runtime, Change runtime type, T4 GPU. "
        "Then restart the session and run all cells.",
    )
device = "cpu" if DRY_RUN else "cuda"
precision = "no" if DRY_RUN else choose_precision(accelerator)
memory = "n/a" if accelerator.memory_gib is None else f"{accelerator.memory_gib:.1f} GiB"
capability = "n/a" if accelerator.capability is None else ".".join(map(str, accelerator.capability))
print(
    spec_rows(
        [
            ("Platform", platform),
            ("Accelerator", f"{accelerator.name} × {max(accelerator.count, 1)}"),
            ("Memory", memory),
            ("Compute capability", capability),
            ("Native bf16", "yes" if accelerator.bf16_native else "no"),
            ("Training device", device),
            ("Mixed precision", precision),
            ("Mode", "CPU dry run (tiny sizes)" if DRY_RUN else "full recipe"),
            ("torch", accelerator.torch_version),
            ("LeRobot", lerobot_version().installed or "not installed"),
        ]
    )
)

# %% [markdown]
# ## 3 · The plan
#
# Four commands, each also runnable in a terminal: **record** demonstrations with the scripted expert,
# **strip** the object poses (`observation.environment_state`) so the policy has to *see* the objects,
# **train** with the stock `lerobot-train`, and **grade** on 30 practice (`val`) seeds. A recipe that compares
# two policies (P5) adds a fifth: it trains the second policy on the same training set right after the first.
# The run's folder must be new: to start again, delete it or set `ROOT` to another folder.

# %%
recipe = get_recipe(RECIPE)
root = Path(ROOT) if ROOT else default_root(platform, RECIPE)
compare = recipe.comparison is not None and bool(globals().get("COMPARE", True))  # only P5's header sets it
plan = plan_run(recipe, root, device=device, precision=precision, dry_run=DRY_RUN, compare=compare)
if plan.root.exists() and any(plan.root.iterdir()):
    raise BenchtopError(
        f"{plan.root} already holds a run.",
        cause="this notebook ran before in this session, or ROOT points at an old run.",
        fix=f"Delete it (import shutil; shutil.rmtree('{plan.root}')) or set ROOT to a new folder.",
    )
plan.root.mkdir(parents=True, exist_ok=True)
plan.rubric.write_text(practice_rubric(plan), encoding="utf-8")
logs = plan.root / "logs"
results = []
print(spec_rows([("Recipe", f"{recipe.name}: {recipe.title}"), ("Folder", str(plan.root))]))
for name, command in plan.steps:
    print(f"\n{name}:\n  {display_command(command)}")

# %% [markdown]
# ## 4 · Record demonstrations
#
# The scripted expert performs the task with a small random disturbance on every joint (1°, the
# noise-injected demonstrations of ADR-048), so the data also shows how to recover from small mistakes. Only
# successful episodes are kept. Recording 200 episodes with cameras takes a while; the step's time goes into
# the run's record.

# %%
results.append(run_step("record", plan.record, log_dir=logs, display=display_command(plan.record)))

# %% [markdown]
# ## 5 · Hide the object poses
#
# `benchtop demo` also records where every object is. A vision policy that could read those numbers would
# never need its cameras, so the training copy of the dataset drops them with `lerobot-edit-dataset`.

# %%
results.append(run_step("strip", plan.strip, log_dir=logs, display=display_command(plan.strip)))

# %% [markdown]
# ## 6 · Train
#
# The stock `lerobot-train`, with no evaluation during training and nothing uploaded. While it runs, this
# cell samples the GPU's memory every two seconds; the highest sample goes into the run's record, the measured
# answer to "does this fit in 16 GB" (a sampled peak: a spike shorter than two seconds can be missed). With a
# comparison policy (P5's ACT, `COMPARE = True`), the same cell then trains it on the same training set, with
# the same seed and precision, into its own folder.

# %%
results.append(run_step("train", plan.train, log_dir=logs, display=display_command(plan.train)))
if plan.compare_step is not None:
    results.append(
        run_step(plan.compare_step, plan.compare, log_dir=logs, display=display_command(plan.compare))
    )

# %% [markdown]
# ## 7 · Practice grade
#
# `benchtop grade` runs the trained policy on 30 `val` seeds and reports the success rate with its 95%
# Wilson interval. The Pass bar here is the recipe's *provisional* one, on practice seeds; the project's real
# thresholds come from a reference measurement on exam seeds (section 8, ADR-051).

# %%
from benchtop_lab.notebooks import grade_summary

results.append(run_step("grade", plan.grade, log_dir=logs, display=display_command(plan.grade)))
grade = grade_summary(plan.grade_dir)
for suite, outcome in grade["suites"].items():
    print(
        spec_rows(
            [
                ("Suite", suite),
                ("Successes", f"{outcome['successes']} of {outcome['episodes']}"),
                ("Lower bound (95%)", f"{outcome['lb95']:.2f}, Pass bar {recipe.pass_bar:.2f} (provisional)"),
            ]
        )
    )

# %% [markdown]
# ## 8 · Reference measurement (optional)
#
# With `MEASURE = True` in the first code cell, the policy is also graded on **100 exam seeds** of every suite
# in its project's measurement rubric, against each success bar of the project's Pass and Merit levels
# (PLAN §5.3). Those bars are *provisional*: no reference has been measured on a GPU yet, and a run with
# `MEASURE = True` is the evidence that can calibrate them (help wanted: see the guide's "Help calibrate the
# GPU thresholds"). It grades 100 more episodes (P5, P6) or 400 (P4), probably an hour or more; its time
# goes into the record. Leave it off for practice.

# %%
exam = None
if MEASURE:
    from benchtop_lab.notebooks import plan_measurement

    measurement = plan_measurement(plan)
    measurement.rubric.write_text(measurement.text, encoding="utf-8")
    command = measurement.command
    try:  # a failed or cut-off exam must not lose the training run's record (section 9)
        results.append(run_step("exam", command, log_dir=logs, display=display_command(command)))
        exam = grade_summary(measurement.out)
    except BenchtopError as error:
        print(f"The exam step did not finish: {error.what}\n{error.cause}\nThe record is saved without it.")
if exam is not None:
    rows = [
        (f"{suite} (exam)", f"{row['successes']} of {row['episodes']}, lower bound {row['lb95']:.2f}")
        for suite, row in exam["suites"].items()
    ]
    rows += [
        (criterion["level"].title(), ("met: " if criterion["met"] else "not met: ") + criterion["detail"])
        for criterion in exam["grade"]["criteria"]
    ]
    print(spec_rows(rows))
elif not MEASURE:
    print(
        "MEASURE is off: no exam grade. To measure the reference, set MEASURE = True in the first code cell."
    )

# %% [markdown]
# ## 9 · Save the record
#
# `notebook-run.json` holds what ran, on which GPU, how long each step took, the GPU memory peak, the
# practice grade and, with `MEASURE = True`, the exam measurement. On Kaggle everything under
# `/kaggle/working` is kept as the notebook's output; on Colab, download
# the zip this cell writes before the runtime ends. A project that hands in its checkpoints (P5) also gets
# `checkpoints.zip`: one folder per policy, named as the project's rubric names it, ready to unzip into the
# project's `outputs/` folder.

# %%
import zipfile

from benchtop_lab.notebooks import bundle_checkpoints, write_record

versions = {
    "benchtop": benchtop_version,
    "lerobot": lerobot_version().installed or "",
    "torch": accelerator.torch_version,
}
record = write_record(
    plan.root / "notebook-run.json",
    plan,
    platform=platform,
    accelerator=accelerator,
    precision=precision,
    steps=results,
    grade=grade,
    versions=versions,
    exam=exam,
)
rows = [(step["name"], f"{step['seconds'] / 60:.1f} min") for step in record["steps"]]
peak = record["peak_gpu_mib"]
rows.append(("GPU memory peak", "n/a (no NVIDIA GPU)" if peak is None else f"{peak / 1024:.1f} GiB"))
print(spec_rows(rows))
if platform == "colab":
    archive = plan.root.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(plan.root.rglob("*")):
            keep = path.is_file() and not path.is_relative_to(plan.root / "data") and path != plan.bundle
            if keep and "checkpoints" not in path.relative_to(plan.root).parts:
                bundle.write(path, path.relative_to(plan.root.parent))
    print(f"Download {archive} from the Files panel before the runtime ends (record, logs, grade).")
print(f"Record: {plan.root / 'notebook-run.json'}")
if plan.bundle is not None:
    bundle_path = bundle_checkpoints(plan)
    print(
        spec_rows(
            [
                ("Checkpoints", f"{bundle_path} ({bundle_path.stat().st_size / 2**20:,.0f} MiB)"),
                ("Policies", ", ".join(f"{name}/" for name in plan.hand_in)),
                ("Unzip into", f"projects/{recipe.project}/outputs/ on your machine"),
            ]
        )
    )
