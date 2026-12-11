# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
# The sections notebooks/p5_diffusion.ipynb adds after the shared body (ADR-059); edit here, then:
# uv run python tools/notebooks.py build

# %% [markdown]
# ## 10 · Train ACT for the comparison
#
# P5's Distinction compares Diffusion Policy with **ACT** trained on the same training set, graded on the same
# exam. With `COMPARE = True` in the first code cell, this cell trains it now, after Diffusion Policy has been
# trained, graded, recorded and packed, so an ACT run that fails or is cut off costs nothing already done. It
# is P4's recipe for ACT from two cameras (50-action chunks, an ImageNet-pretrained ResNet-18, LeRobot's colour
# augmentation) with the same seed and precision, into `train-act/` in the run folder: about 4 more hours on a
# T4 (an estimate, provisional). When it finishes, the record gains its step and `checkpoints.zip` gains
# `act/`. On Colab, whose free runtimes rarely last that long, set `COMPARE = False`: Pass and Merit need
# Diffusion Policy only.

# %%
if plan.compare_step is None:
    print("COMPARE is off: ACT is not trained. Pass and Merit need Diffusion Policy only.")
else:
    try:
        results.append(
            run_step(plan.compare_step, plan.compare, log_dir=logs, display=display_command(plan.compare))
        )
    except BenchtopError as error:
        print(f"The {plan.compare_step} step did not finish: {error.what}\n{error.cause}")
        print(f"The record and {plan.bundle} keep Diffusion Policy's run as it was.")
    else:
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
        bundle_path = bundle_checkpoints(plan)
        print(
            spec_rows(
                [
                    (plan.compare_step, f"{record['steps'][-1]['seconds'] / 60:.1f} min"),
                    ("Checkpoints", f"{bundle_path} ({bundle_path.stat().st_size / 2**20:,.0f} MiB)"),
                    ("Policies", ", ".join(f"{name}/" for name in plan.hand_in)),
                    ("Unzip into", f"projects/{recipe.project}/outputs/ on your machine"),
                ]
            )
        )
