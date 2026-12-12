# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
# The sections notebooks/p4_act_vision.ipynb adds after the shared body (ADR-062, ADR-063); edit here, then:
# uv run python tools/notebooks.py build

# %% [markdown]
# ## 10 · Train the ablation without the wrist camera
#
# P4's Distinction compares `act_vision` with **`act_front_only`**: the same recipe, seed, steps and training
# set, with only the wrist camera removed (lesson chapter 4). With `COMPARE = True` in the first code cell,
# this cell first copies the training set without `observation.images.wrist`, then trains on that copy into
# `train-act_front_only/` in the run folder, after `act_vision` has been trained, graded, recorded and packed,
# so a run that fails or is cut off costs nothing already done: about 4 more hours on a T4 (an estimate,
# provisional). When it finishes, the record gains both steps and `checkpoints.zip` gains `act_front_only/`.
# The grader checks that the two checkpoints differ and that `act_front_only` reads no wrist camera.

# %%
if not plan.compare_steps:
    print("COMPARE is off: act_front_only is not trained. Pass and Merit need act_vision only.")
else:
    try:
        for step_name, command in plan.compare_steps:
            results.append(run_step(step_name, command, log_dir=logs, display=display_command(command)))
    except BenchtopError as error:
        print(f"A step of the ablation did not finish: {error.what}\n{error.cause}")
        print(f"The record and {plan.bundle} keep act_vision's run as it was.")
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
        timed = record["steps"][-len(plan.compare_steps) :]
        print(
            spec_rows(
                [
                    *((step["name"], f"{step['seconds'] / 60:.1f} min") for step in timed),
                    ("Checkpoints", f"{bundle_path} ({bundle_path.stat().st_size / 2**20:,.0f} MiB)"),
                    ("Policies", ", ".join(f"{name}/" for name in plan.hand_in)),
                    ("Unzip into", f"projects/{recipe.project}/outputs/ on your machine"),
                ]
            )
        )
