# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""S37: the CPU training recipes (`tools/train_baselines.py`), their committed timing records and docs table.

The fast tests check the recipes, the command lines, the summary statistics and that the committed records and
the docs page agree. The `slow` test records a tiny state-only dataset and runs both recipes for a few steps
through the real `lerobot-train`, then loads the MLP checkpoint the way `benchtop grade` does.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import train_baselines as tb
from spikes.spike_b_cpu_training import LogWindow

ROOT = Path(__file__).resolve().parent.parent


def _windows(losses: list[float | None], step_s: float = 0.05) -> list[LogWindow]:
    return [LogWindow(1000.0, step_s, step_s - 0.01, 0.002, loss) for loss in losses]


def _record(**overrides: object) -> tb.TrainingRecord:
    record = tb.make_record(
        tb.RECIPES["mlp_bc"],
        steps=1000,
        dataset={"repo_id": "local/x", "episodes": 2, "frames": 500},
        wall_seconds=600.0,
        calendar_seconds=660.0,
        cpu_seconds=3000.0,
        windows=_windows([0.5, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02, 0.02, 0.01, 0.01]),
        machine={"cpu_count": 8},
        threads=2,
        command="lerobot-train ...",
    )
    return replace(record, **overrides)  # type: ignore[arg-type]


def test_both_recipes_are_cpu_runs_with_fixed_seeds_and_no_uploads() -> None:
    assert set(tb.RECIPES) == {"mlp_bc", "act_state", "mlp_p3", "act_p3"}
    for recipe in tb.RECIPES.values():
        argv = tb.train_argv(recipe, Path("data"), Path("out"), repo_id="local/data")
        assert "--policy.device=cpu" in argv
        assert f"--seed={recipe.seed}" in argv
        assert "--policy.push_to_hub=false" in argv
        assert "--trackio.enable=false" in argv
        assert "--env_eval_freq=0" in argv
        assert f"--steps={recipe.steps}" in argv
        assert f"--save_freq={recipe.steps}" in argv  # one checkpoint, at the end
        assert recipe.rationale
        assert recipe.samples == recipe.steps * recipe.batch_size
    assert len({r.seed for r in tb.RECIPES.values()}) == 1  # both use the same seed


def test_the_mlp_recipe_loads_benchtop_mlp_through_lerobots_plugin_flag() -> None:
    policy = tb.RECIPES["mlp_bc"].policy
    assert "--policy.type=benchtop_mlp" in policy
    assert "--policy.discover_packages_path=benchtop_core.policies.mlp" in policy


def test_the_act_recipe_is_spike_bs_act_tiny_reading_state_and_normalised_object_poses() -> None:
    policy = tb.RECIPES["act_state"].policy
    assert "--policy.type=act" in policy
    for flag in (
        "--policy.dim_model=256",
        "--policy.dim_feedforward=1024",
        "--policy.n_encoder_layers=2",
        "--policy.n_vae_encoder_layers=2",
        "--policy.chunk_size=50",
        "--policy.n_action_steps=50",
    ):
        assert flag in policy
    (mapping,) = [f for f in policy if f.startswith("--policy.normalization_mapping=")]
    assert json.loads(mapping.partition("=")[2])["ENV"] == "MEAN_STD"


def test_steps_can_be_overridden_for_smoke_runs_and_the_command_is_copy_pasteable() -> None:
    argv = tb.train_argv(tb.RECIPES["act_state"], Path("my data"), Path("o"), repo_id="r", steps=20)
    assert "--steps=20" in argv
    assert "--log_freq=20" in argv  # never longer than the run
    assert "--save_freq=20" in argv
    command = tb.shell_command(argv)
    assert command.startswith("lerobot-train --policy.type=act ")
    assert "'--dataset.root=my data'" in command
    assert "'--policy.normalization_mapping={" in command


def test_loss_curve_counts_steps_by_window_and_skips_missing_losses() -> None:
    curve = tb.loss_curve(_windows([0.5, None, 0.25, float("nan"), 0.125]), log_freq=100)
    assert curve == [[100.0, 0.5], [300.0, 0.25], [500.0, 0.125]]


def test_final_loss_is_the_mean_of_the_last_tenth() -> None:
    curve = [[float(i), float(i)] for i in range(1, 21)]
    assert tb.final_loss(curve) == pytest.approx(19.5)  # the last 2 of 20
    assert tb.final_loss([[1.0, 0.3]]) == pytest.approx(0.3)
    with pytest.raises(ValueError, match="No loss values"):
        tb.final_loss([])


def test_records_judge_the_budget_on_elapsed_time_and_keep_cpu_and_calendar_time() -> None:
    record = _record()
    assert record.wall_minutes == 10.0
    assert record.calendar_minutes == 11.0
    assert record.cpu_minutes == 50.0
    assert record.step_seconds == pytest.approx(0.05)
    assert record.final_loss == pytest.approx(0.01)
    assert record.within_budget
    slow = tb.make_record(
        tb.RECIPES["act_state"],
        steps=100,
        dataset={},
        wall_seconds=46 * 60.0,
        calendar_seconds=46 * 60.0,
        cpu_seconds=1.0,
        windows=_windows([1.0]),
        machine={},
        threads=4,
        command="",
    )
    assert not slow.within_budget
    with pytest.raises(ValueError, match="No `step:"):
        tb.make_record(
            tb.RECIPES["mlp_bc"],
            steps=1,
            dataset={},
            wall_seconds=1,
            calendar_seconds=1,
            cpu_seconds=1,
            windows=[],
            machine={},
            threads=1,
            command="",
        )


def test_records_round_trip_and_other_versions_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "mlp_bc.json"
    path.write_text(json.dumps(asdict(_record())))
    assert tb.load_record(path) == _record()
    path.write_text(json.dumps({**asdict(_record()), "version": 99}))
    with pytest.raises(ValueError, match="not a version-1 training record"):
        tb.load_record(path)


def test_docs_table_has_a_row_per_run_and_flags_runs_over_budget() -> None:
    table = tb.docs_table([_record(), _record(recipe="act_state", within_budget=False, wall_minutes=50.0)])
    lines = table.strip().splitlines()
    assert len(lines) == 4
    assert lines[2].startswith("| `mlp_bc` | 1,000 × 256 | 0.050 | 10.0 | 50 | 0.010 | yes |")
    assert lines[3].endswith("| **no** |")  # not colour alone: the word says it


def test_recipes_table_lists_every_recipe_with_its_flags() -> None:
    table = tb.recipes_table()
    for recipe in tb.RECIPES.values():
        assert f"| `{recipe.name}` |" in table
        assert all(flag in table for flag in recipe.policy)
    other = f"a\n{tb.RECIPES_MARKERS[0]}\nold\n{tb.RECIPES_MARKERS[1]}\n"
    assert tb.replace_table(other, "new\n", tb.RECIPES_MARKERS).count("new") == 1


def test_replace_table_swaps_only_the_marked_block() -> None:
    page = f"intro\n{tb.TABLE_START}\nold\n{tb.TABLE_END}\noutro\n"
    assert tb.replace_table(page, "new\n") == f"intro\n{tb.TABLE_START}\nnew\n{tb.TABLE_END}\noutro\n"
    with pytest.raises(ValueError, match="needs"):
        tb.replace_table("no markers", "x")


def test_committed_records_match_the_recipes_and_the_docs_page() -> None:
    records = [tb.load_record(ROOT / tb.RECORDS / f"{name}.json") for name in tb.RECIPES]
    for record in records:
        recipe = tb.RECIPES[record.recipe]
        assert record.policy_flags == list(recipe.policy)
        assert (record.steps, record.batch_size, record.seed) == (
            recipe.steps,
            recipe.batch_size,
            recipe.seed,
        )
        assert record.dataset["episodes"] == recipe.episodes
        assert record.dataset["repo_id"] == recipe.repo_id
        assert record.machine["cpu_count"] >= 1
        assert record.within_budget == (record.wall_minutes <= record.budget_minutes)
        assert record.loss_curve[-1][0] == record.steps
        assert str(ROOT) not in record.command  # paths are relative to the repository
    page = (ROOT / tb.DOCS_PAGE).read_text()
    assert tb.docs_table(records) in page, "Run `uv run python tools/train_baselines.py table`."
    assert tb.recipes_table() in page, "Run `uv run python tools/train_baselines.py table`."


def test_counts_must_be_positive(capsys: pytest.CaptureFixture[str]) -> None:
    for flag in ("--steps", "--threads"):
        with pytest.raises(SystemExit):
            tb.main(["command", "mlp_bc", flag, "0"])
        assert "must be at least 1" in capsys.readouterr().err


def test_command_prints_the_recipes_threads_and_a_repository_relative_default(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert tb.main(["command", "act_state", "--steps", "5"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("OMP_NUM_THREADS=4 lerobot-train --policy.type=act ")
    assert f"--dataset.root={tb.DATASET}" in printed


def test_a_missing_dataset_says_how_to_record_it(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"train_baselines\.py data --out"):
        tb.dataset_facts(tmp_path / "nothing", "local/x")


def test_a_missing_p3_dataset_points_at_the_lessons_recording_command(tmp_path: Path) -> None:
    hint = tb.record_hint(tb.RECIPES["mlp_p3"], tmp_path)
    assert "benchtop demo pick_place" in hint
    assert "--episodes 400 --noise 1.0" in hint
    assert "--repo-id local/pick_place-noise-400" in hint
    assert "train_baselines.py data" in tb.record_hint(tb.RECIPES["mlp_bc"], tmp_path)
    with pytest.raises(SystemExit, match=r"--noise 1\.0"):
        tb.dataset_facts(tmp_path / "nothing", "local/x", hint)


def test_a_default_dataset_of_the_wrong_size_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    recipe = tb.RECIPES["mlp_p3"]
    info = root / recipe.dataset / "meta" / "info.json"
    info.parent.mkdir(parents=True)
    info.write_text(json.dumps({"total_episodes": 25, "total_frames": 6000}))
    monkeypatch.setattr(tb, "REPO", root)
    with pytest.raises(SystemExit, match="has 25 episodes but `mlp_p3` trains on 400"):
        tb.run_training(
            recipe, root / recipe.dataset, recipe.repo_id, tmp_path / "out", steps=None, threads=1
        )


def test_another_seed_gets_its_own_checkpoint_folder_and_record() -> None:
    recipe = tb.RECIPES["mlp_p3"]
    assert tb.run_name(recipe, recipe.seed) == "mlp_p3"
    assert tb.run_name(replace(recipe, seed=2000), recipe.seed) == "mlp_p3-s2000"


@pytest.mark.slow
def test_both_recipes_train_for_a_few_steps_and_the_mlp_loads_for_grading(tmp_path: Path) -> None:
    import numpy as np

    from benchtop_core.compat import load_policy

    data = tmp_path / "data"
    assert tb.main(["data", "--episodes", "2", "--out", str(data), "--repo-id", "local/tiny"]) == 0
    for name, steps in (("mlp_bc", 20), ("act_state", 2)):
        record_path = tmp_path / f"{name}.json"
        argv = ["train", name, "--dataset", str(data), "--repo-id", "local/tiny", "--steps", str(steps)]
        assert tb.main([*argv, "--out", str(tmp_path / name), "--record", str(record_path)]) == 0
        record = tb.load_record(record_path)
        assert (record.recipe, record.steps, record.dataset["episodes"]) == (name, steps, 2)
        assert record.loss_curve
    checkpoint = tmp_path / "mlp_bc" / "run" / "checkpoints" / "last" / "pretrained_model"
    policy = load_policy(checkpoint)
    assert policy.card.policy_type == "benchtop_mlp"
    policy.reset(seed=0)
    action = policy.act({"agent_pos": np.zeros(6, np.float32), "environment_state": np.zeros(14, np.float32)})
    assert action.shape == (6,)
    assert np.isfinite(action).all()


def test_p3s_recipes_train_on_its_noise_injected_demonstrations_with_30_step_chunks() -> None:
    # ADR-048: P3's CPU reference is the MLP on 400 demonstrations recorded with `--noise 1.0`; ADR-055 adds
    # the ACT-state recipe its lesson trains on the same data.
    for name in ("mlp_p3", "act_p3"):
        recipe = tb.RECIPES[name]
        assert (recipe.dataset, recipe.repo_id, recipe.episodes) == (tb.P3_DATASET, tb.P3_REPO_ID, 400)
        assert {"--policy.chunk_size=30", "--policy.n_action_steps=30"} <= set(recipe.policy)
    assert tb.RECIPES["mlp_p3"].policy[:2] == tb.RECIPES["mlp_bc"].policy[:2]
    assert '"ENV": "MEAN_STD"' in tb.RECIPES["act_p3"].policy[-1]  # ACT does not normalise ENV by default
    assert "--policy.optimizer_lr=0.0001" in tb.RECIPES["act_p3"].policy


def test_the_seed_and_the_dataset_can_be_overridden(capsys: pytest.CaptureFixture[str]) -> None:
    assert tb.main(["command", "mlp_p3", "--seed", "2000"]) == 0
    line = capsys.readouterr().out
    assert "--seed=2000" in line
    assert f"--dataset.root={tb.P3_DATASET}" in line
    assert f"--dataset.repo_id={tb.P3_REPO_ID}" in line
    assert tb.main(["command", "mlp_bc", "--repo-id", "local/x"]) == 0
    assert "--dataset.repo_id=local/x" in capsys.readouterr().out
