# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D16 · Statistics sanity: stale, malformed or incomplete `meta/stats.json` is caught; fresh stats pass."""

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import numpy.typing as npt
import pytest

from benchtop_data import DoctorConfig, DoctorDataset, Finding, Severity, run_checks
from benchtop_data.checks._text import recompute_stats_command
from benchtop_data.dataset import ACTION, STATE
from benchtop_data.stats import QUANTILES, dataset_stats
from benchtop_data.synthetic import replace_episode, synthetic_dataset
from benchtop_data.synthetic_video import FRONT, reference_film

type Stats = dict[str, dict[str, npt.NDArray[np.float64]]]


@pytest.fixture(scope="module")
def fresh() -> DoctorDataset:
    return synthetic_dataset(12, seed=3, stats=True)


def _stats(dataset: DoctorDataset) -> Stats:
    assert dataset.stats is not None
    return {
        name: {key: np.array(v, np.float64) for key, v in entry.items()}
        for name, entry in dataset.stats.items()
    }


def _with(
    dataset: DoctorDataset, stats: Mapping[str, Mapping[str, npt.NDArray[np.float64]]]
) -> DoctorDataset:
    return replace(dataset, stats=MappingProxyType({k: MappingProxyType(dict(v)) for k, v in stats.items()}))


def _findings(dataset: DoctorDataset, config: DoctorConfig | None = None) -> list[Finding]:
    return list(run_checks(dataset, only=["D16"], config=config).findings)


def test_fresh_statistics_pass(fresh: DoctorDataset) -> None:
    report = run_checks(fresh, only=["D16"])
    assert report.checks[0].status == "passed"
    assert report.score == 100


def test_statistics_from_before_episodes_were_deleted_are_stale(fresh: DoctorDataset) -> None:
    kept = fresh.episodes[:9]  # three episodes deleted (info.json updated), stats.json left alone
    frames = sum(e.length for e in kept)
    trimmed = replace(fresh, episodes=kept, declared_episodes=9, declared_frames=frames)
    (finding,) = _findings(trimmed)
    assert finding.severity is Severity.WARNING
    assert finding.title == "The statistics do not match the data"
    assert f"for {ACTION}, {STATE}:" in finding.detail
    assert "stored," in finding.detail
    assert "in the data" in finding.detail
    assert "(and " in finding.detail  # many statistics disagree; three are shown
    assert "relative actions" in finding.detail  # action stats may differ on purpose
    assert "--operation.type recompute_stats" in finding.fix
    assert finding.docs_url.endswith("#d16")


def test_statistics_of_data_files_that_are_missing_are_not_called_stale(fresh: DoctorDataset) -> None:
    """info.json declares 12 episodes but the files hold 9 (D1): the statistics may be the right ones."""
    report = run_checks(replace(fresh, episodes=fresh.episodes[:9]), only=["D16"])
    (finding,) = report.findings
    assert finding.severity is Severity.INFO
    assert finding.title == "The statistics describe other data than the files hold"
    assert "hold 9 episodes and" in finding.detail
    assert "declares 12 and" in finding.detail
    assert "(see D1)" in finding.detail
    assert "restore the missing data files first" in finding.fix
    assert report.score == 100


def test_more_data_than_declared_is_not_called_missing(fresh: DoctorDataset) -> None:
    """info.json and stats.json describe 9 episodes, but 12 are in the files: extra data, not missing data."""
    nine = replace(fresh, episodes=fresh.episodes[:9])
    stats = {
        name: {**_stats(fresh)[name], **entry} for name, entry in dataset_stats(nine, (STATE, ACTION)).items()
    }
    extra = _with(replace(fresh, declared_episodes=9, declared_frames=nine.n_frames), stats)
    (finding,) = [f for f in _findings(extra) if "other data" in f.title]
    assert finding.severity is Severity.INFO
    assert "added or left behind" in finding.detail
    assert "missing" not in finding.fix


def test_a_hub_dataset_is_told_the_recompute_is_local(fresh: DoctorDataset) -> None:
    hub = _with(replace(fresh, repo_id="lab/so101_pick", path=None), {})
    (finding,) = _findings(hub)
    assert "--repo_id lab/so101_pick" in finding.fix
    assert "rewrites only your local copy" in finding.fix
    assert finding.fix.endswith("--operation.overwrite true")
    assert "local copy" not in _findings(_with(fresh, {}))[0].fix


def test_an_edited_episode_makes_only_its_feature_stale(fresh: DoctorDataset) -> None:
    state = fresh.episodes[2].values[STATE].copy()
    state[:, 1] += 15.0  # someone re-zeroed shoulder_lift in one episode
    (finding,) = _findings(replace_episode(fresh, 2, **{STATE: state}))
    assert f"for {STATE}: {STATE} shoulder_lift.pos" in finding.detail
    assert "relative actions" not in finding.detail


def test_a_stale_row_count_alone_is_found(fresh: DoctorDataset) -> None:
    stats = _stats(fresh)
    stats[STATE]["count"] = stats[STATE]["count"] + 30
    (finding,) = _findings(_with(fresh, stats))
    assert f"{STATE} rows count" in finding.detail


def test_float32_rounding_is_not_staleness(fresh: DoctorDataset) -> None:
    stats = {
        name: {key: value.astype(np.float32).astype(np.float64) for key, value in entry.items()}
        for name, entry in _stats(fresh).items()
    }
    assert not _findings(_with(fresh, stats))


def test_the_tolerance_is_configurable(fresh: DoctorDataset) -> None:
    stats = _stats(fresh)
    span = stats[STATE]["max"] - stats[STATE]["min"]
    stats[STATE]["mean"] = stats[STATE]["mean"] + 0.005 * span
    nudged = _with(fresh, stats)
    assert [f.title for f in _findings(nudged)] == ["The statistics do not match the data"]
    loose = DoctorConfig.model_validate({"stats": {"tolerance": 0.01}})
    assert not _findings(nudged, loose)


def test_malformed_statistics_are_an_error(fresh: DoctorDataset) -> None:
    stats = _stats(fresh)
    stats[STATE]["mean"] = stats[STATE]["mean"][:5]
    stats[ACTION]["std"] = np.full(6, np.nan)
    report = run_checks(_with(fresh, stats), only=["D16"])
    (finding,) = report.findings  # the broken entries are not also reported as stale
    assert finding.severity is Severity.ERROR
    assert finding.title == "The statistics are malformed"
    assert f"{STATE} mean has 5 values, the feature has 6" in finding.detail
    assert f"{ACTION} std contains NaN or infinity" in finding.detail
    assert report.score == 0


@pytest.mark.parametrize(
    ("count", "message"),
    [
        (np.array([]), "count has 0 values, not 1"),
        (np.array([3.0, 4.0]), "count has 2 values, not 1"),
        (np.array([np.nan]), "count is nan, not a whole number of frames"),
        (np.array([-1.0]), "count is -1, not a whole number of frames"),
        (np.array([2.5]), "count is 2.5, not a whole number of frames"),
    ],
)
def test_a_malformed_count_is_an_error_not_a_crash(
    fresh: DoctorDataset, count: npt.NDArray[np.float64], message: str
) -> None:
    """Regression (S34 cross-review): `count: []` raised IndexError out of `diagnose`."""
    stats = _stats(fresh)
    stats[STATE]["count"] = count
    (finding,) = _findings(_with(fresh, stats))
    assert finding.title == "The statistics are malformed"
    assert f"{STATE} {message}" in finding.detail


def test_many_malformed_entries_are_summarised(fresh: DoctorDataset) -> None:
    stats = _stats(fresh)
    for key in ("min", "max", "mean", "std", "q50"):
        stats[STATE][key] = np.zeros(2)
    (finding,) = _findings(_with(fresh, stats))
    assert "(and 2 more)" in finding.detail


def test_missing_statistics_are_found(fresh: DoctorDataset) -> None:
    stats = _stats(fresh)
    del stats[ACTION]
    del stats[STATE]["std"]
    (finding,) = _findings(_with(fresh, stats))
    assert finding.severity is Severity.WARNING
    assert finding.title == "Statistics are missing for some features"
    assert f"for {STATE}, {ACTION}," in finding.detail


def test_an_empty_stats_file_is_found(fresh: DoctorDataset) -> None:
    (finding,) = _findings(_with(fresh, {}))
    assert finding.title == "The dataset has no statistics"
    assert "recompute_stats" in finding.fix


def test_missing_quantiles_are_an_info(fresh: DoctorDataset) -> None:
    stats = _stats(fresh)
    for key in QUANTILES:
        del stats[ACTION][key]
    report = run_checks(_with(fresh, stats), only=["D16"])
    (finding,) = report.findings
    assert finding.severity is Severity.INFO
    assert finding.title == "The statistics have no quantiles"
    assert f"for {ACTION}." in finding.detail
    assert "recompute_stats" in finding.fix
    assert "augment_dataset_quantile_stats" not in finding.fix  # that script also pushes to the Hub
    assert report.score == 100


def test_disordered_quantiles_are_found(fresh: DoctorDataset) -> None:
    stats = _stats(fresh)
    stats[STATE]["q10"], stats[STATE]["q90"] = stats[STATE]["q90"], stats[STATE]["q10"]
    (finding,) = _findings(_with(fresh, stats))
    assert finding.title == "The quantiles are out of order"
    assert f"For {STATE} " in finding.detail


def test_quantiles_beyond_min_and_max_are_found(fresh: DoctorDataset) -> None:
    stats = _stats(fresh)
    stats[ACTION]["q99"] = stats[ACTION]["max"] + 10.0
    assert [f.title for f in _findings(_with(fresh, stats))] == ["The quantiles are out of order"]


def test_camera_statistics_on_the_pixel_scale() -> None:
    film = reference_film().dataset
    on_scale = _stats(film) | {FRONT: {"min": np.zeros(3), "max": np.ones(3), "mean": np.full(3, 0.45)}}
    assert not _findings(_with(film, on_scale))
    off_scale = on_scale | {FRONT: {"min": np.zeros(3), "max": np.full(3, 255.0), "mean": np.full(3, 115.0)}}
    report = run_checks(_with(film, off_scale), only=["D16"])
    (finding,) = report.findings
    assert finding.severity is Severity.INFO
    assert finding.title == "Camera statistics are not on the 0 to 1 scale"
    assert FRONT in finding.detail
    assert "use_imagenet_stats" in finding.fix
    assert report.score == 100


def test_skip_reasons(fresh: DoctorDataset) -> None:
    def reason(dataset: DoctorDataset) -> str | None:
        return run_checks(dataset, only=["D16"]).checks[0].skipped_reason

    assert reason(synthetic_dataset(2)) is not None
    assert "were not loaded" in (reason(synthetic_dataset(2)) or "")
    assert reason(replace(fresh, episodes=())) == "the dataset has no episodes (see D1)"


def test_the_recompute_command_updates_the_dataset_in_place() -> None:
    hub = recompute_stats_command("lab/so101_pick", None)
    assert hub == (
        "lerobot-edit-dataset --repo_id lab/so101_pick --new_repo_id lab/so101_pick "
        "--operation.type recompute_stats --operation.overwrite true"
    )
    local = recompute_stats_command(None, "/data/my pick")
    # without --new_root, LeRobot would write a copy under its cache instead of updating the folder
    assert "--root '/data/my pick' --new_repo_id 'local/my pick' --new_root '/data/my pick'" in local
