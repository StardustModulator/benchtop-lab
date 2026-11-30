# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""D9 · Success labels and the annotations file: failed, unlabelled, contradictory and stale labels."""

import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from benchtop_core.compat import FeatureSpec
from benchtop_core.errors import BenchtopError
from benchtop_data import (
    DatasetAnnotations,
    DoctorConfig,
    DoctorDataset,
    EpisodeAnnotation,
    Finding,
    Severity,
    diagnose,
    load_annotations,
    run_checks,
)
from benchtop_data.synthetic import SUCCESS, replace_episode, synthetic_dataset


@pytest.fixture(scope="module")
def labelled() -> DoctorDataset:
    return synthetic_dataset(8, seed=9, success_labels=True)


@pytest.fixture(scope="module")
def unlabelled() -> DoctorDataset:
    return synthetic_dataset(8, seed=9)


def _findings(dataset: DoctorDataset) -> list[Finding]:
    return list(run_checks(dataset, only=["D9"]).findings)


def _fail(dataset: DoctorDataset, *positions: int) -> DoctorDataset:
    for position in positions:
        dataset = replace_episode(
            dataset, position, **{SUCCESS: np.zeros((dataset.episodes[position].length, 1))}
        )
    return dataset


def _annotated(dataset: DoctorDataset, labels: dict[int, bool | None]) -> DoctorDataset:
    entries = tuple(EpisodeAnnotation(episode_index=i, success=ok) for i, ok in labels.items())
    return replace(dataset, annotations=DatasetAnnotations(episodes=entries))


def test_labelled_successes_pass(labelled: DoctorDataset) -> None:
    report = run_checks(labelled, only=["D9"])
    assert report.findings == ()
    assert report.checks[0].status == "passed"


def test_skipped_without_labels(unlabelled: DoctorDataset) -> None:
    report = run_checks(unlabelled, only=["D9"])
    assert report.checks[0].status == "skipped"
    assert "no next.success column and no annotations file" in (report.checks[0].skipped_reason or "")


def test_failed_episodes_from_the_column(labelled: DoctorDataset) -> None:
    findings = _findings(_fail(labelled, 2, 5))
    assert [(f.severity, f.title, f.episodes) for f in findings] == [
        (Severity.WARNING, "Failed episodes included", (2, 5))
    ]
    assert findings[0].detail.startswith(
        "2 episodes of 8 labelled did not succeed (according to the success column)"
    )
    assert "Every labelled episode failed" not in findings[0].detail
    assert '--operation.episode_indices "[2, 5]"' in findings[0].fix


def test_success_on_any_frame_counts(labelled: DoctorDataset) -> None:
    column = np.zeros((labelled.episodes[1].length, 1))
    column[10] = 1.0  # succeeded early, then kept recording
    assert _findings(replace_episode(labelled, 1, **{SUCCESS: column})) == []


def test_every_episode_failed(labelled: DoctorDataset) -> None:
    report = run_checks(_fail(labelled, *range(8)), only=["D9"])
    assert "Every labelled episode failed." in report.findings[0].detail
    assert report.checks[0].penalty == 1.0


def test_a_non_boolean_column_is_not_read_as_labels(labelled: DoctorDataset) -> None:
    progress = np.linspace(0, 0.9, labelled.episodes[3].length)[:, None]
    findings = _findings(replace_episode(labelled, 3, **{SUCCESS: progress}))
    assert [(f.title, f.episodes) for f in findings] == [("next.success is not true or false", (3,))]


def test_nan_labels_are_not_labels(labelled: DoctorDataset) -> None:
    column = np.full((labelled.episodes[0].length, 1), np.nan)
    assert [f.episodes for f in _findings(replace_episode(labelled, 0, **{SUCCESS: column}))] == [(0,)]


def test_annotations_label_a_real_dataset(unlabelled: DoctorDataset) -> None:
    dataset = _annotated(unlabelled, {0: True, 1: False, 2: True, 3: None})
    findings = _findings(dataset)
    assert [(f.severity, f.title, f.episodes) for f in findings] == [
        (Severity.WARNING, "Failed episodes included", (1,)),
        (Severity.INFO, "Episodes without a success label", (3, 4, 5, 6, 7)),
    ]
    assert "according to the annotations" in findings[0].detail


def test_unlabelled_episodes_cost_nothing(unlabelled: DoctorDataset) -> None:
    report = run_checks(_annotated(unlabelled, {0: True}), only=["D9"])
    assert [f.severity for f in report.findings] == [Severity.INFO]
    assert report.score == 100


def test_annotations_win_over_the_column_and_disagreements_are_reported(labelled: DoctorDataset) -> None:
    dataset = _annotated(_fail(labelled, 4), {4: True, 6: False})
    findings = _findings(dataset)
    assert [(f.title, f.episodes) for f in findings] == [
        ("Failed episodes included", (6,)),
        ("Annotations and next.success disagree", (4, 6)),
    ]
    assert "according to the annotations, then the success column" in findings[0].detail


def test_stale_annotations_are_reported(unlabelled: DoctorDataset) -> None:
    findings = _findings(_annotated(unlabelled, {**dict.fromkeys(range(8), True), 8: False, 11: True}))
    assert [(f.severity, f.title, f.episodes) for f in findings] == [
        (Severity.WARNING, "Annotations name episodes the dataset does not have", ())
    ]
    assert "episodes 8 and 11" in findings[0].detail


def test_the_success_column_is_configurable(labelled: DoctorDataset) -> None:
    features = dict(labelled.features)
    features["is_success"] = features.pop(SUCCESS)
    episodes = tuple(
        replace(
            e,
            values=MappingProxyType({("is_success" if k == SUCCESS else k): v for k, v in e.values.items()}),
        )
        for e in _fail(labelled, 7).episodes
    )
    renamed = replace(labelled, features=MappingProxyType(features), episodes=episodes)
    assert run_checks(renamed, only=["D9"]).checks[0].status == "skipped"
    config = DoctorConfig.model_validate({"success": {"feature": "is_success"}})
    report = run_checks(renamed, only=["D9"], config=config)
    assert [f.episodes for f in report.findings] == [(7,)]


def test_a_declared_but_unloaded_column_leaves_episodes_unlabelled(unlabelled: DoctorDataset) -> None:
    features = {**unlabelled.features, SUCCESS: FeatureSpec(dtype="string", shape=(1,), names=None)}
    findings = _findings(replace(unlabelled, features=MappingProxyType(features)))
    assert [(f.severity, f.episodes) for f in findings] == [(Severity.INFO, tuple(range(8)))]


def test_diagnose_reads_an_annotations_file(unlabelled: DoctorDataset, tmp_path: Path) -> None:
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset": "local/so101",
                "episodes": [{"episode_index": i, "success": i != 5, "note": ""} for i in range(8)],
            }
        ),
        encoding="utf-8",
    )
    report = diagnose(unlabelled, only=["D9"], annotations=path)
    assert [f.episodes for f in report.findings] == [(5,)]
    assert load_annotations(str(path)).success_labels()[5] is False


def test_annotations_must_name_each_episode_once() -> None:
    with pytest.raises(ValueError, match=r"episodes \[2\] are annotated more than once"):
        DatasetAnnotations(episodes=(EpisodeAnnotation(episode_index=2), EpisodeAnnotation(episode_index=2)))


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "Cannot read the annotations file"),
        ("{not json", r"is not valid JSON \(line 1"),
        ('{"schema_version": 1, "episods": []}', "episods"),
        ('{"episodes": []}', "schema_version"),
        ('{"schema_version": 1, "episodes": [{"episode_index": -1}]}', "episode_index"),
    ],
)
def test_bad_annotations_files_are_explained(tmp_path: Path, content: str | None, message: str) -> None:
    path = tmp_path / "annotations.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(BenchtopError, match=message) as caught:
        load_annotations(path)
    assert caught.value.fix


def test_annotations_settle_episodes_whose_column_is_unreadable(labelled: DoctorDataset) -> None:
    """Review S32: an unreadable column was still reported (and cost score) for an annotated episode."""
    progress = np.linspace(0, 0.9, labelled.episodes[3].length)[:, None]
    dataset = _annotated(replace_episode(labelled, 3, **{SUCCESS: progress}), {3: True})
    assert _findings(dataset) == []
