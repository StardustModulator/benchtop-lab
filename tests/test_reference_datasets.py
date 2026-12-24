# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/reference_datasets.py and what it committed: every task's reference dataset scores at least 95."""

from __future__ import annotations

import json
import pickle
import subprocess
from pathlib import Path
from typing import Any

import pytest

import reference_datasets as rd
from benchtop_data import diagnose
from benchtop_data.annotations import DatasetAnnotations
from benchtop_data.broken import broken_dataset
from benchtop_data.models import DoctorReport
from benchtop_data.synthetic import synthetic_dataset
from benchtop_sim import TASKS as SIM_TASKS
from reference_card import MIN_SCORE, ReferenceManifest, docs_table, render_reference_report

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "baselines/datasets"


def _manifest() -> ReferenceManifest:
    return ReferenceManifest.model_validate_json((CARDS / "manifest.json").read_text(encoding="utf-8"))


# --- what is committed -------------------------------------------------------------------------------------


def test_every_task_has_a_reference_dataset() -> None:
    assert tuple(SIM_TASKS) == rd.TASKS
    assert tuple(entry.task for entry in _manifest().datasets) == rd.TASKS


def test_every_reference_dataset_scores_at_least_95_without_errors() -> None:
    manifest = _manifest()
    assert manifest.min_score == MIN_SCORE == 95
    for entry in manifest.datasets:
        assert entry.score >= MIN_SCORE, entry.task
        assert entry.errors == 0, entry.task
        assert entry.cameras == ("front", "wrist")
        assert entry.image_size == (128, 128)
        assert entry.repo_id == f"local/{entry.task}-reference"
        assert entry.episodes == rd.Recipe().episodes, entry.task
        assert entry.path == f"outputs/benchtop/reference/{entry.task}"


def test_reports_and_cards_agree_with_the_manifest() -> None:
    for entry in _manifest().datasets:
        report = DoctorReport.model_validate_json((ROOT / entry.report).read_text(encoding="utf-8"))
        assert report.score == entry.score
        assert report.dataset.n_episodes == entry.episodes
        assert report.dataset.n_frames == entry.frames
        assert report.dataset.path == entry.path  # relative: no machine-specific path is committed
        statuses = {outcome.check_id: outcome.status.value for outcome in report.checks}
        assert len(statuses) == 17, entry.task  # every check, cameras and success labels included
        assert statuses["D9"] == "passed", entry.task
        assert all(status != "skipped" for status in statuses.values()), entry.task
        markdown = (ROOT / entry.report).with_suffix(".md")
        text = markdown.read_text(encoding="utf-8")
        assert f"Score {entry.score}/100" in text
        assert text == render_reference_report(report)
        for finding in report.findings:
            assert f"dataset-doctor.md#{finding.check_id.lower()}--" in text
        card = (ROOT / entry.card).read_text(encoding="utf-8")
        assert card.startswith("---\nlicense: cc-by-4.0\n")
        assert f"| Doctor score | {entry.score}/100 |" in card
        assert f"{rd.COMMAND} {entry.task}" in card
        assert entry.data_sha256 not in card  # the digest lives in the manifest only


def test_docs_page_and_index_show_the_manifest() -> None:
    table = docs_table(_manifest())
    for page in (ROOT / "docs/reference/reference-datasets.md", CARDS / "README.md"):
        text = page.read_text(encoding="utf-8")
        assert rd.replace_table(text, table) == text, f"{page} is stale: run {rd.COMMAND}"


# --- pure helpers -------------------------------------------------------------------------------------------


def _recording(*successes: object) -> dict[str, Any]:
    return {"repo_id": "local/x", "episodes": [{"seed": i, "success": s} for i, s in enumerate(successes)]}


def test_annotations_label_each_saved_episode_from_the_recording_log() -> None:
    data = rd.annotations_for(_recording(True, False, True))
    labels = DatasetAnnotations.model_validate(data)
    assert dict(labels.success_labels()) == {0: True, 1: False, 2: True}
    assert labels.dataset == "local/x"
    assert "workspace" not in data  # D11 keeps reading the task's region from the recording log


def test_annotations_refuse_an_episode_without_a_success_flag() -> None:
    with pytest.raises(rd.BuildError, match="episode 1 of local/x has no success flag"):
        rd.annotations_for(_recording(True, None))


def test_replace_table_swaps_only_the_marked_block() -> None:
    start, end = rd.MARKERS
    text = f"intro\n{start}\nold\n{end}\noutro\n"
    assert rd.replace_table(text, "| new |\n") == f"intro\n{start}\n| new |\n{end}\noutro\n"


@pytest.mark.parametrize("text", ["no markers", f"{rd.MARKERS[1]} {rd.MARKERS[0]}", rd.MARKERS[0]])
def test_replace_table_refuses_a_page_without_its_markers(text: str) -> None:
    with pytest.raises(rd.BuildError, match="no <!-- reference-datasets:start -->"):
        rd.replace_table(text, "| t |\n")


def test_layout_shows_paths_relative_to_its_root(tmp_path: Path) -> None:
    layout = rd.Layout(datasets=tmp_path / "data", cards=tmp_path / "cards", root=tmp_path)
    assert layout.show(tmp_path / "data" / "reach") == "data/reach"
    assert layout.show(Path("/elsewhere/x")) == "/elsewhere/x"
    default = rd.Layout.default()
    assert default.show(default.datasets / "push") == "outputs/benchtop/reference/push"


# --- the doctor step, with the command stubbed --------------------------------------------------------------


def _stub_doctor(monkeypatch: pytest.MonkeyPatch, code: int, report: DoctorReport | None) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        out = Path(kwargs["cwd"]) / args[args.index("--out") + 1]
        if report is not None:
            (out / "doctor-report.json").write_text(report.model_dump_json(), encoding="utf-8")
        return subprocess.CompletedProcess(args, code, stdout="doctor output\n", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def _layout(tmp_path: Path) -> rd.Layout:
    (tmp_path / "cards").mkdir()
    return rd.Layout(datasets=tmp_path / "data", cards=tmp_path / "cards", root=tmp_path)


def test_doctor_runs_the_cli_with_every_check_and_the_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = _layout(tmp_path)
    report = diagnose(synthetic_dataset(12, seed=0))
    calls = _stub_doctor(monkeypatch, 0, report)
    got, command = rd._doctor("reach", tmp_path / "data/reach", layout.cards, layout, rd.Recipe(min_score=0))
    assert got == report
    assert calls[0][1:3] == ["-m", "benchtop_lab"]
    # The card's command has no --out: a reader running it must not overwrite the committed reports.
    assert command == (
        "uv run benchtop data check data/reach --annotations data/reach/meta/benchtop/annotations.json "
        "--video --min-score 0"
    )
    assert calls[0][-2:] == ["--out", "cards"]


def test_doctor_without_cameras_skips_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = _layout(tmp_path)
    _stub_doctor(monkeypatch, 0, diagnose(synthetic_dataset(12, seed=0)))
    _, command = rd._doctor("reach", tmp_path / "d", layout.cards, layout, rd.Recipe(cameras=(), min_score=0))
    assert "--video" not in command


def test_doctor_below_the_bar_fails_the_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = _layout(tmp_path)
    low = diagnose(broken_dataset("flipped-gripper", "jittery-actions", n_episodes=12).dataset)
    assert low.score == 85
    _stub_doctor(monkeypatch, 1, low)
    with pytest.raises(
        rd.BuildError, match=r"reach scored 85/100, below the reference bar of 95\. Read cards/"
    ):
        rd._doctor("reach", tmp_path / "d", layout.cards, layout, rd.Recipe())


def test_a_stale_report_never_passes_for_a_failed_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = _layout(tmp_path)
    stale = diagnose(synthetic_dataset(12, seed=0))
    (layout.cards / "doctor-report.json").write_text(stale.model_dump_json(), encoding="utf-8")
    (layout.cards / "doctor-points.svg").write_text("<svg/>", encoding="utf-8")
    _stub_doctor(monkeypatch, 2, None)
    with pytest.raises(rd.BuildError, match=r"could not check reach \(exit 2\):\ndoctor output"):
        rd._doctor("reach", tmp_path / "d", layout.cards, layout, rd.Recipe())
    assert not (layout.cards / "doctor-points.svg").exists()


# --- the command line ---------------------------------------------------------------------------------------


def test_main_rejects_an_unknown_task(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        rd.main(["build", "juggle"])
    assert exit_info.value.code == 2
    assert "unknown task juggle; choose from reach, push" in capsys.readouterr().err


def test_main_verify_reports_missing_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = rd.Layout(datasets=tmp_path / "none", cards=CARDS, root=ROOT)
    monkeypatch.setattr(rd.Layout, "default", classmethod(lambda cls: layout))
    assert rd.main(["verify", "reach"]) == 1
    assert "reach: no dataset at" in capsys.readouterr().out


def test_main_reports_a_failed_build(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise rd.BuildError("push: only 3 of 30 episodes succeeded in 70 seeds")

    monkeypatch.setattr(rd, "build", fail)
    assert rd.main(["build", "push", "--jobs", "1"]) == 1
    assert "✕ push: only 3 of 30 episodes" in capsys.readouterr().err


# --- end to end, state only (records with the real recorder and checks with the real CLI) -----------------


def _pages(tmp_path: Path) -> tuple[Path, ...]:
    start, end = rd.MARKERS
    page = tmp_path / "page.md"
    page.write_text(f"# Reference\n\n{start}\n{end}\n", encoding="utf-8")
    return (page,)


@pytest.mark.slow
def test_build_records_checks_and_describes_a_dataset_reproducibly(tmp_path: Path) -> None:
    layout = rd.Layout(
        datasets=tmp_path / "data", cards=tmp_path / "cards", tables=_pages(tmp_path), root=tmp_path
    )
    recipe = rd.Recipe(episodes=3, cameras=(), min_score=0)
    manifest = rd.build(("reach",), layout, recipe)
    (entry,) = manifest.datasets
    assert (entry.task, entry.episodes, entry.path, entry.card) == (
        "reach",
        3,
        "data/reach",
        "cards/reach/README.md",
    )
    root = layout.datasets / "reach"
    labels = json.loads((root / "meta/benchtop/annotations.json").read_text(encoding="utf-8"))
    assert [episode["success"] for episode in labels["episodes"]] == [True, True, True]
    assert (root / "README.md").read_text(encoding="utf-8") == (tmp_path / entry.card).read_text(
        encoding="utf-8"
    )
    assert "| `reach` | 3 |" in layout.tables[0].read_text(encoding="utf-8")
    assert rd.verify(("reach",), layout) == []
    # A second build resumes a complete recording: nothing is recorded again and the data are identical.
    again = rd.build(("reach",), layout, recipe)
    assert again == manifest
    # A fresh recording of the same seeds gives the same data.
    other = rd.Layout(datasets=tmp_path / "other", cards=tmp_path / "cards2", root=tmp_path)
    assert rd.build(("reach",), other, recipe).datasets[0].data_sha256 == entry.data_sha256
    # Changed data no longer match the manifest.
    (layout.cards / "manifest.json").write_text(
        manifest.model_copy(
            update={"datasets": (entry.model_copy(update={"data_sha256": "0" * 64}),)}
        ).model_dump_json(),
        encoding="utf-8",
    )
    assert rd.verify(("reach",), layout) == [
        "reach: data digest " + entry.data_sha256[:12] + "… differs from the manifest's"
    ]


def test_verify_without_a_manifest_says_how_to_build_one(tmp_path: Path) -> None:
    layout = rd.Layout(datasets=tmp_path / "data", cards=tmp_path / "cards", root=tmp_path)
    with pytest.raises(
        rd.BuildError, match=r"no manifest at cards/manifest\.json; run: uv run python tools/"
    ):
        rd.verify(("reach",), layout)


def test_a_recorder_error_crosses_the_process_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    from benchtop_core.errors import BenchtopError
    from benchtop_lab.demo import record

    def refuse(*args: object, **kwargs: object) -> None:
        raise BenchtopError("Cannot resume.", cause="other settings", fix="benchtop demo reach")

    monkeypatch.setattr(record, "record_demos", refuse)
    with pytest.raises(rd.BuildError) as raised:
        rd._record("reach", "/nonexistent", rd.Recipe())
    copy = pickle.loads(pickle.dumps(raised.value))  # noqa: S301  (what a worker process sends back)
    assert str(copy).startswith("reach: Cannot resume.")


def test_docs_page_has_the_heading_the_cards_link_to() -> None:
    from reference_card import FOUND_PAGE

    anchor = FOUND_PAGE.rsplit("#", 1)[1]
    assert (
        f"## {anchor.replace('-', ' ').capitalize()}"
        in (ROOT / "docs/reference/reference-datasets.md").read_text()
    )
