# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop data check` and `benchtop data broken` through Typer's runner, on fixtures written to disk."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from benchtop_data import DoctorReport
from benchtop_data.broken import broken_dataset
from benchtop_data.writer import write_dataset
from benchtop_lab.cli import app
from benchtop_lab.data.workspace import RECORDING_LOG, recorded_area

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from benchtop_data.writer import WrittenDataset

EPISODES = 12
ANSI = "\x1b["


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("COLUMNS", "100")


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, WrittenDataset]]:
    root = tmp_path_factory.mktemp("datasets")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        clean = broken_dataset(n_episodes=EPISODES)
        warned = broken_dataset("gripper-chatter", "stale-stats", n_episodes=EPISODES, seed=3)
        failed = broken_dataset("renamed-joints", n_episodes=EPISODES)
        yield {
            "clean": write_dataset(clean.dataset, root / "clean"),
            "warned": write_dataset(warned.dataset, root / "warned"),
            "failed": write_dataset(failed.dataset, root / "failed"),
        }


def _run(*args: str) -> tuple[int, str, str]:
    result = CliRunner().invoke(app, ["data", *args])
    return result.exit_code, result.stdout, result.stderr


def test_a_clean_dataset_passes(folders: dict[str, WrittenDataset]) -> None:
    code, out, _ = _run("check", str(folders["clean"].root))
    assert code == 0
    assert "Dataset doctor" in out
    assert f"{EPISODES} episodes" in out
    assert "✓ Score 100/100: 0 errors, 0 warnings, 0 info. Passes --fail-on error." in out
    assert "Findings" not in out
    assert "D13: the dataset has no cameras" in out
    assert ANSI not in out


def test_warnings_pass_by_default_and_fail_on_request(folders: dict[str, WrittenDataset]) -> None:
    path = str(folders["warned"].root)
    code, out, _ = _run("check", path)
    assert code == 0
    assert "▲ warning  D8 · Gripper chatter in the action" in out
    assert "Fix: " in out
    assert "#d16" in out
    code, out, _ = _run("check", path, "--fail-on", "warning")
    assert code == 1
    assert "Fails --fail-on warning: 2 warnings." in out
    code, out, _ = _run("check", path, "--min-score", "99")
    assert code == 1
    assert "(minimum 99)" in out
    assert _run("check", path, "--fail-on", "WARNING")[0] == 1
    assert _run("check", path, "--min-score", "50")[0] == 0


def test_errors_fail_unless_never(folders: dict[str, WrittenDataset]) -> None:
    path = str(folders["failed"].root)
    code, out, _ = _run("check", path)
    assert code == 1
    assert "✕ failed" in out
    assert "Fails --fail-on error: 2 errors." in out
    assert _run("check", path, "--fail-on", "never")[0] == 0


def test_json_is_the_report_alone_and_markdown_too(folders: dict[str, WrittenDataset]) -> None:
    code, out, _ = _run("check", str(folders["warned"].root), "--json")
    assert code == 0
    report = DoctorReport.model_validate_json(out)
    assert {f.check_id for f in report.findings} == {"D8", "D16"}
    assert "Dataset doctor" not in out
    code, out, _ = _run("check", str(folders["warned"].root), "--markdown")
    assert code == 0
    assert out.startswith("# Dataset doctor report\n")
    assert "### D8 · Gripper chatter in the action" in out
    assert _run("check", str(folders["warned"].root), "--json", "--markdown")[0] == 2


def test_out_writes_both_reports_and_the_figure(folders: dict[str, WrittenDataset], tmp_path: Path) -> None:
    out_dir = tmp_path / "reports" / "nested"
    code, out, _ = _run("check", str(folders["warned"].root), "--out", str(out_dir))
    assert code == 0
    report = DoctorReport.model_validate_json((out_dir / "doctor-report.json").read_text())
    assert report.score is not None
    assert [(p.check_id, p.path) for p in report.plots] == [(None, "doctor-points.svg")]
    markdown = (out_dir / "doctor-report.md").read_text()
    assert f"**Score {report.score}/100" in markdown
    assert "](doctor-points.svg)" in markdown
    assert (out_dir / "doctor-points.svg").read_text().startswith("<svg")
    assert "doctor-report.md" in out
    assert "doctor-points.svg" in out


def test_json_mode_explains_a_failure_on_standard_error(
    folders: dict[str, WrittenDataset], tmp_path: Path
) -> None:
    code, out, err = _run(
        "check", str(folders["warned"].root), "--json", "--out", str(tmp_path), "--fail-on", "warning"
    )
    assert code == 1
    DoctorReport.model_validate_json(out)  # standard output holds the report and nothing else
    verdicts = [line for line in err.splitlines() if "Fails --fail-on warning" in line]
    assert len(verdicts) == 1  # one unwrapped line, so CI logs can be searched for it
    assert verdicts[0].endswith("Fails --fail-on warning: 2 warnings.")
    assert "doctor-report.md" in err
    assert "doctor-report.json" in err


def test_a_hub_id_goes_to_the_hub_with_its_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    import benchtop_data

    asked: dict[str, object] = {}
    clean = benchtop_data.diagnose(broken_dataset(n_episodes=10).dataset)

    def fake(dataset: object, **options: object) -> DoctorReport:
        asked.update(options, dataset=dataset)
        return clean

    monkeypatch.setattr(benchtop_data, "diagnose", fake)
    code, _, _ = _run("check", "user/so101_pick", "--revision", "v1.0", "--json")
    assert code == 0
    assert asked["dataset"] == "user/so101_pick"
    assert asked["revision"] == "v1.0"
    config = asked["config"]
    assert isinstance(config, benchtop_data.DoctorConfig)
    assert config.coverage.area is None  # no recording log to read on the Hub


def test_only_and_skip_choose_checks(folders: dict[str, WrittenDataset]) -> None:
    code, out, _ = _run("check", str(folders["warned"].root), "--json", "--only", "d1,D8", "--only", "D16")
    report = DoctorReport.model_validate_json(out)
    assert [c.check_id for c in report.checks] == ["D1", "D8", "D16"]
    code, out, _ = _run("check", str(folders["warned"].root), "--json", "--skip", "D8,D16")
    report = DoctorReport.model_validate_json(out)
    assert report.findings == ()
    assert code == 0


def test_a_config_file_changes_thresholds(folders: dict[str, WrittenDataset], tmp_path: Path) -> None:
    lenient = tmp_path / "lenient.json"
    lenient.write_text(json.dumps({"chatter": {"min_swings": 100}}))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"chatter": {"no_such_field": 1}}))
    code, out, _ = _run("check", str(folders["warned"].root), "--config", str(lenient), "--json")
    report = DoctorReport.model_validate_json(out)
    assert report.config.chatter.min_swings == 100
    assert {f.check_id for f in report.findings} == {"D16"}
    code, _, err = _run("check", str(folders["warned"].root), "--config", str(bad))
    assert code == 2
    assert "are not valid" in err
    code, _, err = _run("check", str(folders["warned"].root), "--config", str(tmp_path / "missing.json"))
    assert code == 2
    assert "Cannot read the doctor settings file" in err


def test_unusable_input_exits_with_status_2(tmp_path: Path) -> None:
    code, _, err = _run("check", str(tmp_path))
    assert code == 2
    assert "not a LeRobot dataset" in err
    assert "Next:" in err
    code, _, err = _run("check", str(tmp_path), "--fail-on", "sometimes")
    assert code == 2
    assert "--fail-on sometimes is not a level" in err


def test_narrow_and_ascii_terminals(
    folders: dict[str, WrittenDataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "50")
    code, out, _ = _run("check", str(folders["warned"].root))
    assert code == 0
    assert "Points lost" not in out  # blocks instead of the table
    assert "D8 Gripper chatter" in out
    # links, the dataset's own path and the verdict stay on one line (copy, search); everything else wraps
    root = str(folders["warned"].root)
    kept = ("https://", root, "Score ")
    assert all(len(line) <= 50 for line in out.splitlines() if not any(k in line for k in kept))


def test_an_ascii_stream_gets_ascii_only(folders: dict[str, WrittenDataset]) -> None:
    import io

    from benchtop_data import diagnose
    from benchtop_lab.console import make_console
    from benchtop_lab.data.render import Gate, print_report

    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii", errors="strict")
    console = make_console(stream, env={"NO_COLOR": "1"})
    report = diagnose(folders["warned"].root)
    print_report(report, console, gate=Gate(), notes=["D11 note – with a dash"])  # would raise if not ASCII
    stream.flush()
    text = stream.buffer.getvalue().decode("ascii")
    assert "! warned" in text
    assert "+ Score" in text


def test_no_color_output_has_no_escape_codes(
    folders: dict[str, WrittenDataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("FORCE_COLOR", "1")
    _, out, _ = _run("check", str(folders["warned"].root))
    assert ANSI not in out


def test_broken_lists_the_problems() -> None:
    code, out, _ = _run("broken", "--list")
    assert code == 0
    for name in ("renamed-joints", "idle-start", "frozen-frames", "recalibrated-arm"):
        assert name in out
    assert "memory" in out
    assert "folder" in out


def test_broken_writes_a_dataset_the_check_finds(tmp_path: Path) -> None:
    target = tmp_path / "bad"
    code, out, _ = _run("broken", "idle-start", "same-place", "--out", str(target), "--episodes", "12")
    assert code == 0
    assert "Wrote 12 episodes" in out
    assert "with 2 planted problems." in out
    assert f"--annotations {target / RECORDING_LOG.parent / 'annotations.json'}" in out
    code, out, _ = _run(
        "check", str(target), "--annotations", str(target / "meta/benchtop/annotations.json"), "--json"
    )
    report = DoctorReport.model_validate_json(out)
    assert {f.check_id for f in report.findings} == {"D4", "D11"}


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("idle-start",), "No folder to write the dataset to."),
        (("frozen-frames", "--out", "{tmp}/x"), "frozen-frames cannot be written to a dataset folder."),
        (("wrong-fps", "idle-start", "--out", "{tmp}/y"), "These problems cannot be planted together."),
        (("no-such", "--out", "{tmp}/z"), "No such problem. Cause: unknown problem 'no-such'"),
        (
            ("idle-start", "mixed-strategies", "failed-episodes", "--out", "{tmp}/w", "--episodes", "10"),
            "Use --episodes 20",
        ),
    ],
)
def test_broken_refuses_what_it_cannot_write(tmp_path: Path, args: tuple[str, ...], message: str) -> None:
    code, _, err = _run("broken", *(a.format(tmp=tmp_path) for a in args))
    assert code == 2
    assert message in " ".join(err.split())


def test_broken_never_overwrites(tmp_path: Path) -> None:
    (tmp_path / "keep").mkdir()
    (tmp_path / "keep" / "file.txt").write_text("x")
    code, _, err = _run("broken", "--out", str(tmp_path / "keep"))
    assert code == 2
    assert "already exists and is not empty" in err


# ------------------------------------------------------------------- the recorded workspace (D11)


def _demo_log(root: Path, **config: str) -> None:
    path = root / RECORDING_LOG
    log = json.loads(path.read_text())
    log["config"] = {"kind": "benchtop-demo", **config}
    path.write_text(json.dumps(log))


def test_a_simulated_recording_supplies_the_coverage_area(tmp_path: Path) -> None:
    built = broken_dataset(n_episodes=EPISODES, needs=("positions",))
    written = write_dataset(built.dataset, tmp_path / "demo")
    _demo_log(written.root, task="pick_place", region="in_distribution")
    area = recorded_area(written.root)
    assert area is not None
    assert area.area is not None
    assert area.area.kind == "sector"
    code, out, _ = _run("check", str(written.root))
    assert "D11 judges coverage of the pick_place task's in_distribution region" in out
    assert code == 0


def test_recorded_regions_without_an_area_are_explained(tmp_path: Path) -> None:
    written = write_dataset(broken_dataset(n_episodes=10).dataset, tmp_path / "ring")
    _demo_log(written.root, task="pick_place", region="extrapolation")
    ring = recorded_area(written.root)
    assert ring is not None
    assert ring.area is None
    assert "extrapolation region" in ring.note
    _demo_log(written.root, task="no_such_task")
    unknown = recorded_area(written.root)
    assert unknown is not None
    assert "not one this version knows" in unknown.note
    code, out, _ = _run("check", str(written.root))
    assert "D11 has no area to judge coverage against" in out
    assert code == 0
    assert recorded_area(tmp_path) is None


def test_a_region_that_places_only_some_objects_gives_no_area(tmp_path: Path) -> None:
    # Regression (S36): obstacle_place's region is where the wall's centre goes; the cube and goal start
    # either side of it, so using it as D11's area flagged every clean reference episode as out of bounds.
    written = write_dataset(broken_dataset(n_episodes=10).dataset, tmp_path / "wall")
    _demo_log(written.root, task="obstacle_place", region="in_distribution")
    recorded = recorded_area(written.root)
    assert recorded is not None
    assert recorded.area is None
    assert recorded.note == (
        "the obstacle_place region places the wall, while the cube and the goal start outside it, "
        "and D11 applies one area to every object"
    )
    code, out, _ = _run("check", str(written.root))
    assert "D11 has no area to judge coverage against: the obstacle_place region places the wall" in out
    assert code == 0


@pytest.mark.parametrize("task", ["reach", "push", "pick_lift", "pick_place", "sort", "stack"])
def test_tasks_whose_region_holds_every_object_keep_their_area(tmp_path: Path, task: str) -> None:
    written = write_dataset(broken_dataset(n_episodes=10).dataset, tmp_path / task)
    _demo_log(written.root, task=task, region="in_distribution")
    recorded = recorded_area(written.root)
    assert recorded is not None
    assert recorded.area is not None, recorded.note
