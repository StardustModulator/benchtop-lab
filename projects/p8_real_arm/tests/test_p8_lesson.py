# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P8 lesson's shape, its numbers against the rubric, and the recorded outputs it quotes.

The lesson includes its outputs from reference/ with `--8<--`; the tests here run the same commands again
where that needs no arm (the Wilson table, the sim-twin commands, the calibration rehearsal) and compare.
"""

from __future__ import annotations

import re
import runpy
from pathlib import Path
from typing import Final

import pytest
import yaml
from typer.testing import CliRunner

from benchtop_grade.documents import load_rubric
from benchtop_grade.models import CheckCriterion, ReflectionCriterion
from benchtop_lab.cli import app

PROJECT: Final = Path(__file__).resolve().parents[1]
ROOT: Final = PROJECT.parents[1]
LESSON: Final = PROJECT / "lesson"
REFERENCE: Final = PROJECT / "reference"
PAGES: Final = sorted(LESSON.glob("*.md"))
CHAPTERS: Final = sorted(LESSON.glob("0[1-6]-*.md"))
LICENCE_LINE: Final = "<!-- SPDX-" + "License-Identifier: CC-BY-4.0 -->"  # split so REUSE does not read it
FRONT_MATTER: Final = re.compile(r"\A---\n(?P<body>.*?)\n---\n", re.S)
SNIPPET: Final = re.compile(r'^--8<-- "(?P<path>[^"]+)"$', re.M)
NEEDS_ARM: Final = "**Needs your arm"


def _flat(text: str) -> str:
    """Text with every run of whitespace made one space, so terminal width does not matter."""
    return " ".join(text.split())


def test_six_chapters_an_index_and_common_failures() -> None:
    assert [p.name[:2] for p in CHAPTERS] == ["01", "02", "03", "04", "05", "06"]
    assert {p.name for p in PAGES} == {p.name for p in CHAPTERS} | {"index.md", "common-failures.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_a_title_description_licence_eyebrow_and_one_h1(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    match = FRONT_MATTER.match(text)
    assert match, page.name
    meta = yaml.safe_load(match["body"])
    assert meta["title"].startswith("P8 · ")
    assert 60 <= len(meta["description"]) <= 320
    assert LICENCE_LINE in text
    assert "{ .eyebrow }" in text
    assert "{ .lead }" in text
    prose = re.sub(r"^```.*?^```$", "", text, flags=re.M | re.S)
    assert len(re.findall(r"^# ", prose, re.M)) == 1


@pytest.mark.parametrize("page", CHAPTERS, ids=lambda p: p.name)
def test_every_chapter_predicts_before_it_runs_and_ends_with_what_you_keep(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    predict, run, explain = (text.find(w) for w in ('!!! question "Predict"', "**Run.**", "**Explain.**"))
    assert -1 < predict < run < explain, page.name
    assert text.rstrip().rsplit("\n## ", 1)[-1].startswith("You keep")


@pytest.mark.parametrize("page", CHAPTERS, ids=lambda p: p.name)
def test_the_run_step_of_every_chapter_was_really_run(page: Path) -> None:
    """The predict → run → explain experiment quotes a recorded output, never a command that needs an arm."""
    text = page.read_text(encoding="utf-8")
    run_block = text[text.find("**Run.**") : text.find("**Explain.**")]
    assert SNIPPET.search(run_block), f"{page.name}: the Run step shows no recorded output"
    assert NEEDS_ARM not in run_block


def test_every_command_that_moves_or_reads_an_arm_is_marked() -> None:
    hardware = re.compile(
        r"lerobot-(record|rollout|calibrate|teleoperate) (?!--help)|--follower-port|real eval --task"
    )
    for page in CHAPTERS:
        sections = re.split(r"^## ", page.read_text(encoding="utf-8"), flags=re.M)
        for section in sections:
            commands = "\n".join(re.findall(r"^```bash\n(.*?)^```$", section, re.M | re.S))
            if hardware.search(commands):
                assert NEEDS_ARM in section or "Needs a GPU" in section, (page.name, section[:60])


def test_every_included_output_exists_and_every_record_is_quoted() -> None:
    included = {m["path"] for page in PAGES for m in SNIPPET.finditer(page.read_text(encoding="utf-8"))}
    figures = {path for path in included if path.startswith("projects/p8_real_arm/lesson/figures/")}
    assert figures == {"projects/p8_real_arm/lesson/figures/bench.svg"}  # drawn by tools/p8_lesson_figures.py
    included -= figures
    for path in included | figures:
        assert (ROOT / path).is_file(), path
    records = {f"projects/p8_real_arm/reference/{p.name}" for p in REFERENCE.glob("*.txt")}
    unused = {"projects/p8_real_arm/reference/broken.txt"}  # the write step's own output, kept as evidence
    assert records - unused == included


def test_the_index_links_every_chapter_in_order() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    assert re.findall(r"\]\((0[1-6]-[a-z0-9-]+\.md)\)", index) == [p.name for p in CHAPTERS]


def test_every_lesson_page_is_in_the_site_navigation_once() -> None:
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in PAGES:
        assert nav.count(f"projects/p8_real_arm/{page.name}") == 1, page.name
    assert "(p8_real_arm/index.md)" in (ROOT / "docs" / "projects" / "index.md").read_text(encoding="utf-8")


def test_the_readme_lists_every_chapter() -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for page in CHAPTERS:
        assert f"(lesson/{page.name})" in readme, page.name


def test_the_index_states_the_rubrics_numbers() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    criteria = [criterion for _, criterion in load_rubric(PROJECT / "rubric.yaml").grades.by_level()]
    values = {c.check: c.value for c in criteria if isinstance(c, CheckCriterion)}
    words = {c.reflection: c.min_words for c in criteria if isinstance(c, ReflectionCriterion)}
    assert f"below {values['calib_max_offset_deg']:.0f}°" in index
    assert f"At least {values['dataset_episodes']:.0f} real demonstrations" in index
    assert f"at least {values['real_trials']:.0f} trials whose 95% lower bound is at least" in index
    assert f"{values['real_success_lb95']:.0%} (13 of 20 successes)" in index
    assert f"A video file of its own for every trial, at least {values['real_videos']:.0f}" in index
    assert values["unfilmed_trials"] == 0
    assert f"all {values['real_zones_tested']:.0f} zones tested" in index
    assert f"(≥ {words['zones']}&nbsp;words)" in index
    assert f"(≥ {words['sim_vs_real']}&nbsp;words)" in index


def test_the_wilson_table_is_the_scripts_output(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(LESSON / "code" / "wilson_20.py"), run_name="__main__")
    assert capsys.readouterr().out == (REFERENCE / "wilson-20.txt").read_text(encoding="utf-8")


def test_the_sim_twin_commands_are_what_benchtop_teleop_prints() -> None:
    args = ["teleop", "pick_place", "--leader-port", "/dev/ttyACM1", "--leader-id", "my_leader"]
    args += ["--out", "outputs/sim-twin-dataset", "--repo-id", "local/p8-sim-twin", "--episodes", "50"]
    result = CliRunner().invoke(app, args, env={"NO_COLOR": "1", "COLUMNS": "1000"})
    assert result.exit_code == 0, result.output
    assert _flat(result.output) == _flat((REFERENCE / "sim-twin-commands.txt").read_text(encoding="utf-8"))


def test_the_calibration_rehearsal_is_what_calib_check_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A relative --out, as the lesson runs it: an absolute temporary path wraps mid-path on macOS (S64).
    monkeypatch.chdir(tmp_path)
    args = ["real", "calib-check", "--rehearse", "--out", "outputs/calib-check"]
    result = CliRunner().invoke(app, args, input="\n" * 40, env={"NO_COLOR": "1", "COLUMNS": "110"})
    assert result.exit_code == 1, result.output
    summary = result.output[result.output.index("✕ fail Calibration check") :]
    recorded = (REFERENCE / "calib-check-rehearsal.txt").read_text(encoding="utf-8")
    assert _flat(summary) == _flat(recorded)


def test_the_twin_and_the_real_robot_record_the_same_instruction() -> None:
    commands = (REFERENCE / "sim-twin-commands.txt").read_text(encoding="utf-8")
    instruction = re.search(r"--dataset\.single_task=([^']+)'", commands)
    assert instruction is not None
    for name in ("03-record-real-demonstrations.md", "05-deploy-with-lerobot-rollout.md"):
        assert instruction[1] in (LESSON / name).read_text(encoding="utf-8"), name


@pytest.mark.slow
def test_the_doctor_practice_outputs_are_what_the_doctor_prints(tmp_path: Path) -> None:
    """Chapter 3: two planted problems, both warnings, and the dataset still passes `--fail-on error`."""
    # CI sets FORCE_COLOR=1, which beats NO_COLOR in rich, so clear it for every invocation that is compared.
    env = {"NO_COLOR": "1", "COLUMNS": "110", "FORCE_COLOR": None}
    dataset = tmp_path / "practice-dataset"
    runner = CliRunner()
    written = runner.invoke(
        app, ["data", "broken", "recalibrated-arm", "flipped-gripper", "--out", str(dataset)]
    )
    assert written.exit_code == 0, written.output
    plain = runner.invoke(app, ["data", "check", str(dataset)], env=env)
    assert plain.exit_code == 0, plain.output
    recorded = (REFERENCE / "doctor-practice.txt").read_text(encoding="utf-8")
    assert _flat(plain.output.replace(str(dataset), "outputs/practice-dataset")) == _flat(recorded)
    reference = dataset / "meta" / "benchtop" / "calibration-reference.json"
    fingerprinted = runner.invoke(
        app, ["data", "check", str(dataset), "--calibration-reference", str(reference)], env=env
    )
    assert fingerprinted.exit_code == 0, fingerprinted.output
    finding = (REFERENCE / "doctor-practice-reference.txt").read_text(encoding="utf-8")
    assert _flat(finding) in _flat(fingerprinted.output)
