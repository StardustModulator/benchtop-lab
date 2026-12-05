# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The P2 lesson follows the lesson-writing structure, stays in the site navigation, and its numbers hold.

The planted-problem chapters quote the dataset doctor's findings on `benchtop data broken` datasets; those
datasets are deterministic, so the quoted episodes and score are re-derived here and must not drift.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
import yaml

from benchtop_data import diagnose
from benchtop_data.broken import PROBLEMS, broken_dataset
from benchtop_data.registry import REGISTRY
from benchtop_data.scoring import WARNING_FLOOR, overall_score

if TYPE_CHECKING:
    from benchtop_data.dataset import DoctorDataset

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
LESSON = PROJECT / "lesson"
PAGES = sorted(LESSON.glob("*.md"))
CHAPTERS = sorted(LESSON.glob("0[1-7]-*.md"))
PRIMERS = ("coverage-and-consistency.md", "averaging-demonstrations.md")
LICENCE_LINE = "<!-- SPDX-" + "License-Identifier: CC-BY-4.0 -->"  # split so REUSE does not read it
FRONT_MATTER = re.compile(r"\A---\n(?P<body>.*?)\n---\n", re.S)
CODE_BLOCK = re.compile(r"^```(?P<lang>\w*)\n(?P<body>.*?)^```", re.S | re.M)
BROKEN_COMMAND = re.compile(r"benchtop data broken ((?:[a-z]+-[a-z-]+ ?)+)--out")


def _front_matter(page: Path) -> dict[str, object]:
    match = FRONT_MATTER.match(page.read_text(encoding="utf-8"))
    assert match is not None, f"{page.name} has no front matter"
    data = yaml.safe_load(match["body"])
    assert isinstance(data, dict)
    return data


def _blocks(page: Path, lang: str) -> list[str]:
    return [m["body"] for m in CODE_BLOCK.finditer(page.read_text(encoding="utf-8")) if m["lang"] == lang]


def _chapter(prefix: str) -> Path:
    return next(p for p in CHAPTERS if p.name.startswith(prefix))


def test_seven_chapters_an_index_and_common_failures() -> None:
    assert len(CHAPTERS) == 7
    assert {p.name for p in PAGES} - {p.name for p in CHAPTERS} == {"index.md", "common-failures.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_page_has_a_title_description_licence_eyebrow_and_one_h1(page: Path) -> None:
    meta = _front_matter(page)
    assert str(meta["title"]).startswith("P2 ·")
    assert len(str(meta["description"])) >= 40
    text = page.read_text(encoding="utf-8")
    assert LICENCE_LINE in text
    assert "{ .eyebrow }" in text
    body = CODE_BLOCK.sub("", text)
    assert len(re.findall(r"^# ", body, re.M)) == 1


@pytest.mark.parametrize("page", CHAPTERS, ids=lambda p: p.name)
def test_every_chapter_predicts_before_it_runs_and_explains_after(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    predict, run, explain = (text.find(word) for word in ('!!! question "Predict"', "**Run", "**Explain.**"))
    assert -1 < predict < run < explain, page.name


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_python_block_compiles(page: Path) -> None:
    for number, source in enumerate(_blocks(page, "python")):
        compile(source, f"{page.name}[{number}]", "exec")


def test_the_index_links_every_chapter_in_order() -> None:
    index = (LESSON / "index.md").read_text(encoding="utf-8")
    linked = re.findall(r"\]\((0[1-7]-[a-z0-9-]+\.md)\)", index)
    assert linked == [p.name for p in CHAPTERS]


def test_every_chapter_links_the_next_one() -> None:
    for page, following in itertools.pairwise(CHAPTERS):
        assert f"]({following.name})" in page.read_text(encoding="utf-8"), page.name


def test_every_lesson_page_and_primer_is_in_the_site_navigation() -> None:
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"projects/p2_demonstrations/{page.name}" in nav, page.name
    concepts = (ROOT / "docs" / "concepts" / "index.md").read_text(encoding="utf-8")
    for primer in PRIMERS:
        assert (ROOT / "docs" / "concepts" / primer).is_file(), primer
        assert f"concepts/{primer}" in nav, primer
        assert f"]({primer})" in concepts, primer


def test_the_readme_lists_every_chapter() -> None:
    readme = (PROJECT / "README.md").read_text(encoding="utf-8")
    for page in CHAPTERS:
        assert f"(lesson/{page.name})" in readme, page.name


def test_every_planted_problem_the_lesson_names_exists() -> None:
    texts = [page.read_text(encoding="utf-8") for page in PAGES]
    commands = [m.group(1).split() for text in texts for m in BROKEN_COMMAND.finditer(text)]
    assert commands, "the lesson plants no problems"
    for names in commands:
        assert set(names) <= set(PROBLEMS), names


def test_the_diagnosis_example_uses_real_problem_names_and_their_checks() -> None:
    examples = [b for b in _blocks(_chapter("07"), "yaml") if b.lstrip().startswith("problems:")]
    assert len(examples) == 1
    diagnosis = yaml.safe_load(examples[0])
    assert len(diagnosis["problems"]) == 3
    for entry in diagnosis["problems"]:
        assert set(entry) == {"problem", "check", "episodes"}
        assert PROBLEMS[entry["problem"]].check_id == entry["check"], entry


def _output_after(page: Path, marker: str) -> str:
    """The first `text` block after the block that contains `marker` (a command's quoted output)."""
    blocks = list(CODE_BLOCK.finditer(page.read_text(encoding="utf-8")))
    index = next(i for i, block in enumerate(blocks) if marker in block["body"])
    return next(block["body"] for block in blocks[index + 1 :] if block["lang"] == "text")


def _numbers(row: str) -> list[int]:
    return [int(float(v)) for v in re.findall(r"−?-?\d+(?:\.\d+)?", row.replace("−", "-"))]


def test_the_practice_diagnosis_matches_what_the_doctor_finds() -> None:
    """Chapter 7's practice dataset: the findings, episodes and score its output block quotes."""
    chapter = _chapter("07")
    (command,) = [m.group(1).split() for m in BROKEN_COMMAND.finditer(chapter.read_text(encoding="utf-8"))]
    output = _output_after(chapter, "--out outputs/practice")
    report = diagnose(broken_dataset(*command).dataset)
    found = {f.check_id: tuple(f.episodes) for f in report.findings}
    quoted: dict[str, tuple[int, ...]] = {}
    for check, rest in re.findall(r"▲ warning  (D\d+) · .*\n\s+(.*)", output):
        listed = re.match(r"Episodes? ([\d, ]+)$", rest.strip())
        quoted[check] = tuple(int(e) for e in listed.group(1).split(", ")) if listed else ()
    assert found == quoted
    score = re.search(r"Score (\d+)/100: (\d+) errors, (\d+) warnings", output)
    assert score is not None
    assert (report.score, 0, len(found)) == tuple(int(v) for v in score.groups())
    examples = [b for b in _blocks(chapter, "yaml") if b.lstrip().startswith("problems:")]
    diagnosis = yaml.safe_load(examples[0])
    assert {e["problem"] for e in diagnosis["problems"]} == set(command)
    assert {e["check"]: tuple(e["episodes"]) for e in diagnosis["problems"]} == found


def _rounded(values: object) -> list[int]:
    return [int(v) for v in np.round(np.asarray(values, dtype=np.float64))]


def _pan(dataset: DoctorDataset, points: int = 11) -> dict[int, npt.NDArray[np.float64]]:
    pan: dict[int, npt.NDArray[np.float64]] = {}
    for episode in dataset.episodes:
        action = episode.get("action")
        assert action is not None
        pan[episode.index] = np.interp(
            np.linspace(0.0, 1.0, points), np.linspace(0.0, 1.0, len(action)), action[:, 0]
        )
    return pan


def test_the_averaging_example_holds() -> None:
    """Chapter 4: D10's minority group, the argument the page passes and the three rows it prints."""
    chapter = _chapter("04")
    dataset = broken_dataset("mixed-strategies").dataset
    (finding,) = diagnose(dataset, only=["D10"]).findings
    minority = set(finding.episodes)
    argument = re.search(r"average\.py outputs/two-ways ([\d,]+)", chapter.read_text(encoding="utf-8"))
    assert argument is not None
    assert {int(e) for e in argument.group(1).split(",")} == minority
    assert f"Episodes {', '.join(map(str, sorted(minority)))}" in _output_after(chapter, "--only D10")
    pan = _pan(dataset)
    rows = {
        "usual way": np.mean([p for e, p in pan.items() if e not in minority], axis=0),
        "other way": np.mean([p for e, p in pan.items() if e in minority], axis=0),
        "average": np.mean(list(pan.values()), axis=0),
    }
    printed = _output_after(chapter, "average.py outputs/two-ways")
    for label, values in rows.items():
        line = next(line for line in printed.splitlines() if line.startswith(label))
        assert _numbers(line[len(label) :]) == _rounded(values), label


def test_the_primers_table_holds() -> None:
    """The averaging primer's table: both groups' means, the mean of all and the median of all."""
    primer = (ROOT / "docs" / "concepts" / "averaging-demonstrations.md").read_text(encoding="utf-8")
    dataset = broken_dataset("mixed-strategies").dataset
    (finding,) = diagnose(dataset, only=["D10"]).findings
    minority = set(finding.episodes)
    pan = _pan(dataset)
    everyone = np.stack(list(pan.values()))
    rows = {
        "The 15": np.mean([p for e, p in pan.items() if e not in minority], axis=0),
        "The 5": np.mean([p for e, p in pan.items() if e in minority], axis=0),
        "Mean of all 20": everyone.mean(axis=0),
        "Median of all 20": np.median(everyone, axis=0),
    }
    for label, values in rows.items():
        line = next(line for line in primer.splitlines() if line.startswith(f"| {label} "))
        quoted = _numbers(line.split("|", 2)[2])
        measured = _rounded(values)
        assert quoted == [*measured[:5], measured[5]], label  # the page merges points 5–10 into one column
        assert len(set(measured[5:])) == 1, label
    ends = np.round(everyone[:, -1])
    assert f"between −{int(-ends.min())}° and +{int(ends.max())}°" in primer


def test_chapter_6s_score_by_hand_matches_the_doctor() -> None:
    """Chapter 6's Python block uses the doctor's weights and prints the line the page quotes."""
    chapter = _chapter("06")
    (code,) = _blocks(chapter, "python")
    namespace: dict[str, object] = {}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(code, "chapter-6", "exec"), namespace)  # noqa: S102 - the lesson's own example
    assert namespace["weights"] == {check.id: check.weight for check in REGISTRY}
    assert printed.getvalue().strip() == _output_after(chapter, "weights = {").strip()
    ran = {check.id: check.weight for check in REGISTRY if check.id not in {"D9", "D13", "D14", "D15"}}

    def score(lost: set[str]) -> int | None:
        """The score when the checks in `lost` lose their whole share and every other check passes."""
        return overall_score([(w, 1.0 if c in lost else 0.0) for c, w in ran.items()], has_error=False)

    text = " ".join(chapter.read_text(encoding="utf-8").split())
    assert f"a score of {score({'D4'})}" in text
    assert f"the score would fall to {score({'D4', 'D8'})}" in text
    floor = 100 * ran["D11"] * WARNING_FLOOR / sum(ran.values())
    assert f"costs only the fifth: {floor:.1f} points" in text


def _blind_script() -> str:
    (code,) = [b for b in _blocks(_chapter("07"), "python") if "blind-answer" in b]
    return code


def _run_blind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int) -> tuple[list[list[str]], str]:
    """Run chapter 7's blind script with a seeded generator and a stand-in for the CLI."""
    calls: list[list[str]] = []

    def fake_run(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append([str(a) for a in args])
        if args[:3] == ["benchtop", "data", "broken"]:
            meta = Path(args[-1]) / "meta" / "benchtop"
            meta.mkdir(parents=True)
            if "recalibrated-arm" in args:
                (meta / "calibration-reference.json").write_text("{}", encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs").mkdir(exist_ok=True)
    monkeypatch.setattr(subprocess, "run", fake_run)
    real_rng = np.random.default_rng

    def seeded(*args: Any, **kwargs: Any) -> np.random.Generator:
        """The script's unseeded draw gets `seed`; the library's own seeded calls are left alone."""
        return real_rng(*args, **kwargs) if args or kwargs else real_rng(seed)

    monkeypatch.setattr(np.random, "default_rng", seeded)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(_blind_script(), "blind.py", "exec"), {})  # noqa: S102 - the lesson's own example
    return calls, printed.getvalue()


@pytest.mark.parametrize("seed", range(6))
def test_the_blind_practice_script_plants_three_problems_it_does_not_show(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    """Chapter 7's blind draw: three plantable problems, the same side files every time, nothing shown."""
    calls, printed = _run_blind(tmp_path, monkeypatch, seed)
    planted = calls[0]
    assert planted[:3] == ["benchtop", "data", "broken"]
    assert planted[-2:] == ["--out", "outputs/blind"]
    picked = planted[3:-2]
    assert len(picked) == 3
    assert all(PROBLEMS[name].writable for name in picked)
    assert "same-place" not in picked  # it alone adds object positions, so D11 running would name it
    broken_dataset(*picked)  # a combination that can be planted
    answer = (tmp_path / "outputs" / "blind-answer.txt").read_text(encoding="utf-8")
    assert answer.split() == sorted(picked)
    check = calls[-1]
    assert check[:4] == ["benchtop", "data", "check", "outputs/blind"]
    assert "--calibration-reference" in check
    assert "--annotations" not in check
    assert (tmp_path / "outputs/blind/meta/benchtop/calibration-reference.json").exists()
    assert not any(name in printed for name in picked)
    assert not any(name in " ".join(check) for name in picked)


def test_the_blind_practice_script_refuses_an_old_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "outputs" / "blind").mkdir(parents=True)
    with pytest.raises(SystemExit, match="already exists"):
        _run_blind(tmp_path, monkeypatch, 0)
