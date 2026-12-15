# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The GPU notebooks (S39, ADR-050): generated from sources, well formed, run top to bottom on the CPU.

The slow tests are MILESTONES S39's acceptance: each notebook executes every cell in CPU dry-run mode.
P6 also needs LeRobot's `smolvla` extra (not in Benchtop Lab's lock: `num2words` is LGPL) and the Hugging
Face Hub for SmolVLM2's configuration, so its run is marked `network` and the nightly workflow installs the
extra into a throwaway environment for it.
"""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

import gpu_memory as gm
import notebooks as nb
from benchtop_lab.notebooks import RECIPES


def test_one_notebook_per_recipe() -> None:
    assert set(nb.NAMES) == set(RECIPES)
    for name in nb.NAMES:
        assert (nb.NOTEBOOKS / f"{name}.ipynb").is_file()
        assert (nb.SOURCES / f"{name}.py").is_file()


def test_committed_notebooks_equal_their_sources() -> None:
    assert nb.stale() == [], "run: uv run python tools/notebooks.py build"


@pytest.mark.parametrize("name", nb.NAMES)
def test_notebook_shape(name: str) -> None:
    notebook = json.loads((nb.NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 5)
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    assert notebook["metadata"]["colab"]["gpuType"] == "T4"
    cells = notebook["cells"]
    assert len({cell["id"] for cell in cells}) == len(cells)
    first = "".join(cells[0]["source"])
    assert cells[0]["cell_type"] == "markdown"
    assert first.startswith("# P")
    assert (
        f"colab.research.google.com/github/StardustModulator/benchtop-lab/blob/main/notebooks/{name}.ipynb"
        in first
    )
    assert (
        f"kaggle.com/kernels/welcome?src=https://github.com/StardustModulator/benchtop-lab/blob/main/notebooks/{name}.ipynb"
        in first
    )
    assert "BENCHTOP_DRY_RUN=1" in first
    assert "issues/new?template=gpu-result.yml" in first, "the help-wanted note links the result form"
    settings: dict[str, object] = {}
    exec("".join(cells[1]["source"]), settings)  # noqa: S102  (our own notebook's settings cell)
    assert settings["RECIPE"] == name
    assert settings["EXTRAS"] == RECIPES[name].extras
    assert settings["MEASURE"] is False, "the exam measurement is opt-in (ADR-051)"
    if RECIPES[name].comparison is not None:  # ADR-064/067: P5 trains ACT, P4 its ablation
        assert settings["COMPARE"] is True
    else:
        assert "COMPARE" not in settings
    if name == "p6_smolvla":  # ADR-066: grading the hand-in on P6's rubric is opt-in, like the measurement
        assert settings["OFFICIAL_GRADE"] is False
    else:
        assert "OFFICIAL_GRADE" not in settings
    for cell in cells:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
    headings = [c["source"][0] for c in cells if c["cell_type"] == "markdown"][1:]
    # notebooks/src/*_after.py: P5's section 10 trains ACT, P4's its front-only ablation; P6's 10 and 11
    # write and grade the hand-in
    sections = {"p4_act_vision": 10, "p5_diffusion": 10, "p6_smolvla": 11}.get(name, 9)
    assert [h.split(" · ")[0] for h in headings] == [f"## {n}" for n in range(1, sections + 1)]


def test_a_notebooks_own_sections_come_after_the_shared_body() -> None:
    cells = nb.notebook_cells("p5_diffusion")
    body = nb.parse_cells(nb.BODY.read_text(encoding="utf-8"))
    after = nb.parse_cells((nb.SOURCES / "p5_diffusion_after.py").read_text(encoding="utf-8"))
    assert after, "P5 adds its comparison training after the body"
    assert cells[-len(after) :] == after
    assert cells[-len(after) - len(body) : -len(after)] == body
    for name in ("p4_act_vision", "p6_smolvla"):  # P4's ablation (S50), P6's hand-in grade (S54)
        own = nb.parse_cells((nb.SOURCES / f"{name}_after.py").read_text(encoding="utf-8"))
        assert own, name
        cells = nb.notebook_cells(name)
        assert cells[-len(own) :] == own
        assert cells[-len(own) - len(body) : -len(own)] == body


def test_parse_cells_markdown_code_and_header() -> None:
    source = (
        "# file header, dropped\n\n# %% [markdown]\n# # Title\n#\n# text\n\n# %%\nx = 1\n\n\n# %%\ny = 2\n"
    )
    assert nb.parse_cells(source) == [
        nb.Cell("markdown", "# Title\n\ntext"),
        nb.Cell("code", "x = 1"),
        nb.Cell("code", "y = 2"),
    ]


@pytest.mark.parametrize("line", ["!pip install x", "%pip install x", "  !ls"])
def test_parse_cells_refuses_ipython_syntax(line: str) -> None:
    with pytest.raises(ValueError, match="IPython syntax"):
        nb.parse_cells(f"# %%\n{line}\n")


def test_parse_cells_refuses_uncommented_markdown() -> None:
    with pytest.raises(ValueError, match="not a comment"):
        nb.parse_cells("# %% [markdown]\n# fine\nnot fine\n")


def test_check_command_fails_on_a_stale_notebook(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nb, "stale", lambda: ["p4_act_vision"])
    assert nb.main(["check"]) == 1
    monkeypatch.setattr(nb, "stale", list)
    assert nb.main(["check"]) == 0


# --- the 16 GB check ---


def test_fit_line_and_estimate() -> None:
    fit = gm.fit_line([(8, 3.0), (16, 4.0), (32, 6.0)])
    assert fit.intercept == pytest.approx(2.0)
    assert fit.slope == pytest.approx(0.125)
    est = gm.estimate(fit, 64, total_params=500 * 1024**3 // 1000)
    assert est["fp32_cpu_peak_gib"] == pytest.approx(10.0)
    assert est["fp16_weight_copies_gib"] == pytest.approx(1.0, abs=0.01)
    assert est["t4_estimate_gib"] == pytest.approx(12.0, abs=0.01)
    assert est["headroom_gib"] == pytest.approx(3.0, abs=0.01)
    with pytest.raises(ValueError, match="two distinct"):
        gm.fit_line([(8, 1.0), (8, 1.1)])


def test_parse_params_from_a_lerobot_log() -> None:
    log = "INFO num_learnable_params=51597190 (52M)\nINFO num_total_params=51613758 (52M)\n"
    assert gm.parse_params(log) == (51_597_190, 51_613_758)
    assert gm.parse_params("nothing here") is None


def test_memory_evidence_fits_a_t4_and_follows_from_its_measurements() -> None:
    document = json.loads(gm.EVIDENCE.read_text(encoding="utf-8"))
    assert {entry["recipe"] for entry in document["recipes"]} == set(RECIPES)
    assert gm.check(document) == []


def test_guide_memory_table_matches_the_evidence() -> None:
    document = json.loads(gm.EVIDENCE.read_text(encoding="utf-8"))
    page = gm.DOCS_PAGE.read_text(encoding="utf-8")
    fix = "run: uv run python tools/gpu_memory.py table"
    assert gm.replace_table(page, gm.docs_table(document)) == page, fix
    with pytest.raises(ValueError, match="markers"):
        gm.replace_table("no markers", "x")


def test_memory_check_rejects_a_batch_that_does_not_fit_or_a_forged_estimate() -> None:
    entry = {
        "recipe": "p4_act_vision",
        "batch_size": RECIPES["p4_act_vision"].batch_size,
        "total_params": 50_000_000,
        "measured": [{"batch": 8, "peak_rss_gib": 6.0}, {"batch": 16, "peak_rss_gib": 10.0}],
        "t4_estimate_gib": 1.0,
    }
    problems = gm.check({"recipes": [entry]})
    assert any("does not follow" in p for p in problems)
    assert any("does not fit" in p for p in problems)


# --- acceptance: every notebook runs top to bottom in CPU dry-run mode ---


def _dry_run(
    name: str, tmp_path: Path, *, measure: bool = False, extra_env: dict[str, str] | None = None
) -> None:
    env = {"BENCHTOP_DRY_RUN": "1", "BENCHTOP_NOTEBOOK_ROOT": str(tmp_path / "run")}
    env |= {"BENCHTOP_MEASURE": "1"} if measure else {}
    # P6's network dry run with the official grade took 22-31 min in CI and over 40 on a slow runner (S50);
    # its job allows 60.
    done = nb.run(name, cwd=tmp_path, env=env | (extra_env or {}), timeout=3300)
    assert done.returncode == 0, (done.stdout[-3000:], done.stderr[-3000:])
    assert "[notebook] every cell ran" in done.stderr
    record = json.loads((tmp_path / "run" / "notebook-run.json").read_text(encoding="utf-8"))
    assert record["recipe"] == name
    assert record["dry_run"] is True
    assert record["precision"] == "no"
    official = "BENCHTOP_OFFICIAL_GRADE" in (extra_env or {})
    steps = [
        "record",
        "strip",
        "train",
        "grade",
        *(["exam"] if measure else []),
        *(["official"] if official else []),
    ]
    assert [step["name"] for step in record["steps"]] == steps
    assert record["grade"]["suites"]["nominal"]["episodes"] == 1
    if measure:  # one episode per suite of the measurement rubric: practice, so never evidence
        assert record["exam"]["official"] is False
        assert record["exam"]["exam_salt"] == RECIPES[name].project
        assert {row["episodes"] for row in record["exam"]["suites"].values()} == {1}
        levels = [criterion["level"] for criterion in record["exam"]["grade"]["criteria"]]
        assert levels == ["pass", "merit", "merit"]
    else:
        assert record["exam"] is None
    assert (
        tmp_path / "run" / "train" / "checkpoints" / "last" / "pretrained_model" / "config.json"
    ).is_file()


# P4's and P5's dry runs (with their comparison training and hand-in bundle) are their projects' end-to-end
# tests: projects/p4_seeing_is_believing/tests/test_p4_end_to_end.py and
# projects/p5_when_averaging_fails/tests/test_p5_end_to_end.py.


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.skipif(importlib.util.find_spec("transformers") is None, reason="needs LeRobot's smolvla extra")
def test_smolvla_notebook_runs_top_to_bottom_in_dry_run_mode(tmp_path: Path) -> None:
    # The per-instruction criterion on a real grade, then section 11's grade of the hand-in on P6's own
    # rubric with the model answer as the reflections (ADR-066).
    project = "p6_language_in_the_loop"
    model_answer = Path(__file__).resolve().parents[1] / "projects" / project / "solution" / "reflections.md"
    # COLAB_RELEASE_TAG: also run the Colab-only zips (the run folder's, then the hand-in's).
    official = {
        "BENCHTOP_OFFICIAL_GRADE": "1",
        "BENCHTOP_REFLECTIONS": str(model_answer),
        "COLAB_RELEASE_TAG": "dry-run",
    }
    _dry_run("p6_smolvla", tmp_path, measure=True, extra_env=official)
    hand_in = tmp_path / "run" / "hand-in" / project
    handed_in = (hand_in / "reflections.md").read_text(encoding="utf-8")
    assert handed_in == model_answer.read_text(encoding="utf-8")
    results = hand_in / "outputs" / "benchtop" / "grade" / project / "results.json"
    graded = json.loads(results.read_text(encoding="utf-8"))
    assert graded["official"] is False, "one dry-run episode per suite is practice, never the official grade"
    suites = {suite["suite_id"]: suite["n"] for suite in graded["policies"][0]["suites"]}
    assert suites == {"nominal": 1, "held_out": 1}
    criteria = graded["grade"]["criteria"]
    reflections = {
        c["criterion"]["reflection"]: c["met"] for c in criteria if c["criterion"].get("reflection")
    }
    assert reflections == {"predictions": True, "architecture": True, "paraphrases": True}
    with zipfile.ZipFile(hand_in.with_suffix(".zip")) as archive:
        names = set(archive.namelist())
    for part in ("rubric.yaml", "reflections.md", "outputs/smolvla/config.json", "outputs/benchtop/grade/"):
        assert any(name.startswith(f"{project}/{part}") for name in names), (part, sorted(names)[:20])
