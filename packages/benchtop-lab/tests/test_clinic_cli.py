# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop clinic list` and `benchtop clinic generate`."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from benchtop_lab.cli import app
from benchtop_lab.clinic import CASE_FILE, FAULTS, CaseFile, assign

SEED = 7


def _run(*args: str) -> tuple[int, str, str]:
    result = CliRunner().invoke(app, ["clinic", *args])
    return result.exit_code, result.stdout, result.stderr


@pytest.fixture(autouse=True)
def _plain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "120")


def test_the_cli_lists_clinic() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "clinic" in result.stdout


def test_list_shows_the_nine_diagnoses_in_order_without_colour() -> None:
    code, out, _ = _run("list")
    assert code == 0
    assert "\x1b[" not in out
    positions = [out.index(f"{fault.number}  {fault.id}") for fault in FAULTS.values()]
    assert positions == sorted(positions)
    assert "benchtop clinic generate --seed N --out cases" in out


def test_generate_writes_the_asked_case_and_names_no_fault(tmp_path: Path) -> None:
    code, out, err = _run(
        "generate", "--seed", str(SEED), "--out", str(tmp_path), "--episodes", "10", "--case", "case-5"
    )
    assert code == 0, err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["case-5"]
    stored = CaseFile.model_validate_json((tmp_path / "case-5" / CASE_FILE).read_text(encoding="utf-8"))
    assert stored.seed == SEED
    assert stored.episodes == 10
    assert "\x1b[" not in out
    assert "case-5" in out
    assert "10  none" in out
    assert f"Next: read {tmp_path / 'case-5' / 'BRIEF.md'}" in out
    secret = assign(SEED)[4].fault
    assert secret.id not in out.lower()
    assert all(fault.id not in out.lower() for fault in FAULTS.values())


def test_generate_refuses_a_case_that_does_not_exist(tmp_path: Path) -> None:
    code, _, err = _run("generate", "--seed", "1", "--out", str(tmp_path), "--case", "case-9")
    assert code == 2
    assert "There is no case-9." in err
    assert "case-1 to case-6" in err
    assert not any(tmp_path.iterdir())


def test_generate_never_overwrites_a_case(tmp_path: Path) -> None:
    (tmp_path / "case-1").mkdir()
    (tmp_path / "case-1" / "notes.txt").write_text("mine", encoding="utf-8")
    code, _, err = _run(
        "generate", "--seed", "1", "--out", str(tmp_path), "--episodes", "10", "--case", "case-1"
    )
    assert code == 2
    assert "already exists and is not empty" in err
    assert "Next: choose another --out folder" in err
    assert (tmp_path / "case-1" / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_generate_clean_variants_says_what_they_are_for(tmp_path: Path) -> None:
    code, out, err = _run(
        "generate", "--seed", "1", "--out", str(tmp_path), "--episodes", "10", "--case", "case-2", "--clean"
    )
    assert code == 0, err
    assert "Clean variants: train on each exactly as on its case" in out
    stored = CaseFile.model_validate_json((tmp_path / "case-2-clean" / CASE_FILE).read_text(encoding="utf-8"))
    assert stored.variant == "clean"


@pytest.mark.parametrize(
    "args",
    [
        ("generate", "--out", "x"),  # no seed
        ("generate", "--seed", "1"),  # no folder
        ("generate", "--seed", "-1", "--out", "x"),
        ("generate", "--seed", "1", "--out", "x", "--episodes", "9"),
    ],
)
def test_generate_refuses_bad_options(
    args: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    code, _, _ = _run(*args)
    assert code == 2
    assert not (tmp_path / "x").exists()


def test_clean_variants_are_for_instructors_and_hidden_from_help() -> None:
    result = CliRunner().invoke(app, ["clinic", "generate", "--help"])
    assert result.exit_code == 0
    assert "--clean" not in result.stdout


def test_a_failed_case_lists_what_was_written_and_how_to_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchtop_core.errors import BenchtopError
    from benchtop_lab.clinic import build

    real = build.build_case

    def flaky(case: object, episodes: int, *, clean: bool = False) -> object:
        if getattr(case, "label", "") == "case-2":
            raise BenchtopError("The expert gave up.", cause="a test.", fix="retry.")
        return real(case, episodes, clean=clean)  # type: ignore[arg-type]

    monkeypatch.setattr(build, "build_case", flaky)
    code, out, err = _run(
        "generate",
        "--seed",
        "3",
        "--out",
        str(tmp_path),
        "--episodes",
        "10",
        "--case",
        "case-1,case-2,case-3",
    )
    assert code == 2
    assert "case-1" in out
    assert "The expert gave up." in err
    assert "Then finish with: --case case-2 --case case-3" in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["case-1"]


def test_a_seed_beyond_64_bits_is_refused_by_the_option(tmp_path: Path) -> None:
    code, _, _ = _run("generate", "--seed", str(2**63), "--out", str(tmp_path))
    assert code == 2


def test_sheet_writes_an_empty_sheet_and_never_overwrites_without_force(tmp_path: Path) -> None:
    from benchtop_lab.clinic.diagnosis import load_sheet, template

    out = tmp_path / "outputs" / "diagnoses.yaml"
    code, stdout, _ = _run("sheet", "--seed", str(SEED), "--out", str(out))
    assert code == 0
    assert "six cases, seed 7" in stdout
    assert "benchtop grade ." in stdout
    assert out.read_text(encoding="utf-8") == template(SEED)
    assert load_sheet(out).seed == SEED
    out.write_text("my answers", encoding="utf-8")
    code, _, stderr = _run("sheet", "--seed", str(SEED), "--out", str(out))
    assert code == 2
    assert "already exists" in stderr
    assert "--force" in stderr
    assert out.read_text(encoding="utf-8") == "my answers"
    code, stdout, _ = _run("sheet", "--seed", str(SEED), "--out", str(out), "--vision", "--force")
    assert code == 0
    assert "--vision" in stdout
    assert load_sheet(out).vision


def test_sheet_reports_a_path_it_cannot_write(tmp_path: Path) -> None:
    blocker = tmp_path / "outputs"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    code, _, stderr = _run("sheet", "--seed", str(SEED), "--out", str(blocker / "diagnoses.yaml"))
    assert code == 2
    assert "Could not write" in stderr
    assert "Next:" in stderr


def test_sheet_refuses_a_negative_seed(tmp_path: Path) -> None:
    code, _, _ = _run("sheet", "--seed", "-1", "--out", str(tmp_path / "d.yaml"))
    assert code == 2
    assert not (tmp_path / "d.yaml").exists()
