# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop doctor` end to end through the CLI, with the machine faked: table, fixes, verdict, `--json`.

The acceptance criteria (MILESTONES.md S03): a clear pass/warn/fail table with a fix per failure, and an exit
code that reflects the required checks only.
"""

import io
import json
import re
from collections.abc import Callable
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from benchtop_core.compat import HubLogin, hub_login
from benchtop_lab import doctor
from benchtop_lab.cli import app
from benchtop_lab.console import make_console
from benchtop_lab.doctor import report as report_module
from benchtop_lab.doctor.checks import DoctorReport, RenderOutcome, Status
from benchtop_lab.doctor.report import print_report, verdict
from benchtop_lab.doctor.runner import Probes, run_checks

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SENTINEL = "doctor-test-sentinel-value-0123456789"
CHECK_COUNT = 11
runner = CliRunner()
ProbeFactory = Callable[..., Probes]  # the `healthy` fixture from conftest.py


@pytest.fixture
def use_report(monkeypatch: pytest.MonkeyPatch, healthy: ProbeFactory) -> Callable[..., DoctorReport]:
    """`use_report(**overrides)` makes `benchtop doctor` see a healthy machine with some probes replaced."""

    def use(**overrides: Any) -> DoctorReport:
        report = run_checks(healthy(**overrides))
        monkeypatch.setattr(doctor, "run_checks", lambda: report)
        return report

    return use


UseReport = Callable[..., DoctorReport]


def doctor_output(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, ["doctor", *args])
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    return result.exit_code, result.output


def failed_render(_backend: str | None, _fallback: bool) -> RenderOutcome:
    return RenderOutcome(ok=False, detail="RuntimeError: cannot initialize GLFW")


# --- the table


def test_ready_machine_exits_zero_with_a_table_and_verdict(use_report: UseReport) -> None:
    report = use_report()
    code, out = doctor_output()
    assert code == 0
    assert "Benchtop Lab doctor" in out
    for header in ("Status", "Check", "Result"):
        assert header in out
    for result in report.results:
        assert result.title in out
    assert out.count("✓ pass") == CHECK_COUNT
    assert "How to fix" not in out
    assert out.rstrip().endswith("✓ Ready: 11 passed.")


def test_required_failure_exits_one_and_shows_its_fix(use_report: UseReport) -> None:
    use_report(render=failed_render, which=lambda _name: None)
    code, out = doctor_output()
    assert code == 1
    assert "✕ fail" in out
    assert "▲ warn" in out
    assert "How to fix" in out
    assert "✕ Offscreen rendering (required)" in out
    assert "▲ ffmpeg (recommended)" in out
    assert "sudo apt-get install -y libegl1" in out  # the fix, unwrapped so it can be copied
    assert "sudo apt-get install -y ffmpeg" in out
    assert "✕ Not ready: 1 required check failed. Apply the fixes above, then run: benchtop doctor" in out


def test_every_failure_and_warning_gets_a_fix_line(use_report: UseReport) -> None:
    report = use_report(
        python_version=lambda: (3, 11, 2),
        ram_gib=lambda: 4.0,
        cpu_count=lambda: 2,
        disk_free_gib=lambda _path: 1.0,
        render=failed_render,
    )
    _, out = doctor_output()
    problems = [result for result in report.results if result.status in {Status.FAIL, Status.WARN}]
    assert len(problems) == 5
    for result in problems:
        assert result.fix is not None
        assert result.fix in out
    assert "Not ready: 3 required checks failed." in out


def test_warnings_alone_keep_exit_code_zero(use_report: UseReport) -> None:
    use_report(ram_gib=lambda: 4.0, system=lambda: "Windows")
    code, out = doctor_output()
    assert code == 0
    assert "✓ Ready: 9 passed, 2 warnings." in out
    assert "(recommended)" in out
    assert "(required)" not in out


def test_skipped_optional_check_is_counted_but_not_listed_as_a_fix(use_report: UseReport) -> None:
    use_report(hub_login=lambda: HubLogin(logged_in=False))
    code, out = doctor_output()
    assert code == 0
    assert "• skip" in out
    assert "How to fix" not in out
    assert out.rstrip().endswith("✓ Ready: 10 passed, 1 skipped.")


# --- colour and terminals


def test_no_color_output_has_no_ansi_codes(use_report: UseReport, monkeypatch: pytest.MonkeyPatch) -> None:
    use_report(render=failed_render)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("FORCE_COLOR", "1")
    _, out = doctor_output()
    assert not ANSI.search(out)
    assert "✕ fail" in out


def test_forced_colour_styles_the_status_but_keeps_glyph_and_word(
    use_report: UseReport, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_report(render=failed_render)
    monkeypatch.setenv("FORCE_COLOR", "1")
    code, out = doctor_output()
    assert code == 1
    assert ANSI.search(out)
    plain = ANSI.sub("", out)
    assert "✕ fail" in plain
    assert "✓ pass" in plain


# --- --json


def test_json_output_is_the_report(use_report: UseReport, monkeypatch: pytest.MonkeyPatch) -> None:
    report = use_report(render=failed_render)
    monkeypatch.setenv("FORCE_COLOR", "1")
    code, out = doctor_output("--json")
    assert code == 1
    assert not ANSI.search(out)
    assert DoctorReport.model_validate_json(out) == report
    data = json.loads(out)
    assert data["ok"] is False
    assert len(data["results"]) == CHECK_COUNT
    assert {"status", "required", "summary", "fix"} <= set(data["results"][0])
    assert "fingerprint" in data


def test_json_output_for_a_ready_machine_exits_zero(use_report: UseReport) -> None:
    use_report()
    code, out = doctor_output("--json")
    assert code == 0
    assert json.loads(out)["ok"] is True


# --- secrets


@pytest.mark.parametrize("args", [(), ("--json",)])
def test_the_hugging_face_token_is_never_printed(
    use_report: UseReport, monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...]
) -> None:
    monkeypatch.setenv("HF_TOKEN", SENTINEL)
    use_report(hub_login=hub_login)  # the real probe, reading the token from the environment
    code, out = doctor_output(*args)
    assert code == 0
    assert SENTINEL not in out
    assert "token found (not shown)" in out


# --- help and the verdict sentence


def test_doctor_help_explains_json_and_the_exit_status() -> None:
    result = runner.invoke(app, ["doctor", "--help"])
    assert result.exit_code == 0
    assert "--json" in result.output
    assert "Exits with status 1 when a required check fails" in " ".join(result.output.split())


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, "Ready: 11 passed."),
        ({"ram_gib": lambda: 4.0}, "Ready: 10 passed, 1 warning."),
        ({"ram_gib": lambda: 4.0, "cpu_count": lambda: 1}, "Ready: 9 passed, 2 warnings."),
        (
            {"python_version": lambda: (3, 10, 0)},
            "Not ready: 1 required check failed. Apply the fixes above, then run: benchtop doctor",
        ),
    ],
)
def test_verdict(healthy: ProbeFactory, overrides: dict[str, Any], expected: str) -> None:
    assert verdict(run_checks(healthy(**overrides))) == expected


def test_verdict_counts_optional_failures_separately(healthy: ProbeFactory) -> None:
    report = run_checks(healthy(which=lambda _name: None))
    results = tuple(
        result.model_copy(update={"status": Status.FAIL}) if result.id == "ffmpeg" else result
        for result in report.results
    )
    assert verdict(report.model_copy(update={"results": results})) == "Ready: 10 passed, 1 optional failed."


# --- narrow terminals and streams that cannot encode Unicode


def ascii_console() -> tuple[io.BytesIO, Console]:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="ascii", write_through=True)
    return raw, make_console(file=stream, env={})


def test_ascii_stream_gets_ascii_glyphs_and_does_not_crash(healthy: ProbeFactory) -> None:
    raw, console = ascii_console()
    report = run_checks(healthy(render=failed_render, ram_gib=lambda: 4.0))
    print_report(report, console)
    out = raw.getvalue().decode("ascii")
    assert "x fail" in out
    assert "! warn" in out
    assert "+ pass" in out
    assert "64x64" not in out  # the failing render has no size; the passing text is checked below
    assert "x Not ready: 1 required check failed." in out


def test_ascii_stream_transliterates_the_render_summary(healthy: ProbeFactory) -> None:
    raw, console = ascii_console()
    print_report(run_checks(healthy()), console)
    assert "64x64 test" in raw.getvalue().decode("ascii")


def test_ascii_stdout_gets_escaped_json(use_report: UseReport, monkeypatch: pytest.MonkeyPatch) -> None:
    report = use_report()
    monkeypatch.setattr(report_module, "is_unicode", lambda _console: False)
    code, out = doctor_output("--json")
    assert code == 0
    assert out.isascii()
    assert "\\u00d7" in out
    assert DoctorReport.model_validate_json(out) == report


def test_narrow_terminal_gets_one_block_per_check(
    use_report: UseReport, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = use_report(render=failed_render)
    monkeypatch.setenv("COLUMNS", "40")
    _, out = doctor_output()
    assert "Result" not in out  # no table header
    for result in report.results:
        assert result.title in out
    assert "✕ fail  Offscreen rendering" in out
    blocks = out.split("How to fix")[0]  # fixes and the verdict stay unwrapped so commands copy cleanly
    assert max(len(line.rstrip()) for line in blocks.splitlines()) <= 40


def test_wide_terminal_gets_the_table(use_report: UseReport, monkeypatch: pytest.MonkeyPatch) -> None:
    use_report()
    monkeypatch.setenv("COLUMNS", "100")
    _, out = doctor_output()
    assert "Result" in out
