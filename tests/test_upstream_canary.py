# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The LeRobot upstream canary's verdict and issue text (tools/upstream_canary.py, S64, ADR-072)."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

import upstream_canary as uc

ROOT = Path(__file__).resolve().parents[1]
SHA = "0123456789abcdef0123456789abcdef01234567"
RUN = "https://github.com/StardustModulator/benchtop-lab/actions/runs/1"

JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" errors="1" failures="2" tests="4">
  <testcase classname="tests.compat.test_compat_datasets" name="test_open_dataset_reads_frames" time="1.0">
    <failure message="AttributeError: 'LeRobotDataset' has no attribute 'meta'&#10;second line">tb</failure>
  </testcase>
  <testcase classname="tests.compat.test_compat_policies" name="test_load_policy[act]" time="2.0"/>
  <testcase classname="tests.compat.test_lerobot_contract" name="test_eval_runs" time="3.0">
    <error message="">ImportError: cannot import name 'make_env'
more</error>
  </testcase>
  <testcase classname="tests.compat.test_recorder" name="test_skipped" time="0.0">
    <skipped message="no EGL"/>
  </testcase>
</testsuite></testsuites>
"""


@pytest.mark.parametrize(
    ("pinned", "install", "main", "verdict"),
    [
        ("success", "success", "success", "green"),
        ("success", "success", "failure", "contract-broken"),
        ("success", "failure", "skipped", "install-broken"),
        # Our own tests fail on the pinned LeRobot: never blamed on upstream, whatever main does.
        ("failure", "skipped", "skipped", "baseline-red"),
        ("failure", "success", "failure", "baseline-red"),
        ("cancelled", "skipped", "skipped", "incomplete"),
        ("success", "cancelled", "skipped", "incomplete"),
        ("success", "success", "cancelled", "incomplete"),
        ("success", "success", "skipped", "incomplete"),
        ("", "", "", "incomplete"),
    ],
)
def test_only_a_failure_the_baseline_does_not_share_is_upstreams(
    pinned: str, install: str, main: str, verdict: uc.Verdict
) -> None:
    assert uc.decide(pinned, install, main) == verdict


def test_issues_are_filed_only_for_upstream_breakages() -> None:
    assert {"install-broken", "contract-broken"} == uc.UPSTREAM_BREAKS
    assert set(uc.VERDICTS) >= uc.UPSTREAM_BREAKS | {"green", "baseline-red", "incomplete"}
    for verdict in set(uc.VERDICTS) - uc.UPSTREAM_BREAKS:
        with pytest.raises(ValueError, match="not an upstream breakage"):
            uc.issue_body(verdict, sha=SHA, version="0.8.0", failures=[], run_url=RUN)


def test_failures_come_from_the_junit_report(tmp_path: Path) -> None:
    junit = tmp_path / "canary.xml"
    junit.write_text(JUNIT, encoding="utf-8")
    assert uc.read_failures(junit) == [
        uc.Failure(
            "tests.compat.test_compat_datasets::test_open_dataset_reads_frames",
            "AttributeError: 'LeRobotDataset' has no attribute 'meta'",
        ),
        # An empty message attribute falls back to the first line of the element's text.
        uc.Failure(
            "tests.compat.test_lerobot_contract::test_eval_runs", "ImportError: cannot import name 'make_env'"
        ),
    ]


def test_a_missing_report_has_no_failures(tmp_path: Path) -> None:
    assert uc.read_failures(tmp_path / "absent.xml") == []


def test_long_lists_and_messages_are_cut_to_fit_an_issue() -> None:
    failures = [uc.Failure(f"m::t{i}", "x" * 500) for i in range(uc.MAX_LISTED + 5)]
    lines = uc.failure_lines(failures)
    assert len(lines) == uc.MAX_LISTED + 1
    assert lines[-1] == "… and 5 more (see the run's log)"
    assert len(uc._first_line("y" * 500)) == uc.MAX_MESSAGE
    assert uc.failure_lines([uc.Failure("m::t", "")]) == ["m::t"]


def test_the_issue_says_what_broke_where_and_how_to_reproduce() -> None:
    lines = ["m::test_a — AttributeError: x", "m::test_b — ImportError: y"]
    body = uc.issue_body("contract-broken", sha=SHA, version="0.8.0.dev0", failures=lines, run_url=RUN)
    assert "2 contract tests failed" in body
    assert f"[`{SHA[:12]}`](https://github.com/huggingface/lerobot/commit/{SHA}) (version 0.8.0.dev0)" in body
    assert "pass against the pinned LeRobot in the same run" in body
    assert "```text\nm::test_a — AttributeError: x\nm::test_b — ImportError: y\n```" in body
    assert f"**Run:** {RUN}" in body
    assert f'"lerobot[dataset] @ git+https://github.com/huggingface/lerobot.git@{SHA}"' in body
    assert "uv pip install --constraint torch-constraints.txt" in body  # no CUDA wheels on a laptop
    assert "uv run --no-sync pytest" in body  # a plain `uv run` would put the pinned LeRobot back
    assert "uv run --no-sync python -c" in body
    assert "uv sync --all-packages --all-groups --extra cpu" in body
    assert "benchtop_core.compat" in body
    assert "closes this issue" in body


def test_one_failure_reads_in_the_singular_and_the_overflow_line_is_not_counted() -> None:
    body = uc.issue_body("contract-broken", sha=SHA, version="", failures=["m::t — boom"], run_url=RUN)
    assert "**1 contract test failed**" in body
    assert "(version unknown)" in body
    many = [f"m::t{i}" for i in range(uc.MAX_LISTED)] + ["… and 3 more (see the run's log)"]
    assert f"**{uc.MAX_LISTED + 3} contract tests failed**" in uc.issue_body(
        "contract-broken", sha=SHA, version="", failures=many, run_url=RUN
    )


def test_an_install_failure_points_at_the_resolver_log() -> None:
    body = uc.issue_body("install-broken", sha="", version="", failures=[], run_url=RUN)
    assert "did not install" in body
    assert "an unknown commit" in body
    assert "```text" not in body
    assert "git+https://github.com/huggingface/lerobot.git@main" in body


def test_upstream_text_cannot_escape_its_code_block_or_mention_anyone() -> None:
    hostile = ["m::t — ```\n@octocat <script>"]
    body = uc.issue_body("contract-broken", sha=SHA, version="1", failures=hostile, run_url=RUN)
    block = body[body.index("```text") : body.index("```", body.index("```text") + 7) + 3]
    assert "@octocat" in block  # inside the fence, so GitHub renders it as text and notifies no one
    assert block.count("```") == 2


def test_the_reproduce_commands_run_what_the_workflow_runs() -> None:
    workflow = (ROOT / ".github" / "workflows" / "canary.yml").read_text(encoding="utf-8")
    assert f"CANARY_TESTS: {' '.join(uc.TEST_PATHS)}" in workflow
    assert f'CANARY_MARKERS: "{uc.MARKERS}"' in workflow
    for path in uc.TEST_PATHS:
        assert (ROOT / path).is_dir()
    assert "lerobot[dataset]" in (ROOT / "packages" / "benchtop-core" / "pyproject.toml").read_text("utf-8")


def test_outputs_survive_multiline_values(tmp_path: Path) -> None:
    out = tmp_path / "github_output"
    uc.write_outputs(out, {"verdict": "contract-broken", "failures": "a\nb"})
    text = out.read_text(encoding="utf-8")
    found = re.findall(r"^([\w-]+)<<(EOF_\w+)\n(.*?)\n\2$", text, flags=re.MULTILINE | re.DOTALL)
    parsed = {key: value for key, _, value in found}
    assert parsed == {"verdict": "contract-broken", "failures": "a\nb"}


def _junit(tmp_path: Path) -> Path:
    junit = tmp_path / "canary.xml"
    junit.write_text(JUNIT, encoding="utf-8")
    return junit


def test_verdict_command_writes_outputs_and_summary_and_fails_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    args = ["verdict", "--pinned", "success", "--install", "success", "--main", "failure"]
    args += ["--junit", str(_junit(tmp_path)), "--lerobot-sha", SHA, "--lerobot-version", "0.8.0"]
    assert uc.main(args) == 1
    outputs = (tmp_path / "out").read_text(encoding="utf-8")
    assert "verdict<<" in outputs
    assert "\ncontract-broken\n" in outputs
    assert "test_open_dataset_reads_frames — AttributeError" in outputs
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "## LeRobot upstream canary" in summary
    expected = "✕ 2 contract test(s) fail against LeRobot `main` (on `main`, the report job files the issue)."
    assert expected in " ".join(summary.split())
    assert summary in capsys.readouterr().out


@pytest.mark.parametrize(
    "case",
    [
        ("success", "success", 0, "✓ green"),
        ("failure", "skipped", 1, "our breakage, not upstream's"),
    ],
)
def test_verdict_command_without_github_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: tuple[str, str, int, str],
) -> None:
    pinned, main, status, words = case
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    install = "success" if pinned == "success" else "skipped"
    args = [
        "verdict",
        "--pinned",
        pinned,
        "--install",
        install,
        "--main",
        main,
        "--junit",
        str(_junit(tmp_path)),
    ]
    assert uc.main(args) == status
    printed = capsys.readouterr().out
    assert words in printed
    assert "```text" not in printed  # the report's failures are only read for a contract break


def test_issue_command_writes_the_title_and_body(tmp_path: Path) -> None:
    args = ["issue", "--verdict", "contract-broken", "--failures", "m::t — boom\n\n", "--run-url", RUN]
    args += ["--out", str(tmp_path / "issue"), "--lerobot-sha", SHA]
    assert uc.main(args) == 0
    assert (tmp_path / "issue" / "title.txt").read_text(encoding="utf-8") == uc.TITLE + "\n"
    assert "**1 contract test failed**" in (tmp_path / "issue" / "body.md").read_text(encoding="utf-8")


def test_issue_command_writes_the_recovery_comment_when_green(tmp_path: Path) -> None:
    args = [
        "issue",
        "--verdict",
        "green",
        "--run-url",
        RUN,
        "--out",
        str(tmp_path / "issue"),
        "--lerobot-sha",
        SHA,
    ]
    assert uc.main(args) == 0
    assert sorted(p.name for p in (tmp_path / "issue").iterdir()) == ["recovered.md"]
    comment = (tmp_path / "issue" / "recovered.md").read_text(encoding="utf-8")
    assert "passes Benchtop Lab's contract tests again" in comment
    assert RUN in comment


@pytest.mark.parametrize("verdict", ["baseline-red", "incomplete"])
def test_issue_command_writes_nothing_for_other_verdicts(
    tmp_path: Path, verdict: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert uc.main(["issue", "--verdict", verdict, "--run-url", RUN, "--out", str(tmp_path / "i")]) == 0
    assert list((tmp_path / "i").iterdir()) == []
    assert "wrote nothing" in capsys.readouterr().out


def test_unknown_verdicts_are_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        uc.main(["issue", "--verdict", "broken", "--run-url", RUN, "--out", "x"])
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_a_half_written_report_still_reads_as_a_contract_break(tmp_path: Path) -> None:
    junit = tmp_path / "canary.xml"
    junit.write_text(JUNIT[: len(JUNIT) // 2], encoding="utf-8")  # pytest killed mid-write
    assert uc.read_failures(junit) == []
    body = uc.issue_body("contract-broken", sha=SHA, version="", failures=[], run_url=RUN)
    assert "**Some contract tests failed**" in body


def test_a_hostile_version_fails_validation_quickly() -> None:
    # Regression (S64 review): `[.+-]?` inside a repeated group backtracked exponentially, ~1 s at 26 chars.
    start = time.perf_counter()
    for n in range(20, 64):
        assert uc.clean_version("1" + "a" * n + "!") == ""
        assert uc.clean_version("1.0" + ".a1" * (n // 3) + "!") == ""
    assert time.perf_counter() - start < 0.5


@pytest.mark.parametrize(
    ("version", "kept"),
    [
        ("0.8.0", True),
        ("0.8.0.dev0", True),
        ("0.7.2+git.8912ef5", True),
        ("1.0rc1", True),
        ("@octocat", False),
        ("0.8 [click](https://x.test)", False),
        ("1.0rc1.post2+local.7", True),
        ("1" * 65, False),
        ("", False),
    ],
)
def test_versions_from_the_canary_job_are_validated(version: str, kept: bool) -> None:
    # Job outputs come from a job that ran LeRobot main's code; the version is printed outside a code block.
    assert uc.clean_version(version) == (version if kept else "")
    body = uc.issue_body("install-broken", sha=SHA, version=version, failures=[], run_url=RUN)
    assert (f"(version {version})" in body) is kept
    assert "@octocat" not in body


@pytest.mark.parametrize("sha", ["", "main", SHA[:12], SHA.upper(), SHA + "0", "x" * 40, f"{SHA[:39]})"])
def test_anything_but_a_full_commit_sha_is_dropped(sha: str) -> None:
    assert uc.clean_sha(sha) == ""
    body = uc.issue_body("install-broken", sha=sha, version="", failures=[], run_url=RUN)
    assert "an unknown commit" in body
    assert "lerobot.git@main" in body


def test_the_count_includes_the_tests_beyond_the_listed_ones() -> None:
    assert uc.failure_count([]) == 0
    assert uc.failure_count(["a", "b"]) == 2
    assert uc.failure_count(["a", "… and 12 more (see the run's log)"]) == 13
    assert uc.failure_count(["… and 12 more of something else"]) == 1


@pytest.mark.parametrize(
    ("outcomes", "status"),
    [
        (("success", "success", "failure"), 0),  # upstream: reported, not red, on a pull request
        (("success", "failure", "skipped"), 0),
        (("failure", "skipped", "skipped"), 1),  # ours: still red
        (("success", "skipped", "skipped"), 1),
        (("success", "success", "success"), 0),
    ],
)
def test_a_pull_request_is_red_only_for_our_own_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcomes: tuple[str, str, str], status: int
) -> None:
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    pinned, install, main = outcomes
    args = ["verdict", "--pinned", pinned, "--install", install, "--main", main]
    args += ["--junit", str(_junit(tmp_path)), "--pull-request"]
    assert uc.main(args) == status


def test_the_summary_says_some_when_the_failures_could_not_be_read() -> None:
    # A contract-broken run whose JUnit file is missing must not claim "0 contract test(s) fail".
    summary = uc.summary_table("contract-broken", sha=SHA, version="0.8.0", failures=[])
    assert "Some contract test(s) fail" in summary
    assert "0 contract test(s)" not in summary


def test_the_issue_body_carries_the_full_commit_the_report_job_dedupes_on() -> None:
    # canary.yml skips the nightly comment when the open issue already names this LeRobot commit in full.
    body = uc.issue_body("contract-broken", sha=SHA, version="0.8.0", failures=[], run_url=RUN)
    assert SHA in body
