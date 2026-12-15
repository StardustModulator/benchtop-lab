# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The LeRobot upstream canary's verdict and issue text (S64, ADR-072; `.github/workflows/canary.yml`).

The canary runs Benchtop's LeRobot contract tests twice: against the pinned LeRobot from `uv.lock` (the
baseline), then against LeRobot's `main` branch. Only a failure that the baseline does not share is
upstream's; that one is reported as a GitHub issue. This module turns the step outcomes and pytest's JUnit
XML into:

- `verdict`: one of `VERDICTS`, written to `$GITHUB_OUTPUT` with the failing tests, and a Markdown table to
  `$GITHUB_STEP_SUMMARY`. It exits 1 unless the verdict is `green`, so the run shows red.
- `issue`: the issue's title and body (or the closing comment once `main` passes again), as files for `gh`.

Standard library only: the job that files issues runs it with the runner's `python3` and never installs
or imports LeRobot, so no upstream code runs next to the token that can write issues.

Run `python3 tools/upstream_canary.py --help` for the options.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

Verdict = Literal["green", "baseline-red", "install-broken", "contract-broken", "incomplete"]
VERDICTS: Final[tuple[Verdict, ...]] = (
    "green",
    "baseline-red",
    "install-broken",
    "contract-broken",
    "incomplete",
)
# Verdicts that are LeRobot main's doing, so they open (or update) the canary issue.
UPSTREAM_BREAKS: Final[frozenset[Verdict]] = frozenset({"install-broken", "contract-broken"})

LABEL: Final = "upstream-canary"
TITLE: Final = "Upstream canary: LeRobot main breaks Benchtop Lab's contract tests"
LEROBOT_GIT: Final = "https://github.com/huggingface/lerobot"
# What the canary runs: the compat layer's and the policy plugin's tests, the only code that imports LeRobot
# (ARCHITECTURE §6). Every marker except the ones that need hardware, a GPU, the network or a render job.
TEST_PATHS: Final = ("packages/benchtop-core/tests/compat", "packages/benchtop-core/tests/policies")
MARKERS: Final = "not render and not network and not gpu and not hardware"
MAX_LISTED: Final = 30
MAX_MESSAGE: Final = 200
_SHA: Final = re.compile(r"[0-9a-f]{40}")
# Release, an optional pre-release tag glued to it (`1.0rc1`), then suffixes that each start with a
# separator. Every part is unambiguous, so a non-matching string fails in linear time (an optional
# separator inside a repeated group backtracks exponentially on input the canary job controls).
_VERSION: Final = re.compile(r"[0-9]+(\.[0-9]+)*([A-Za-z][A-Za-z0-9]*)?([.+-][A-Za-z0-9]+)*")
MAX_VERSION: Final = 64
_MORE: Final = re.compile(r"… and ([0-9]+) more \(see the run's log\)")
# The torch pins, read the way the workflow reads them (package metadata, not `uv pip freeze`).
TORCH_PINS: Final = (
    "uv run --no-sync python -c 'from importlib.metadata import version as v; "
    '[print(f"{n}=={v(n)}") for n in ("torch", "torchvision")]\''
)

Outcome = str  # a GitHub Actions step outcome: success, failure, cancelled or skipped


@dataclass(frozen=True)
class Failure:
    """One failing test from the JUnit report.

    Attributes:
        test: The report's dotted class name and test name (`packages.benchtop-core.tests.compat.test_x::
            test_y`): it names the test for a reader; it is not a pytest node id you can pass back.
        message: The first line of the failure or error message, shortened.
    """

    test: str
    message: str


def decide(pinned: Outcome, install: Outcome, main: Outcome) -> Verdict:
    """Classify a canary run from its three step outcomes.

    Args:
        pinned: The contract tests against the pinned LeRobot.
        install: Installing LeRobot `main` over it (skipped when the baseline failed).
        main: The contract tests against LeRobot `main` (skipped when the install failed).

    Returns:
        `baseline-red` when the pinned run fails (our breakage: the nightly and pull-request checks report
        it, so no issue), `install-broken` or `contract-broken` for upstream breakages, `green`, or
        `incomplete` when a step was cancelled or never ran.
    """
    if pinned == "failure":
        return "baseline-red"
    if pinned != "success":
        return "incomplete"
    if install == "failure":
        return "install-broken"
    if install != "success":
        return "incomplete"
    if main == "failure":
        return "contract-broken"
    return "green" if main == "success" else "incomplete"


def _first_line(text: str | None) -> str:
    line = next((part.strip() for part in (text or "").splitlines() if part.strip()), "")
    return line if len(line) <= MAX_MESSAGE else line[: MAX_MESSAGE - 1] + "…"


def read_failures(junit: Path) -> list[Failure]:
    """The failing and erroring tests in a pytest JUnit XML report.

    Empty when the file is missing or unreadable (pytest killed mid-write, say): the verdict still stands as
    `contract-broken` and the issue says "Some contract tests failed".

    Args:
        junit: The `--junitxml` file.

    Returns:
        One entry per failing test, in report order.
    """
    if not junit.is_file():
        return []
    try:
        # Written by a pytest process that ran LeRobot main's code, so not fully trusted; expat's limits on
        # entity expansion bound what a hostile file could do, and nothing from it is executed.
        root = ET.parse(junit).getroot()  # noqa: S314 - see the comment above
    except ET.ParseError:
        return []
    failures: list[Failure] = []
    for case in root.iter("testcase"):
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        if problem is None:
            continue
        test = f"{case.get('classname', '')}::{case.get('name', '')}".strip(":")
        failures.append(Failure(test, _first_line(problem.get("message") or problem.text)))
    return failures


def _fenced(lines: Sequence[str]) -> str:
    # Messages come from upstream exceptions: keep them in a code block (no Markdown, no @-mentions) and make
    # sure none of them can close the fence early.
    safe = [line.replace("```", "'''") for line in lines]
    return "\n".join(["```text", *safe, "```"])


def failure_lines(failures: Sequence[Failure]) -> list[str]:
    """One line per failing test (`test — message`), at most `MAX_LISTED`, then a count of the rest."""
    lines = [f"{f.test} — {f.message}" if f.message else f.test for f in failures[:MAX_LISTED]]
    if len(failures) > MAX_LISTED:
        lines.append(f"… and {len(failures) - MAX_LISTED} more (see the run's log)")
    return lines


def reproduce(sha: str) -> str:
    """The commands that reproduce a canary run on a learner's or maintainer's machine."""
    ref = clean_sha(sha) or "main"
    return "\n".join(
        [
            "```bash",
            "# Hold torch at your locked build (no multi-gigabyte CUDA wheels), then install LeRobot main.",
            TORCH_PINS + " > torch-constraints.txt",
            "uv pip install --constraint torch-constraints.txt "
            f'"lerobot[dataset] @ git+{LEROBOT_GIT}.git@{ref}"',
            "# --no-sync: a plain `uv run` would re-sync and put the pinned LeRobot back.",
            f'MUJOCO_GL=egl uv run --no-sync pytest {" ".join(TEST_PATHS)} -m "{MARKERS}"',
            "uv sync --all-packages --all-groups --extra cpu  # back to the pinned LeRobot",
            "```",
        ]
    )


def clean_sha(sha: str) -> str:
    """The commit if it is a full 40-hex SHA, else empty (job outputs from the canary job are untrusted)."""
    return sha if _SHA.fullmatch(sha) else ""


def clean_version(version: str) -> str:
    """The version if it looks like a PEP 440 version, else empty (it is printed outside a code block)."""
    return version if len(version) <= MAX_VERSION and _VERSION.fullmatch(version) else ""


def _commit(sha: str, version: str) -> str:
    sha, version = clean_sha(sha), clean_version(version)
    where = f"[`{sha[:12]}`]({LEROBOT_GIT}/commit/{sha})" if sha else "an unknown commit"
    return f"{where} (version {version or 'unknown'})"


def failure_count(lines: Sequence[str]) -> int:
    """How many tests failed, from `failure_lines` output (the listed ones plus the "… and N more")."""
    count = 0
    for line in lines:
        more = _MORE.fullmatch(line)
        count += int(more.group(1)) if more else 1
    return count


def issue_body(verdict: Verdict, *, sha: str, version: str, failures: Sequence[str], run_url: str) -> str:
    """The issue body for an upstream breakage, or the comment added to an issue that is already open.

    Args:
        verdict: `install-broken` or `contract-broken`.
        sha: LeRobot `main`'s commit that was tested.
        version: Its package version.
        failures: Lines from `failure_lines` (empty for an install failure).
        run_url: The workflow run, where the full log is.

    Returns:
        GitHub-flavoured Markdown.

    Raises:
        ValueError: If the verdict is not an upstream breakage.
    """
    if verdict not in UPSTREAM_BREAKS:
        raise ValueError(
            f"{verdict!r} is not an upstream breakage; only {sorted(UPSTREAM_BREAKS)} file issues"
        )
    if verdict == "install-broken":
        what = (
            "**LeRobot `main` did not install** over Benchtop Lab's locked environment (with torch held at "
            "the locked CPU build). Its dependencies have probably moved past ours; the run's log shows the "
            "resolver's message."
        )
    else:
        count = failure_count(failures)
        what = (
            f"**{count or 'Some'} contract test{'s' if count != 1 else ''} failed** against LeRobot "
            "`main`. They pass against the pinned LeRobot in the same run, so the change is upstream."
        )
    parts = [
        f"The nightly upstream canary tested LeRobot `main` at {_commit(sha, version)}.",
        "",
        what,
    ]
    if failures:
        parts += ["", _fenced(failures)]
    parts += [
        "",
        f"**Run:** {run_url}",
        "",
        "**Reproduce locally**",
        "",
        reproduce(sha),
        "",
        "**Next step.** Adapt `benchtop_core.compat` (or the `benchtop_core.policies` plugin), the only "
        "code that imports LeRobot (ARCHITECTURE §6), before the next LeRobot release; if the change is a "
        "real design choice, record an ADR. Do not patch around it elsewhere. The canary comments here on "
        "every failing night and closes this issue on the first night `main` passes again.",
    ]
    return "\n".join(parts) + "\n"


def recovery_comment(*, sha: str, version: str, run_url: str) -> str:
    """The comment that closes the canary issue once LeRobot `main` passes again."""
    return (
        f"LeRobot `main` at {_commit(sha, version)} passes Benchtop Lab's contract tests again "
        f"({run_url}). Closing; the canary reopens a new issue if it breaks again.\n"
    )


def summary_table(verdict: Verdict, *, sha: str, version: str, failures: Sequence[Failure]) -> str:
    """The Markdown the verdict step writes to the run's summary page."""
    meaning = {
        "green": "✓ green: LeRobot `main` passes the contract tests.",
        "baseline-red": "✕ the contract tests fail against the **pinned** LeRobot: our breakage, not "
        "upstream's (no issue; the nightly and pull-request checks report it).",
        "install-broken": "✕ LeRobot `main` does not install over the locked environment (on `main`, the "
        "report job files the issue).",
        "contract-broken": f"✕ {len(failures) or 'Some'} contract test(s) fail against LeRobot `main` (on "
        "`main`, the report job files the issue).",
        "incomplete": "• incomplete: a step was cancelled or did not run; no verdict.",
    }[verdict]
    lines = [
        "## LeRobot upstream canary",
        "",
        "| | |",
        "| --- | --- |",
        f"| Verdict | {meaning} |",
        f"| LeRobot `main` | {_commit(sha, version)} |",
        f'| Tests | `{" ".join(TEST_PATHS)}` · `-m "{MARKERS}"` |',
    ]
    if failures:
        lines += ["", _fenced(failure_lines(failures))]
    return "\n".join(lines) + "\n"


def write_outputs(path: Path, values: dict[str, str]) -> None:
    """Append step outputs to a `$GITHUB_OUTPUT` file, multi-line values with a random delimiter."""
    with path.open("a", encoding="utf-8") as stream:
        for key, value in values.items():
            delimiter = f"EOF_{uuid.uuid4().hex}"
            stream.write(f"{key}<<{delimiter}\n{value}\n{delimiter}\n")


def _verdict_command(args: argparse.Namespace) -> int:
    verdict = decide(args.pinned, args.install, args.main)
    failures = read_failures(Path(args.junit)) if verdict == "contract-broken" else []
    outputs = {
        "verdict": verdict,
        "failures": "\n".join(failure_lines(failures)),
        "lerobot-sha": args.lerobot_sha,
        "lerobot-version": args.lerobot_version,
    }
    summary = summary_table(verdict, sha=args.lerobot_sha, version=args.lerobot_version, failures=failures)
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        write_outputs(Path(github_output), outputs)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with Path(step_summary).open("a", encoding="utf-8") as stream:
            stream.write(summary)
    print(summary, end="")
    if args.pull_request and verdict in UPSTREAM_BREAKS:
        # A pull request proves the canary itself; LeRobot main's breakage must not block an unrelated merge.
        print("Pull request run: upstream's breakage is reported above, not failed (main files the issue).")
        return 0
    return 0 if verdict == "green" else 1


def _issue_command(args: argparse.Namespace) -> int:
    verdict: Verdict = args.verdict
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if verdict in UPSTREAM_BREAKS:
        failures = [line for line in args.failures.splitlines() if line.strip()]
        body = issue_body(
            verdict,
            sha=args.lerobot_sha,
            version=args.lerobot_version,
            failures=failures,
            run_url=args.run_url,
        )
        (out / "title.txt").write_text(TITLE + "\n", encoding="utf-8")
        (out / "body.md").write_text(body, encoding="utf-8")
    elif verdict == "green":
        comment = recovery_comment(sha=args.lerobot_sha, version=args.lerobot_version, run_url=args.run_url)
        (out / "recovered.md").write_text(comment, encoding="utf-8")
    print(f"canary verdict {verdict}: wrote {', '.join(sorted(p.name for p in out.iterdir())) or 'nothing'}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 tools/upstream_canary.py",
        description="Verdict and issue text for the LeRobot upstream canary (.github/workflows/canary.yml).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    verdict = commands.add_parser("verdict", help="classify a run; exit 1 unless LeRobot main is green")
    for step in ("pinned", "install", "main"):
        verdict.add_argument(f"--{step}", required=True, help=f"the `{step}` step's outcome")
    verdict.add_argument("--junit", required=True, help="pytest --junitxml report of the run against main")
    verdict.add_argument(
        "--pull-request",
        action="store_true",
        help="exit 0 for an upstream breakage (the run only proves the canary); ours stay red",
    )
    issue = commands.add_parser("issue", help="write the issue title/body or the recovery comment")
    issue.add_argument("--verdict", required=True, choices=VERDICTS)
    issue.add_argument("--failures", default="", help="the verdict step's `failures` output")
    issue.add_argument("--run-url", required=True)
    issue.add_argument("--out", required=True, help="folder for title.txt and body.md, or recovered.md")
    for command in (verdict, issue):
        command.add_argument("--lerobot-sha", default="", help="LeRobot main's tested commit")
        command.add_argument("--lerobot-version", default="", help="its package version")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a subcommand; see `--help`."""
    args = _parser().parse_args(argv)
    if args.command == "verdict":
        return _verdict_command(args)
    return _issue_command(args)


if __name__ == "__main__":
    sys.exit(main())
