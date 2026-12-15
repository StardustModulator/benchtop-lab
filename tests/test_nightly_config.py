# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The nightly matrix, the benchmark job and the LeRobot upstream canary (S64, ADR-072).

General workflow hygiene (pinned actions, timeouts, least privilege) is in test_ci_config.py; this file pins
down what S64 added and the security shape of the one job that can write issues.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

import upstream_canary as uc

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
REPO_GUARD = "github.repository == 'StardustModulator/benchtop-lab'"


def load(path: Path) -> dict[Any, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def triggers(workflow: dict[Any, Any]) -> dict[str, Any]:
    raw = workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare `on` as True
    assert isinstance(raw, dict)
    return raw


@pytest.fixture(scope="module")
def nightly() -> dict[Any, Any]:
    return load(WORKFLOWS / "nightly.yml")


@pytest.fixture(scope="module")
def canary() -> dict[Any, Any]:
    return load(WORKFLOWS / "canary.yml")


def _shards(job: dict[Any, Any]) -> dict[str, str]:
    return {str(s["name"]): " ".join(str(s["args"]).split()) for s in job["strategy"]["matrix"]["shard"]}


def _runs(job: dict[Any, Any]) -> str:
    return "\n".join(str(step.get("run", "")) for step in job["steps"])


def _uses(job: dict[Any, Any]) -> list[str]:
    return [str(step["uses"]) for step in job["steps"] if "uses" in step]


class TestNightly:
    def test_every_job_stays_in_the_main_repository_on_schedule(self, nightly: dict[Any, Any]) -> None:
        for job_id, job in nightly["jobs"].items():
            assert REPO_GUARD in job["if"], f"{job_id}: guard scheduled runs to the main repository"

    def test_the_fast_suite_runs_on_every_platform_and_python(self, nightly: dict[Any, Any]) -> None:
        job = nightly["jobs"]["platform"]
        assert job["strategy"]["fail-fast"] is False
        assert "make test" in _runs(job)
        assert "make test-slow" not in _runs(job), "the slow suite runs in shards, not in one capped job"

    def test_the_linux_slow_suite_uses_cis_shards_on_python_313(self, nightly: dict[Any, Any]) -> None:
        job = nightly["jobs"]["slow"]
        ci = load(WORKFLOWS / "ci.yml")["jobs"]["slow"]
        # Equal shards, so test_ci_config.py's "every test file exactly once" check covers the nightly too.
        assert _shards(job) == _shards(ci)
        assert job["strategy"]["fail-fast"] is False
        assert job["env"] == {"MUJOCO_GL": "egl", "SLOW_ARGS": "${{ matrix.shard.args }}"}
        assert job["timeout-minutes"] == "${{ matrix.shard.timeout }}"
        setup = next(s for s in job["steps"] if "actions/setup" in str(s.get("uses", "")))
        assert setup["with"]["python-version"] == "3.13", "pull requests already run the slow suite on 3.12"
        assert "libegl1" in _runs(job)
        assert job["steps"][-1]["run"] == "make test-slow"

    def test_slow_tests_run_on_linux_only_for_now(self, nightly: dict[Any, Any]) -> None:
        # Restore a macOS slow job once the macOS findings in PROGRESS.md (S64) are fixed.
        slow = [job for job in nightly["jobs"].values() if "make test-slow" in _runs(job)]
        assert [job["runs-on"] for job in slow] == ["ubuntu-latest"]

    def test_the_benchmark_job_renders_and_checks_the_committed_thresholds(
        self, nightly: dict[Any, Any]
    ) -> None:
        job = nightly["jobs"]["benchmark"]
        assert job["env"]["MUJOCO_GL"] == "egl"
        runs = _runs(job)
        assert "libegl1" in runs
        assert "make benchmark" in runs
        assert "set -o pipefail" in runs, "`| tee` must not hide the benchmark's exit status"
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        recipe = re.search(r"^benchmark:.*\n((?:\t.*\n)+)", makefile, flags=re.MULTILINE)
        assert recipe is not None
        assert "--thresholds $(BENCHMARK_THRESHOLDS)" in recipe.group(1)
        default = re.search(r"^BENCHMARK_THRESHOLDS \?= (\S+)$", makefile, flags=re.MULTILINE)
        assert default is not None
        thresholds = json.loads((ROOT / default.group(1)).read_text(encoding="utf-8"))
        assert thresholds["command"] == "make benchmark"

    def test_the_link_check_skips_pages_that_exist_only_in_the_site_build(self) -> None:
        # tools/docs_hooks.py serves projects/<p>/lesson/ at docs/projects/<p>/; lychee sees no file there.
        config = (ROOT / "lychee.toml").read_text(encoding="utf-8")
        (pattern,) = re.findall(r"'(\^file://[^']*docs/projects[^']*)'", config)
        hook_page = (
            "file:///home/runner/work/benchtop-lab/benchtop-lab/docs/projects/p3_first_policy/index.md"
        )
        assert re.search(pattern, hook_page)
        assert not re.search(pattern, "file:///x/docs/projects/index.md"), "the real index page stays checked"
        assert not re.search(pattern, "file:///x/docs/concepts/behaviour-cloning.md")
        lessons = sorted(p.name for p in (ROOT / "projects").glob("p[0-9]*_*") if (p / "lesson").is_dir())
        assert lessons, "no project lessons found"
        for name in lessons:
            assert not (ROOT / "docs" / "projects" / name).exists(), f"docs/projects/{name} is real: check it"
            assert re.search(pattern, f"file:///x/docs/projects/{name}/index.md"), name


class TestCanary:
    def test_runs_nightly_by_hand_and_on_its_own_changes(self, canary: dict[Any, Any]) -> None:
        events = triggers(canary)
        assert {"schedule", "workflow_dispatch", "pull_request"} <= set(events)
        assert set(events["pull_request"]["paths"]) == {
            ".github/workflows/canary.yml",
            "tools/upstream_canary.py",
        }

    def test_the_test_job_holds_no_token_and_no_write_scope(self, canary: dict[Any, Any]) -> None:
        job = canary["jobs"]["canary"]
        assert "permissions" not in job, "inherits `contents: read`"
        assert "github.token" not in yaml.safe_dump(job)
        assert REPO_GUARD in job["if"]

    def test_the_test_job_runs_the_baseline_first_and_always_reaches_a_verdict(
        self, canary: dict[Any, Any]
    ) -> None:
        steps = {step.get("id"): step for step in canary["jobs"]["canary"]["steps"] if "id" in step}
        assert list(steps) == ["pinned", "prepare", "install", "version", "main", "verdict"]
        for step_id in ("pinned", "install", "main"):
            assert steps[step_id]["continue-on-error"] is True, step_id
        # Our own preparation is not upstream's: if it fails, the install is skipped and the run `incomplete`.
        assert "continue-on-error" not in steps["prepare"]
        assert uc.decide("success", "skipped", "skipped") == "incomplete"
        assert steps["prepare"]["if"] == "steps.pinned.outcome == 'success'"
        assert steps["install"]["if"] == "steps.prepare.outcome == 'success'"
        assert steps["main"]["if"] == "steps.install.outcome == 'success'"
        assert steps["verdict"]["if"] == "always()"
        assert "tools/upstream_canary.py verdict" in steps["verdict"]["run"]
        assert steps["verdict"]["env"]["EVENT"] == "${{ github.event_name }}"
        assert 'if [ "$EVENT" = pull_request ]; then flags=(--pull-request); fi' in steps["verdict"]["run"]
        assert "--junitxml" in steps["main"]["run"]
        assert "--junitxml" not in steps["pinned"]["run"]
        # One flaky fetch or one flaky test must not file an issue: the install retries, failures re-run once.
        assert "for attempt in 1 2" in steps["install"]["run"]
        assert "--last-failed --last-failed-no-failures none" in steps["main"]["run"]
        assert "no:cacheprovider" not in steps["main"]["run"], "--last-failed needs the cache"

    def test_lerobot_main_is_installed_at_a_recorded_commit_with_torch_held(
        self, canary: dict[Any, Any]
    ) -> None:
        steps = {step.get("id"): step for step in canary["jobs"]["canary"]["steps"] if "id" in step}
        prepare, install = steps["prepare"]["run"], steps["install"]["run"]
        assert "set -o pipefail" in prepare
        assert 'git ls-remote "$LEROBOT_GIT.git" refs/heads/main' in prepare
        assert 'echo "sha=$sha" >> "$GITHUB_OUTPUT"' in prepare
        # setup-uv exports UV_PYTHON, which points a bare `uv pip` at the interpreter, not the workspace.
        assert "importlib.metadata import version" in prepare
        assert '"torch", "torchvision"' in prepare
        assert "uv pip install --python .venv --constraint" in install
        assert '"lerobot[dataset] @ git+$LEROBOT_GIT.git@$SHA"' in install
        assert steps["install"]["env"]["SHA"] == "${{ steps.prepare.outputs.sha }}"
        assert canary["jobs"]["canary"]["outputs"]["lerobot-sha"] == "${{ steps.prepare.outputs.sha }}"
        assert canary["env"]["LEROBOT_GIT"] == uc.LEROBOT_GIT
        assert canary["env"]["UV_NO_SYNC"] == "1", "a re-sync would put the locked LeRobot back mid-run"

    def test_the_selection_matches_the_tool(self, canary: dict[Any, Any]) -> None:
        assert canary["env"]["CANARY_TESTS"].split() == list(uc.TEST_PATHS)
        assert canary["env"]["CANARY_MARKERS"] == uc.MARKERS

    def test_only_the_report_job_writes_and_only_issues(self, canary: dict[Any, Any]) -> None:
        report = canary["jobs"]["report"]
        assert report["permissions"] == {"contents": "read", "issues": "write"}
        assert report["needs"] == "canary"

    def test_issues_are_filed_only_from_main_on_the_schedule_or_by_hand(self, canary: dict[Any, Any]) -> None:
        condition = " ".join(canary["jobs"]["report"]["if"].split())
        assert condition.startswith("always() && ")
        assert REPO_GUARD in condition
        assert "github.ref == 'refs/heads/main'" in condition
        assert "(github.event_name == 'schedule' || github.event_name == 'workflow_dispatch')" in condition
        assert "pull_request" not in condition
        listed = re.search(r"fromJSON\('(\[.*?\])'\)", condition)
        assert listed is not None
        # Upstream breakages open or update the issue; green closes it; nothing else reaches the job.
        assert set(json.loads(listed.group(1))) == uc.UPSTREAM_BREAKS | {"green"}

    def test_the_report_job_never_installs_or_runs_the_workspace(self, canary: dict[Any, Any]) -> None:
        report = canary["jobs"]["report"]
        assert _uses(report) == [next(u for u in _uses(report) if u.startswith("actions/checkout@"))]
        runs = _runs(report)
        assert "uv " not in runs
        assert "pip" not in runs
        assert "python3 tools/upstream_canary.py issue" in runs

    def test_the_token_reaches_only_the_gh_step(self, canary: dict[Any, Any]) -> None:
        steps = canary["jobs"]["report"]["steps"]
        with_token = [s for s in steps if "github.token" in yaml.safe_dump(s)]
        assert len(with_token) == 1
        assert with_token[0]["env"]["GH_TOKEN"] == "${{ github.token }}"  # noqa: S105 - an expression
        assert "python" not in with_token[0]["run"]

    def test_the_gh_step_dedupes_on_the_label_and_closes_on_recovery(self, canary: dict[Any, Any]) -> None:
        run = _runs(canary["jobs"]["report"])
        assert f"gh issue list --label {uc.LABEL} --author app/github-actions --state open" in run
        # A breakage already reported for this LeRobot commit is not commented again every night.
        assert 'grep -qF -- "$SHA"' in run
        assert "^[0-9a-f]{40}$" in run
        assert 'gh issue comment "$open" --body-file "$out/body.md"' in run
        assert f"gh label create {uc.LABEL} --force" in run
        assert f'--label {uc.LABEL} --body-file "$out/body.md"' in run
        assert 'gh issue close "$open"' in run
        assert "recovered.md" in run
