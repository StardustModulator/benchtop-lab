# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""S30 cross-check: `benchtop grade` and `lerobot-eval` agree on the same checkpoint and seeds (slow).

One real LeRobot ACT checkpoint is graded twice: by `benchtop grade` on a two-suite rubric, and by
`lerobot-eval` on the task's EnvHub export, with the same start seed, episode count, region, cameras and
image size. The two must agree on every episode's success (not only on the totals), on the success count and
on the 95% Wilson interval (PLAN §7.2, ARCHITECTURE §4).

The checkpoint holds one joint pose: the pose the scripted expert ends in on one validation seed. Holding it
succeeds exactly on the seeds whose target that pose reaches, so the policy is deterministic and its
success pattern is mixed (on MuJoCo 4.0.1, 2 of the 8 `in_distribution` episodes, the 3rd and the 7th).
The `extrapolation` suite runs the first 3 of the same seeds in the outer region, where the pose reaches
nothing: if either side ignored the region, the pose's own seed would succeed there and the check would fail.

lerobot-eval runs contiguous seeds from `--seed`, so the suites use the `val` split (contiguous from
`VAL_START`); exam seeds are salted per task and cannot be reproduced with one start seed. lerobot-eval
films every evaluation, so both sides render the front camera at 16x16 (the checkpoint ignores it); the
three runs are started together because offscreen rendering dominates their time.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from benchtop_test_process import kill_group
from benchtop_tiny_policies import save_holding_act

from benchtop_grade.models import Results, SuiteResult
from benchtop_sim import BenchtopEnv, EnvConfig, make_expert
from benchtop_sim.envhub import export
from benchtop_sim.splits import VAL_START
from benchtop_sim.tasks import make_task

if TYPE_CHECKING:
    from collections.abc import Iterable

pytestmark = pytest.mark.slow

TASK = "reach"
POSE_SEED = VAL_START + 2
"""The validation seed whose expert end pose the checkpoint holds (the 3rd episode of each suite)."""
EPISODES = {"in_distribution": 8, "extrapolation": 3}
"""Episodes per suite; the suite id is also its region."""
IMAGE = 16
BIN = Path(sys.executable).parent
TIMEOUT_S = 900
"""One deadline for all three runs (about 150 s on 8 cores), well inside CI's 45-minute slow job."""
# Headless Linux renders through EGL, as CI's slow job does.
_GL = {"MUJOCO_GL": "egl"} if sys.platform == "linux" and not os.environ.get("MUJOCO_GL") else {}
RUBRIC = f"""\
schema_version: 1
project: p0_cross_check
title: "Grader and lerobot-eval cross-check"
task: {TASK}
policy_inputs: [state, environment_state, front]
image_size: [{IMAGE}, {IMAGE}]
suites:
{
    "".join(
        f"  - {{id: {region}, split: val, episodes: {count}, region: {region}}}\n"
        for region, count in EPISODES.items()
    )
}grades:
  pass:
    - {{suite: in_distribution, metric: success_rate, op: ">=", value: 0.0}}
"""
_PROBE = (
    "import mujoco; from benchtop_sim.render import open_renderer; "
    "open_renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8).close()"
)


@dataclass(frozen=True)
class CrossCheck:
    """What each side reported: the grader's suites by id and lerobot-eval's `eval_info.json` by region."""

    grader: dict[str, SuiteResult]
    lerobot: dict[str, dict[str, Any]]


def _expert_end_pose(seed: int) -> tuple[list[float], int]:
    """The expert's last action on `seed` (it ends the episode with success) and the env-state width."""
    env = BenchtopEnv(make_task(TASK), EnvConfig(cameras=(), environment_state=True))
    try:
        expert = make_expert(env)
        obs, info = env.reset(seed=seed)
        expert.reset(obs, info)
        width = int(np.asarray(obs["environment_state"]).shape[0])
        terminated = truncated = False
        while not (terminated or truncated):
            action = expert.act(obs, info)
            obs, _, terminated, truncated, info = env.step(action)
        assert info["is_success"], f"the {TASK} expert failed seed {seed}, so its end pose reaches nothing"
        return [float(value) for value in np.asarray(action)], width
    finally:
        env.close()


def _environ(home: Path) -> dict[str, str]:
    """Run headless and offline, without touching the user's Hugging Face caches."""
    return {
        **os.environ,
        **_GL,
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": str(home / "hf-home"),
        "HF_LEROBOT_HOME": str(home / "lerobot-home"),
        "NO_COLOR": "1",
    }


def _require_rendering(cwd: Path) -> None:
    """Probe an offscreen OpenGL context once: Linux CI must have one; elsewhere the check skips."""
    probe = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        env=_environ(cwd),
        check=False,
        timeout=120,
    )
    if probe.returncode == 0:
        return
    reason = (probe.stderr.strip().splitlines() or ["no output"])[-1]
    if sys.platform == "linux":
        pytest.fail(f"Offscreen rendering is unavailable on Linux (install EGL, set MUJOCO_GL=egl): {reason}")
    pytest.skip(f"No offscreen OpenGL context, and lerobot-eval films every episode: {reason}")


def _lerobot_eval_args(folder: Path, checkpoint: Path, region: str, output: Path) -> list[str]:
    options = {
        "cameras": ["front"],
        "image_size": [IMAGE, IMAGE],
        "environment_state": True,
        "region": region,
    }
    return [
        str(BIN / "lerobot-eval"),
        f"--policy.path={checkpoint}",
        "--policy.device=cpu",
        "--env.type=envhub",
        f"--env.hub_path={folder}",
        "--env.trust_remote_code=true",
        f"--env.make_env_kwargs={json.dumps(options)}",
        f"--eval.n_episodes={EPISODES[region]}",
        "--eval.batch_size=1",
        f"--seed={VAL_START}",
        f"--output_dir={output}",
    ]


def _run_together(commands: dict[str, list[str]], cwd: Path) -> None:
    """Start every command at once, wait for all, and fail with the output of any that did not exit 0."""
    logs = {name: (cwd / f"{name}.log").open("w", encoding="utf-8") for name in commands}
    running: dict[str, subprocess.Popen[str]] = {}
    try:
        try:
            for name, command in commands.items():
                running[name] = subprocess.Popen(
                    command,
                    stdout=logs[name],
                    stderr=subprocess.STDOUT,
                    env=_environ(cwd),
                    cwd=cwd,
                    text=True,
                    start_new_session=True,
                )
            deadline = time.monotonic() + TIMEOUT_S
            codes = {
                name: process.wait(timeout=max(0.0, deadline - time.monotonic()))
                for name, process in running.items()
            }
        except subprocess.TimeoutExpired:
            unfinished = [name for name, process in running.items() if process.poll() is None]
            pytest.fail(
                f"{', '.join(unfinished)} did not finish within {TIMEOUT_S} s:\n\n{_tails(cwd, commands)}"
            )
        finally:
            for process in running.values():
                kill_group(process)  # and anything it started, so no worker outlives the test
    finally:
        for log in logs.values():
            log.close()
    failed = [name for name, code in codes.items() if code != 0]
    assert not failed, f"{', '.join(failed)} failed (exit {[codes[name] for name in failed]}):\n\n" + _tails(
        cwd, failed
    )


def _tails(cwd: Path, names: Iterable[str]) -> str:
    """The last 3,000 characters of each named run's log."""
    return "\n\n".join(
        f"{name}:\n{(cwd / f'{name}.log').read_text(encoding='utf-8')[-3000:]}" for name in names
    )


@pytest.fixture(scope="module")
def cross_check(tmp_path_factory: pytest.TempPathFactory) -> CrossCheck:
    """One checkpoint through `benchtop grade` (two workers) and `lerobot-eval` (once per region)."""
    work = tmp_path_factory.mktemp("cross-check")
    _require_rendering(work)
    pose, width = _expert_end_pose(POSE_SEED)
    checkpoint = save_holding_act(work / "pretrained_model", pose, environment_state=width)
    rubric = work / "p0_cross_check" / "rubric.yaml"
    rubric.parent.mkdir()
    rubric.write_text(RUBRIC, encoding="utf-8")
    folder = export(TASK, work / "envhub").path

    grade = [str(BIN / "benchtop"), "grade", str(rubric), "--policy", str(checkpoint)]
    grade += ["--no-videos", "--workers", "2", "--out", str(work / "grade")]
    commands = {"grade": grade}
    for region in EPISODES:
        commands[f"eval-{region}"] = _lerobot_eval_args(folder, checkpoint, region, work / f"eval-{region}")
    _run_together(commands, work)

    results = Results.model_validate_json((work / "grade" / "results.json").read_text(encoding="utf-8"))
    (policy,) = results.policies
    assert policy.kind == "lerobot_checkpoint"
    lerobot = {
        region: json.loads((work / f"eval-{region}" / "eval_info.json").read_text(encoding="utf-8"))
        for region in EPISODES
    }
    return CrossCheck(grader={suite.suite_id: suite for suite in policy.suites}, lerobot=lerobot)


def test_the_checkpoint_has_a_mixed_success_pattern(cross_check: CrossCheck) -> None:
    """Agreement on all-fail or all-succeed would prove little: the holding pose must split the seeds."""
    nominal = cross_check.grader["in_distribution"]
    by_seed = {episode.seed: episode.success for episode in nominal.episodes}
    assert by_seed[POSE_SEED], "the pose fails on its own seed"
    assert 0 < nominal.successes < nominal.n
    outer = cross_check.grader["extrapolation"]
    assert outer.region == "extrapolation"
    assert POSE_SEED in {episode.seed for episode in outer.episodes}
    assert outer.successes == 0, "the in-distribution pose should reach no extrapolation target"


@pytest.mark.parametrize("region", list(EPISODES))
def test_lerobot_eval_agrees_with_the_grader_episode_by_episode(cross_check: CrossCheck, region: str) -> None:
    """Same seeds in the same order, the same success on each, the same count and the same Wilson interval."""
    suite = cross_check.grader[region]
    info = cross_check.lerobot[region]
    (task,) = info["per_task"]
    assert task["task_group"] == TASK

    seeds = [episode.seed for episode in suite.episodes]
    assert seeds == list(range(VAL_START, VAL_START + EPISODES[region])), "lerobot-eval runs --seed, +1, ..."
    grader = [episode.success for episode in suite.episodes]
    lerobot = [bool(flag) for flag in task["metrics"]["successes"]]
    assert lerobot == grader, f"per-episode success differs on seeds {seeds}"

    overall = info["overall"]
    assert (overall["n_episodes"], overall["n_success"]) == (suite.n, suite.successes)
    assert overall["pc_success"] == pytest.approx(100 * suite.rate)
    low, high = overall["pc_success_ci95"]
    assert (low / 100, high / 100) == (pytest.approx(suite.lb95), pytest.approx(suite.ub95))
