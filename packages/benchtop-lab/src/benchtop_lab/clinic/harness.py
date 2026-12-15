# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The clinic's deployment harness: run a policy the way a case says and compare it with the clean baseline.

`deploy` runs a trained checkpoint (or, to check that a case can be solved at all, the scripted expert) in a
case's deployment, with the conditions `case.json` does not say (`benchtop_lab.clinic.deploy.conditions`), on
the `val` split's first seeds, and returns a `DeploymentRecord`. The same seeds are used for every case and
variant, so a fixed policy and the clean baseline meet the same starting positions. `compare` is PLAN's bar
(ADR-068): a fix restores a case when its policy's success is within `RESTORE_WITHIN` of the clean
baseline's, and the clean baseline must itself succeed more often than that, or the comparison shows nothing.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np

from benchtop_core.errors import BenchtopError
from benchtop_lab.clinic.deploy import Conditions, assigned_case, conditions, deployment_env, observe
from benchtop_lab.clinic.models import CASE_FILE, CaseFile, DeployedPolicy, DeploymentRecord

if TYPE_CHECKING:
    from collections.abc import Callable

    from benchtop_grade.policy_adapter import PolicyAdapter
    from benchtop_sim import BenchtopEnv

__all__ = [
    "EVALUATION_EPISODES",
    "MAX_EPISODES",
    "RESTORE_WITHIN",
    "Verdict",
    "compare",
    "deploy",
    "evaluation_seeds",
    "read_case",
]

EVALUATION_EPISODES: Final = 50
"""Episodes a deployment runs by default, and the fewest the P7 checker accepts (provisional, ADR-068)."""
MAX_EPISODES: Final = 1_000
RESTORE_WITHIN: Final = 0.10
"""PLAN §5.3 P7's bar: a fix restores a case within 10 percentage points of the clean baseline
(`thresholds.json` `p7_debugging_clinic.fix_restores_within`, provisional; a test keeps them equal)."""
_TOLERANCE: Final = 1e-9
_CONFIG: Final = "config.json"
_MODEL: Final = "pretrained_model"


def evaluation_seeds(episodes: int = EVALUATION_EPISODES) -> tuple[int, ...]:
    """The evaluation seeds: the first `episodes` seeds of the `val` split, disjoint from every case's data.

    Raises:
        ValueError: If `episodes` is not between 1 and `MAX_EPISODES`.
    """
    if not 1 <= episodes <= MAX_EPISODES:
        raise ValueError(f"A deployment runs 1 to {MAX_EPISODES} episodes, got {episodes}.")
    from benchtop_sim.splits import SeedSplits  # noqa: PLC0415

    return tuple(SeedSplits().val("pick_place")[:episodes])


def read_case(folder: Path) -> CaseFile:
    """Read a case folder's `case.json`.

    Raises:
        BenchtopError: If the folder has no readable `case.json`.
    """
    path = folder / CASE_FILE
    try:
        return CaseFile.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        raise BenchtopError(
            f"{folder} has no {CASE_FILE}.",
            cause="a deployment needs the case it is for; fixed copies keep the case's case.json.",
            fix=f"Deploy a folder made by `benchtop clinic generate`, or a copy of one (cp -r cases/case-N "
            f"fixes/case-N), such as: benchtop clinic deploy {folder.parent / 'case-1'} --policy …",
        ) from None
    except (OSError, ValueError) as error:
        raise BenchtopError(
            f"{path} is not a readable case file ({type(error).__name__}).",
            cause="the file was edited or truncated.",
            fix="Copy case.json again from the case generated with `benchtop clinic generate`.",
        ) from None


class _Observed:
    """A `BenchtopEnv` whose observations carry the case's appended readings, with a space that says so.

    Everything else (the task, the expert's access to the arm, rendering) is the wrapped environment's.
    """

    def __init__(self, env: Any, hidden: Conditions) -> None:  # noqa: ANN401  (BenchtopEnv)
        from gymnasium import spaces  # noqa: PLC0415

        self._env = env
        self._hidden = hidden
        space = env.observation_space
        box = space["environment_state"]
        extra = len(hidden.appended)
        widened = spaces.Box(
            low=np.concatenate([box.low, np.full(extra, -np.inf, np.float32)]),
            high=np.concatenate([box.high, np.full(extra, np.inf, np.float32)]),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict({**space.spaces, "environment_state": widened})

    def reset(self, **options: Any) -> tuple[dict[str, Any], Any]:  # noqa: ANN401
        obs, info = self._env.reset(**options)
        return observe(obs, self._hidden), info

    def step(self, action: Any) -> tuple[dict[str, Any], Any, bool, bool, Any]:  # noqa: ANN401
        obs, reward, terminated, truncated, info = self._env.step(action)
        return observe(obs, self._hidden), reward, terminated, truncated, info

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        return getattr(self._env, name)


def _checkpoint(path: Path) -> Path:
    for folder in (path, path / _MODEL):
        if (folder / _CONFIG).is_file():
            return folder
    raise BenchtopError(
        f"{path} is not a LeRobot checkpoint (no {_CONFIG} in it or in {_MODEL}/).",
        cause="a deployment loads the pretrained_model folder lerobot-train saves.",
        fix="Pass the checkpoint, e.g. --policy outputs/train/case-1/checkpoints/last/pretrained_model, "
        "or --policy expert to check that the case can be solved.",
    )


def _tree_sha256(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _ref(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:  # outside the folder: its last parts say which run it was, without a home directory
        return "/".join(path.resolve().parts[-4:])


def _policy(target: str, case_file: CaseFile, base: Path) -> tuple[PolicyAdapter, DeployedPolicy]:
    from benchtop_grade.adapters import ExpertAdapter, LeRobotCheckpointAdapter  # noqa: PLC0415
    from benchtop_grade.policy_spec import processor_code  # noqa: PLC0415
    from benchtop_grade.submission import find_pickles  # noqa: PLC0415
    from benchtop_sim import __version__ as sim_version  # noqa: PLC0415

    if target == "expert":
        sha = hashlib.sha256(f"expert\0pick_place\0{sim_version}".encode()).hexdigest()
        return ExpertAdapter(case_file.deployment.task), DeployedPolicy(
            kind="expert", ref="expert", sha256=sha
        )
    folder = _checkpoint(Path(target).expanduser())
    unsafe = [str(path) for path in find_pickles(folder)] + processor_code(folder)
    if unsafe:
        raise BenchtopError(
            f"The checkpoint {target} holds files that can run code when loaded: {', '.join(unsafe[:3])}.",
            cause="pickled files and processor steps named by Python class execute code on load.",
            fix="Save the policy with lerobot-train (safetensors weights, registered processor steps).",
        )
    deployment = case_file.deployment
    inputs = ["state", *deployment.cameras] + (["environment_state"] if deployment.environment_state else [])
    ref = _ref(folder, base)
    adapter = LeRobotCheckpointAdapter(
        folder, policy_inputs=inputs, image_size=deployment.image_size, ref=ref
    )
    return adapter, DeployedPolicy(kind="checkpoint", ref=ref, sha256=_tree_sha256(folder))


def deploy(
    folder: Path,
    target: str,
    *,
    episodes: int = EVALUATION_EPISODES,
    base: Path | None = None,
    on_episode: Callable[[int, bool], None] | None = None,
) -> DeploymentRecord:
    """Deploy a policy the way a case says and record how often it succeeds.

    Args:
        folder: A case folder (generated, a fixed copy of one, or a clean variant) holding `case.json`.
        target: A LeRobot checkpoint folder, or `expert` for the scripted expert.
        episodes: How many evaluation seeds to run (`evaluation_seeds`).
        base: The folder the checkpoint is recorded relative to (default: the current folder).
        on_episode: Called after each episode with its number (from 1) and whether it succeeded.

    Returns:
        The record; nothing is written (the CLI writes it into the case folder).

    Raises:
        BenchtopError: If the case or the policy cannot be read, the policy cannot run in the case's
            deployment, or the environment fails.
        ValueError: If `episodes` is out of range.
    """
    from benchtop_grade.episode import run_episode  # noqa: PLC0415
    from benchtop_lab import __version__  # noqa: PLC0415
    from benchtop_sim.tasks import make_task  # noqa: PLC0415

    seeds = evaluation_seeds(episodes)
    case_file = read_case(folder)
    hidden = conditions(assigned_case(case_file), clean=case_file.variant == "clean")
    adapter, used = _policy(target, case_file, base or Path.cwd())
    env = deployment_env(case_file)
    # The expert reads the simulator's own object poses; a trained policy gets what the case's sensors give.
    # Duck-typed: the grader's loop and adapters only use what _Observed forwards.
    wrap = hidden.appended and used.kind == "checkpoint"
    observed = cast("BenchtopEnv", _Observed(env, hidden)) if wrap else env
    stages = tuple(make_task(case_file.deployment.task).stages)
    successes: list[bool] = []
    try:
        _check_inputs(adapter, observed, case_file)
        adapter.bind(observed)
        for number, seed in enumerate(seeds, start=1):
            success = run_episode(observed, adapter, seed, stages).success
            successes.append(success)
            if on_episode is not None:
                on_episode(number, success)
    finally:
        adapter.close()
        env.close()
    return DeploymentRecord(
        label=case_file.label,
        seed=case_file.seed,
        vision=case_file.vision,
        variant=case_file.variant,
        deployment=case_file.deployment,
        policy=used,
        seeds=seeds,
        successes=tuple(successes),
        generator=f"benchtop-lab {__version__}",
    )


def _check_inputs(adapter: PolicyAdapter, env: BenchtopEnv, case_file: CaseFile) -> None:
    """Refuse a checkpoint that cannot read what the case's deployment gives, in the clinic's words."""
    from benchtop_grade.adapters import LeRobotCheckpointAdapter  # noqa: PLC0415

    if not isinstance(adapter, LeRobotCheckpointAdapter):
        return
    problems = adapter.inputs.check_space(env.observation_space)
    if problems:
        width = len(case_file.deployment.environment_state)
        raise BenchtopError(
            f"This checkpoint cannot be deployed in {case_file.label}: {'; '.join(problems)}.",
            cause=f"the deployment always gives the policy the joint state and the {width} numbers that "
            "case.json's environment_state names (the tracker included), and a policy trained without some "
            "of them cannot run on it.",
            fix="Train on the full columns of your fixed copy. To take a shortcut input away, change its "
            "values in the data (fix_case.py --fix leader-in-view parks the tracker), not the columns.",
        )


@dataclass(frozen=True, slots=True)
class Verdict:
    """Whether a fixed policy restores its case.

    Attributes:
        restored: `True` or `False`, or `None` when the two records cannot be compared.
        why: One line for the report: the two success rates, or why they cannot be compared. It never names
            the case's fault.
    """

    restored: bool | None
    why: str


def _percent(rate: float) -> str:
    return f"{rate * 100:.0f} %"


def _incomparable(fixed: DeploymentRecord, baseline: DeploymentRecord, minimum: int) -> str | None:
    problems = {
        "the fixed policy's record is not of the assigned case": fixed.variant != "case",
        "the baseline's record is not of a clean variant": baseline.variant != "clean",
        "the two records are of different cases": (fixed.label, fixed.seed, fixed.vision)
        != (baseline.label, baseline.seed, baseline.vision),
        "the two were deployed differently": fixed.deployment != baseline.deployment,
        "the two ran different evaluation seeds": fixed.seeds != baseline.seeds,
        f"fewer than {minimum} episodes were run": len(fixed.seeds) < minimum,
        "a record is of the scripted expert, not a trained policy": "expert"
        in {fixed.policy.kind, baseline.policy.kind},
        "the fixed policy is the baseline's own checkpoint": fixed.policy.sha256 == baseline.policy.sha256,
    }
    return next((problem for problem, found in problems.items() if found), None)


def compare(
    fixed: DeploymentRecord,
    baseline: DeploymentRecord,
    *,
    within: float = RESTORE_WITHIN,
    minimum: int = EVALUATION_EPISODES,
) -> Verdict:
    """PLAN's bar: does the fixed policy succeed within `within` of the clean baseline?

    The baseline must succeed in more than `within` of its episodes: otherwise even a policy that never
    succeeds would be "within" it, and the comparison says nothing about the fix.

    Args:
        fixed: The record of the learner's policy, trained on their fixed copy of the case.
        baseline: The record of the policy trained on the case's clean variant.
        within: The bar, as a fraction (0.10 is 10 percentage points).
        minimum: The fewest evaluation episodes accepted.

    Returns:
        The verdict and its one-line reason.
    """
    problem = _incomparable(fixed, baseline, minimum)
    if problem:
        return Verdict(None, f"not compared: {problem}")
    mine, clean = fixed.success_rate, baseline.success_rate
    rates = f"{_percent(mine)} vs clean {_percent(clean)} ({len(fixed.seeds)} episodes)"
    if clean <= within + _TOLERANCE:
        return Verdict(
            None,
            f"not compared: the clean baseline succeeds in {_percent(clean)}, not more than the "
            f"{_percent(within)} bar, so it cannot show that a fix restores anything",
        )
    return Verdict(mine >= clean - within - _TOLERANCE, rates)
