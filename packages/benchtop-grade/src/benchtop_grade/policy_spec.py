# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Turn `--policy [NAME=]TARGET` options into named policy adapters for a rubric.

A target is read in this order:

1. `expert` or `expert:<task>`: the scripted expert (`ExpertAdapter`).
2. An existing folder with `config.json` (or `pretrained_model/config.json`): a LeRobot checkpoint, loaded
   with the rubric's `policy_inputs` and `image_size` (`LeRobotCheckpointAdapter.for_rubric`).
3. Another existing file or folder: recorded actions (`ReplayAdapter`, a `.npz` or a folder of `.npy`).
4. `package.module:object`: Python code (`CallableAdapter`); refused when code is not allowed (`--batch`).
5. `owner/name`: a checkpoint on the Hugging Face Hub.

Each policy also gets an *identity*: a SHA-256 over what decides its actions (the checkpoint's files, the
replay's bytes, the callable's source file, or the simulator version for an expert). The grader keys its
resume files by it, so retraining a checkpoint in place never resumes the old checkpoint's episodes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

from benchtop_core.errors import BenchtopError
from benchtop_grade.adapters import CallableAdapter, ExpertAdapter, LeRobotCheckpointAdapter, ReplayAdapter
from benchtop_grade.documents import file_sha256
from benchtop_grade.models import DEFAULT_POLICY
from benchtop_grade.submission import find_pickles

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from pydantic import JsonValue

    from benchtop_grade.adapters import PolicyAdapter
    from benchtop_grade.models import Rubric

__all__ = [
    "GradedPolicy",
    "PolicySpec",
    "assign_policies",
    "is_code",
    "load_policy",
    "parse_policy_spec",
    "processor_code",
]

_NAME: Final = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_CALLABLE: Final = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")
_HUB_ID: Final = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_CONFIG: Final = "config.json"
_WEIGHTS: Final = "model.safetensors"


@dataclass(frozen=True)
class PolicySpec:
    """One `--policy` option.

    Attributes:
        name: The policy name before `=`, or `None` when the option is just a target.
        target: What to load (see the module docstring).
    """

    name: str | None
    target: str


def is_code(target: str) -> bool:
    """Whether a policy target names Python code (`package.module:object`) rather than files or a Hub id.

    Example:
        >>> is_code("p1.expert:PickLiftFSM"), is_code("outputs/act/pretrained_model")
        (True, False)
        >>> is_code("expert:pick_lift")
        False

    `expert` and `expert:<task>` name the built-in expert, as `load_policy` reads them, not learner code.
    """
    if target == "expert" or target.startswith("expert:"):
        return False
    return bool(_CALLABLE.fullmatch(target))


def parse_policy_spec(text: str) -> PolicySpec:
    """Parse `NAME=TARGET` or `TARGET`.

    A `=` counts as a separator only when what precedes it is a policy name (lower-case letters, digits and
    `_`), so a path that contains `=` still works as a bare target.

    Raises:
        BenchtopError: If the option is empty.

    Examples:
        >>> parse_policy_spec("act_state=outputs/act/pretrained_model")
        PolicySpec(name='act_state', target='outputs/act/pretrained_model')
        >>> parse_policy_spec("expert")
        PolicySpec(name=None, target='expert')
    """
    head, sep, tail = text.partition("=")
    if sep and _NAME.fullmatch(head.strip()):
        name, target = head.strip(), tail.strip()
    else:
        name, target = None, text.strip()
    if not target:
        raise BenchtopError(
            f"--policy {text!r} names no policy to load.",
            cause="Each --policy needs a checkpoint folder, a recording, module:object or expert.",
            fix="Write --policy NAME=PATH, for example --policy act_state=outputs/act/pretrained_model.",
        )
    return PolicySpec(name, target)


def assign_policies(specs: Sequence[PolicySpec], rubric: Rubric) -> dict[str, str]:
    """Match `--policy` options to the rubric's policy names, primary first.

    A rubric without `policies` grades one policy called `policy`, which may be given without a name. A rubric
    with names needs every policy named; a single unnamed option is the primary policy.

    Returns:
        Policy name → target, in the rubric's order.

    Raises:
        BenchtopError: If a policy is missing, unknown or given twice.
    """
    names = rubric.policies or [DEFAULT_POLICY]
    example = " ".join(f"--policy {name}=PATH" for name in names)
    if not specs:
        raise BenchtopError(
            "No policy to grade.",
            cause=f"The rubric of {rubric.project} grades {_listed(names)}.",
            fix=f"Add {example}.",
        )
    assigned: dict[str, str] = {}
    for spec in specs:
        name = spec.name
        if name is None:
            if len(specs) > 1:
                raise BenchtopError(
                    f"--policy {spec.target!r} has no name, and {len(specs)} policies were given.",
                    cause="With several policies, each one needs its name to be told apart.",
                    fix=f"Write {example}.",
                )
            name = names[0]
        if name not in names:
            raise BenchtopError(
                f"The rubric of {rubric.project} has no policy called {name!r}.",
                cause=f"It grades {_listed(names)}.",
                fix=f"Write {example}.",
            )
        if name in assigned:
            raise BenchtopError(
                f"Policy {name!r} is given twice.",
                cause="Each policy is graded once per run.",
                fix="Keep one --policy for it.",
            )
        assigned[name] = spec.target
    return {name: assigned[name] for name in names if name in assigned}


def _listed(names: Iterable[str]) -> str:
    return ", ".join(f"`{name}`" for name in names)


@dataclass(frozen=True)
class GradedPolicy:
    """A policy ready to grade.

    Attributes:
        name: Its name in the rubric.
        adapter: The adapter the suite runner drives.
        identity: SHA-256 over what decides its actions (module docstring).
        checkpoint_sha256: SHA-256 of `model.safetensors`, for a local LeRobot checkpoint.
        config_summary: A few facts for the report: policy type, inputs, chunk size, device.
    """

    name: str
    adapter: PolicyAdapter
    identity: str
    checkpoint_sha256: str | None = None
    config_summary: dict[str, JsonValue] = field(default_factory=dict)


def _ref_for(path: Path, base: Path) -> str:
    """A ref for `results.json`: relative to `base`, else to the working directory, else the folder name."""
    resolved = path.resolve()
    for root in (base, Path.cwd()):
        try:
            return resolved.relative_to(root.resolve()).as_posix() or path.name
        except ValueError:
            continue
    return resolved.name


def _checkpoint_folder(path: Path) -> Path | None:
    if (path / _CONFIG).is_file():
        return path
    if (path / "pretrained_model" / _CONFIG).is_file():
        return path / "pretrained_model"
    return None


def _tree_sha256(path: Path) -> str:
    """SHA-256 over every file's relative name and SHA-256 under `path` (or of the file itself)."""
    if path.is_file():
        return file_sha256(path)
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(item.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(file_sha256(item).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _text_sha256(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _callable_identity(target: str) -> str:
    """Hash the source file of the callable's module, so editing the code starts its episodes over."""
    module = target.partition(":")[0]
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        spec = None
    origin = Path(spec.origin) if spec is not None and spec.origin else None
    if origin is not None and origin.is_file():
        return _text_sha256("callable", target, file_sha256(origin))
    return _text_sha256("callable", target)


def _refuse_pickles(folder: Path, target: str) -> None:
    if found := find_pickles(folder):
        shown = ", ".join(path.as_posix() for path in found[:5])
        raise BenchtopError(
            f"The checkpoint {target!r} contains files only pickle can load: {shown}.",
            cause="Loading a pickle runs any code it carries; graded checkpoints must be safetensors.",
            fix="Submit the pretrained_model/ folder lerobot-train writes (config.json, model.safetensors).",
        )


def processor_code(folder: Path) -> list[str]:
    """Processor steps in a checkpoint that LeRobot would import by class path, which runs code.

    LeRobot's processor files (`policy_preprocessor.json`, ...) name each step by `registry_name` (one of
    LeRobot's own steps) or by `class`, a `module.Name` it imports and calls with the step's config. The
    second form can run anything, so untrusted checkpoints may only use registered steps.

    Returns:
        One `<file>: <step>` entry per offending step; empty when every step is registered.
    """
    found = []
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        steps = data.get("steps") if isinstance(data, dict) else None
        if not isinstance(steps, list):
            continue
        for index, step in enumerate(steps):
            if (
                not isinstance(step, dict)
                or "class" in step
                or not isinstance(step.get("registry_name"), str)
            ):
                name = step.get("class", f"step {index}") if isinstance(step, dict) else f"step {index}"
                found.append(f"{path.name}: {name}")
    return found


def _refuse_processor_code(folder: Path, target: str) -> None:
    if found := processor_code(folder):
        raise BenchtopError(
            f"The checkpoint {target!r} names processor steps by Python class: {', '.join(found[:3])}.",
            cause="LeRobot imports and calls such a class while loading processors, which can run any code.",
            fix="Save the processors with lerobot-train, which records LeRobot's registered steps by name.",
        )


def load_policy(
    name: str,
    target: str,
    rubric: Rubric,
    *,
    base: Path,
    device: str = "cpu",
    rename_map: Mapping[str, str] | None = None,
    allow_code: bool = True,
    allow_hub: bool = True,
) -> GradedPolicy:
    """Build the adapter for one policy.

    Args:
        name: The policy's name in the rubric.
        target: What to load (module docstring).
        rubric: The rubric, for a checkpoint's inputs and image size.
        base: Folder that relative refs are recorded against (the submission folder).
        device: Torch device for a checkpoint.
        rename_map: LeRobot's `--rename_map` for a checkpoint.
        allow_code: Accept `module:object` targets and checkpoints whose processors name steps by Python
            class. `--batch` passes `False`.
        allow_hub: Accept Hugging Face repository ids. `--batch` passes `False` (no network).

    Returns:
        The policy, ready for `benchtop_grade.grading.grade`.

    Raises:
        BenchtopError: If the target cannot be loaded or is not allowed here.
    """
    from benchtop_sim import __version__ as sim_version  # noqa: PLC0415

    if target == "expert" or target.startswith("expert:"):
        task = target.partition(":")[2] or None
        return GradedPolicy(name, ExpertAdapter(task), _text_sha256("expert", target, sim_version))
    path = Path(target).expanduser()
    if path.exists():
        ref = _ref_for(path, base)
        folder = _checkpoint_folder(path) if path.is_dir() else None
        if folder is None:
            replay = ReplayAdapter.from_path(path, ref=ref)
            return GradedPolicy(name, replay, _text_sha256("replay", _tree_sha256(path)))
        _refuse_pickles(folder, target)
        if not allow_code:
            _refuse_processor_code(folder, target)
        checkpoint = LeRobotCheckpointAdapter.for_rubric(
            folder, rubric, device=device, rename_map=rename_map, ref=ref
        )
        weights = folder / _WEIGHTS
        return GradedPolicy(
            name,
            checkpoint,
            _text_sha256("checkpoint", _tree_sha256(folder)),
            checkpoint_sha256=file_sha256(weights) if weights.is_file() else None,
            config_summary=_summary(checkpoint),
        )
    if _CALLABLE.fullmatch(target):
        if not allow_code:
            raise BenchtopError(
                f"Policy {name!r} is Python code ({target}), which is run only when you name it yourself.",
                cause="--verify and --batch do not run code that a results file or a submission names.",
                fix=f"To verify, add -p {name}={target} (with its folder on PYTHONPATH). To batch-grade, "
                "submit a LeRobot checkpoint folder (policy/ or policies/<name>/) instead.",
            )
        return GradedPolicy(name, CallableAdapter(target), _callable_identity(target))
    if _HUB_ID.fullmatch(target) and allow_hub:
        hub = LeRobotCheckpointAdapter.for_rubric(target, rubric, device=device, rename_map=rename_map)
        return GradedPolicy(name, hub, _text_sha256("hub", target), config_summary=_summary(hub))
    raise BenchtopError(
        f"Policy {name!r}: there is nothing to load at {target!r}.",
        cause="It is not an existing path, module:object, expert, or a Hugging Face id (owner/name).",
        fix="Check the path; lerobot-train saves to outputs/train/<run>/checkpoints/last/pretrained_model.",
    )


def _summary(adapter: LeRobotCheckpointAdapter) -> dict[str, JsonValue]:
    card = adapter.card
    summary: dict[str, JsonValue] = {
        "policy_type": card.policy_type,
        "inputs": [feature.name for feature in card.inputs],
        "cameras": list(adapter.inputs.cameras),  # the cameras actually fed, after any rename map (ADR-063)
        "device": adapter.device,
    }
    if card.n_action_steps is not None:
        summary["n_action_steps"] = card.n_action_steps
    return summary
