# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Finding a LeRobot checkpoint and reading what it consumes and produces, without loading weights (ADR-034).

`read_policy_card` reads `config.json` only, so the grader can check a checkpoint against a rubric in the
parent process before any worker loads the model. `resolve_device` checks a device request against this
machine. `lerobot` and `torch` are imported only inside the functions that need them (PLAN §11).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from benchtop_core.errors import BenchtopError

__all__ = [
    "ENV_STATE_KEY",
    "IMAGE_PREFIX",
    "STATE_KEY",
    "InputKind",
    "PolicyCard",
    "PolicyInputFeature",
    "read_policy_card",
    "resolve_device",
]

STATE_KEY = "observation.state"
"""LeRobot's key for the joint state (`agent_pos` in the environment)."""
ENV_STATE_KEY = "observation.environment_state"
"""LeRobot's key for privileged object poses (`environment_state` in the environment)."""
IMAGE_PREFIX = "observation.images."
"""Prefix of LeRobot's camera keys: `observation.images.front` is the environment's `pixels["front"]`."""

InputKind = Literal["state", "environment_state", "image", "other"]
"""What a policy input is, from its LeRobot feature type."""

_CONFIG = "config.json"
_HUB_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_KINDS: dict[str, InputKind] = {"STATE": "state", "ENV": "environment_state", "VISUAL": "image"}


@dataclass(frozen=True)
class PolicyInputFeature:
    """One input a checkpoint declares, in LeRobot's terms.

    Attributes:
        name: The LeRobot key, for example `observation.images.front`.
        kind: `state`, `environment_state`, `image` or `other`, from the feature type.
        shape: The declared shape; images are channel first, `(3, height, width)`.
    """

    name: str
    kind: InputKind
    shape: tuple[int, ...]


@dataclass(frozen=True)
class PolicyCard:
    """What a checkpoint's `config.json` says about its inputs and outputs, read without loading weights.

    Attributes:
        policy_type: LeRobot's policy type, for example `act` or `diffusion`.
        inputs: The input features, in the order the config lists them. Placeholder cameras that a policy
            fills itself (`empty_cameras`) are left out, as `lerobot-eval` leaves them out.
        action_shape: The shape of one action, `(6,)` for an SO-101 policy.
        n_action_steps: How many actions the policy plays from one prediction, when the config says.
    """

    policy_type: str
    inputs: tuple[PolicyInputFeature, ...]
    action_shape: tuple[int, ...]
    n_action_steps: int | None


def resolve_device(device: str) -> str:
    """Turn a device request into a device torch can use here.

    Args:
        device: `auto` (CUDA, then Apple MPS, then the CPU), `cpu`, `cuda`, `cuda:N` or `mps`.

    Returns:
        The device name, lower case: `cpu`, `cuda`, `cuda:N` or `mps`.

    Raises:
        BenchtopError: If the name is unknown or that device is not available on this machine.

    Examples:
        >>> resolve_device("CPU")
        'cpu'
    """
    name = device.strip().lower()
    if name == "cpu":
        return name
    if name not in {"auto", "cuda", "mps"} and not re.fullmatch(r"cuda:\d+", name):
        raise BenchtopError(
            f"Unknown device {device!r}.",
            cause="Policies run on `cpu`, `cuda`, `cuda:N` (one GPU), `mps` (Apple silicon) or `auto`.",
            fix="Pass --device cpu, or --device auto to use a GPU when there is one.",
        )
    torch = torch_module()
    cuda = bool(torch.cuda.is_available())
    mps = bool(torch.backends.mps.is_available())
    if name == "auto":
        return "cuda" if cuda else "mps" if mps else "cpu"
    if name == "mps":
        if not mps:
            raise _unavailable(device, "this machine has no Apple MPS device, or torch was built without it")
        return name
    if not cuda:
        raise _unavailable(device, "torch sees no CUDA GPU (no driver, or a CPU-only torch build)")
    index = int(name.partition(":")[2] or 0)
    count = int(torch.cuda.device_count())
    if index >= count:
        raise _unavailable(device, f"this machine has {count} CUDA device(s), numbered from 0")
    return name


def read_policy_card(path: str | Path) -> PolicyCard:
    """Read a checkpoint's inputs and outputs from its `config.json`, without loading the weights.

    Args:
        path: A `pretrained_model/` folder, a checkpoint folder that contains one, or a Hub repository id.

    Returns:
        The checkpoint's card.

    Raises:
        BenchtopError: If there is no checkpoint there or its config cannot be read.
    """
    return card_from_config(read_config(locate(path)))


def torch_module() -> Any:  # noqa: ANN401  (a module; tests replace it)
    """Import torch on first use (tests replace this function to fake a GPU)."""
    import torch  # noqa: PLC0415  (lazy: slow to import)

    return torch


def locate(path: str | Path) -> str:
    """The checkpoint folder for `path`, or `path` itself when it is a Hub id (`owner/name`, a `str`).

    Raises:
        BenchtopError: If nothing usable is there.
    """
    local = Path(path).expanduser()
    if local.is_dir():
        if (local / _CONFIG).is_file():
            return str(local)
        nested = local / "pretrained_model"
        if (nested / _CONFIG).is_file():
            return str(nested)
        raise BenchtopError(
            f"{str(path)!r} is a folder but not a LeRobot checkpoint (no {_CONFIG}).",
            cause="A checkpoint is the `pretrained_model/` folder lerobot-train writes, for example "
            "outputs/train/<run>/checkpoints/last/pretrained_model.",
            fix="Point at that folder; it holds config.json, model.safetensors and the processor files.",
        )
    if local.exists():
        raise BenchtopError(
            f"{str(path)!r} is a file, not a checkpoint folder.",
            cause="LeRobot checkpoints are folders.",
            fix="Pass the `pretrained_model/` folder that contains this file.",
        )
    text = str(path)
    if isinstance(path, str) and _HUB_ID.fullmatch(text):
        return text
    raise BenchtopError(
        f"There is no checkpoint at {text!r}.",
        cause="The path does not exist, and it is not a Hugging Face repository id (owner/name).",
        fix="Check the path; lerobot-train saves to outputs/train/<run>/checkpoints/last/pretrained_model.",
    )


def read_config(source: str) -> Any:  # noqa: ANN401  (a lerobot PreTrainedConfig)
    """Read `config.json` from a located checkpoint.

    Raises:
        BenchtopError: If it cannot be read or names an unknown policy type.
    """
    try:
        # Importing lerobot.policies registers the built-in policy types (`act`, `diffusion`, ...) and
        # register_third_party_plugins the installed `lerobot_policy_*` packages, as lerobot-eval does.
        # Without them a fresh process (a spawned grading worker) knows no policy type at all.
        import lerobot.policies  # noqa: F401, PLC0415  (lazy: imports torch; registers policy types)
        from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
        from lerobot.utils.import_utils import register_third_party_plugins  # noqa: PLC0415

        # Benchtop Lab's own policy plugins (`benchtop_mlp`, `benchtop_act`; ADR-007) are part of
        # benchtop-core, not `lerobot_policy_*` distributions, so LeRobot's discovery does not find them:
        # register them here.
        import benchtop_core.policies.act  # noqa: PLC0415  (lazy: imports torch; registers benchtop_act)
        import benchtop_core.policies.mlp  # noqa: F401, PLC0415  (lazy: imports torch; registers benchtop_mlp)

        register_third_party_plugins()
        config = PreTrainedConfig.from_pretrained(source)
    except ImportError as exc:
        raise missing_extra(None, exc) from exc
    except Exception as exc:
        raise unreadable(source, exc) from exc
    config.pretrained_path = Path(source) if Path(source).is_dir() else source
    return config


def card_from_config(config: Any) -> PolicyCard:  # noqa: ANN401
    """The card of a LeRobot policy config.

    Raises:
        BenchtopError: If the config declares no `action` output.
    """
    empty = int(getattr(config, "empty_cameras", 0))
    placeholders = {f"{IMAGE_PREFIX}empty_camera_{i}" for i in range(empty)}
    inputs = tuple(
        PolicyInputFeature(name, _KINDS.get(feature.type.name, "other"), tuple(int(v) for v in feature.shape))
        for name, feature in (config.input_features or {}).items()
        if name not in placeholders
    )
    outputs = config.output_features or {}
    if "action" not in outputs:
        raise BenchtopError(
            "The checkpoint declares no `action` output.",
            cause=f"Its config lists outputs {sorted(outputs)}; a control policy outputs `action`.",
            fix="Check that this is a policy checkpoint (config.json with an `output_features.action`).",
        )
    steps = getattr(config, "n_action_steps", None)
    return PolicyCard(
        policy_type=str(config.type),
        inputs=inputs,
        action_shape=tuple(int(v) for v in outputs["action"].shape),
        n_action_steps=int(steps) if isinstance(steps, int) else None,
    )


def _unavailable(device: str, cause: str) -> BenchtopError:
    return BenchtopError(
        f"Device {device!r} is not available.",
        cause=f"{cause}.",
        fix="Run `uv run benchtop doctor` to see what torch can use, or pass --device cpu.",
    )


def missing_extra(policy_type: str | None, exc: ImportError) -> BenchtopError:
    """A missing package, with LeRobot's own install hint (it names the right extra)."""
    if policy_type is None:
        return BenchtopError(
            f"Reading the checkpoint needs a package that is not installed: {exc}",
            cause="LeRobot (or one of its dependencies) is missing from this environment.",
            fix="Run `uv sync`, then `uv run benchtop doctor`.",
        )
    return BenchtopError(
        f"Loading the {policy_type} policy needs a package that is not installed: {exc}",
        cause="Some LeRobot policies need an extra; Diffusion, for example, needs `diffusers` "
        "(`lerobot[diffusion]`).",
        fix="Install what the message above names into this environment with `uv pip install`, then rerun.",
    )


def unreadable(source: str, exc: BaseException) -> BenchtopError:
    """A checkpoint that exists but cannot be loaded, or a Hub id that could not be fetched."""
    if not Path(source).is_dir():
        return BenchtopError(
            f"Could not load {source!r} from the Hugging Face Hub: {type(exc).__name__}: {exc}",
            cause="There is no local folder of that name, so it was looked up as a Hub repository id; the "
            "repository is missing, private, offline, or not a LeRobot policy.",
            fix="Check the local path (a typo makes it look like a Hub id), or the repository name and your "
            "network.",
        )
    return BenchtopError(
        f"Could not load the checkpoint at {source!r}: {type(exc).__name__}: {exc}",
        cause="A file is missing or damaged, or the checkpoint was saved by a different LeRobot version "
        "(policies need config.json, model.safetensors and the policy_preprocessor/postprocessor files).",
        fix="Re-save it with LeRobot 0.7 (lerobot-train writes all of these) or use another checkpoint.",
    )
