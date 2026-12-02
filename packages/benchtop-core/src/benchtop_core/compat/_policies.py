# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Loading pretrained LeRobot policies with their processors, reduced to NumPy in and out (ADR-033).

`load_policy` repeats what `lerobot-eval` does for one environment: the saved pre-processor (rename, batch,
device, normalise), `select_action` under `torch.inference_mode`, `PolicyOutput` or tensor returns through
`policy_output_to_transition`, and the saved post-processor (unnormalise, back to the CPU). On top of that it
seeds torch per episode, because Diffusion draws its noise from torch's global generator, and it queues an
action chunk when a policy returns several steps at once.

`lerobot` and `torch` are imported only inside the functions that need them (PLAN §11).
"""

from __future__ import annotations

import contextlib
import io
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np

from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

__all__ = [
    "ENV_STATE_KEY",
    "IMAGE_PREFIX",
    "STATE_KEY",
    "InputKind",
    "LoadedPolicy",
    "PolicyCard",
    "PolicyInputFeature",
    "load_policy",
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
_RGB = 3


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


@runtime_checkable
class LoadedPolicy(Protocol):
    """A pretrained policy with its pre- and post-processors, reduced to plain NumPy in and out.

    Attributes:
        device: The device the policy runs on (`cpu`, `cuda`, `cuda:N` or `mps`).
        card: The checkpoint's inputs and outputs.
    """

    device: str
    card: PolicyCard

    def reset(self, seed: int | None = None) -> None:
        """Clear per-episode state (action queues, processor caches) before a new episode.

        Args:
            seed: Seeds torch's global generator, which sampling policies such as Diffusion draw their
                noise from, so an episode's actions depend only on its seed. `None` leaves it alone.
        """

    def act(self, observation: Mapping[str, object], task: str = "") -> npt.NDArray[np.float32]:
        """Return the next action for one environment observation.

        Args:
            observation: The environment observation: `pixels` (camera name to HWC `uint8`), `agent_pos`
                and optional `environment_state`. Keys the policy does not use are ignored.
            task: The instruction given to language-conditioned policies; empty for the others.

        Returns:
            One action, `float32` with the card's `action_shape` (`(6,)` for the SO-101).
        """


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
    torch = _torch()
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
    return _card(_read_config(_locate(path)))


def load_policy(
    path: str | Path,
    device: str = "cpu",
    *,
    rename_map: Mapping[str, str] | None = None,
    threads: int | None = 1,
) -> LoadedPolicy:
    """Load a pretrained LeRobot policy and the processors saved next to it.

    Args:
        path: A `pretrained_model/` folder (with `config.json`, `model.safetensors` and the
            `policy_preprocessor.json` / `policy_postprocessor.json` pipelines), a checkpoint folder that
            contains one, or a Hub repository id.
        device: Passed to `resolve_device` (`cpu`, `cuda`, `cuda:N`, `mps` or `auto`).
        rename_map: LeRobot's `--rename_map`: environment-side key to policy-side key, for example
            `{"observation.images.front": "observation.images.top"}`. It replaces the map saved with the
            checkpoint, as in `lerobot-eval`.
        threads: Sets torch's intra-op CPU threads for this process. One thread (the default) keeps
            results bit-identical however many workers run, and is fastest with one worker per core.
            `None` leaves torch's setting alone.

    Returns:
        The loaded policy, in evaluation mode, on `device`.

    Raises:
        BenchtopError: If the checkpoint is missing or incomplete, needs a LeRobot extra that is not
            installed, or the device is not available.
    """
    if threads is not None and threads < 1:
        raise BenchtopError(
            f"threads must be at least 1, got {threads}.",
            cause="torch needs at least one CPU thread.",
            fix="Pass threads=1, or threads=None to keep torch's default.",
        )
    source = _locate(path)
    chosen = resolve_device(device)
    config = _read_config(source)
    card = _card(config)
    renames = dict(rename_map or {})
    torch = _torch()
    if threads is not None:
        torch.set_num_threads(threads)
    config.device = chosen
    try:
        from lerobot.policies import make_pre_post_processors  # noqa: PLC0415  (lazy: imports torch)
        from lerobot.policies.factory import get_policy_class  # noqa: PLC0415  (lazy: imports torch)
        from lerobot.processor import bind_relative_anchor  # noqa: PLC0415  (lazy: imports torch)

        # LeRobot prints "Loading weights from local directory" to stdout; it would break the grader's
        # progress lines, so it is swallowed here.
        with contextlib.redirect_stdout(io.StringIO()):
            policy = get_policy_class(config.type).from_pretrained(source, config=config)
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=source,
            preprocessor_overrides={"device_processor": {"device": chosen}},
        )
    except ImportError as exc:
        raise _missing_extra(config.type, exc) from exc
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise _unreadable(source, exc) from exc
    policy.eval()
    _clear_saved_renames(preprocessor)
    bind_relative_anchor(policy, preprocessor)
    return _LeRobotPolicy(policy, preprocessor, postprocessor, card=card, device=chosen, rename_map=renames)


class _LeRobotPolicy:
    """`LoadedPolicy` over a LeRobot `PreTrainedPolicy` and its two processor pipelines."""

    def __init__(
        self,
        policy: Any,  # noqa: ANN401  (lerobot ships no type information)
        preprocessor: Any,  # noqa: ANN401
        postprocessor: Any,  # noqa: ANN401
        *,
        card: PolicyCard,
        device: str,
        rename_map: dict[str, str],
    ) -> None:
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self.card = card
        self.device = device
        self._rename_map = rename_map
        self._queue: deque[npt.NDArray[np.float32]] = deque()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            _torch().manual_seed(seed)
        self._policy.reset()
        self._preprocessor.reset()
        self._postprocessor.reset()
        self._queue.clear()

    def act(self, observation: Mapping[str, object], task: str = "") -> npt.NDArray[np.float32]:
        if self._queue:
            return self._queue.popleft()
        from lerobot.processor import (  # noqa: PLC0415  (lazy: imports torch)
            policy_output_to_transition,
            transition_to_policy_action,
        )

        torch = _torch()
        batch: dict[str, object] = {
            self._rename_map.get(key, key): value for key, value in to_lerobot_batch(observation).items()
        }
        batch["task"] = [task]
        with torch.inference_mode():
            processed = self._preprocessor(batch)
            output = self._policy.select_action(processed)
            action = self._postprocessor(transition_to_policy_action(policy_output_to_transition(output)))
        steps = action_steps(action.detach().to("cpu").float().numpy(), self.card.action_shape)
        self._queue.extend(steps[1:])
        return steps[0]


def to_lerobot_batch(observation: Mapping[str, object]) -> dict[str, object]:
    """Turn one environment observation into a batch of one, keyed and laid out as LeRobot policies expect.

    Images become `float32` in `[0, 1]`, channel first (`(1, 3, H, W)`), under `observation.images.<camera>`;
    `agent_pos` becomes `observation.state` and `environment_state` `observation.environment_state`, both
    `(1, N)` `float32`. This is `lerobot.envs.utils.preprocess_observation` for a single environment.

    Raises:
        BenchtopError: If an image is not HWC `uint8` with three channels.
    """
    torch = _torch()
    batch: dict[str, object] = {}
    pixels = observation.get("pixels")
    if isinstance(pixels, dict):
        for camera, image in pixels.items():
            array = np.asarray(image)
            if array.dtype != np.uint8 or array.ndim != _RGB or array.shape[2] != _RGB:
                raise BenchtopError(
                    f"Camera {camera!r} gave an image of shape {array.shape} and dtype {array.dtype}.",
                    cause="LeRobot policies take height x width x 3 uint8 images from the environment.",
                    fix="Pass the observation from BenchtopEnv.reset or BenchtopEnv.step unchanged.",
                )
            tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0)
            batch[f"{IMAGE_PREFIX}{camera}"] = tensor.contiguous().float() / 255
    for name, key in (("agent_pos", STATE_KEY), ("environment_state", ENV_STATE_KEY)):
        if name in observation:
            values = np.asarray(observation[name], dtype=np.float32).reshape(1, -1)
            batch[key] = torch.from_numpy(values)
    return batch


def action_steps(action: npt.NDArray[Any], shape: tuple[int, ...]) -> list[npt.NDArray[np.float32]]:
    """Split a post-processed action into the steps to play, first one first.

    Args:
        action: `(*shape)`, `(1, *shape)` for one step of a batch of one, or `(1, T, *shape)` for a chunk.
        shape: The shape of one action.

    Returns:
        One `float32` array per step.

    Raises:
        BenchtopError: If the action has any other shape.

    Examples:
        >>> [step.tolist() for step in action_steps(np.zeros((1, 2, 1)), (1,))]
        [[0.0], [0.0]]
    """
    array = np.asarray(action, dtype=np.float32)
    rank = len(shape)
    if array.shape == shape:
        rows = array[None]
    elif array.ndim == rank + 1 and array.shape[0] == 1 and array.shape[1:] == shape:
        rows = array
    elif array.ndim == rank + 2 and array.shape[0] == 1 and array.shape[2:] == shape and array.shape[1] > 0:
        rows = array[0]
    else:
        raise BenchtopError(
            f"The policy returned an action of shape {array.shape}; one action is {shape}.",
            cause="A batch of one environment gives (1, action) per step or (1, steps, action) per chunk.",
            fix="Check the checkpoint's output feature and its post-processor.",
        )
    return [row.copy() for row in rows]


def _torch() -> Any:  # noqa: ANN401  (a module; tests replace it)
    import torch  # noqa: PLC0415  (lazy: slow to import)

    return torch


def _locate(path: str | Path) -> str:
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
    if isinstance(path, str) and _HUB_ID.fullmatch(text) and not text.startswith("."):
        return text
    raise BenchtopError(
        f"There is no checkpoint at {text!r}.",
        cause="The path does not exist, and it is not a Hugging Face repository id (owner/name).",
        fix="Check the path; lerobot-train saves to outputs/train/<run>/checkpoints/last/pretrained_model.",
    )


def _read_config(source: str) -> Any:  # noqa: ANN401  (a lerobot PreTrainedConfig)
    try:
        # Importing lerobot.policies registers the built-in policy types (`act`, `diffusion`, ...) and
        # register_third_party_plugins the installed `lerobot_policy_*` packages, as lerobot-eval does.
        # Without them a fresh process (a spawned grading worker) knows no policy type at all.
        import lerobot.policies  # noqa: F401, PLC0415  (lazy: imports torch; registers policy types)
        from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
        from lerobot.utils.import_utils import register_third_party_plugins  # noqa: PLC0415

        register_third_party_plugins()
        config = PreTrainedConfig.from_pretrained(source)
    except ImportError as exc:
        raise _missing_extra(None, exc) from exc
    except Exception as exc:
        raise _unreadable(source, exc) from exc
    config.pretrained_path = Path(source) if Path(source).is_dir() else source
    return config


def _card(config: Any) -> PolicyCard:  # noqa: ANN401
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


def _clear_saved_renames(preprocessor: Any) -> None:  # noqa: ANN401
    """Drop the rename map saved at training time; `load_policy` applies the caller's (as `lerobot-eval`)."""
    for step in getattr(preprocessor, "steps", ()):
        if hasattr(step, "rename_map"):
            step.rename_map = {}


def _unavailable(device: str, cause: str) -> BenchtopError:
    return BenchtopError(
        f"Device {device!r} is not available.",
        cause=f"{cause}.",
        fix="Run `uv run benchtop doctor` to see what torch can use, or pass --device cpu.",
    )


def _missing_extra(policy_type: str | None, exc: ImportError) -> BenchtopError:
    if policy_type is None:
        return BenchtopError(
            f"Reading the checkpoint needs a package that is not installed: {exc}",
            cause="LeRobot (or one of its dependencies) is missing from this environment.",
            fix="Run `uv sync`, then `uv run benchtop doctor`.",
        )
    return BenchtopError(
        f"Loading the {policy_type} policy needs a package that is not installed: {exc}",
        cause="Some LeRobot policies need an extra; Diffusion, for example, needs `diffusers`.",
        fix=f"Install the extra, for example `uv add 'lerobot[{policy_type}]==0.7.*'`, then rerun.",
    )


def _unreadable(source: str, exc: BaseException) -> BenchtopError:
    return BenchtopError(
        f"Could not load the checkpoint at {source!r}: {type(exc).__name__}: {exc}",
        cause="A file is missing or damaged, or the checkpoint was saved by a different LeRobot version "
        "(policies need config.json, model.safetensors and the policy_preprocessor/postprocessor files).",
        fix="Re-save it with LeRobot 0.7 (lerobot-train writes all of these) or use another checkpoint.",
    )
