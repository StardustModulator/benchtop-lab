# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Loading pretrained LeRobot policies with their processors, reduced to NumPy in and out (ADR-034).

`load_policy` repeats what `lerobot-eval` does for one environment: the saved pre-processor (rename, batch,
device, normalise), `select_action` under `torch.inference_mode` (and `torch.autocast` when the config asks
for `use_amp`), `PolicyOutput` or tensor returns through `policy_output_to_transition`, and the saved
post-processor (unnormalise, back to the CPU). On top of that it seeds torch per episode, because Diffusion
draws its noise from torch's global generator, and it queues an action chunk when a policy returns several
steps at once. Finding the checkpoint and reading its card live in `_policy_card`.

`lerobot` and `torch` are imported only inside the functions that need them (PLAN §11).
"""

from __future__ import annotations

import contextlib
import io
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from benchtop_core.compat import _policy_card as card_module
from benchtop_core.compat._policy_card import (
    ENV_STATE_KEY,
    IMAGE_PREFIX,
    STATE_KEY,
    PolicyCard,
    missing_extra,
    unreadable,
)
from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

__all__ = ["LoadedPolicy", "action_steps", "load_policy", "to_lerobot_batch"]

_RGB = 3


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
    source = card_module.locate(path)
    chosen = card_module.resolve_device(device)
    config = card_module.read_config(source)
    card = card_module.card_from_config(config)
    renames = dict(rename_map or {})
    torch = card_module.torch_module()
    if threads is not None:
        torch.set_num_threads(threads)
    config.device = chosen
    # ACT, Diffusion and VQ-BeT build their vision backbone from torchvision's ImageNet weights (a download)
    # before the checkpoint's own weights replace every parameter. Skipping it changes nothing in the loaded
    # model and lets a checkpoint load offline (the grader container runs with no network, ADR-036).
    if getattr(config, "pretrained_backbone_weights", None) is not None:
        config.pretrained_backbone_weights = None
    if getattr(config, "use_peft", False) and Path(source, "adapter_config.json").is_file():
        raise BenchtopError(
            f"{source!r} is a PEFT adapter, which Benchtop Lab cannot grade yet.",
            cause="An adapter holds only the fine-tuned weights; the base model is loaded from elsewhere.",
            fix="Merge the adapter into the base model and save a full checkpoint, then grade that folder.",
        )
    try:
        from lerobot.policies import make_pre_post_processors  # noqa: PLC0415  (lazy: imports torch)
        from lerobot.policies.factory import get_policy_class  # noqa: PLC0415  (lazy: imports torch)
        from lerobot.processor import bind_relative_anchor  # noqa: PLC0415  (lazy: imports torch)

        # LeRobot prints "Loading weights from local directory" to stdout; it would break the grader's
        # progress lines, so it is swallowed. redirect_stdout swaps sys.stdout for the whole process, but
        # only while the weights load, before any episode or progress refresh of this worker.
        with contextlib.redirect_stdout(io.StringIO()):
            policy = get_policy_class(config.type).from_pretrained(source, config=config)
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=source,
            preprocessor_overrides={"device_processor": {"device": chosen}},
        )
    except ImportError as exc:
        raise missing_extra(config.type, exc) from exc
    except Exception as exc:
        raise unreadable(source, exc) from exc
    policy.eval()
    _clear_saved_renames(preprocessor)
    bind_relative_anchor(policy, preprocessor)
    return _LeRobotPolicy(
        policy,
        preprocessor,
        postprocessor,
        card=card,
        device=chosen,
        rename_map=renames,
        amp=bool(getattr(config, "use_amp", False)),
    )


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
        amp: bool = False,
    ) -> None:
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self.card = card
        self.device = device
        self._rename_map = rename_map
        self._queue: deque[npt.NDArray[np.float32]] = deque()
        self._amp = amp

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            card_module.torch_module().manual_seed(seed)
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

        torch = card_module.torch_module()
        batch: dict[str, object] = {
            self._rename_map.get(key, key): value for key, value in to_lerobot_batch(observation).items()
        }
        batch["task"] = [task]
        # lerobot-eval runs under torch.autocast when the policy config sets use_amp; so does this.
        amp = torch.autocast(device_type=self.device.split(":")[0]) if self._amp else contextlib.nullcontext()
        with torch.inference_mode(), amp:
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
    torch = card_module.torch_module()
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


def _clear_saved_renames(preprocessor: Any) -> None:  # noqa: ANN401
    """Drop the rename map saved at training time; `load_policy` applies the caller's (as `lerobot-eval`)."""
    for step in getattr(preprocessor, "steps", ()):
        if hasattr(step, "rename_map"):
            step.rename_map = {}
