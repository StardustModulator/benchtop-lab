# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""What the training machine's accelerator is, and which mixed precision it can run (S39, ADR-050).

The GPU notebooks (`notebooks/`) print this before training and record it with their results. The precision
choice matters on the free GPUs: Kaggle's and Colab's NVIDIA T4 (compute capability 7.5) has no native
bfloat16 arithmetic, so a run that asks for `bf16` there is emulated and slow or fails, while `fp16` with a
gradient scaler runs on its tensor cores. Native bfloat16 starts with Ampere (compute capability 8.0).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

from benchtop_core.compat._policy_card import torch_module

__all__ = ["AcceleratorInfo", "MixedPrecision", "choose_precision", "describe_accelerator"]

MixedPrecision = Literal["no", "fp16", "bf16"]
"""LeRobot's `--accelerator.mixed_precision` values: full fp32, float16 with a gradient scaler, bfloat16."""

_BF16_NATIVE = (8, 0)
"""The first CUDA compute capability with native bfloat16 matrix maths (Ampere)."""

_GIB = 1024**3


@dataclass(frozen=True)
class AcceleratorInfo:
    """The device a training run would use.

    Attributes:
        device: `cuda`, `mps` or `cpu`.
        name: The GPU's name (`Tesla T4`), `Apple MPS`, or `CPU`.
        count: CUDA devices visible (Kaggle's "GPU T4 x2" shows 2), else 0.
        memory_gib: Total memory of the first CUDA device in GiB, or `None` when it is not a CUDA device.
        capability: CUDA compute capability `(major, minor)`, or `None`.
        torch_version: The torch version string.
        cuda_version: The CUDA version torch was built with, or `None` for a CPU-only build.
    """

    device: Literal["cuda", "mps", "cpu"]
    name: str
    count: int
    memory_gib: float | None
    capability: tuple[int, int] | None
    torch_version: str
    cuda_version: str | None

    @property
    def bf16_native(self) -> bool:
        """Whether the GPU does bfloat16 arithmetic natively (compute capability 8.0 or newer)."""
        return self.capability is not None and self.capability >= _BF16_NATIVE


def choose_precision(info: AcceleratorInfo) -> MixedPrecision:
    """The mixed precision a training run should use on `info`'s device.

    `bf16` on GPUs that compute it natively, `fp16` (with LeRobot's gradient scaler) on older CUDA GPUs such
    as the T4, and `no` (fp32) on the CPU and Apple MPS, where LeRobot does not use mixed precision.

    Args:
        info: The accelerator, from `describe_accelerator`.

    Returns:
        A value for `--accelerator.mixed_precision`.
    """
    if info.device != "cuda":
        return "no"
    return "bf16" if info.bf16_native else "fp16"


def describe_accelerator() -> AcceleratorInfo:
    """Look at the accelerator torch can use here: the first CUDA GPU, else Apple MPS, else the CPU.

    Returns:
        The accelerator's description.
    """
    torch = torch_module()
    version = str(torch.__version__)
    cuda_version = getattr(torch.version, "cuda", None)
    cuda_built = None if cuda_version is None else str(cuda_version)
    if bool(torch.cuda.is_available()):
        props = torch.cuda.get_device_properties(0)
        major, minor = torch.cuda.get_device_capability(0)
        return AcceleratorInfo(
            device="cuda",
            name=str(props.name),
            count=int(torch.cuda.device_count()),
            memory_gib=round(float(props.total_memory) / _GIB, 2),
            capability=(int(major), int(minor)),
            torch_version=version,
            cuda_version=cuda_built,
        )
    if _mps_available():
        return AcceleratorInfo("mps", "Apple MPS", 0, None, None, version, cuda_built)
    return AcceleratorInfo("cpu", "CPU", 0, None, None, version, cuda_built)


def _mps_available() -> bool:
    """Whether Apple MPS is usable, without torch's warning about Metal devices it skips.

    On a Mac whose only GPU lacks Metal 2.0 (GitHub's macOS VMs expose an "Apple Paravirtual device"), torch
    warns `Skipping device ... that does not support Metal 2.0` while probing. The answer (`False`) is what
    matters; the warning would only confuse a learner, and it fails test runs that treat warnings as errors.
    `warnings.catch_warnings` swaps process-wide state, so this is not thread-safe; call it from one thread
    (the CLI and the doctor do).
    """
    torch = torch_module()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Skipping device .*Metal", category=UserWarning)
        return bool(torch.backends.mps.is_available())
