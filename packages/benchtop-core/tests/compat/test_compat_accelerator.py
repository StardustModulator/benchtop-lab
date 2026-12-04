# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The accelerator probe and the mixed-precision choice (S39): T4 → fp16, Ampere → bf16, CPU/MPS → fp32."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from benchtop_core.compat import AcceleratorInfo, choose_precision, describe_accelerator
from benchtop_core.compat import _accelerator as accelerator_module


def _fake_torch(*, cuda: bool, mps: bool = False, capability: tuple[int, int] = (7, 5)) -> Any:
    name = "Tesla T4" if capability < (8, 0) else "NVIDIA A100"
    props = SimpleNamespace(name=name, total_memory=15_828_320_256)
    return SimpleNamespace(
        __version__="2.15.0",
        version=SimpleNamespace(cuda="12.8" if cuda else None),
        cuda=SimpleNamespace(
            is_available=lambda: cuda,
            get_device_properties=lambda _index: props,
            get_device_capability=lambda _index: capability,
            device_count=lambda: 2,
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


def _info(device: str = "cuda", capability: tuple[int, int] | None = (7, 5)) -> AcceleratorInfo:
    return AcceleratorInfo(device, "x", 1, 15.0, capability, "2.15.0", "12.8")  # type: ignore[arg-type]


def test_t4_has_no_native_bf16_so_training_uses_fp16() -> None:
    t4 = _info(capability=(7, 5))
    assert not t4.bf16_native
    assert choose_precision(t4) == "fp16"


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (9, 0)])
def test_ampere_and_newer_use_bf16(capability: tuple[int, int]) -> None:
    gpu = _info(capability=capability)
    assert gpu.bf16_native
    assert choose_precision(gpu) == "bf16"


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_cpu_and_mps_train_in_fp32(device: str) -> None:
    assert choose_precision(_info(device, None)) == "no"


def test_describe_a_t4(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accelerator_module, "torch_module", lambda: _fake_torch(cuda=True))
    info = describe_accelerator()
    assert info == AcceleratorInfo("cuda", "Tesla T4", 2, 14.74, (7, 5), "2.15.0", "12.8")
    assert choose_precision(info) == "fp16"


def test_describe_mps_and_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accelerator_module, "torch_module", lambda: _fake_torch(cuda=False, mps=True))
    assert describe_accelerator().device == "mps"
    monkeypatch.setattr(accelerator_module, "torch_module", lambda: _fake_torch(cuda=False))
    cpu = describe_accelerator()
    assert (cpu.device, cpu.name, cpu.count, cpu.memory_gib, cpu.capability, cpu.cuda_version) == (
        "cpu",
        "CPU",
        0,
        None,
        None,
        None,
    )


def test_describe_this_machine_without_fakes() -> None:
    info = describe_accelerator()
    assert info.device in {"cuda", "mps", "cpu"}
    assert info.torch_version
