# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The doctor's render probe reports each failure stage as one JSON line, without a real GL backend."""

from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from benchtop_lab.doctor import render_probe


class _Renderer:
    """Stands in for `mujoco.Renderer`, returning a fixed image and recording that it was closed."""

    closed = False

    def __init__(self, image: np.ndarray[Any, Any] | Exception) -> None:
        self.image = image

    def update_scene(self, data: object, camera: str) -> None:
        assert camera == "probe"

    def render(self) -> np.ndarray[Any, Any]:
        if isinstance(self.image, Exception):
            raise self.image
        return self.image

    def close(self) -> None:
        _Renderer.closed = True


def _fake_mujoco(image: np.ndarray[Any, Any] | Exception) -> ModuleType:
    module = ModuleType("mujoco")
    module.MjModel = SimpleNamespace(from_xml_string=lambda xml: ("model", xml))  # type: ignore[attr-defined]
    module.MjData = lambda model: "data"  # type: ignore[attr-defined]
    module.mj_forward = lambda model, data: None  # type: ignore[attr-defined]
    module.Renderer = lambda model, height, width: _Renderer(image)  # type: ignore[attr-defined]
    return module


def _scene(colours: int) -> np.ndarray[Any, Any]:
    image = np.zeros((render_probe.SIZE, render_probe.SIZE, 3), dtype=np.uint8)
    for index in range(1, colours):
        image[index, 0] = (index, 0, 0)
    return image


def _run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], module: object
) -> tuple[int, Any]:
    monkeypatch.setitem(sys.modules, "mujoco", module)
    status = render_probe.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    return status, json.loads(lines[0])


def test_render_test_scene_counts_colours_and_closes_the_renderer() -> None:
    _Renderer.closed = False
    result = render_probe.render_test_scene(_fake_mujoco(_scene(5)))
    assert result == {"shape": [64, 64, 3], "dtype": "uint8", "colours": 5}
    assert _Renderer.closed


def test_render_test_scene_closes_the_renderer_when_rendering_fails() -> None:
    _Renderer.closed = False
    with pytest.raises(RuntimeError, match="EGL"):
        render_probe.render_test_scene(_fake_mujoco(RuntimeError("EGL init failed")))
    assert _Renderer.closed


def test_a_good_image_passes(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    status, payload = _run(monkeypatch, capsys, _fake_mujoco(_scene(3)))
    assert status == 0
    assert payload == {"ok": True, "stage": "render", "shape": [64, 64, 3], "dtype": "uint8", "colours": 3}


def test_a_blank_image_fails(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    status, payload = _run(monkeypatch, capsys, _fake_mujoco(_scene(1)))
    assert status == 1
    assert payload["ok"] is False
    assert payload["colours"] == 1


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((32, 64, 3), dtype=np.uint8),
        np.zeros((64, 64, 4), dtype=np.uint8),
        np.arange(64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3),
    ],
)
def test_a_wrong_shape_or_dtype_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], image: np.ndarray[Any, Any]
) -> None:
    image = image.copy()
    image.reshape(-1)[:2] = 7  # at least two colours, so only the shape or dtype is wrong
    status, payload = _run(monkeypatch, capsys, _fake_mujoco(image))
    assert status == 1
    assert payload["ok"] is False


def test_a_render_error_is_reported_on_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    error = RuntimeError("gladLoadGL error\nsecond line of detail")
    status, payload = _run(monkeypatch, capsys, _fake_mujoco(error))
    assert status == 1
    assert payload == {"ok": False, "stage": "render", "error": "RuntimeError: gladLoadGL error"}


def test_an_import_error_is_reported_as_the_import_stage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    status, payload = _run(monkeypatch, capsys, None)
    assert status == 1
    assert payload["ok"] is False
    assert payload["stage"] == "import"
    assert payload["error"].startswith(("ImportError", "ModuleNotFoundError"))
