# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""A lazily created offscreen renderer for the environment's cameras.

The OpenGL context is created on the first `render()`, not when the renderer object is made. An
environment can therefore be constructed in one process and used in another (Gymnasium's
`AsyncVectorEnv`, LeRobot's async evaluation) and state-only use never touches OpenGL at all.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import mujoco

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

__all__ = ["CameraRenderer", "RenderingUnavailableError", "open_renderer"]


class RenderingUnavailableError(RuntimeError):
    """No offscreen OpenGL context could be created (no `MUJOCO_GL` backend that works here)."""


class CameraRenderer:
    """Render named cameras of one model at a fixed image size.

    Args:
        model: The compiled model. Its offscreen buffer must be at least `width` by `height`.
        height: Image height in pixels.
        width: Image width in pixels.

    Raises:
        ValueError: If the size is not positive or exceeds the model's offscreen buffer.
    """

    def __init__(self, model: mujoco.MjModel, height: int, width: int) -> None:
        buffer = (int(model.vis.global_.offheight), int(model.vis.global_.offwidth))
        if height <= 0 or width <= 0 or height > buffer[0] or width > buffer[1]:
            raise ValueError(
                f"Image size {height}x{width} (height x width) does not fit the model's offscreen buffer "
                f"of {buffer[0]}x{buffer[1]}; choose a size between 1x1 and {buffer[0]}x{buffer[1]}."
            )
        self._model = model
        self._height = height
        self._width = width
        self._renderer: mujoco.Renderer | None = None
        self._closed = False

    def __getstate__(self) -> dict[str, object]:
        # An OpenGL context cannot cross processes: pickle without it, and reopen lazily on the other side.
        state = dict(self.__dict__)
        state["_renderer"] = None
        return state

    @property
    def is_open(self) -> bool:
        """Whether the OpenGL context exists (it is created by the first `render()`)."""
        return self._renderer is not None

    def render(self, data: mujoco.MjData, camera: str) -> npt.NDArray[np.uint8]:
        """Render one camera.

        Args:
            data: The simulation state to draw.
            camera: Camera name in the model.

        Returns:
            A new `(height, width, 3)` `uint8` RGB image.

        Raises:
            RuntimeError: If the renderer was closed.
            RenderingUnavailableError: If no offscreen OpenGL context can be created.
        """
        if self._closed:
            raise RuntimeError("This renderer was closed; create the environment again to render.")
        if self._renderer is None:
            self._renderer = self._open()
        self._renderer.update_scene(data, camera=camera)
        image: npt.NDArray[np.uint8] = self._renderer.render()
        return image

    def close(self) -> None:
        """Release the OpenGL context. Safe to call more than once, and before any render."""
        self._closed = True
        renderer, self._renderer = self._renderer, None
        if renderer is not None:
            renderer.close()

    def _open(self) -> mujoco.Renderer:
        return open_renderer(self._model, height=self._height, width=self._width)


def open_renderer(model: mujoco.MjModel, height: int, width: int) -> mujoco.Renderer:
    """Create a `mujoco.Renderer`, explaining a missing OpenGL backend.

    Raises:
        RenderingUnavailableError: If no offscreen OpenGL context can be created.
    """
    try:
        return mujoco.Renderer(model, height=height, width=width)
    except Exception as error:  # MuJoCo raises plain exceptions for GL failures.
        backend = os.environ.get("MUJOCO_GL", "<unset>")
        raise RenderingUnavailableError(
            f"Could not create an offscreen OpenGL context for rendering (MUJOCO_GL={backend}): {error}. "
            "On a headless Linux machine set MUJOCO_GL=egl (or MUJOCO_GL=osmesa without a GPU) before "
            "starting Python, then run `uv run benchtop doctor` to check rendering."
        ) from error
