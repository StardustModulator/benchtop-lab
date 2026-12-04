# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""An SO-101 motor bus in memory, for tests and rehearsals of the hardware tools (no serial port, no LeRobot).

The fake keeps the arm's *physical* pose: the angles an ideally calibrated arm would read. A calibration
error is an offset added to every reading (`offsets`), so two fakes placed in the same physical pose read
differently by the difference of their offsets, exactly as a real leader and follower do. With the torque on,
a goal moves the arm to where its own reading equals the goal (less an optional gravity `sag`), as a position
servo settles.
Every write is recorded in `writes`, so tests can prove a read-only tool wrote nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_core.compat._hardware import SO101_MOTORS, ArmBackend

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

__all__ = ["FakeSO101Bus"]

_ZERO: Final = (0.0,) * len(SO101_MOTORS)


def _six(values: Sequence[float], what: str) -> list[float]:
    if len(values) != len(SO101_MOTORS):
        raise ValueError(
            f"{what} needs {len(SO101_MOTORS)} values ({', '.join(SO101_MOTORS)}), got {len(values)}"
        )
    return [float(value) for value in values]


class FakeSO101Bus:
    """An in-memory SO-101 bus with LeRobot's `SerialMotorsBus` methods (`benchtop_core.compat.MotorBus`).

    Attributes:
        pose: Physical joint angles, `SO101_MOTORS` order (degrees; gripper 0–100).
        offsets: Calibration error per joint, added to every reading.
        sag: How far below its goal each joint settles with the torque on (gravity), in reading units.
        noise: Standard deviation of the reading noise (needs `rng`).
        torque: Torque state per joint.
        calibrated: What `is_calibrated` answers (whether the motors hold the file's calibration).
        writes: Every register write, in order: `(register, {motor: value})`.
        connect_error: Raised by `connect()` when set (an unplugged arm, a wrong port).
    """

    def __init__(
        self,
        *,
        pose: Sequence[float] = _ZERO,
        offsets: Sequence[float] = _ZERO,
        sag: Sequence[float] = _ZERO,
        noise: float = 0.0,
        rng: np.random.Generator | None = None,
        torque: bool = False,
        calibrated: bool = True,
        connect_error: Exception | None = None,
    ) -> None:
        """Create a disconnected bus; see the class attributes for the arguments."""
        if noise and rng is None:
            raise ValueError("noise needs an rng (numpy.random.Generator) so readings are reproducible")
        self.pose = _six(pose, "pose")
        self.offsets = _six(offsets, "offsets")
        self.sag = _six(sag, "sag")
        self.noise = float(noise)
        self.rng = rng
        self.torque = dict.fromkeys(SO101_MOTORS, torque)
        self.calibrated = calibrated
        self.connect_error = connect_error
        self.writes: list[tuple[str, dict[str, float]]] = []
        self.reads = 0
        self._connected = False

    def backend(self) -> ArmBackend:
        """This bus as an `ArmBackend`; its `configure` turns every torque on, like LeRobot's."""
        return ArmBackend(bus=self, configure=self._configure)

    def place(self, pose: Sequence[float]) -> None:
        """Move the arm by hand to a physical pose (only possible with every torque off)."""
        if any(self.torque.values()):
            raise RuntimeError("the torque is on: the joints resist being moved by hand")
        self.pose = _six(pose, "pose")

    @property
    def is_connected(self) -> bool:
        """Whether `connect()` was called and `disconnect()` was not."""
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        """The `calibrated` attribute (a register read on a real bus)."""
        self._check_connected()
        return self.calibrated

    def connect(self, handshake: bool = True) -> None:
        """Open the fake port, or raise `connect_error`."""
        if self._connected:
            raise RuntimeError("already connected")
        if self.connect_error is not None:
            raise self.connect_error
        self._connected = True

    def disconnect(self, disable_torque: bool = True) -> None:
        """Close the fake port, turning the torque off first unless `disable_torque` is false."""
        if not self._connected:
            return
        if disable_torque:
            self.disable_torque()
        self._connected = False

    def _check_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("the bus is not connected")

    def _reading(self, index: int) -> float:
        value = self.pose[index] + self.offsets[index]
        if self.noise and self.rng is not None:
            value += float(self.rng.normal(0.0, self.noise))
        return value

    def sync_read(
        self,
        data_name: str,
        motors: str | Sequence[str] | None = None,
        *,
        normalize: bool = True,
        num_retry: int = 0,
    ) -> dict[str, float]:
        """`Present_Position` (physical pose + offset + noise) or `Torque_Enable` (0/1)."""
        self._check_connected()
        self.reads += 1
        names = SO101_MOTORS if motors is None else ((motors,) if isinstance(motors, str) else tuple(motors))
        if data_name == "Present_Position":
            return {name: self._reading(SO101_MOTORS.index(name)) for name in names}
        if data_name == "Torque_Enable":
            return {name: float(self.torque[name]) for name in names}
        raise KeyError(f"the fake bus does not model register {data_name!r}")

    def sync_write(
        self,
        data_name: str,
        values: float | dict[str, float],
        *,
        normalize: bool = True,
        num_retry: int = 0,
    ) -> None:
        """Record a write; a `Goal_Position` moves every joint whose torque is on."""
        self._check_connected()
        goals = (
            dict.fromkeys(SO101_MOTORS, float(values)) if isinstance(values, int | float) else dict(values)
        )
        self.writes.append((data_name, goals))
        if data_name == "Goal_Position":
            for name, goal in goals.items():
                index = SO101_MOTORS.index(name)
                if self.torque[name]:
                    self.pose[index] = goal - self.offsets[index] - self.sag[index]

    def disable_torque(self, motors: str | list[str] | None = None, num_retry: int = 0) -> None:
        """Turn the torque off (recorded as a `Torque_Enable` write)."""
        self._check_connected()
        names = SO101_MOTORS if motors is None else ((motors,) if isinstance(motors, str) else tuple(motors))
        self.writes.append(("Torque_Enable", dict.fromkeys(names, 0.0)))
        for name in names:
            self.torque[name] = False

    def _configure(self) -> None:
        """Like LeRobot's `SOFollower.configure`: torque off, motor settings, torque back on."""
        self._check_connected()
        self.disable_torque()
        self.writes.append(("Configure", {}))
        self.writes.append(("Torque_Enable", dict.fromkeys(SO101_MOTORS, 1.0)))
        for name in SO101_MOTORS:
            self.torque[name] = True
