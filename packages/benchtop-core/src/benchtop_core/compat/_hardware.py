# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Hardware access for `benchtop_real`: SO-101 arms, read-only unless asked (ARCHITECTURE §6).

LeRobot's own `SOFollower.connect()` is not read-only: it may start an interactive calibration that writes the
motors' EEPROM, writes PID gains and torque limits, and leaves the torque on. Benchtop's hardware tools only
need to *read* joint positions, so `connect_so101` opens LeRobot's motor bus for the arm (`SerialMotorsBus`,
with the calibration file `lerobot-calibrate` saved) and nothing else:

- **Read-only by default.** Without `allow_motion=True` the arm reads positions, the torque state and whether
  the motors hold the calibration in the file. Every method that writes raises `MotionNotAllowedError`, and
  closing the arm closes the port without touching the torque.
- **Motion is explicit.** With `allow_motion=True` (followers only), `hold()` first sets each motor's goal to
  where it already is, then runs LeRobot's `configure()` (which turns the torque on), so turning the torque on
  never makes the arm jump; `command()` sends absolute targets; `release()` turns the torque off.

Tests and `benchtop real calib-check --rehearse` pass an `ArmBackend` around an in-memory bus
(`benchtop_core.compat.FakeSO101Bus`) instead of opening a serial port.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, Self

from benchtop_core.errors import BenchtopError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from types import TracebackType

__all__ = [
    "SO101_MOTORS",
    "ArmBackend",
    "ArmRole",
    "MotionNotAllowedError",
    "MotorBus",
    "SO101Arm",
    "calibrate_command",
    "calibration_file",
    "connect_so101",
]

SO101_MOTORS: Final[tuple[str, ...]] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
"""Motor names in LeRobot's order; readings are keyed `<motor>.pos` (degrees; gripper 0 closed, 100 open)."""

ArmRole = Literal["follower", "leader"]
"""`follower`: the motorised arm a policy drives. `leader`: the passive arm a person moves by hand."""

READ_RETRIES: Final = 2
"""Extra attempts when a read returns a corrupted packet (LeRobot's own default, `num_read_retries`)."""

_LEROBOT_TYPE: Final[dict[str, tuple[str, str, str]]] = {
    # role: (LeRobot calibration folder, class name, CLI flag prefix)
    "follower": ("robots/so_follower", "so101_follower", "robot"),
    "leader": ("teleoperators/so_leader", "so101_leader", "teleop"),
}


class MotorBus(Protocol):
    """The part of LeRobot's `SerialMotorsBus` Benchtop uses (pinned by the compat contract tests)."""

    @property
    def is_connected(self) -> bool:
        """Whether the serial port is open."""
        ...

    @property
    def is_calibrated(self) -> bool:
        """Whether the motors hold the calibration the bus was built with (reads registers only)."""
        ...

    def connect(self, handshake: bool = True) -> None:
        """Open the port and check every motor answers."""
        ...

    def disconnect(self, disable_torque: bool = True) -> None:
        """Close the port, by default turning every motor's torque off first."""
        ...

    def sync_read(
        self,
        data_name: str,
        motors: str | Sequence[str] | None = None,
        *,
        normalize: bool = True,
        num_retry: int = 0,
    ) -> dict[str, float]:
        """Read one register of several motors."""
        ...

    def sync_write(
        self,
        data_name: str,
        values: float | dict[str, float],
        *,
        normalize: bool = True,
        num_retry: int = 0,
    ) -> None:
        """Write one register of several motors."""
        ...

    def disable_torque(self, motors: str | list[str] | None = None, num_retry: int = 0) -> None:
        """Turn the torque of the motors off."""
        ...


@dataclass(frozen=True, slots=True)
class ArmBackend:
    """What an `SO101Arm` talks to.

    Attributes:
        bus: The motor bus, not yet connected.
        configure: Prepares the motors for position control and turns the torque on (LeRobot's
            `SOFollower.configure`). Called only by `SO101Arm.hold`, after the goals are set to where the
            motors already are.
    """

    bus: MotorBus
    configure: Callable[[], None]


class MotionNotAllowedError(BenchtopError):
    """A read-only arm was asked to move, or a leader arm was opened for motion."""


def calibrate_command(role: ArmRole, port: str, arm_id: str) -> str:
    """The `lerobot-calibrate` command line that (re)calibrates an arm."""
    _, kind, prefix = _LEROBOT_TYPE[role]
    return f"lerobot-calibrate --{prefix}.type={kind} --{prefix}.port={port} --{prefix}.id={arm_id}"


def calibration_file(role: ArmRole, arm_id: str, calibration_dir: Path | None = None) -> Path:
    """Where `lerobot-calibrate` saved an arm's calibration.

    Args:
        role: `follower` or `leader`.
        arm_id: The `id` the arm was calibrated with (`--robot.id` or `--teleop.id`).
        calibration_dir: The folder passed as `--robot.calibration_dir` / `--teleop.calibration_dir`, if any.
            Defaults to LeRobot's: `$HF_LEROBOT_CALIBRATION/robots/so_follower` for followers and
            `$HF_LEROBOT_CALIBRATION/teleoperators/so_leader` for leaders.

    Returns:
        `<folder>/<arm_id>.json`. The file may not exist.
    """
    if calibration_dir is None:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION  # noqa: PLC0415  (lazy)

        calibration_dir = Path(HF_LEROBOT_CALIBRATION) / _LEROBOT_TYPE[role][0]
    return calibration_dir / f"{arm_id}.json"


def _lerobot_backend(role: ArmRole, port: str, arm_id: str, calibration_dir: Path) -> ArmBackend:
    """LeRobot's bus for the arm, built from its calibration file; opens no port.

    `use_degrees=True` is passed explicitly: Benchtop's units are degrees (gripper 0–100) whatever LeRobot's
    default becomes.
    """
    from draccus.utils import DraccusException  # noqa: PLC0415  (LeRobot's config library)

    try:
        if role == "follower":
            from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig  # noqa: PLC0415

            robot = SOFollower(
                SOFollowerRobotConfig(port=port, id=arm_id, calibration_dir=calibration_dir, use_degrees=True)
            )
            return ArmBackend(bus=robot.bus, configure=robot.configure)
        from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig  # noqa: PLC0415

        leader = SOLeader(
            SOLeaderTeleopConfig(port=port, id=arm_id, calibration_dir=calibration_dir, use_degrees=True)
        )
        return ArmBackend(bus=leader.bus, configure=leader.configure)
    except ImportError as error:
        raise BenchtopError(
            f"Cannot talk to the SO-101 {role}: LeRobot's motor driver is not installed.",
            cause=f"{error}. Benchtop Lab installs LeRobot without its serial-motor extra.",
            fix='Install it next to Benchtop Lab: uv pip install "lerobot[feetech]>=0.7,<0.8"',
        ) from error
    except (ValueError, KeyError, TypeError, OSError, DraccusException) as error:  # LeRobot loading the file
        raise BenchtopError(
            f"Cannot read the calibration file of the SO-101 {role} '{arm_id}' "
            f"({calibration_dir / f'{arm_id}.json'}).",
            cause=f"{str(error).strip() or type(error).__name__} (the file is damaged or not a LeRobot "
            "calibration).",
            fix=f"Calibrate the arm again: {calibrate_command(role, port, arm_id)}",
        ) from error


def connect_so101(
    role: ArmRole,
    port: str,
    arm_id: str,
    *,
    calibration_dir: Path | None = None,
    allow_motion: bool = False,
    backend: ArmBackend | None = None,
) -> SO101Arm:
    """Open an SO-101 arm, read-only unless `allow_motion` is set.

    Nothing is written to the motors here: no calibration, no configuration, no torque change. An arm whose
    calibration file is missing is refused (run `lerobot-calibrate` first); whether the motors hold the
    calibration in the file is `SO101Arm.calibration_matches()`.

    Args:
        role: `follower` or `leader`.
        port: Serial port, e.g. `/dev/ttyACM0` (find it with `lerobot-find-port`).
        arm_id: The `id` the arm was calibrated with.
        calibration_dir: Folder of the calibration file; LeRobot's default when `None`.
        allow_motion: Allow `hold`, `command` and `release` (followers only). Callers must have shown the
            safety checklist and been given `--allow-motion` first.
        backend: The bus to use instead of LeRobot's serial bus (tests, rehearsals).

    Returns:
        The connected arm. Use it as a context manager, or call `close()`.

    Raises:
        MotionNotAllowedError: If `allow_motion` is asked for a leader arm.
        BenchtopError: If the calibration file is missing, LeRobot's motor driver is not installed, or the
            port cannot be opened or the motors do not answer.
    """
    if not arm_id.strip():
        raise BenchtopError(
            f"The SO-101 {role} needs an id.",
            cause="The id names the calibration file lerobot-calibrate saved (<id>.json).",
            fix=f"Pass the id you calibrated with, e.g. --{role}-id my_{role}.",
        )
    if allow_motion and role != "follower":
        raise MotionNotAllowedError(
            "Only the follower arm can be opened for motion.",
            cause="A leader arm is moved by hand; Benchtop Lab never drives it.",
            fix="Open the leader read-only (allow_motion=False).",
        )
    path = calibration_file(role, arm_id, calibration_dir)
    if not path.is_file():
        raise BenchtopError(
            f"No calibration file for the SO-101 {role} '{arm_id}' ({path}).",
            cause="The arm was not calibrated with this id, or was calibrated into another folder.",
            fix=f"Calibrate it: {calibrate_command(role, port, arm_id)}",
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()  # before the port opens: nothing to clean up
    if backend is None:
        backend = _lerobot_backend(role, port, arm_id, path.parent)
    try:
        backend.bus.connect(handshake=True)
    except (ConnectionError, OSError, RuntimeError) as error:
        raise BenchtopError(
            f"Cannot open the SO-101 {role} on {port}.",
            cause=f"{str(error).strip() or type(error).__name__} (wrong port, arm unpowered, or another "
            "program has the port).",
            fix="Find the port with lerobot-find-port, check the arm's power supply, and close other LeRobot "
            "commands.",
        ) from error
    try:
        return SO101Arm(
            role=role,
            port=port,
            arm_id=arm_id,
            calibration_path=path,
            backend=backend,
            allow_motion=allow_motion,
            calibration_sha256=digest,
        )
    except BaseException:
        backend.bus.disconnect(disable_torque=False)  # never leave the port open, never write
        raise


class SO101Arm:
    """A connected SO-101 arm (from `connect_so101`)."""

    def __init__(
        self,
        *,
        role: ArmRole,
        port: str,
        arm_id: str,
        calibration_path: Path,
        backend: ArmBackend,
        allow_motion: bool,
        calibration_sha256: str | None = None,
    ) -> None:
        """Wrap a connected bus; use `connect_so101` rather than calling this."""
        self.role: Final = role
        self.port: Final = port
        self.arm_id: Final = arm_id
        self.calibration_path: Final = calibration_path
        self.calibration_sha256: Final = (
            calibration_sha256 or hashlib.sha256(calibration_path.read_bytes()).hexdigest()
        )
        self.allow_motion: Final = allow_motion
        self._backend = backend
        self._torque_on = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def bus(self) -> MotorBus:
        """The underlying bus (read it; write only through this class)."""
        return self._backend.bus

    @property
    def holding(self) -> bool:
        """Whether this arm turned its torque on (`hold()`) and has not released it."""
        return self._torque_on

    def read_positions(self) -> dict[str, float]:
        """Present joint positions, keyed `<motor>.pos` in `SO101_MOTORS` order (degrees; gripper 0–100)."""
        values = self.bus.sync_read("Present_Position", num_retry=READ_RETRIES)
        return {f"{motor}.pos": float(values[motor]) for motor in SO101_MOTORS}

    def calibration_matches(self) -> bool:
        """Whether the motors hold the calibration in the file (homing offsets and limits; read-only)."""
        return bool(self.bus.is_calibrated)

    def torque_enabled(self) -> dict[str, bool]:
        """Which motors have their torque on (such a joint resists being moved by hand)."""
        values = self.bus.sync_read("Torque_Enable", normalize=False, num_retry=READ_RETRIES)
        return {motor: bool(values[motor]) for motor in SO101_MOTORS}

    def _require_motion(self, action: str) -> None:
        if not self.allow_motion:
            raise MotionNotAllowedError(
                f"Refusing to {action}: the SO-101 {self.role} '{self.arm_id}' was opened read-only.",
                cause="Commands that move a real arm need --allow-motion and the safety checklist.",
                fix="Re-run the command with --allow-motion after reading its safety checklist.",
            )

    def hold(self) -> None:
        """Turn the torque on where the arm already is (goals first, so nothing jumps). Motion only.

        The goals are copied from the present positions as raw servo values, so a reading the calibration
        would clamp is not moved either. LeRobot's `configure()` turns the torque off while it writes the
        motors' settings, so an arm whose torque is already on would drop for that moment: it is refused.

        Raises:
            MotionNotAllowedError: If the arm is read-only.
            BenchtopError: If any joint's torque is already on.
        """
        self._require_motion("turn the torque on")
        stiff = [motor for motor, on in self.torque_enabled().items() if on]
        if stiff:
            raise BenchtopError(
                f"The follower's torque is already on ({', '.join(stiff)}).",
                cause="Another program left it on; configuring the motors would let the arm drop for a "
                "moment.",
                fix="Hold the follower, unplug its power for five seconds and plug it back in (its motors "
                "start with the torque off), then run the command again.",
            )
        here = self.bus.sync_read("Present_Position", normalize=False, num_retry=READ_RETRIES)
        self.bus.sync_write("Goal_Position", {motor: here[motor] for motor in SO101_MOTORS}, normalize=False)
        self._torque_on = True  # set first: configure() turns the torque on even when it fails part-way
        self._backend.configure()

    def command(self, targets: Mapping[str, float]) -> None:
        """Send absolute joint targets, keyed `<motor>.pos` (all six). Motion only, after `hold()`.

        Raises:
            MotionNotAllowedError: If the arm is read-only.
            ValueError: If `hold()` was not called first, or a joint is missing.
        """
        self._require_motion("move the arm")
        if not self._torque_on:
            raise ValueError("call hold() before command(): the torque is off")
        missing = [f"{motor}.pos" for motor in SO101_MOTORS if f"{motor}.pos" not in targets]
        if missing:
            raise ValueError(f"targets lack {', '.join(missing)}")
        self.bus.sync_write(
            "Goal_Position", {motor: float(targets[f"{motor}.pos"]) for motor in SO101_MOTORS}
        )

    def release(self) -> None:
        """Turn the torque off: the arm goes limp and falls if nothing supports it. Motion only."""
        self._require_motion("turn the torque off")
        self.bus.disable_torque(num_retry=5)
        self._torque_on = False

    def close(self) -> None:
        """Close the port, turning the torque off only if this arm turned it on (and did not release it).

        A read-only arm, or a motion arm that never held, closes without writing anything: an arm found with
        its torque on is left as it was rather than dropped.
        """
        if self.bus.is_connected:
            self.bus.disconnect(disable_torque=self._torque_on)
        self._torque_on = False
