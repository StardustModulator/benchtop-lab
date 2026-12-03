# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Where `benchtop teleop`'s inputs come from: the terminal's keys, a key script, or a gamepad.

Every source answers `poll(steps)` once per control step with what happened since the last call: `Jog`s and
`Event`s (keys), or `ToolDelta`s (a gamepad's sticks, already scaled to one step). The meaning of a key is
`benchtop_sim.teleop.keys`; this module only reads devices.

* `TerminalKeys` reads the keyboard of the terminal the command runs in (no window focus needed, works over
  SSH). Keys arrive as the terminal sends them: one press, then auto-repeat while held.
* `ScriptedKeys` replays a fixed list of key presses, one entry per step (tests, lessons, `--keys-from`).
* `PygameGamepad` reads a game controller through `pygame`, when it is installed (it is optional and not a
  Benchtop dependency).
"""

from __future__ import annotations

import os
import re
import sys
from typing import TYPE_CHECKING, Any, Final, Protocol, Self

from benchtop_core.errors import BenchtopError
from benchtop_sim.teleop import ToolDelta, gamepad_input, lookup

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path
    from types import TracebackType

    from benchtop_sim.teleop import JogSteps, KeyAction

__all__ = [
    "InputSource",
    "PygameGamepad",
    "ScriptedKeys",
    "TerminalKeys",
    "open_gamepad",
    "parse_keys",
    "read_key_script",
]

_ESC: Final = "\x1b"
_ARROWS: Final = {"A": "up", "B": "down", "C": "right", "D": "left"}
_NAMED: Final = {
    "\r": "enter",
    "\n": "enter",
    " ": "space",
    "\x7f": "backspace",
    "\x08": "backspace",
    "\t": "tab",
}
_UNFINISHED: Final = re.compile(r"\x1b(?:[\[O][0-9;]*)?$")
"""An `ESC`, or an escape sequence without its final character, at the end of a read."""
_MAX_WAIT: Final = 100_000
"""Longest `wait N` in a key script, steps (about 55 minutes at 30 fps)."""
_WINDOWS_ARROWS: Final = {"H": "up", "P": "down", "K": "left", "M": "right"}


class InputSource(Protocol):
    """Anything `record_teleop` can read inputs from."""

    name: str
    """Stored with every episode (`keyboard`, `gamepad`, `script`)."""

    def poll(self, steps: JogSteps) -> list[KeyAction | ToolDelta]:
        """Everything that happened since the last call (`steps` scales continuous inputs)."""
        ...

    def close(self) -> None:
        """Release the device (restore the terminal)."""
        ...


def parse_keys(text: str) -> list[str]:
    r"""Split what a terminal sent into key names (`w`, `enter`, `up`, `escape`, ...).

    Arrow keys arrive as escape sequences (`ESC [ A`); other sequences (function keys, modifiers) and Alt+key
    (`ESC` then the key) are dropped; an `ESC` at the end of the text, or before another `ESC`, is the Escape
    key. Control characters without a meaning are dropped. `TerminalKeys` holds an `ESC` (or an unfinished
    sequence) at the end of a read back for one poll, so a sequence split across two reads stays whole.

    Examples:
        >>> parse_keys("w\x1b[Aq\r\x1bw\x1b")
        ['w', 'up', 'q', 'enter', 'escape']
    """
    keys: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == _ESC:
            index = _escape(text, index, keys)
            continue
        if char in _NAMED:
            keys.append(_NAMED[char])
        elif char.isprintable():
            keys.append(char)
        index += 1
    return keys


def _escape(text: str, index: int, keys: list[str]) -> int:
    """Parse the escape sequence at `index`; return the index after it."""
    rest = text[index + 1 :]
    if not rest or rest[0] == _ESC:
        keys.append("escape")
        return index + 1
    if rest[0] not in "[O":
        return index + 2  # Alt+key arrives as ESC + key: neither a quit nor a jog
    # CSI / SS3: parameters (digits and ';'), then one final letter or '~'.
    end = index + 2
    while end < len(text) and (text[end].isdigit() or text[end] == ";"):
        end += 1
    if end < len(text):
        final = text[end]
        if final in _ARROWS and end == index + 2:
            keys.append(_ARROWS[final])
        return end + 1
    return end


def _actions(keys: Iterable[str]) -> list[KeyAction | ToolDelta]:
    return [action for key in keys if (action := lookup(key)) is not None]


class ScriptedKeys:
    """Replays key presses: entry `k` is what is pressed at step `k` (`None` or `""` presses nothing).

    An entry may hold several keys separated by spaces (`"w w"` presses `w` twice in one step). When the
    script runs out, it presses `escape` (quit), so a recording always ends.

    Args:
        script: One entry per control step.
    """

    name = "script"

    def __init__(self, script: Sequence[str | None]) -> None:
        self._script = list(script)
        self._index = 0

    def poll(self, steps: JogSteps) -> list[KeyAction | ToolDelta]:
        """The next entry's actions (`quit` after the end)."""
        if self._index >= len(self._script):
            return ["quit"]
        entry = self._script[self._index] or ""
        self._index += 1
        return _actions(entry.split())

    def close(self) -> None:
        """Nothing to release."""


def read_key_script(path: Path) -> list[str | None]:
    """Read a key script: one line per control step, keys separated by spaces, `#` starts a comment.

    A line `wait N` (or `. N`) is `N` steps without a key; an empty line is one step without a key.

    Raises:
        BenchtopError: If the file cannot be read or names a key that does nothing.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise BenchtopError(
            f"Cannot read the key script {path}.",
            cause=str(exc),
            fix="check the path given to --keys-from.",
        ) from exc
    script: list[str | None] = []
    for number, raw in enumerate(lines, start=1):
        line = raw.split("#", 1)[0].strip()
        words = line.split()
        if len(words) == 2 and words[0] in {"wait", "."} and words[1].isdigit():  # noqa: PLR2004
            if int(words[1]) > _MAX_WAIT:
                raise BenchtopError(
                    f"Line {number} of {path} waits {int(words[1]):,} steps.",
                    cause=f"a key script waits at most {_MAX_WAIT:,} steps (about 55 minutes) at a time.",
                    fix="split the wait over several lines, or shorten it.",
                )
            script.extend([None] * int(words[1]))
            continue
        unknown = [w for w in words if lookup(w) is None]
        if unknown:
            raise BenchtopError(
                f"Line {number} of {path} names keys that do nothing: {', '.join(unknown)}.",
                cause="a key script uses the names of `benchtop teleop`'s keys (w, enter, backspace, ...).",
                fix="see the key table in: benchtop teleop --help",
            )
        script.append(line or None)
    return script


class TerminalKeys:
    """Reads key presses from the controlling terminal without waiting (POSIX cbreak mode, or Windows).

    Use it as a context manager: the terminal's settings are restored on exit, also after Ctrl-C.

    Raises:
        BenchtopError: If standard input is not an interactive terminal.
    """

    name = "keyboard"

    def __init__(self) -> None:
        if not sys.stdin.isatty():
            raise BenchtopError(
                "benchtop teleop needs an interactive terminal to read the keyboard.",
                cause="standard input is a pipe or a file, not a terminal.",
                fix="run it in a terminal window, or replay keys with --keys-from FILE.",
            )
        self._fd = sys.stdin.fileno()
        self._saved: Any = None
        self._pending = ""
        if os.name == "posix":
            import termios  # noqa: PLC0415
            import tty  # noqa: PLC0415

            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)

    def poll(self, steps: JogSteps) -> list[KeyAction | ToolDelta]:
        """The keys pressed since the last call."""
        new = self._read()
        text, self._pending = self._pending + new, ""
        tail = _UNFINISHED.search(text)
        if tail is not None and new:
            # Hold it for one poll: the rest of the sequence may still be on its way (tmux, SSH).
            text, self._pending = text[: tail.start()], tail.group()
        return _actions(parse_keys(text))

    def _read(self) -> str:
        if os.name != "posix":  # pragma: no cover - Windows console
            return _read_windows()
        import select  # noqa: PLC0415

        chunks: list[bytes] = []
        while select.select([self._fd], [], [], 0)[0]:
            chunk = os.read(self._fd, 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8", errors="ignore")

    def close(self) -> None:
        """Restore the terminal's settings. Idempotent."""
        if self._saved is not None:
            import termios  # noqa: PLC0415

            termios.tcsetattr(
                self._fd, termios.TCSAFLUSH, self._saved
            )  # unread repeats stay out of the shell
            self._saved = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _read_windows() -> str:  # pragma: no cover - Windows console
    import msvcrt  # type: ignore[import-not-found,unused-ignore]  # noqa: PLC0415

    text: list[str] = []
    while msvcrt.kbhit():  # type: ignore[attr-defined,unused-ignore]
        char = msvcrt.getwch()  # type: ignore[attr-defined,unused-ignore]
        if char in {"\x00", "\xe0"}:  # arrow and function keys: a prefix, then a code
            code = msvcrt.getwch()  # type: ignore[attr-defined,unused-ignore]
            arrow = _WINDOWS_ARROWS.get(code)
            if arrow is not None:
                text.append({"up": "\x1b[A", "down": "\x1b[B", "right": "\x1b[C", "left": "\x1b[D"}[arrow])
            continue
        text.append(char)
    return "".join(text)


class PygameGamepad:
    """A game controller read through `pygame`'s SDL game-controller API (the standard pad layout).

    Args:
        pygame: The imported `pygame` module.
        controller: An opened `pygame._sdl2.controller.Controller`.
        fps: Control rate, steps per second.
    """

    name = "gamepad"
    _AXES: Final = 6
    _BUTTONS: Final = 15

    def __init__(self, pygame: Any, controller: Any, fps: int = 30) -> None:  # noqa: ANN401
        self._pygame = pygame
        self._controller = controller
        self._fps = fps
        self._previous: list[bool] = [False] * self._BUTTONS
        self.device = str(getattr(controller, "name", "game controller"))

    def poll(self, steps: JogSteps) -> list[KeyAction | ToolDelta]:
        """This step's stick motion and the buttons pressed since the last call."""
        try:
            self._pygame.event.pump()
        except self._pygame.error as exc:
            raise BenchtopError(
                "Lost the gamepad: pygame could not read its events.",
                cause=str(exc),
                fix="run with --input keyboard, or plug the controller in again.",
            ) from exc
        axes = [self._controller.get_axis(i) / 32767.0 for i in range(self._AXES)]
        buttons = [bool(self._controller.get_button(i)) for i in range(self._BUTTONS)]
        delta, events = gamepad_input(axes, buttons, self._previous, steps=steps, fps=self._fps)
        self._previous = buttons
        out: list[KeyAction | ToolDelta] = list(events)
        if not delta.is_zero:
            out.insert(0, delta)
        return out

    def close(self) -> None:
        """Release the controller."""
        self._controller.quit()


def open_gamepad(fps: int = 30) -> PygameGamepad | None:
    """The first connected game controller, or `None` when `pygame` is missing or no pad is plugged in."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")  # no banner on stdout (it would break --json)
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # events still pump without a display
    try:
        import pygame  # type: ignore[import-not-found,unused-ignore]  # noqa: PLC0415
        from pygame._sdl2 import controller  # type: ignore[import-not-found,unused-ignore]  # noqa: PLC0415
    except ImportError:
        return None
    pygame.init()
    controller.init()
    for index in range(controller.get_count()):
        if controller.is_controller(index):
            return PygameGamepad(pygame, controller.Controller(index), fps)
    return None
