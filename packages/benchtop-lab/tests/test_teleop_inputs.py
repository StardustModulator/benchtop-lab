# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop teleop` inputs: terminal key parsing, a real pseudo-terminal, key scripts, a fake gamepad."""

from __future__ import annotations

import os
import sys
import types
from typing import TYPE_CHECKING, Any

import pytest

from benchtop_core.errors import BenchtopError
from benchtop_lab.teleop import inputs
from benchtop_lab.teleop.inputs import (
    PygameGamepad,
    ScriptedKeys,
    TerminalKeys,
    open_gamepad,
    parse_keys,
    read_key_script,
)
from benchtop_sim.teleop import STEP_LEVELS, Jog, ToolDelta

if TYPE_CHECKING:
    from pathlib import Path

STEPS = STEP_LEVELS[1]


@pytest.mark.parametrize(
    ("text", "keys"),
    [
        ("wasd", ["w", "a", "s", "d"]),
        ("\x1b[A\x1b[B\x1b[C\x1b[D", ["up", "down", "right", "left"]),
        ("\x1bOA", ["up"]),  # application cursor mode
        ("\r\n \x7f\x08", ["enter", "enter", "space", "backspace", "backspace"]),
        ("\x1b", ["escape"]),
        ("\x1bw", ["escape", "w"]),
        ("\x1b[1;5A\x1b[15~q", ["q"]),  # Ctrl-arrow and F5: dropped
        ("\x1b[", []),  # a cut-off sequence
        ("\x01\x02\t", ["tab"]),  # named, but no action
        ("Wé", ["W", "é"]),
    ],
)
def test_parse_keys(text: str, keys: list[str]) -> None:
    assert parse_keys(text) == keys


def test_scripted_keys_replay_one_entry_per_step_then_quit() -> None:
    source = ScriptedKeys(["w", None, "enter w w", "", "nonsense escape"])
    assert source.poll(STEPS) == [Jog("x", 1)]
    assert source.poll(STEPS) == []
    assert source.poll(STEPS) == ["episode", Jog("x", 1), Jog("x", 1)]
    assert source.poll(STEPS) == []
    assert source.poll(STEPS) == ["quit"]  # unknown words are ignored
    assert source.poll(STEPS) == ["quit"]
    source.close()


def test_read_key_script(tmp_path: Path) -> None:
    path = tmp_path / "keys.txt"
    path.write_text("- enter  # start\nw\n\nwait 3\n. 1\nescape\n", encoding="utf-8")
    assert read_key_script(path) == ["- enter", "w", None, None, None, None, None, "escape"]


def test_read_key_script_errors_say_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(BenchtopError, match="Cannot read") as missing:
        read_key_script(tmp_path / "nope.txt")
    assert "--keys-from" in missing.value.fix
    bad = tmp_path / "bad.txt"
    bad.write_text("w\nwait five\nzz\n", encoding="utf-8")
    with pytest.raises(BenchtopError, match="Line 2") as error:
        read_key_script(bad)
    assert "wait, five" in error.value.what


def test_terminal_keys_need_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: False))
    with pytest.raises(BenchtopError, match="interactive terminal") as error:
        TerminalKeys()
    assert "--keys-from" in error.value.fix


@pytest.mark.skipif(os.name != "posix", reason="pseudo-terminals are POSIX")
def test_terminal_keys_read_a_real_terminal_and_restore_it(monkeypatch: pytest.MonkeyPatch) -> None:
    import pty
    import termios

    leader, follower = pty.openpty()
    try:
        stdin = os.fdopen(follower, "r", closefd=False)
        monkeypatch.setattr(sys, "stdin", stdin)
        before = termios.tcgetattr(follower)
        with TerminalKeys() as keys:
            assert keys.poll(STEPS) == []
            os.write(leader, b"w\x1b[D\r")
            assert keys.poll(STEPS) == [Jog("x", 1), Jog("y", 1), "episode"]
            assert not termios.tcgetattr(follower)[3] & termios.ICANON  # cbreak while reading
        assert termios.tcgetattr(follower) == before
        keys.close()  # idempotent
    finally:
        os.close(leader)
        os.close(follower)


class FakeController:
    def __init__(self, axes: list[int], buttons: list[int]) -> None:
        self.axes = axes
        self.buttons = buttons
        self.name = "Test Pad"
        self.closed = False

    def get_axis(self, index: int) -> int:
        return self.axes[index]

    def get_button(self, index: int) -> int:
        return self.buttons[index]

    def quit(self) -> None:
        self.closed = True


def fake_pygame(controllers: list[FakeController]) -> tuple[Any, Any]:
    pumped: list[int] = []
    pygame = types.SimpleNamespace(
        init=lambda: None, event=types.SimpleNamespace(pump=lambda: pumped.append(1))
    )
    controller = types.SimpleNamespace(
        init=lambda: None,
        get_count=lambda: len(controllers) + 1,
        is_controller=lambda i: i > 0,  # index 0 is a joystick without a controller mapping
        Controller=lambda i: controllers[i - 1],
    )
    return pygame, controller


def test_gamepad_reads_sticks_and_button_presses() -> None:
    pad = FakeController([0, -32767, 0, 0, -32768, -32768], [0] * 15)
    pygame, _ = fake_pygame([pad])
    source = PygameGamepad(pygame, pad)
    assert source.device == "Test Pad"
    first = source.poll(STEPS)
    assert isinstance(first[0], ToolDelta)
    assert first[0].dx > 0
    pad.axes[1] = 0
    pad.buttons[0] = 1
    assert source.poll(STEPS) == ["episode"]
    assert source.poll(STEPS) == []  # held, not pressed again
    source.close()
    assert pad.closed


def test_open_gamepad(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pygame", None)
    assert open_gamepad() is None  # pygame not installed
    pad = FakeController([0] * 6, [0] * 15)
    pygame, controller = fake_pygame([pad])
    sdl2 = types.ModuleType("pygame._sdl2")
    sdl2.controller = controller  # type: ignore[attr-defined]
    module = types.ModuleType("pygame")
    module.init = pygame.init  # type: ignore[attr-defined]
    module.event = pygame.event  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pygame", module)
    monkeypatch.setitem(sys.modules, "pygame._sdl2", sdl2)
    found = open_gamepad()
    assert isinstance(found, inputs.PygameGamepad)
    assert found.device == "Test Pad"
    controller.get_count = lambda: 1  # only the unmapped joystick
    assert open_gamepad() is None
