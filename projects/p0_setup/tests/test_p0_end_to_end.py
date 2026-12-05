# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P0 end to end: do the project as the lesson says, hand in the reference solution, and earn Distinction.

Every deliverable is made by the lesson's own commands, in a fresh hand-in folder:

1. `benchtop doctor --json > outputs/doctor.json` (chapter 1);
2. five episodes of `reach` **typed on the keyboard** into `benchtop teleop` (chapter 4). The test plays the
   person: it opens a pseudo-terminal, starts `benchtop teleop` on it, and types the presses a careful person
   would type (`reach_key_script`), one key per control step, waiting for the program to read each key. The
   program reads them as it reads any keyboard, so the recording log says `keyboard`, which is what it was;
3. `solution/tour_dataset.py` on that dataset (chapter 5);
4. the EnvHub export and `lerobot-replay --robot.type=sim` of episode 0, logged to `outputs/replay.log`
   (chapters 3 and 6);
5. `solution/quiz.json` and `solution/reflections.md` (chapter 7);

then `benchtop grade` measures the hand-in with P0's checker and must award Distinction with every criterion
met. POSIX only (pseudo-terminals); needs offscreen rendering (`MUJOCO_GL=egl`) for the cameras. On a machine
short of memory, `BENCHTOP_P0_E2E_CAMERAS=none` records a state-only dataset instead (CI records both cameras,
as the lesson does).
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self

import pytest

if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(sys.platform == "win32", reason="drives benchtop teleop through a pseudo-terminal"),
]

PROJECT: Final = Path(__file__).resolve().parents[1]
EPISODES: Final = 5
CAMERAS: Final = os.environ.get("BENCHTOP_P0_E2E_CAMERAS", "front,wrist")
CONTROL_PERIOD: Final = 1 / 30
"""The fastest a person's keys are sent: one per control step at 30 fps."""


def _env() -> dict[str, str]:
    env = dict(os.environ, NO_COLOR="1", COLUMNS="120", HF_HUB_OFFLINE="1")
    env.setdefault("MUJOCO_GL", "egl")
    env.pop("DISPLAY", None)  # no viewer window
    return env


def _run(argv: Sequence[str], cwd: Path, log: Path | None = None, timeout: float = 900) -> str:
    result = subprocess.run(
        list(argv), cwd=cwd, env=_env(), capture_output=True, text=True, timeout=timeout, check=False
    )
    output = result.stdout + result.stderr
    if log is not None:
        log.write_text(result.stdout if argv[-1] == "--json" else output, encoding="utf-8")
    assert result.returncode == 0, f"{' '.join(argv)} exited {result.returncode}:\n{output[-3000:]}"
    return output


class _Typist:
    """Types keys into a program running on a pseudo-terminal, one key per control step.

    A context manager: on the way out (a failed assertion included) the program is killed if it still runs
    and the terminal is closed, so a failing test leaves nothing behind.
    """

    def __init__(self, argv: Sequence[str], cwd: Path) -> None:
        import pty

        self.master, self.slave = pty.openpty()
        self.output = bytearray()
        self.proc = subprocess.Popen(
            list(argv), cwd=cwd, env=_env(), stdin=self.slave, stdout=self.slave, stderr=self.slave
        )
        threading.Thread(target=self._read, daemon=True).start()
        self.period = CONTROL_PERIOD
        self.last: float | None = None

    def _read(self) -> None:
        while True:
            try:
                data = os.read(self.master, 4096)
            except OSError:
                return
            if not data:
                return
            self.output.extend(data)

    def _unread(self) -> int:
        import fcntl
        import termios

        raw = fcntl.ioctl(self.slave, termios.FIONREAD, b"\0\0\0\0")
        return int(struct.unpack("i", raw)[0])

    def wait_for(self, text: str, timeout: float) -> None:
        end = time.monotonic() + timeout
        while text.encode() not in self.output:
            assert self.proc.poll() is None, f"teleop exited early:\n{self.text[-2000:]}"
            assert time.monotonic() < end, f"no {text!r} after {timeout} s:\n{self.text[-2000:]}"
            time.sleep(0.1)

    def press(self, key: str) -> None:
        """Send one key, no sooner than one control step after the last, and wait until it is read."""
        if self.last is not None:
            time.sleep(max(0.0, self.last + CONTROL_PERIOD - time.monotonic()))
        os.write(self.master, b"\r" if key == "enter" else key.encode())
        deadline = time.monotonic() + 120
        while self._unread():
            assert self.proc.poll() is None, f"teleop exited early:\n{self.text[-2000:]}"
            assert time.monotonic() < deadline, "teleop stopped reading the keyboard"
            time.sleep(0.002)
        now = time.monotonic()
        if self.last is not None:  # how long a control step takes on this machine (cameras are slow)
            self.period = 0.8 * self.period + 0.2 * max(now - self.last, CONTROL_PERIOD)
        self.last = now

    def idle(self, steps: int) -> None:
        """Let `steps` control steps pass without a key (with a margin: the hold must complete)."""
        time.sleep(steps * self.period * 1.5 + 0.5)
        self.last = None

    def finish(self, timeout: float) -> int:
        return self.proc.wait(timeout=timeout)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=30)
        os.close(self.master)
        os.close(self.slave)

    @property
    def text(self) -> str:
        return self.output.decode("utf-8", errors="replace")


def _record_by_keyboard(hand_in: Path) -> str:
    from benchtop_sim import BenchtopEnv, EnvConfig, ReachTask
    from benchtop_sim.teleop.script import reach_key_script

    env = BenchtopEnv(ReachTask(), EnvConfig(cameras=(), environment_state=True))
    try:
        lines = reach_key_script(env, seeds=range(EPISODES))
    finally:
        env.close()
    argv = [sys.executable, "-m", "benchtop_lab", "teleop", "reach", "--out", "outputs/reach-teleop"]
    argv += ["--repo-id", "local/p0-reach", "--no-viewer", "--cameras", CAMERAS]
    with _Typist(argv, hand_in) as typist:
        typist.wait_for("Input", timeout=300)
        time.sleep(1.0)
        for line in lines:
            if line.startswith("wait"):
                typist.idle(int(line.split()[1]))
            elif line and not line.startswith("#"):
                typist.press(line)
        code = typist.finish(timeout=600)
        assert code == 0, typist.text[-3000:]
        return typist.text


def test_the_solution_with_keyboard_episodes_earns_distinction(tmp_path: Path) -> None:
    hand_in = tmp_path / "hand-in"
    (hand_in / "outputs").mkdir(parents=True)
    benchtop = [sys.executable, "-m", "benchtop_lab"]

    _run([*benchtop, "doctor", "--json"], hand_in, log=hand_in / "outputs" / "doctor.json")

    recorded = _record_by_keyboard(hand_in)
    assert "Input     keyboard (this terminal)" in recorded
    assert f"Saved {EPISODES} episodes" in recorded
    log = json.loads((hand_in / "outputs/reach-teleop/meta/benchtop/recording.json").read_text())
    assert [episode["input"] for episode in log["episodes"]] == ["keyboard"] * EPISODES

    if "front" in CAMERAS:  # the chapter 5 script reads the front camera
        shutil.copy(PROJECT / "solution" / "tour_dataset.py", hand_in / "outputs" / "tour_dataset.py")
        toured = _run([sys.executable, "outputs/tour_dataset.py"], hand_in)
        assert f"episodes: {EPISODES} |" in toured
        assert "front image: (3, 128, 128) torch.float32" in toured

    export = "from benchtop_sim.envhub import export; export('reach', './outputs/envhub/reach')"
    _run([sys.executable, "-c", export], hand_in)
    replay = [
        "lerobot-replay",
        "--robot.type=sim",
        "--robot.env.type=envhub",
        "--robot.env.hub_path=./outputs/envhub/reach",
        "--robot.env.trust_remote_code=true",
        '--robot.env.make_env_kwargs={"image_size": [128, 128]}',
        "--dataset.repo_id=local/p0-reach",
        "--dataset.root=outputs/reach-teleop",
        "--dataset.episode=0",
        "--play_sounds=false",
    ]
    lerobot_replay = shutil.which("lerobot-replay", path=str(Path(sys.executable).parent))
    assert lerobot_replay is not None
    _run([lerobot_replay, *replay[1:]], hand_in, log=hand_in / "outputs" / "replay.log")

    shutil.copy(PROJECT / "solution" / "quiz.json", hand_in / "outputs" / "quiz.json")
    shutil.copy(PROJECT / "solution" / "reflections.md", hand_in / "reflections.md")

    run = tmp_path / "run"
    graded = _run(
        [*benchtop, "grade", str(PROJECT), "--submission", str(hand_in), "--out", str(run)], tmp_path
    )
    results = json.loads((run / "results.json").read_text())
    unmet = [c["detail"] for c in results["grade"]["criteria"] if not c["met"]]
    assert results["grade"]["level"] == "distinction", f"{unmet}\n{graded[-3000:]}"
    assert unmet == []
    assert results["policies"] == []
    checks = json.loads((run / "checks.json").read_text())
    assert checks["doctor_failures"] == 0
    assert checks["dataset_episodes"] == EPISODES
    assert checks["dataset_by_hand"] == EPISODES
    assert checks["dataset_errors"] == 0
    assert checks["dataset_score"] >= 90
    assert checks["quiz_score"] == 100
    assert checks["replay_steps"] >= 1
    assert "Grade: ✓ Distinction" in graded
    assert (run / "report.html").is_file()
