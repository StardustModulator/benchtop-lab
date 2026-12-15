# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`--help` screens: worked examples for every command, and prose that wraps to the terminal.

`EXAMPLES` holds two or so real command lines per command, each under a one-line comment. They are kept here,
in one table, so a test can check that every command has them and that every one still parses against the
command it names. `BenchtopGroup`, the root command's class, attaches them to the help screens as an
"Examples" section (`# comment` lines, so a pasted example is still a valid shell command) and joins the
hard-wrapped lines of docstring paragraphs, so prose wraps to the terminal's width instead of breaking at the
source code's 110 columns.

The root group also prints a `BenchtopError` that escapes a command as what happened, the cause and the next
step (`benchtop_lab.errors.fail`), instead of a traceback.
"""

import inspect
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import typer
import typer.core
from rich.markup import escape

from benchtop_core.errors import BenchtopError

__all__ = [
    "EXAMPLES",
    "EXAMPLE_WIDTH",
    "BenchtopGroup",
    "Example",
    "examples_epilog",
    "iter_commands",
    "rewrap",
    "wrap_command",
]

EXAMPLE_WIDTH: Final = 76
"""Longest example line before it continues on the next with a trailing backslash."""


@dataclass(frozen=True, slots=True)
class Example:
    """One worked example on a help screen.

    Attributes:
        summary: What the command line does, as a short sentence without a final full stop.
        command: The full command line, starting with `benchtop`, as a learner would type it.
    """

    summary: str
    command: str


def _ex(summary: str, command: str) -> Example:
    return Example(summary, command)


POLICY = "outputs/act/pretrained_model"
RESULTS = "outputs/benchtop/grade/p3_first_policy/results.json"

EXAMPLES: Final[Mapping[str, tuple[Example, ...]]] = MappingProxyType(
    {
        "": (
            _ex("Check that this machine can run Benchtop Lab", "benchtop doctor"),
            _ex("See the simulated tasks", "benchtop envs list"),
            _ex("Grade your P3 policy", f"benchtop grade p3 --policy {POLICY}"),
        ),
        "demo": (
            _ex(
                "Record 50 scripted demonstrations of pick_lift",
                "benchtop demo pick_lift --episodes 50 --out outputs/demos/pick_lift",
            ),
            _ex(
                "A quick state-only dataset (no cameras)", "benchtop demo reach --episodes 20 --cameras none"
            ),
        ),
        "teleop": (
            _ex(
                "Drive the arm with the keyboard and record 5 episodes", "benchtop teleop reach --episodes 5"
            ),
            _ex(
                "Print the LeRobot commands for a real leader arm",
                "benchtop teleop pick_lift --leader-port /dev/ttyACM1",
            ),
        ),
        "grade": (
            _ex("Grade a policy on the exam seeds", f"benchtop grade p3 --policy {POLICY}"),
            _ex(
                "A quick practice run: one suite, 10 episodes",
                f"benchtop grade p3 --policy {POLICY} --suites practice --episodes 10",
            ),
            _ex("Check someone else's results.json", f"benchtop grade p3 --verify {RESULTS}"),
        ),
        "report": (
            _ex(
                "Rebuild the report cards after editing reflections.md",
                "benchtop report outputs/benchtop/grade/p3_first_policy",
            ),
        ),
        "doctor": (
            _ex("Check this machine", "benchtop doctor"),
            _ex("The full report as JSON, to attach to a bug report", "benchtop doctor --json"),
        ),
        "envs": (
            _ex("List the tasks", "benchtop envs list"),
            _ex("Watch one", "benchtop envs view pick_lift"),
        ),
        "envs list": (
            _ex("Every task with its stages, time limit and goal", "benchtop envs list"),
            _ex("The same as JSON", "benchtop envs list --json"),
        ),
        "envs show": (
            _ex("Spaces, stages, metrics and regions of a task", "benchtop envs show pick_place"),
            _ex("The same as JSON", "benchtop envs show pick_place --json"),
        ),
        "envs view": (
            _ex("Watch a task (a window, or a video without a display)", "benchtop envs view pick_lift"),
            _ex(
                "A front-camera video of seed 3",
                "benchtop envs view stack --mode video --seed 3 --camera front --out stack.mp4",
            ),
        ),
        "envs export": (
            _ex("Export one task as an EnvHub folder", "benchtop envs export reach --out envhub/reach"),
            _ex("Export every task under ./envhub", "benchtop envs export --all"),
        ),
        "envs verify": (_ex("Check an export against its manifest", "benchtop envs verify envhub/reach"),),
        "envs expert-report": (
            _ex(
                "The scripted expert on 100 seeds",
                "benchtop envs expert-report obstacle_place --episodes 100",
            ),
            _ex(
                "Also film the failed seeds",
                "benchtop envs expert-report pick_place --videos outputs/expert/pick_place",
            ),
        ),
        "data": (
            _ex("Check a dataset you recorded", "benchtop data check outputs/demos/pick_lift"),
            _ex("Make a broken one to practise on", "benchtop data broken idle-start --out bad_demo"),
        ),
        "data check": (
            _ex("Check a local dataset", "benchtop data check outputs/demos/pick_lift"),
            _ex(
                "Check a Hub dataset, decode its videos and save the report",
                "benchtop data check lerobot/svla_so101_pickplace --video --out outputs/doctor",
            ),
            _ex(
                "Fail on warnings too (for CI)",
                "benchtop data check outputs/demos/pick_lift --fail-on warning",
            ),
        ),
        "data broken": (
            _ex("See the problems that can be planted", "benchtop data broken --list"),
            _ex(
                "Plant two problems, then find them",
                "benchtop data broken idle-start stale-stats --out bad_demo",
            ),
        ),
        "clinic": (
            _ex("The diagnoses a case can call for", "benchtop clinic list"),
            _ex("Write your six cases", "benchtop clinic generate --seed 7 --out cases"),
        ),
        "clinic list": (_ex("The nine diagnoses", "benchtop clinic list"),),
        "clinic generate": (
            _ex(
                "Write your six cases (use the seed you were given)",
                "benchtop clinic generate --seed 7 --out cases",
            ),
            _ex("Rewrite only case 2", "benchtop clinic generate --seed 7 --out cases --case case-2"),
        ),
        "clinic sheet": (
            _ex(
                "An empty diagnosis sheet for the same seed",
                "benchtop clinic sheet --seed 7 --out outputs/diagnoses.yaml",
            ),
        ),
        "clinic deploy": (
            _ex(
                "Deploy the policy you trained on your fixed copy of case 3",
                "benchtop clinic deploy outputs/fixes/case-3 "
                "--policy outputs/train/case-3/checkpoints/last/pretrained_model",
            ),
            _ex(
                "Check that a case can be solved at all",
                "benchtop clinic deploy outputs/cases/case-3 --policy expert",
            ),
        ),
        "real": (
            _ex("Rehearse the calibration check without an arm", "benchtop real calib-check --rehearse"),
            _ex("Print the grid mat on A4", "benchtop real mat --paper a4"),
        ),
        "real calib-check": (
            _ex("Rehearse the check with simulated arms", "benchtop real calib-check --rehearse"),
            _ex(
                "Check both arms (read-only: neither arm moves)",
                "benchtop real calib-check --follower-port /dev/ttyACM0 --follower-id my_follower "
                "--leader-port /dev/ttyACM1 --leader-id my_leader",
            ),
        ),
        "real eval": (
            _ex(
                "Start a logged evaluation",
                'benchtop real eval --task "pick_place: cube into the bin" '
                "--policy outputs/train/act/checkpoints/last "
                "--calib-check outputs/benchtop/real/calib-check/calib-check.json",
            ),
            _ex(
                "Continue it, and write the numbers into P8's checks.json",
                "benchtop real eval --resume --checks projects/p8_real_arm/checks.json",
            ),
        ),
        "real mat": (
            _ex("A3 sheet (or tabloid): one page", "benchtop real mat --paper a3"),
            _ex("Every paper size into one folder", "benchtop real mat --paper all --out outputs/mat"),
        ),
    }
)
"""Worked examples by command path (`""` is `benchtop` itself, `"envs view"` is `benchtop envs view`)."""

_OPTION_BREAK = re.compile(r" (?=--?[A-Za-z])")


def wrap_command(command: str, width: int = EXAMPLE_WIDTH) -> list[str]:
    """Split a long command line before its options, continuing each line with a backslash.

    Args:
        command: The command line.
        width: The longest line before an option moves to the next line.

    Returns:
        The lines; every line but the last ends with a backslash and every line but the first is indented,
        so the result pastes into a shell as one command.
    """
    lines: list[str] = []
    for part in _OPTION_BREAK.split(command):
        if lines and len(lines[-1]) + 1 + len(part) <= width:
            lines[-1] = f"{lines[-1]} {part}"
        else:
            lines.append(part)
    return [
        f"{'' if index == 0 else '    '}{line}{' \\' if index < len(lines) - 1 else ''}"
        for index, line in enumerate(lines)
    ]


def examples_epilog(examples: tuple[Example, ...]) -> str:
    """Render examples as the Rich markup of a help screen's "Examples" section.

    Args:
        examples: The command's examples.

    Returns:
        A heading, then each example as a dimmed `# summary` line over its command line(s).
    """
    blocks = []
    for example in examples:
        # Raw `dim`/`bold`: Typer renders help with its own console, which does not carry our THEME.
        lines = [f"  [dim]# {escape(example.summary)}[/dim]"]
        for line in wrap_command(example.command):
            text, continued = (line[:-2], " \\") if line.endswith(" \\") else (line, "")
            lines.append(f"  {escape(text)}{continued}")  # escape() would double a trailing backslash
        blocks.append("\n".join(lines))
    # The leading newline keeps the indent: Typer dedents every line after the first (`inspect.cleandoc`).
    return "\n[bold]Examples[/bold]\n" + "\n\n".join(blocks)


def rewrap(help_text: str) -> str:
    """Join the hard line breaks inside prose paragraphs so the help screen wraps them to the terminal.

    Paragraphs are separated by a blank line. A paragraph whose lines are indented or start with a list
    marker keeps its line breaks, as does a paragraph starting with Click's no-rewrap marker (a backspace).

    Args:
        help_text: A command's docstring.

    Returns:
        The help text with one line per prose paragraph.
    """
    paragraphs = inspect.cleandoc(help_text).split("\n\n")
    joined = []
    for paragraph in paragraphs:
        lines = paragraph.split("\n")
        keep = paragraph.startswith("\b") or any(
            line[:1].isspace() or line.lstrip().startswith(("- ", "* ", "• ")) for line in lines
        )
        joined.append(paragraph if keep else " ".join(line.strip() for line in lines))
    return "\n\n".join(joined)


def iter_commands(command: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:  # noqa: ANN401
    """Yield `(path, command)` for `command` and every visible subcommand, depth first.

    Args:
        command: The root of the tree (a Click command or group from Typer's bundled Click).
        path: Its path (empty for the root).

    Yields:
        Each command's path and the Click command object.
    """
    yield path, command
    subcommands: dict[str, Any] = getattr(command, "commands", None) or {}
    for name, sub in subcommands.items():
        if not sub.hidden:
            yield from iter_commands(sub, (*path, name))


class BenchtopGroup(typer.core.TyperGroup):
    """The root `benchtop` group: polished help screens for every command, and errors without tracebacks."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 (Click's signature)
        super().__init__(*args, **kwargs)
        for path, command in iter_commands(self):
            if command.help:
                command.help = rewrap(command.help)
            examples = EXAMPLES.get(" ".join(path))
            if examples:
                command.epilog = examples_epilog(examples)

    def invoke(self, ctx: Any) -> Any:  # noqa: ANN401 (Click's signature; Typer bundles its own Click)
        """Run the command; print a `BenchtopError` as what, cause and next step, and exit with status 1."""
        from benchtop_lab.errors import report  # noqa: PLC0415 (errors imports the console, cheap but late)

        try:
            return super().invoke(ctx)
        except BenchtopError as error:
            report(error)
