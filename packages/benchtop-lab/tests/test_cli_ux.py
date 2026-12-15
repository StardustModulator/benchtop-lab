# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The command-line UX checklist (docs/contributing/cli-ux.md), enforced.

Errors: every error names what happened, the likely cause and the next step, with no traceback. Help: every
command has worked examples that still parse, and prose wraps to the terminal. Completion: scripts for every
shell, and values (tasks, projects, regions, ...) complete.
"""

import ast
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import typer
import typer.main
from typer.testing import CliRunner

import benchtop_lab.cli
from benchtop_core.errors import BenchtopError
from benchtop_lab import completion, helptext
from benchtop_lab.cli import app, main
from benchtop_lab.errors import EXIT_BUG, fail, print_error, unexpected_errors
from benchtop_lab.helptext import EXAMPLES, BenchtopGroup, Example, examples_epilog, rewrap, wrap_command

ROOT = Path(__file__).resolve().parents[3]
LAB_SRC = ROOT / "packages" / "benchtop-lab" / "src" / "benchtop_lab"
PACKAGES = ROOT / "packages"
PLAIN = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "100"}
ANSI = re.compile(r"\x1b\[")


def _tree() -> list[tuple[tuple[str, ...], Any]]:
    return list(helptext.iter_commands(typer.main.get_command(app)))


COMMANDS = _tree()
EXAMPLE_CASES = [(key, example) for key, examples in EXAMPLES.items() for example in examples]


# --- Help: examples -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path", [path for path, _ in COMMANDS], ids=lambda path: " ".join(path) or "benchtop"
)
def test_every_command_has_examples_on_its_help_screen(path: tuple[str, ...]) -> None:
    examples = EXAMPLES.get(" ".join(path), ())
    assert examples, f"add examples for `benchtop {' '.join(path)}` to benchtop_lab.helptext.EXAMPLES"
    result = CliRunner().invoke(app, [*path, "--help"], env=PLAIN, terminal_width=100)
    assert result.exit_code == 0, result.output
    assert "Examples" in result.output
    for example in examples:
        assert f"# {example.summary}" in result.output
        assert wrap_command(example.command)[0] in result.output
    assert not ANSI.search(result.output)


def test_examples_name_only_commands_that_exist() -> None:
    paths = {" ".join(path) for path, _ in COMMANDS}
    assert set(EXAMPLES) <= paths, f"stale keys in EXAMPLES: {sorted(set(EXAMPLES) - paths)}"


@pytest.mark.parametrize(("key", "example"), EXAMPLE_CASES, ids=[e.command for _, e in EXAMPLE_CASES])
def test_every_example_parses_against_its_command(key: str, example: Example) -> None:
    words = shlex.split(example.command)
    assert words[0] == "benchtop"
    command: Any = typer.main.get_command(app)
    args = words[1:]
    path: list[str] = []
    while getattr(command, "commands", None) and args and args[0] in command.commands:
        path.append(args[0])
        command = command.commands[args.pop(0)]
    prefix = key.split()
    assert path[: len(prefix)] == prefix, f"{example.command!r} is listed under {key!r}"
    assert not getattr(command, "commands", None), f"{example.command!r} names a group, not a command"
    context = command.make_context(" ".join(["benchtop", *path]), list(args))
    assert context.command is command  # parsed: options exist, values convert, required arguments present


def test_example_summaries_are_short_sentences_without_full_stops() -> None:
    for _, example in EXAMPLE_CASES:
        assert example.summary[0].isupper()
        assert not example.summary.endswith(".")
        assert len(example.summary) <= 72


def test_wrap_command_keeps_short_lines_and_continues_long_ones() -> None:
    assert wrap_command("benchtop doctor") == ["benchtop doctor"]
    long = 'benchtop real eval --task "pick_place: cube into the bin" --policy a/b/c/d --calib-check x.json'
    lines = wrap_command(long, width=60)
    assert len(lines) > 1
    assert all(line.endswith(" \\") for line in lines[:-1])
    assert all(line.startswith("    ") for line in lines[1:])
    assert all(len(line) <= 60 + 2 for line in lines)
    joined = " ".join(line.removesuffix(" \\").strip() for line in lines)
    assert shlex.split(joined) == shlex.split(long)


def test_examples_epilog_escapes_rich_markup() -> None:
    epilog = examples_epilog((Example("Use [bold]", "benchtop demo [x]"),))
    assert "\\[bold]" in epilog
    assert "\\[x]" in epilog


# --- Help: prose wraps to the terminal ----------------------------------------------------------------------


def test_rewrap_joins_prose_and_keeps_blocks() -> None:
    text = (
        "Summary line.\n\nOne paragraph\nhard-wrapped.\n\n- a list\n- kept\n\n"
        "Code:\n    kept as is\n\n\bverbatim\nlines"
    )
    assert rewrap(text).split("\n\n") == [
        "Summary line.",
        "One paragraph hard-wrapped.",
        "- a list\n- kept",
        "Code:\n    kept as is",
        "\bverbatim\nlines",
    ]


@pytest.mark.parametrize(
    "path", [path for path, _ in COMMANDS], ids=lambda path: " ".join(path) or "benchtop"
)
def test_help_prose_has_no_hard_line_breaks(path: tuple[str, ...]) -> None:
    command = dict(COMMANDS)[path]
    for paragraph in (command.help or "").split("\n\n"):
        lines = paragraph.split("\n")
        assert len(lines) == 1 or any(line[:1].isspace() or line.startswith("- ") for line in lines), (
            paragraph
        )


def test_help_wraps_to_a_narrow_terminal() -> None:
    result = CliRunner().invoke(
        app, ["real", "eval", "--help"], env={**PLAIN, "COLUMNS": "60"}, terminal_width=60
    )
    assert result.exit_code == 0
    assert max(len(line) for line in result.output.splitlines()) <= 60


def test_help_does_not_import_the_simulator_or_torch() -> None:
    """`benchtop --help` and tab completion start a fresh Python each time, so the CLI imports stay light."""
    code = "import sys, benchtop_lab.cli; print(sorted(set(sys.argv[1:]) & set(sys.modules)))"
    heavy = ["mujoco", "torch", "lerobot", "benchtop_sim", "benchtop_data", "benchtop_grade", "pandas"]
    result = subprocess.run([sys.executable, "-c", code, *heavy], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


# --- Errors: what, cause, next step -------------------------------------------------------------------------


def test_fail_prints_what_cause_and_next_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(typer.Exit) as exit_info:
        fail("It broke [badly].", cause="a cause.", fix="benchtop doctor", code=2)
    assert exit_info.value.exit_code == 2
    out, err = capsys.readouterr()
    assert out == ""
    glyph = "✕" if sys.stderr.encoding.lower().startswith("utf") else "x"
    assert err.splitlines() == [f"{glyph} It broke [badly].", "  Cause: a cause.", "  Next: benchtop doctor"]


def test_print_error_without_colour_has_no_ansi(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("FORCE_COLOR", "1")
    print_error("What.", cause="Cause.", fix="Next.")
    assert not ANSI.search(capsys.readouterr().err)


def _raising_app(error: Exception) -> typer.Typer:
    test_app = typer.Typer(cls=BenchtopGroup, add_completion=False)

    @test_app.command()
    def boom() -> None:
        raise error

    @test_app.command()
    def fine() -> None:
        """Do nothing."""

    return test_app


def test_root_group_prints_a_benchtop_error_without_a_traceback() -> None:
    error = BenchtopError("The thing failed.", cause="A cause.", fix="benchtop doctor")
    result = CliRunner().invoke(_raising_app(error), ["boom"], env=PLAIN)
    assert result.exit_code == 1
    assert "The thing failed." in result.stderr
    assert "Cause: A cause." in result.stderr
    assert "Next: benchtop doctor" in result.stderr
    assert "Traceback" not in result.output
    assert isinstance(result.exception, SystemExit)


def test_unexpected_errors_become_a_bug_report_pointer(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info, unexpected_errors({}):
        raise RuntimeError("disk\nexploded")
    assert exit_info.value.code == EXIT_BUG
    err = capsys.readouterr().err
    assert "RuntimeError: disk exploded" in err
    assert "Cause:" in err
    assert "benchtop doctor" in err
    assert "BENCHTOP_DEBUG=1" in err


def test_unexpected_errors_show_the_traceback_with_benchtop_debug() -> None:
    with pytest.raises(RuntimeError, match="raw"), unexpected_errors({"BENCHTOP_DEBUG": "1"}):
        raise RuntimeError("raw")
    with pytest.raises(SystemExit), unexpected_errors({"BENCHTOP_DEBUG": "0"}):
        raise RuntimeError("caught")


def test_unexpected_errors_print_a_benchtop_error_raised_outside_a_command(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info, unexpected_errors({}):
        raise BenchtopError("Outside.", cause="C.", fix="F.")
    assert exit_info.value.code == 1
    assert "Next: F." in capsys.readouterr().err


def test_unexpected_errors_pass_exits_through() -> None:
    with pytest.raises(SystemExit) as exit_info, unexpected_errors({}):
        raise SystemExit(3)
    assert exit_info.value.code == 3


def test_main_turns_a_crash_into_exit_70(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(benchtop_lab.cli, "app", _raising_app(KeyError("x")))
    monkeypatch.setattr("sys.argv", ["benchtop", "boom"])
    monkeypatch.delenv("BENCHTOP_DEBUG", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == EXIT_BUG
    assert "KeyError" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        "envs show nope",
        "envs view reach --mode bogus",
        "envs view reach --region bogus",
        "envs expert-report reach --region bogus",
        "demo reach --region bogus",
        "teleop reach --region bogus",
        "teleop reach --input bogus",
        "data check x --fail-on bogus",
        "real mat --paper bogus",
    ],
)
def test_a_bad_value_exits_with_status_2_and_a_next_step(args: str) -> None:
    result = CliRunner().invoke(app, args.split())
    assert result.exit_code == 2, result.output
    assert "Cause:" in result.stderr
    assert "Next:" in result.stderr


def test_usage_errors_point_at_help() -> None:
    result = CliRunner().invoke(app, ["envs", "view", "reach", "--no-such-option"], env=PLAIN)
    assert result.exit_code == 2
    assert "No such option" in result.output
    assert "--help" in result.output


def _calls(tree: ast.AST, names: set[str]) -> list[ast.Call]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else ""
            )
            if name in names:
                found.append(node)
    return found


def _empty(value: ast.expr) -> bool:
    return isinstance(value, ast.Constant) and not str(value.value).strip()


def test_every_error_in_the_code_names_a_cause_and_a_next_step() -> None:
    """Static audit: `fail`, `print_error` and `BenchtopError` calls all pass a non-empty cause and fix."""
    problems = []
    sources = sorted(PACKAGES.glob("*/src/**/*.py"))
    assert len(sources) > 100
    for source in sources:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for call in _calls(tree, {"fail", "print_error", "BenchtopError"}):
            keywords = {keyword.arg: keyword.value for keyword in call.keywords}
            if any(keyword.arg is None for keyword in call.keywords):
                continue  # **kwargs forwarded from a typed signature
            for needed in ("cause", "fix"):
                if needed not in keywords or _empty(keywords[needed]):
                    problems.append(f"{source.relative_to(ROOT)}:{call.lineno} has no {needed}")
    assert not problems, "\n".join(problems)


def test_commands_print_errors_through_one_helper() -> None:
    """No command module grows its own copy of `fail` again."""
    copies = []
    for source in sorted(LAB_SRC.rglob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.FunctionDef)
                and node.name in {"fail", "_fail"}
                and source.name != "errors.py"
            ):
                copies.append(f"{source.relative_to(ROOT)}:{node.lineno}")
    assert not copies


# --- Completion ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shell", "marker"),
    [
        ("bash", "complete -o default -F"),
        ("zsh", "#compdef benchtop"),
        ("fish", "complete --command benchtop"),
        ("powershell", "Register-ArgumentCompleter"),
    ],
)
def test_completion_script_for_every_shell(shell: str, marker: str) -> None:
    """The documented way to get another shell's script: `_BENCHTOP_COMPLETE=source_<shell> benchtop`."""
    env = {**PLAIN, "_BENCHTOP_COMPLETE": f"source_{shell}"}
    result = CliRunner().invoke(app, [], prog_name="benchtop", env=env)
    assert result.exit_code == 0, result.output
    assert marker in result.output


def test_install_and_show_completion_are_on_the_root_help() -> None:
    result = CliRunner().invoke(app, ["--help"], env=PLAIN, terminal_width=100)
    assert "--install-completion" in result.output
    assert "--show-completion" in result.output


def _complete(words: str) -> list[str]:
    cword = len(words.split()) - (0 if words.endswith(" ") else 1)
    env = {**PLAIN, "_BENCHTOP_COMPLETE": "complete_bash", "COMP_WORDS": words, "COMP_CWORD": str(cword)}
    result = CliRunner().invoke(app, [], prog_name="benchtop", env=env)
    assert result.exit_code == 0, result.output
    return result.output.split()


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ("benchtop en", {"envs"}),
        ("benchtop envs v", {"view", "verify"}),
        ("benchtop envs show pi", {"pick_lift", "pick_place"}),
        ("benchtop demo st", {"stack"}),
        ("benchtop teleop re", {"reach"}),
        ("benchtop envs view reach --region ex", {"extrapolation"}),
        ("benchtop envs view reach --mode ", {"auto", "window", "video"}),
        ("benchtop envs view reach --camera w", {"wrist"}),
        ("benchtop demo reach --cameras front,", {"front,wrist"}),
        ("benchtop data check x --fail-on w", {"warning"}),
        ("benchtop data check x --only D1", {"D1", "D10"}),
        ("benchtop data check x --only d", set()),
        ("benchtop data broken idle", {"idle-start"}),
        ("benchtop real mat --paper a", {"a3", "a4", "all"}),
        ("benchtop grade p3 --device c", {"cpu", "cuda"}),
        ("benchtop teleop reach --input k", {"keyboard"}),
    ],
)
def test_values_complete(words: str, expected: set[str]) -> None:
    found = set(_complete(words))
    assert expected <= found if expected else not found


def test_projects_complete_from_the_working_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("p3_first_policy", "p4_seeing_is_believing", "notes"):
        (tmp_path / "projects" / name).mkdir(parents=True)
    for name in ("p3_first_policy", "p4_seeing_is_believing"):
        (tmp_path / "projects" / name / "rubric.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert [value for value, _ in completion.complete_project("p")] == [
        "p3",
        "p3_first_policy",
        "p4",
        "p4_seeing_is_believing",
    ]
    assert completion.complete_project("projects/p3") == []  # a path: the shell's own file completion
    assert {"p3", "p3_first_policy"} <= set(_complete("benchtop grade p3"))


def test_ambiguous_short_project_names_are_not_offered(tmp_path: Path) -> None:
    for name in ("p3_a", "p3_b"):
        (tmp_path / "projects" / name).mkdir(parents=True)
        (tmp_path / "projects" / name / "rubric.yaml").write_text("{}\n", encoding="utf-8")
    assert [value for value, _ in completion.project_names(tmp_path)] == ["p3_a", "p3_b"]


def test_camera_lists_complete_one_camera_at_a_time() -> None:
    assert [value for value, _ in completion.complete_camera_list("")] == ["front", "none", "wrist"]
    assert [value for value, _ in completion.complete_camera_list("front,")] == ["front,wrist"]
    assert completion.complete_camera_list("front,wrist,") == []


def test_completion_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> list[tuple[str, str]]:
        raise ImportError("benchtop_sim is not installed")

    monkeypatch.setattr(completion, "_tasks", broken)
    assert completion.complete_task("p") == []


def test_completion_values_match_their_sources() -> None:
    from benchtop_data import REGISTRY
    from benchtop_lab.data.commands import _FAIL_ON
    from benchtop_sim import TASKS
    from benchtop_sim.regions import REGIONS

    assert tuple(REGIONS) == completion.REGIONS
    assert set(_FAIL_ON) == set(completion.FAIL_ON_LEVELS)
    assert [value for value, _ in completion.complete_task("")] == sorted(TASKS)
    assert len(completion.complete_check("")) == len(REGISTRY)


_MENTION = re.compile(r"(?<![\w/.-])benchtop ([a-z][a-z-]*)(?: ([a-z][a-z-]*))?")


def _strings(tree: ast.AST) -> list[tuple[int, str]]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.append((node.lineno, node.value))
    return found


def test_every_benchtop_command_named_in_the_code_exists() -> None:
    """A next step that names `benchtop envs expert` (no such command) sends a learner nowhere."""
    root: Any = typer.main.get_command(app)
    missing = []
    for source in sorted(PACKAGES.glob("*/src/**/*.py")):
        for line, text in _strings(ast.parse(source.read_text(encoding="utf-8"))):
            for match in _MENTION.finditer(text):
                first, second = match.groups()
                command = root.commands.get(first)
                if command is None:
                    missing.append(f"{source.relative_to(ROOT)}:{line}: benchtop {first}")
                elif getattr(command, "commands", None) and second and second not in command.commands:
                    missing.append(f"{source.relative_to(ROOT)}:{line}: benchtop {first} {second}")
    assert not missing, "\n".join(missing)
