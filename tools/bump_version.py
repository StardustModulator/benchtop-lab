# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep the one shared Benchtop Lab version in step everywhere it is written (PLAN §11, Releasing guide).

The version lives in the workspace root `pyproject.toml` and in the `__version__` of each of the six packages,
and every package pins its sibling packages to exactly that version (`"benchtop-core==0.1.0"`), so an install
from PyPI can never mix releases.

Usage:
    uv run python tools/bump_version.py --check     # exit 1 and list every place that disagrees
    uv run python tools/bump_version.py 0.2.0.dev0  # write the new version everywhere, then run `uv lock`

The script only edits files; it never tags, commits or publishes anything.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[1]
ROOT_VERSION = re.compile(r'^(?P<head>version\s*=\s*")(?P<value>[^"]*)(?P<tail>")', re.MULTILINE)
DUNDER_VERSION = re.compile(r'^(?P<head>__version__\s*=\s*")(?P<value>[^"]*)(?P<tail>")', re.MULTILINE)
DEPENDENCIES = re.compile(r"^dependencies\s*=\s*\[(?P<body>.*?)^\]", re.MULTILINE | re.DOTALL)
PACKAGE_NAME = re.compile(r'^name\s*=\s*"(?P<name>[^"]+)"', re.MULTILINE)


@dataclass(frozen=True)
class Spot:
    """One place where the shared version is written: a file and the version found there."""

    path: Path
    what: str
    value: str


@dataclass(frozen=True)
class Package:
    """A workspace member: its distribution name, `pyproject.toml` and `__init__.py`."""

    name: str
    pyproject: Path
    init: Path


def packages(root: Path) -> list[Package]:
    """Find the workspace members under `root/packages` (one `src/<module>/__init__.py` each)."""
    found = []
    for pyproject in sorted(root.glob("packages/*/pyproject.toml")):
        match = PACKAGE_NAME.search(pyproject.read_text(encoding="utf-8"))
        if match is None:
            raise SystemExit(f"{pyproject}: no `name = ...` in [project]; is this a package?")
        name = match["name"]
        init = pyproject.parent / "src" / name.replace("-", "_") / "__init__.py"
        found.append(Package(name, pyproject, init))
    return found


def _pin_pattern(names: list[str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    # The name must end where a requirement's extras, specifier, marker or the string itself begins.
    return re.compile(rf'"(?P<requirement>(?P<name>{alternatives})(?:[\[\s=<>!~;@][^"]*)?)"')


def _parts(requirement: str) -> tuple[str, str, str, str]:
    """Split `name[extras] spec ; marker` into its four parts, keeping the marker text exactly as written."""
    body, _, marker = requirement.partition(";")
    match = re.fullmatch(r"\s*(?P<name>[A-Za-z0-9._-]+)\s*(?P<extras>\[[^\]]*\])?\s*(?P<spec>.*?)\s*", body)
    if match is None:
        raise SystemExit(f"cannot read the requirement {requirement!r}; write it as name[extras]==version")
    return match["name"], match["extras"] or "", match["spec"], marker.strip()


def _pinned_version(requirement: str) -> str:
    """Return X for a requirement pinned to exactly `==X` (extras and markers allowed), else a description."""
    spec = _parts(requirement)[2]
    version = spec.removeprefix("==").strip()
    if spec.startswith("==") and version and not re.search(r"[,<>=!~*\s]", version):
        return version
    return f"<not pinned: {spec or 'any'}>"


def _repin(requirement: str, version: str) -> str:
    """Rewrite a requirement to `==version`, keeping its extras and environment marker as written."""
    name, extras, _, marker = _parts(requirement)
    return f"{name}{extras}=={version}" + (f"; {marker}" if marker else "")


def spots(root: Path) -> list[Spot]:
    """Return every place the shared version is written, with the value found there."""
    members = packages(root)
    pin = _pin_pattern([p.name for p in members])
    rel = root / "pyproject.toml"
    match = ROOT_VERSION.search(rel.read_text(encoding="utf-8"))
    found = [Spot(rel, "workspace version", match["value"] if match else "<missing>")]
    for package in members:
        dunder = (
            DUNDER_VERSION.search(package.init.read_text(encoding="utf-8"))
            if package.init.is_file()
            else None
        )
        found.append(
            Spot(package.init, f"{package.name} __version__", dunder["value"] if dunder else "<missing>")
        )
        deps = DEPENDENCIES.search(package.pyproject.read_text(encoding="utf-8"))
        for dep in pin.finditer(deps["body"] if deps else ""):
            value = _pinned_version(dep["requirement"])
            found.append(Spot(package.pyproject, f"{package.name} pin of {dep['name']}", value))
    return found


def check(root: Path) -> list[str]:
    """Return one message per place that disagrees with the workspace version (empty when all agree)."""
    found = spots(root)
    expected = found[0].value
    problems = (
        [] if _is_valid(expected) else [f"{found[0].path}: {expected!r} is not a valid PEP 440 version"]
    )
    for spot in found[1:]:
        if spot.value != expected:
            problems.append(
                f"{spot.path.relative_to(root)}: {spot.what} is {spot.value}, expected {expected}"
            )
    return problems


def _is_valid(value: str) -> bool:
    try:
        return str(Version(value)) == value
    except InvalidVersion:
        return False


def _replace(pattern: re.Pattern[str], text: str, value: str) -> str:
    return pattern.sub(lambda m: f"{m['head']}{value}{m['tail']}", text, count=1)


def bump(root: Path, new: str) -> list[Path]:
    """Write `new` into every spot under `root`; return the files changed.

    Raises:
        ValueError: `new` is not a normalised PEP 440 version, or not newer than the current version.
    """
    try:
        parsed = Version(new)
    except InvalidVersion:
        raise ValueError(
            f"{new!r} is not a PEP 440 version; use e.g. 0.2.0, 0.2.0rc1 or 0.2.0.dev0"
        ) from None
    if str(parsed) != new:
        raise ValueError(f"write the version in its normal form: {parsed} (not {new})")
    current = spots(root)[0].value
    if _is_valid(current) and parsed <= Version(current):
        raise ValueError(f"{new} is not newer than the current version {current}; versions only move forward")
    members = packages(root)
    pin = _pin_pattern([p.name for p in members])
    edits: dict[Path, str] = {}
    root_pyproject = root / "pyproject.toml"
    edits[root_pyproject] = _replace(ROOT_VERSION, root_pyproject.read_text(encoding="utf-8"), new)
    for package in members:
        edits[package.init] = _replace(DUNDER_VERSION, package.init.read_text(encoding="utf-8"), new)
        text = package.pyproject.read_text(encoding="utf-8")
        deps = DEPENDENCIES.search(text)
        if deps:
            body = pin.sub(lambda m: f'"{_repin(m["requirement"], new)}"', deps["body"])
            text = text[: deps.start("body")] + body + text[deps.end("body") :]
        edits[package.pyproject] = text
    changed = [path for path, text in edits.items() if path.read_text(encoding="utf-8") != text]
    for path in changed:
        path.write_text(edits[path], encoding="utf-8")
    return changed


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    """Command-line entry point; returns the process exit code."""
    args = sys.argv[1:] if argv is None else argv
    if args == ["--check"]:
        problems = check(root)
        if problems:
            print(f"bump_version: {len(problems)} place(s) disagree with the workspace version:")
            print("\n".join(f"  ✗ {problem}" for problem in problems))
            print("Run `uv run python tools/bump_version.py <version>` to write one version everywhere.")
            return 1
        print(f"bump_version: ✓ every package is at {spots(root)[0].value} and pins its siblings to it.")
        return 0
    if len(args) == 1 and not args[0].startswith("-"):
        try:
            changed = bump(root, args[0])
        except ValueError as error:
            print(f"bump_version: {error}")
            return 2
        reinstall = " ".join(f"--reinstall-package {package.name}" for package in packages(root))
        print(
            f"bump_version: wrote {args[0]} to {len(changed)} file(s). Next: `uv lock`, then\n"
            # uv keys an editable install's metadata on its pyproject.toml, which a bump leaves alone for a
            # package without sibling pins, so a plain sync would keep reporting the old version.
            f"  uv sync --all-packages --all-groups {reinstall}\n"
            "(add the --extra you installed with, e.g. --extra cpu, or it swaps in the default torch)\n"
            "and review the diff."
        )
        return 0
    print("usage: python tools/bump_version.py (--check | VERSION)")
    return 2


if __name__ == "__main__":
    sys.exit(main())
