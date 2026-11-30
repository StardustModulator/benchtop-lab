# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop_sim.envhub.export`: the folder's contents, reproducibility, integrity and safe replacement."""

from __future__ import annotations

import ast
import dataclasses
import json
import os
import shutil
import stat
import sys
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import benchtop_sim
from benchtop_sim import EnvConfig
from benchtop_sim.envhub import (
    EXPORT_FORMAT,
    MANIFEST_NAME,
    REQUIREMENTS,
    VENDOR_DIR,
    _copy_runtime,
    export,
    hub_env_source,
    requirement_pins,
    verify,
)
from benchtop_sim.envhub import card as card_module

TOP_LEVEL = {"env.py", "requirements.txt", "README.md", "LICENSE", "NOTICE", MANIFEST_NAME}


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One export of `reach`, shared by the read-only tests of this module."""
    return export("reach", tmp_path_factory.mktemp("envhub") / "reach").path


def test_export_writes_the_documented_layout(exported: Path) -> None:
    top = {path.name for path in exported.iterdir()}
    assert top == TOP_LEVEL | {VENDOR_DIR}
    vendored = exported / VENDOR_DIR / "benchtop_sim"
    assert (vendored / "__init__.py").is_file()
    assert (vendored / "tasks" / "reach.py").is_file()
    assert (vendored / "assets" / "robotstudio_so101" / "so101.xml").is_file()
    assert (vendored / "assets" / "robotstudio_so101" / "LICENSE").is_file()


def test_export_leaves_out_tools_caches_and_test_helpers(exported: Path) -> None:
    vendored = exported / VENDOR_DIR / "benchtop_sim"
    for excluded in ("benchmark", "envhub", "testing.py", "ik_mink.py", "reachability_cli.py"):
        assert not (vendored / excluded).exists(), excluded
    assert not [path for path in exported.rglob("*") if "__pycache__" in path.parts or path.suffix == ".pyc"]


def test_vendored_runtime_is_a_byte_copy_of_the_installed_package(exported: Path) -> None:
    package = Path(benchtop_sim.__file__).parent
    vendored = exported / VENDOR_DIR / "benchtop_sim"
    for path in vendored.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (package / path.relative_to(vendored)).read_bytes(), path


def test_env_py_is_the_shipped_entry_point_unchanged(exported: Path) -> None:
    assert (exported / "env.py").read_bytes() == hub_env_source().read_bytes()


def test_manifest_names_the_task_versions_and_every_file(exported: Path) -> None:
    manifest = json.loads((exported / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["format"] == EXPORT_FORMAT
    assert manifest["task"] == "reach"
    assert manifest["benchtop_sim_version"] == benchtop_sim.__version__
    assert manifest["requirements"] == requirement_pins()
    files = {path.relative_to(exported).as_posix() for path in exported.rglob("*") if path.is_file()}
    assert set(manifest["files"]) == files - {MANIFEST_NAME}
    assert all(len(digest) == 64 for digest in manifest["files"].values())


def test_requirements_pin_exactly_the_runtime_dependencies(exported: Path) -> None:
    lines = (exported / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert lines == [f"{name}=={metadata.version(name)}" for name in REQUIREMENTS]
    # The vendored runtime must not need anything else (lerobot, torch, other Benchtop packages).
    # Optional extras (`mink`, ADR-016) are not part of an export.
    declared = {
        requirement.name
        for requirement in map(Requirement, metadata.requires("benchtop-sim") or [])
        if requirement.marker is None or "extra" not in str(requirement.marker)
    }
    assert declared == set(REQUIREMENTS)


def test_vendored_modules_import_only_the_stdlib_the_requirements_and_themselves(exported: Path) -> None:
    allowed = set(sys.stdlib_module_names) | set(REQUIREMENTS) | {"benchtop_sim"}
    imported: dict[str, str] = {}
    for path in (exported / VENDOR_DIR / "benchtop_sim").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                imported.setdefault(name.split(".")[0], path.name)
    assert {name: where for name, where in imported.items() if name not in allowed} == {}


def test_licence_and_notice_cover_the_code_and_the_model(exported: Path) -> None:
    assert "Apache License" in (exported / "LICENSE").read_text(encoding="utf-8")
    notice = (exported / "NOTICE").read_text(encoding="utf-8")
    assert "MuJoCo Menagerie" in notice
    assert "_vendor/benchtop_sim/assets/robotstudio_so101/" in notice


def test_export_is_byte_for_byte_reproducible(exported: Path, tmp_path: Path) -> None:
    again = export("reach", tmp_path / "again").path
    first = (exported / MANIFEST_NAME).read_bytes()
    assert (again / MANIFEST_NAME).read_bytes() == first
    assert verify(again) == []


def test_export_result_lists_the_files_and_their_size(tmp_path: Path) -> None:
    result = export("reach", tmp_path / "out")
    assert result.task == "reach"
    assert result.path == (tmp_path / "out").absolute()
    on_disk = sorted(
        path.relative_to(result.path).as_posix() for path in result.path.rglob("*") if path.is_file()
    )
    assert list(result.files) == on_disk
    assert result.total_bytes == sum((result.path / name).stat().st_size for name in result.files)


# ----------------------------------------------------------------------------------------- verify


def test_verify_reports_changed_missing_and_unlisted_files(tmp_path: Path) -> None:
    folder = export("reach", tmp_path / "reach").path
    assert verify(folder) == []
    (folder / "README.md").write_text("edited\n", encoding="utf-8")
    (folder / "NOTICE").unlink()
    (folder / "extra.txt").write_text("x", encoding="utf-8")
    assert verify(folder) == ["missing: NOTICE", "changed: README.md", "not in the manifest: extra.txt"]


def test_verify_ignores_bytecode_caches(tmp_path: Path) -> None:
    folder = export("reach", tmp_path / "reach").path
    cache = folder / VENDOR_DIR / "benchtop_sim" / "__pycache__"
    cache.mkdir()
    (cache / "env.cpython-312.pyc").write_bytes(b"\0")
    assert verify(folder) == []


def test_verify_needs_a_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        verify(tmp_path)


# ----------------------------------------------------------------------------------------- target folder


def test_unknown_task_is_refused_with_the_available_ones(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"Unknown task 'nope'.*'reach'"):
        export("nope", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_empty_existing_folder_is_used(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    assert export("reach", tmp_path / "out").files


def test_an_earlier_export_is_kept_unless_overwrite(tmp_path: Path) -> None:
    folder = export("reach", tmp_path / "out").path
    (folder / "README.md").write_text("edited\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        export("reach", folder)
    assert (folder / "README.md").read_text(encoding="utf-8") == "edited\n"
    export("reach", folder, overwrite=True)
    assert verify(folder) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out"]  # no staging or retired folders left


def test_a_folder_that_is_not_an_export_is_never_replaced(tmp_path: Path) -> None:
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not an earlier export"):
        export("reach", folder, overwrite=True)
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "keep me"


@pytest.mark.parametrize("extra", ["notes.txt", ".git/HEAD", "checkpoints/model.safetensors"])
def test_overwrite_never_deletes_files_the_export_did_not_write(tmp_path: Path, extra: str) -> None:
    folder = export("reach", tmp_path / "out").path
    (folder / extra).parent.mkdir(parents=True, exist_ok=True)
    (folder / extra).write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError, match=r"files it did not write \(" + extra.replace(".", r"\.")):
        export("reach", folder, overwrite=True)
    assert (folder / extra).read_text(encoding="utf-8") == "keep me"


def test_a_failed_replacement_puts_the_earlier_export_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = export("reach", tmp_path / "out").path
    before = (folder / MANIFEST_NAME).read_bytes()
    rename = Path.rename
    calls = []

    def fail_second(self: Path, target: str | os.PathLike[str]) -> Path:
        calls.append(self)
        if len(calls) == 2:
            raise OSError("rename failed")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_second)
    with pytest.raises(OSError, match="rename failed"):
        export("reach", folder, overwrite=True)
    monkeypatch.undo()
    assert (folder / MANIFEST_NAME).read_bytes() == before
    assert verify(folder) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_the_export_folder_gets_the_usual_permissions(tmp_path: Path) -> None:
    mask = os.umask(0o022)
    try:
        folder = export("reach", tmp_path / "out").path
    finally:
        os.umask(mask)
    assert stat.S_IMODE(folder.stat().st_mode) == 0o755


def test_only_runtime_files_are_vendored(tmp_path: Path) -> None:
    source = tmp_path / "src"
    shutil.copytree(Path(benchtop_sim.__file__).parent / "tasks", source / "tasks")
    for junk in (".DS_Store", "tasks/reach.py.orig", "tasks/.reach.py.swp", "MUJOCO_LOG.TXT", ".cache/x.py"):
        (source / junk).parent.mkdir(parents=True, exist_ok=True)
        (source / junk).write_text("junk", encoding="utf-8")
    _copy_runtime(source, tmp_path / "out")
    copied = sorted(path.relative_to(tmp_path / "out").as_posix() for path in (tmp_path / "out").rglob("*"))
    assert "tasks/reach.py" in copied
    assert [name for name in copied if any(part.startswith(".") for part in name.split("/"))] == []
    assert not {".DS_Store", "MUJOCO_LOG.TXT", "tasks/reach.py.orig", ".cache"} & set(copied)


def test_verify_explains_a_manifest_that_is_not_ours(tmp_path: Path) -> None:
    (tmp_path / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match=r"not valid JSON.*export the folder again"):
        verify(tmp_path)
    (tmp_path / MANIFEST_NAME).write_text(json.dumps({"format": "other-v9", "files": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"format 'other-v9', not 'benchtop-envhub-v1'"):
        verify(tmp_path)


def test_a_file_in_the_way_is_refused(tmp_path: Path) -> None:
    (tmp_path / "out").write_text("", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        export("reach", tmp_path / "out")


def test_a_failed_export_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = export("reach", tmp_path / "out").path
    before = (folder / MANIFEST_NAME).read_bytes()

    def broken(*_: object, **__: object) -> str:
        raise OSError("disk full")

    monkeypatch.setattr("benchtop_sim.envhub.task_card", broken)
    with pytest.raises(OSError, match="disk full"):
        export("reach", folder, overwrite=True)
    assert (folder / MANIFEST_NAME).read_bytes() == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out"]


def test_parent_folders_are_created(tmp_path: Path) -> None:
    assert export("reach", tmp_path / "a" / "b" / "reach").path.is_dir()


# ----------------------------------------------------------------------------------------- task card


def test_card_has_front_matter_and_the_sections_a_user_needs(exported: Path) -> None:
    card = (exported / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\ntitle: Benchtop Lab reach (SO-101, MuJoCo)\nlicense: apache-2.0\n")
    assert "library_name: lerobot" in card
    for heading in (
        "# Benchtop Lab · `reach`",
        "## At a glance",
        "## The task",
        "## What LeRobot sees",
        "### Action and state",
        "## Options",
        "## Use it",
        "## Requirements",
        "## Licences",
    ):
        assert f"\n{heading}\n" in card, heading
    for key in ("observation.images.front", "observation.images.wrist", "observation.state"):
        assert f"`{key}`" in card
    assert "Move the gripper tip into a target sphere" in card
    assert card.endswith("\n")
    assert not card.endswith("\n\n")


def test_card_documents_every_option_and_every_joint(exported: Path) -> None:
    card = (exported / "README.md").read_text(encoding="utf-8")
    options = [field.name for field in dataclasses.fields(EnvConfig) if field.name != "fps"]
    assert set(card_module.OPTION_HELP) == set(options), "describe every new EnvConfig option in the card"
    for name in options:
        assert f"| `{name}` |" in card
    assert "| `fps` |" not in card
    for joint in benchtop_sim.JOINT_NAMES:
        assert f"`{joint}`" in card
    assert "| `image_size` | `[128, 128]` |" in card
    assert "| `episode_length` | `null` |" in card
    assert '| `region` | `"in_distribution"` |' in card
    assert "| `environment_state` | `false` |" in card


def test_card_drops_references_to_the_planning_docs(exported: Path) -> None:
    card = (exported / "README.md").read_text(encoding="utf-8")
    assert "PLAN §" not in card
    assert "see the module docstring" not in card


def test_card_commands_point_at_the_export_and_never_push(exported: Path) -> None:
    card = (exported / "README.md").read_text(encoding="utf-8")
    assert "--env.type=envhub --env.hub_path=./envhub/reach --env.trust_remote_code=true" in card
    assert "--robot.type=sim --robot.env.type=envhub" in card
    assert "--dataset.push_to_hub=false" in card
    assert "--dataset.reset_time_s=0" in card


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (None, "null"),
        (True, "true"),
        (False, "false"),
        ((1, 2), "[1, 2]"),
        ("a", '"a"'),
        (0.01, "0.01"),
        (3, "3"),
    ],
)
def test_card_shows_defaults_as_json(value: object, text: str) -> None:
    assert card_module.as_json(value) == text
