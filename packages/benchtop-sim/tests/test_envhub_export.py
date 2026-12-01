# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop_sim.envhub.export`: the folder's contents, reproducibility, integrity and safe replacement."""

from __future__ import annotations

import dataclasses
import json
import os
import stat
from importlib import metadata
from pathlib import Path

import pytest

import benchtop_sim
import benchtop_sim.envhub as envhub_module
from benchtop_sim import EnvConfig
from benchtop_sim.envhub import (
    EXPORT_FORMAT,
    MANIFEST_NAME,
    REQUIREMENTS,
    VENDOR_DIR,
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
    for excluded in ("benchmark", "envhub", "testing.py"):
        assert not (vendored / excluded).exists(), excluded
    assert not [path for path in exported.rglob("*") if "__pycache__" in path.parts or path.suffix == ".pyc"]


def test_every_runtime_file_of_the_package_is_vendored(exported: Path) -> None:
    package = Path(benchtop_sim.__file__).parent
    vendored = exported / VENDOR_DIR / "benchtop_sim"
    expected = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file()
        and path.relative_to(package).parts[0] not in {"benchmark", "envhub", "testing.py"}
        and "__pycache__" not in path.parts
        and not path.name.startswith(".")
    }
    copied = {path.relative_to(vendored).as_posix() for path in vendored.rglob("*") if path.is_file()}
    assert copied == expected


def test_stray_files_in_the_source_tree_are_not_vendored(tmp_path: Path) -> None:
    source = tmp_path / "src"
    (source / "assets" / ".cache").mkdir(parents=True)
    kept = ("__init__.py", "py.typed", "assets/arm.xml", "assets/link.stl", "assets/LICENSE", "README.md")
    for name in kept:
        (source / name).write_text("kept\n", encoding="utf-8")
    for name in (".env", ".DS_Store", "x.py.swp", "MUJOCO_LOG.TXT", "notes.txt", "assets/.cache/a.py"):
        (source / name).write_text("secret\n", encoding="utf-8")
    envhub_module._copy_runtime(source, tmp_path / "out")
    copied = {path.relative_to(tmp_path / "out").as_posix() for path in (tmp_path / "out").rglob("*")}
    assert {path for path in copied if not path.endswith("assets")} == {
        "__init__.py",
        "py.typed",
        "README.md",
        "assets/arm.xml",
        "assets/link.stl",
        "assets/LICENSE",
    }


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_the_export_folder_is_readable_like_any_new_folder(tmp_path: Path) -> None:
    folder = export("reach", tmp_path / "reach").path
    plain = tmp_path / "plain"
    plain.mkdir()
    assert stat.S_IMODE(folder.stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)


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
    # The vendored runtime must not need anything else (lerobot, torch, other Benchtop packages). Optional
    # extras (`mink`, imported lazily by `ik_mink`, ADR-016) are not runtime requirements.
    declared = {
        req.split(";")[0].split(">")[0].split("<")[0].split("=")[0].strip()
        for req in metadata.requires("benchtop-sim") or []
        if "extra ==" not in req
    }
    assert declared == set(REQUIREMENTS)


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


@pytest.mark.parametrize("name", ["../outside.txt", "/etc/hostname", "_vendor/../../outside.txt"])
def test_verify_never_reads_outside_the_folder(tmp_path: Path, name: str) -> None:
    folder = export("reach", tmp_path / "out").path
    (tmp_path / "outside.txt").write_text("x", encoding="utf-8")
    manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["files"][name] = "0" * 64
    (folder / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    assert verify(folder) == [f"unsafe path in the manifest: {name}"]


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
    with pytest.raises(envhub_module.ExportExistsError, match="replace it with overwrite"):
        export("reach", folder)
    assert (folder / "README.md").read_text(encoding="utf-8") == "edited\n"
    export("reach", folder, overwrite=True)
    assert verify(folder) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out"]  # no staging or retired folders left


def test_files_added_to_an_earlier_export_are_never_deleted(tmp_path: Path) -> None:
    folder = export("reach", tmp_path / "out").path
    (folder / ".git").mkdir()
    (folder / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (folder / "notes.md").write_text("mine\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match=r"not part of it \(\.git/HEAD, notes\.md\).*Move them out"):
        export("reach", folder, overwrite=True)
    assert (folder / ".git" / "HEAD").is_file()
    assert (folder / "notes.md").is_file()


def test_bytecode_caches_do_not_block_overwriting_an_export(tmp_path: Path) -> None:
    folder = export("reach", tmp_path / "out").path
    (folder / "__pycache__").mkdir()
    (folder / "__pycache__" / "env.cpython-312.pyc").write_bytes(b"\0")
    export("reach", folder, overwrite=True)
    assert verify(folder) == []


def test_an_unreadable_manifest_is_not_taken_for_an_export(tmp_path: Path) -> None:
    folder = export("reach", tmp_path / "out").path
    (folder / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    with pytest.raises(FileExistsError, match="cannot be read"):
        export("reach", folder, overwrite=True)
    assert (folder / "env.py").is_file()


def test_dot_dot_in_the_target_names_the_folder_it_resolves_to(tmp_path: Path) -> None:
    sibling = tmp_path / "keep"
    sibling.mkdir()
    (sibling / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not an earlier export"):
        export("reach", tmp_path / "x" / ".." / "keep", overwrite=True)
    assert export("reach", tmp_path / "keep" / ".." / "fresh").path == tmp_path / "fresh"


def test_the_file_system_root_is_refused() -> None:
    with pytest.raises(ValueError, match="file-system root"):
        export("reach", Path(Path.cwd().anchor))


def test_a_failed_swap_puts_the_earlier_export_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = export("reach", tmp_path / "out").path
    before = (folder / MANIFEST_NAME).read_bytes()
    original = Path.rename
    calls = 0

    def flaky(self: Path, target: str | os.PathLike[str]) -> Path:
        nonlocal calls
        calls += 1
        if calls == 2:  # the first call retires the earlier export; the second moves the new one in
            raise OSError("cross-device link")
        return original(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    with pytest.raises(OSError, match="cross-device link"):
        export("reach", folder, overwrite=True)
    monkeypatch.undo()
    assert (folder / MANIFEST_NAME).read_bytes() == before
    assert verify(folder) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out"]


def test_a_folder_that_is_not_an_export_is_never_replaced(tmp_path: Path) -> None:
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not an earlier export"):
        export("reach", folder, overwrite=True)
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "keep me"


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
