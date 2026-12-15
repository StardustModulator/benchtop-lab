# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""tools/sbom.py: a reproducible CycloneDX SBOM of uv.lock with a licence on every component."""

from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING, Any

import pytest

import license_audit
import sbom

if TYPE_CHECKING:
    from pathlib import Path

BOM: dict[str, Any] = {
    "bomFormat": "CycloneDX",
    "specVersion": "1.5",
    "version": 1,
    "serialNumber": "urn:uuid:random",
    "metadata": {
        "timestamp": "2026-12-15T00:00:00Z",
        "component": {
            "type": "library",
            "bom-ref": "ws-9",
            "name": "ws",
            "properties": [{"name": "uv:package:is_synthetic_root", "value": "true"}],
        },
    },
    "components": [
        {"type": "library", "bom-ref": "zlib-ish-2@1.0", "name": "Zlib_Ish", "version": "1.0"},
        {"type": "library", "bom-ref": "attrs-1@25.1", "name": "attrs", "version": "25.1"},
        {
            "type": "library",
            "bom-ref": "ws-1@0.1",
            "name": "ws",
            "properties": [{"name": "uv:package:is_project_root", "value": "true"}],
        },
    ],
}
LICENSES = {"attrs": "MIT", "zlib-ish": "Zlib"}


def test_enrich_adds_licences_and_names_the_root() -> None:
    out = sbom.enrich(BOM, LICENSES, "ab" * 32, "1.2.3")
    by_name = {item["name"]: item for item in out["components"]}
    assert by_name["attrs"]["licenses"] == [{"expression": "MIT"}]
    assert by_name["Zlib_Ish"]["licenses"] == [{"expression": "Zlib"}]
    assert by_name["ws"]["licenses"] == [{"expression": "Apache-2.0"}]
    root = out["metadata"]["component"]
    assert (root["name"], root["version"], root["type"]) == ("benchtop-lab", "1.2.3", "application")
    assert "properties" not in root
    assert [item["bom-ref"] for item in out["components"]] == sorted(
        item["bom-ref"] for item in BOM["components"]
    )
    assert "licenses" not in BOM["components"][0]  # the input is not mutated


def test_enrich_is_reproducible_per_lockfile() -> None:
    first = sbom.enrich(BOM, LICENSES, "ab" * 32, "1.2.3")
    again = sbom.enrich(BOM, LICENSES, "ab" * 32, "1.2.3")
    other = sbom.enrich(BOM, LICENSES, "cd" * 32, "1.2.3")
    assert "timestamp" not in first["metadata"]
    assert first == again
    assert first["serialNumber"].startswith("urn:uuid:")
    assert first["serialNumber"] != other["serialNumber"]


def test_enrich_refuses_components_without_a_licence() -> None:
    with pytest.raises(sbom.SbomError, match=r"no licence known for attrs\. Run `make licenses`"):
        sbom.enrich(BOM, {"zlib-ish": "Zlib"}, "ab" * 32, "1.2.3")


def test_export_reports_a_failing_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 2, "", "error: lockfile needs to be updated")

    monkeypatch.setattr(subprocess, "run", failing)
    with pytest.raises(sbom.SbomError, match="Run `uv lock`"):
        sbom.export_bom()


def test_export_reports_a_missing_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("uv")

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(sbom.SbomError, match="not on PATH"):
        sbom.export_bom()


def test_main_writes_a_licensed_sbom_of_the_lockfile(tmp_path: Path) -> None:
    out = tmp_path / "sbom.cdx.json"
    assert sbom.main(["--out", str(out)]) == 0
    first = out.read_bytes()
    document = json.loads(first)
    assert (document["bomFormat"], document["specVersion"]) == ("CycloneDX", "1.5")
    assert document["metadata"]["component"]["name"] == "benchtop-lab"
    names = {item["name"] for item in document["components"]}
    assert {"lerobot", "mujoco", "torch", "benchtop-sim"} <= names
    assert all(item.get("licenses") for item in document["components"])
    assert sbom.main(["--out", str(out)]) == 0
    assert out.read_bytes() == first


def test_main_refuses_when_the_licence_audit_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(license_audit, "installed_metadata", dict)
    monkeypatch.setattr(license_audit, "POLICY", tmp_path / "policy.toml")
    (tmp_path / "policy.toml").write_text(
        '[first-party]\npackages = []\nlicense = "Apache-2.0"\n[allow]\nlicenses = ["MIT"]\n',
        encoding="utf-8",
    )
    assert sbom.main(["--out", str(tmp_path / "sbom.json")]) == 1
    assert "make licenses" in capsys.readouterr().err
    assert not (tmp_path / "sbom.json").exists()
