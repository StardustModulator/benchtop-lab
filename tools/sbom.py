# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Write a CycloneDX 1.5 software bill of materials (SBOM) for everything in `uv.lock`, with licences.

`uv export --format cyclonedx1.5` lists every locked package with its version, purl and hashes but no licence.
This script adds the licence that `tools/license_audit.py` resolves for each component, names the root
component `benchtop-lab` at the workspace version, and makes the file reproducible: the serial number is
derived from the lockfile's SHA-256 and the timestamp is left out, so the same `uv.lock`, uv version and
synced environment always give the same bytes (uv names itself in `metadata.tools`; licences come from the
installed metadata and the policy). Each component's licence is the one the audit resolved for its name: where
a package is locked at several versions (torch per wheel flavour), the installed version's licence stands for
all of them.

Usage:
    uv run python tools/sbom.py                    # writes dist/sbom.cdx.json
    uv run python tools/sbom.py --out my-sbom.json

The file is a build artefact (ADR-073): CI checks that it builds on every run and the release (S70) attaches
it; it is not committed, so it can never go stale. Run `uv sync --all-packages --all-groups` first (licences
come from the installed metadata and the policy's overrides).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tomllib
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import license_audit

if TYPE_CHECKING:
    from collections.abc import Mapping

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "dist" / "sbom.cdx.json"
UV_EXPORT = (
    "uv",
    "export",
    "--format",
    "cyclonedx1.5",
    "--frozen",
    "--all-packages",
    "--all-groups",
    "--all-extras",
    "--quiet",
)


class SbomError(RuntimeError):
    """The SBOM could not be built; the message says why and what to run next."""


def export_bom(root: Path = ROOT) -> dict[str, Any]:
    """Run `uv export` in `root` and return the CycloneDX document it prints."""
    try:
        done = subprocess.run(UV_EXPORT, cwd=root, capture_output=True, text=True, check=False)
    except FileNotFoundError as error:
        raise SbomError("`uv` is not on PATH. Install uv (https://docs.astral.sh/uv/) and rerun.") from error
    if done.returncode != 0:
        raise SbomError(
            f"`{' '.join(UV_EXPORT)}` failed: {done.stderr.strip()}\n"
            "Likely cause: uv.lock is out of date with pyproject.toml. Run `uv lock`, then rerun this script."
        )
    document: dict[str, Any] = json.loads(done.stdout)
    return document


def enrich(
    bom: dict[str, Any], licenses: Mapping[str, str], lock_sha256: str, version: str
) -> dict[str, Any]:
    """Return a copy of `bom` with licences, a named root component and reproducible metadata.

    Raises `SbomError` naming every component whose licence is unknown.
    """
    out: dict[str, Any] = json.loads(json.dumps(bom))
    out["serialNumber"] = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, 'benchtop-lab:uv.lock:' + lock_sha256)}"
    metadata = out.setdefault("metadata", {})
    metadata.pop("timestamp", None)
    root = metadata.setdefault("component", {})
    root.update(
        {
            "type": "application",
            "name": "benchtop-lab",
            "version": version,
            "licenses": [{"expression": "Apache-2.0"}],
        }
    )
    root.pop("properties", None)
    missing = []
    for component in out.get("components", []):
        license_text = licenses.get(license_audit.normalize(component.get("name", "")))
        if license_text is None and _is_project_root(component):
            license_text = "Apache-2.0"  # the workspace root that carries the dependency groups: our own code
        if license_text is None:
            missing.append(component.get("name", "?"))
            continue
        component["licenses"] = [{"expression": license_text}]
    if missing:
        raise SbomError(
            f"no licence known for {', '.join(sorted(missing))}. Run `make licenses` to see why, fix "
            "tools/license_policy.toml, then rerun."
        )
    out["components"] = sorted(out.get("components", []), key=lambda item: item.get("bom-ref", ""))
    return out


def _is_project_root(component: Mapping[str, Any]) -> bool:
    return any(
        item.get("name") == "uv:package:is_project_root" and item.get("value") == "true"
        for item in component.get("properties", [])
    )


def workspace_version(root: Path = ROOT) -> str:
    """The shared Benchtop Lab version from the root `pyproject.toml`."""
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="output file (default: dist/sbom.cdx.json)"
    )
    args = parser.parse_args(argv)
    lock = (ROOT / "uv.lock").read_bytes()
    policy = license_audit.load_policy(license_audit.POLICY.read_text(encoding="utf-8"))
    result = license_audit.audit(
        license_audit.locked_packages(lock.decode("utf-8")), license_audit.installed_metadata(), policy
    )
    if not result.ok:
        print(
            "sbom: the dependency licence audit fails, so the SBOM would record licences that break the "
            "policy. Run `make licenses` to see why, fix it, then rerun `make sbom`.",
            file=sys.stderr,
        )
        return 1
    licenses = {row.name: row.license for row in result.rows if row.license is not None}
    try:
        bom = enrich(export_bom(), licenses, hashlib.sha256(lock).hexdigest(), workspace_version())
    except SbomError as error:
        print(f"sbom: {error}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bom, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(bom['components'])} components, CycloneDX {bom.get('specVersion')}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
