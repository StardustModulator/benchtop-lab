# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""docs/guides/troubleshooting.md quotes `benchtop doctor`; keep its quotes in step with the code."""

from __future__ import annotations

from pathlib import Path

from benchtop_lab.doctor.checks import GL_PACKAGES, GOOD_CPUS, GOOD_DISK_GIB, GOOD_RAM_GIB, MIN_DISK_GIB, SYNC

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guides" / "troubleshooting.md"


def _guide() -> str:
    return GUIDE.read_text(encoding="utf-8")


def test_the_gl_packages_are_the_doctors() -> None:
    assert GL_PACKAGES in _guide()


def test_the_sync_command_is_the_doctors_with_an_extra() -> None:
    text = _guide()
    assert f"`{SYNC}`" in text  # quoted as the doctor prints it, in the warning
    assert f"{SYNC} --extra cpu" in text


def test_the_thresholds_are_the_doctors() -> None:
    text = _guide()
    assert f"Fewer than {GOOD_CPUS} logical CPUs warns" in text
    assert f"Less than {GOOD_RAM_GIB:.0f} GiB warns" in text
    assert f"Less than {MIN_DISK_GIB:.0f} GiB free fails; less than {GOOD_DISK_GIB:.0f} GiB warns" in text
