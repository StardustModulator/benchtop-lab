# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The calibration check report as Markdown (`calib-check.md`) and the number formats the CLI shares with it.

Numbers use a true minus sign, an explicit plus on signed offsets, degrees as `4.1°` and the gripper's
opening as `2.0 %` (with a no-break space), so a column of offsets reads at a glance.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from benchtop_core.compat import calibrate_command

if TYPE_CHECKING:
    from benchtop_real.calib.models import CalibCheckReport, JointResult

__all__ = [
    "GLYPHS",
    "magnitude",
    "render_markdown",
    "signed",
    "status_label",
    "summary_line",
    "target_text",
    "threshold_text",
]

GLYPHS: Final = {"pass": "✓", "fail": "✕"}
_MINUS: Final = "\N{MINUS SIGN}"
_NBSP: Final = "\N{NO-BREAK SPACE}"


def _unit(unit: str, text: str) -> str:
    return f"{text}°" if unit == "deg" else f"{text}{_NBSP}%"


def signed(value: float, unit: str) -> str:
    """`+0.4°`, `−1.2°`, `+2.0 %` (one decimal, explicit sign, true minus)."""
    text = f"{abs(value):.1f}"
    sign = "" if text == "0.0" else ("+" if value > 0 else _MINUS)
    return _unit(unit, f"{sign}{text}")


def magnitude(value: float, unit: str) -> str:
    """`0.4°`, `2.0 %`: an unsigned amount with one decimal."""
    return _unit(unit, f"{abs(value):.1f}")


def target_text(value: float, unit: str) -> str:
    """A pose target: `+45°`, `−30°`, `0°` for joints, `50 %` for the gripper's opening."""
    text = f"{abs(value):g}"
    if unit != "deg":
        return _unit(unit, text)
    sign = "" if text == "0" else ("+" if value > 0 else _MINUS)
    return _unit(unit, f"{sign}{text}")


def threshold_text(value: float, unit: str) -> str:
    """A threshold without needless decimals: `3°`, `5 %`, `2.5°`."""
    return _unit(unit, f"{value:g}")


def status_label(status: str) -> str:
    """`✓ pass` or `✕ fail`: never colour alone."""
    return f"{GLYPHS[status]} {status}"


def summary_line(report: CalibCheckReport) -> str:
    """One sentence: the verdict and, when it fails, which joints and by how much."""
    failing = report.failing
    if not failing:
        worst = max(report.joints, key=lambda result: result.max_abs_offset / result.threshold)
        return (
            f"Every joint is within its threshold; the closest is {worst.joint} at "
            f"{magnitude(worst.max_abs_offset, worst.unit)} of {threshold_text(worst.threshold, worst.unit)}."
        )
    parts = [
        f"{result.joint} ({magnitude(result.max_abs_offset, result.unit)} in {result.worst_pose})"
        for result in failing
    ]
    noun = "joint is" if len(failing) == 1 else "joints are"
    return f"{len(failing)} {noun} at or above the threshold: {', '.join(parts)}."


def _joint_row(result: JointResult) -> str:
    cells = (
        f"`{result.joint}`",
        signed(result.mean_offset, result.unit),
        magnitude(result.mean_abs_offset, result.unit),
        magnitude(result.max_abs_offset, result.unit),
        result.worst_pose,
        threshold_text(result.threshold, result.unit),
        f"**{status_label(result.status)}**" if result.status == "fail" else status_label(result.status),
    )
    return "| " + " | ".join(cells) + " |"


def _escape(text: str) -> str:
    return text.replace("|", "\\|")


def render_markdown(report: CalibCheckReport) -> str:
    """The report as Markdown: verdict, per-joint table, what to do next, per-pose offsets, notes, arms.

    Args:
        report: A calibration check report.

    Returns:
        GitHub-flavoured Markdown ending with a newline.
    """
    when = report.created.strftime("%Y-%m-%d %H:%M %z")
    rehearsal = " (a rehearsal with simulated arms: no real arm was read)" if report.rehearsal else ""
    how = (
        "both arms posed by hand"
        if report.mode == "passive"
        else "the follower driving itself, leader matched"
    )
    lines = [
        f"# Calibration check: {status_label(report.verdict)}",
        "",
        f"Follower `{report.follower.id}` against leader `{report.leader.id}`, {report.mode} mode ({how}), "
        f"{len(report.poses)} poses × {report.samples_per_pose} readings, {when}{rehearsal}.",
        "",
        f"**{summary_line(report)}** An offset is the follower's reading minus the leader's with both arms "
        "in the same physical pose; a joint passes while its largest offset stays below the threshold.",
        "",
        "## Joints",
        "",
        "| Joint | Mean offset | Mean size | Largest | Worst pose | Threshold | Status |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- |",
        *(_joint_row(result) for result in report.joints),
        "",
        "## Next step",
        "",
    ]
    if report.failing:
        lines += [
            "Offsets compare the two arms, so they cannot say which arm is off. Recalibrate the one you "
            "trust less, sweeping every joint firmly to both of its stops when `lerobot-calibrate` asks (0° "
            "is the middle of the swept range; only `wrist_roll` takes it from the pose you hold), then run "
            "the check again:",
            "",
            "```bash",
            calibrate_command("follower", report.follower.port, report.follower.id),
            calibrate_command("leader", report.leader.port, report.leader.id),
            "```",
        ]
    else:
        lines.append(
            "Nothing to fix. Keep this report with your P8 submission; its calibration hashes identify the "
            "calibration files your evaluation must use."
        )
    joints = [result.joint for result in report.joints]
    units = {result.joint: result.unit for result in report.joints}
    lines += [
        "",
        "## Poses",
        "",
        "Offset per joint in each pose (follower − leader); *spread* is how much the arms moved while "
        "being read.",
        "",
        "| # | Pose | " + " | ".join(f"`{joint}`" for joint in joints) + " | Spread | Attempts |",
        "| ---: | --- | " + " | ".join("---:" for _ in joints) + " | ---: | ---: |",
    ]
    for item in report.poses:
        offsets = " | ".join(signed(item.offset[joint], units[joint]) for joint in joints)
        lines.append(f"| {item.index} | {item.name} | {offsets} | {item.spread:.1f} | {item.attempts} |")
    tracked = [item for item in report.poses if item.tracking_error is not None]
    if tracked:
        lines += [
            "",
            "Follower tracking error (goal − reading) in the active mode, mostly gravity; it does not "
            "count towards the verdict:",
            "",
            "| # | Pose | " + " | ".join(f"`{joint}`" for joint in joints) + " |",
            "| ---: | --- | " + " | ".join("---:" for _ in joints) + " |",
        ]
        for item in tracked:
            error = item.tracking_error or {}
            cells = " | ".join(signed(error[joint], units[joint]) for joint in joints)
            lines.append(f"| {item.index} | {item.name} | {cells} |")
    if report.notes:
        lines += ["", "## Notes", "", *(f"- {_escape(note)}" for note in report.notes)]
    lines += [
        "",
        "## Arms",
        "",
        "| Arm | Id | Port | Calibration file | SHA-256 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for arm in (report.follower, report.leader):
        lines.append(
            f"| {arm.role} | `{_escape(arm.id)}` | `{_escape(arm.port)}` | "
            f"`{_escape(arm.calibration_file)}` | `{arm.calibration_sha256[:16]}…` |"
        )
    lines += [
        "",
        f"<small>benchtop-real {report.generator} · report schema v{report.schema_version} · thresholds "
        f"{threshold_text(report.thresholds.degrees, 'deg')} (arm joints), "
        f"{threshold_text(report.thresholds.gripper, 'percent')} (gripper)</small>",
        "",
    ]
    return "\n".join(lines)
