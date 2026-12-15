# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""`benchtop clinic deploy`: run a policy in a case's deployment and write `deployment.json` (ADR-068).

The P7 checker compares the record of a learner's fixed policy (`outputs/fixes/case-N/deployment.json`) with
the record of the clean baseline (`outputs/clean/case-N-clean/deployment.json`).
"""

from __future__ import annotations

from pathlib import Path  # noqa: TC003  (Typer reads the annotations at runtime)
from typing import Annotated

import typer
from rich.markup import escape
from rich.status import Status

from benchtop_lab.clinic.commands import _status, clinic_app
from benchtop_lab.clinic.harness import EVALUATION_EPISODES, MAX_EPISODES
from benchtop_lab.clinic.models import DEPLOYMENT_FILE
from benchtop_lab.console import STATUS_GLYPHS, make_console
from benchtop_lab.grade.commands import fail

__all__ = ["deploy_command"]


@clinic_app.command("deploy")
def deploy_command(
    case: Annotated[
        Path,
        typer.Argument(
            help="The case folder: your fixed copy (outputs/fixes/case-N) or a clean variant (case-N-clean).",
            show_default=False,
        ),
    ],
    policy: Annotated[
        str,
        typer.Option(
            help="The policy trained on that folder's dataset (its pretrained_model folder), or `expert` "
            "to check that the case can be solved.",
            show_default=False,
        ),
    ],
    episodes: Annotated[
        int,
        typer.Option(
            help=f"Evaluation episodes (the val split's first seeds); the grade needs {EVALUATION_EPISODES}.",
            min=1,
            max=MAX_EPISODES,
        ),
    ] = EVALUATION_EPISODES,
) -> None:
    """Deploy a policy the way a clinic case says and record how often it succeeds.

    The case's hidden conditions apply, exactly as for the clean baseline. The record goes into the case
    folder as deployment.json, which `benchtop grade .` compares with the clean baseline's.
    The policy is the pretrained_model folder lerobot-train saves in checkpoints/last/ of its output_dir.
    Example: benchtop clinic deploy outputs/cases/case-3 --policy expert

    Exit status: 0 when the record was written, 2 when the case or the policy cannot be deployed.
    """
    from benchtop_core.errors import BenchtopError  # noqa: PLC0415
    from benchtop_lab.clinic.harness import deploy  # noqa: PLC0415

    console = make_console()
    with _status(console, f"{case.name}: loading the policy") as status:

        def progress(number: int, _success: bool) -> None:
            if isinstance(status, Status):
                status.update(escape(f"{case.name}: episode {number}/{episodes}") + "\N{HORIZONTAL ELLIPSIS}")

        try:
            record = deploy(case, policy, episodes=episodes, on_episode=progress)
        except BenchtopError as error:
            fail(error.what, cause=error.cause, fix=error.fix, code=2)
    out = case / DEPLOYMENT_FILE
    try:
        out.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except OSError as error:
        fail(
            f"Could not write {out}: {error.strerror or error}.",
            cause="The case folder may be read-only, or the disk full.",
            fix="Copy the case folder somewhere writable (cp -r) and deploy the copy.",
            code=2,
        )
    glyph = STATUS_GLYPHS["success"] if console.encoding.lower().startswith("utf") else "+"
    won = sum(record.successes)
    variant = " (clean variant)" if record.variant == "clean" else ""
    console.print(
        f"[success]{glyph}[/success] {record.label}{variant}: {won} of {len(record.successes)} episodes "
        f"succeeded ({record.success_rate * 100:.0f} %). Wrote {escape(str(out))}.",
        soft_wrap=True,
    )
    if record.policy.kind == "expert":
        console.print(
            "[muted]The scripted expert only shows that the case can be solved; the grade never counts "
            "it.[/muted]",
            soft_wrap=True,
        )
    elif episodes < EVALUATION_EPISODES:
        console.print(
            f"[muted]The grade compares {EVALUATION_EPISODES} episodes or more; deploy again with "
            f"--episodes {EVALUATION_EPISODES} before you hand in.[/muted]",
            soft_wrap=True,
        )
    else:
        console.print(
            "[muted]Next:[/muted] uv run benchtop grade . in the project folder compares it with the clean "
            "baseline",
            soft_wrap=True,
        )
