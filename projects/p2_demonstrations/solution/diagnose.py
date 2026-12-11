# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""P2 chapter 7, the reference diagnosis: read the doctor's report on the exam and name each problem.

This is how the reference solution reasons, written as a script so it can be checked on any exam. Do it by
hand first: read every finding, then look the check up in `benchtop data broken --list`. Run it from the
project folder after the doctor has checked the exam with `--out outputs/exam-doctor`:

    uv run python solution/diagnose.py outputs/exam-doctor/doctor-report.json > outputs/diagnosis.yaml

A finding names a problem only if its check can find that problem and its title says what the problem's
fault is: D4 also reports idle ends and arms that never move, and D5 values out of range and the wrong
units, which are not what `idle-start` and `flipped-gripper` planted. Info findings are not problems.
"""

import json
import sys
from pathlib import Path
from typing import Any

from benchtop_data.broken import PROBLEMS

CUES = {
    "idle-start": "at the start",
    "flipped-gripper": "wrong way round",
    "wrong-fps": "metadata says",
    "dropped-frames": "dropped frames",
}
"""Words in a finding's title that tell apart the faults one check can report. The D2 cues never fire on the
exam (`wrong-fps` is planted alone, `dropped-frames` cannot be written to a folder); they make the script
work on any dataset `benchtop data broken` writes."""


def diagnose(report: dict[str, Any]) -> list[dict[str, Any]]:
    """One diagnosis entry per warning or error the report lists that a planted problem explains."""
    entries: list[dict[str, Any]] = []
    for finding in report["findings"]:
        if finding["severity"] == "info":
            continue  # a description, not a problem
        title = str(finding["title"]).lower()
        for name, problem in PROBLEMS.items():
            if problem.check_id != finding["check_id"]:
                continue
            if name in CUES and CUES[name] not in title:
                continue
            entries.append({"problem": name, "check": problem.check_id, "episodes": finding["episodes"]})
    return entries


if __name__ == "__main__":
    if len(sys.argv[1:]) != 1:
        sys.exit("usage: python solution/diagnose.py <doctor-report.json>")
    found = diagnose(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print("problems:" if found else "problems: []")
    for entry in found:
        print(f"  - problem: {entry['problem']}")
        print(f"    check: {entry['check']}")
        print(f"    episodes: {json.dumps(entry['episodes'])}")
