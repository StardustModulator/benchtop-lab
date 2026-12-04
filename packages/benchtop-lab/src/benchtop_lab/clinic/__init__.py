# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The debugging clinic (P7): cases to diagnose, generated deterministically (`benchtop clinic`, ADR-043).

Each learner gets six cases from a seed (`assign`). A case is a `pick_place` dataset recorded with the
scripted expert, carrying one of nine faults (`FAULTS`), plus how a policy trained on it is deployed
(`case.json`). The learner trains a policy, finds what is wrong without being told, and fixes it.

```python
from benchtop_lab.clinic import assign

for case in assign(seed=7):
    print(case.label, case.fault.id)  # the answer key; learners see only the labels
```

Recording needs the simulator, so building and writing live in `benchtop_lab.clinic.build` and
`benchtop_lab.clinic.write`; importing this package stays light.
"""

from benchtop_lab.clinic.assign import CASES_PER_LEARNER, AssignedCase, assign
from benchtop_lab.clinic.faults import FAULTS, Fault
from benchtop_lab.clinic.models import CASE_FILE, CaseFile, Deployment

__all__ = [
    "CASES_PER_LEARNER",
    "CASE_FILE",
    "FAULTS",
    "AssignedCase",
    "CaseFile",
    "Deployment",
    "Fault",
    "assign",
]
