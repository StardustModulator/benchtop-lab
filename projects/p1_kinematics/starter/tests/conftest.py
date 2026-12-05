# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Make `import p1` find your package, starter/p1, so the tests need no PYTHONPATH.

Set P1_PACKAGE_DIR to test another copy (the repository runs these tests on the solution that way).
"""

import os
import sys
from pathlib import Path

PACKAGE_DIR = Path(os.environ.get("P1_PACKAGE_DIR") or Path(__file__).resolve().parents[1]).resolve()
for name in [name for name in sys.modules if name == "p1" or name.startswith("p1.")]:
    del sys.modules[name]
sys.path.insert(0, str(PACKAGE_DIR))
