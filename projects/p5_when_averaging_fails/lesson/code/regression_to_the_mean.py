# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Chapter 2: the single prediction with the lowest squared error against two equally common answers.

At the moment the demonstrations split, half of them turn the base (shoulder_pan) to +40 degrees, half to
-40 degrees, from the same observation. A policy that outputs one number for that observation and is trained
with mean squared error (MSE) is scored here for every candidate output from -40 to +40.
"""

from __future__ import annotations

import numpy as np

targets = np.repeat([40.0, -40.0], 500)
print(f"demonstrations: {np.sum(targets > 0)} turn to +40, {np.sum(targets < 0)} turn to -40")
print(f"{'prediction':>10}  {'MSE':>7}  {'mean |error|':>12}")
for prediction in (-40.0, -20.0, 0.0, 20.0, 40.0):
    error = targets - prediction
    print(f"{prediction:>+10.0f}  {np.mean(error**2):>7.0f}  {np.mean(np.abs(error)):>12.1f}")
best = float(np.mean(targets))
print(f"lowest MSE: {best:+.0f} degrees, the mean of the targets, an action no demonstration took")
print("mean |error| is 40.0 for every prediction between -40 and +40: it cannot choose either")
