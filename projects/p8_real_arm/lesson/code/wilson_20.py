# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""The 95% Wilson interval for every success count out of 20 trials near P8's Pass bar."""

from benchtop_core.stats import wilson_interval
from benchtop_real.evaluation import DEFAULT_TRIALS as TRIALS
from benchtop_real.evaluation import PASS_LOWER_BOUND

print("successes  rate  lower  upper  Pass (lower >= 40%)")
for successes in range(10, 17):
    interval = wilson_interval(successes, TRIALS)
    verdict = "yes" if interval.low >= PASS_LOWER_BOUND else "no"
    rate = successes / TRIALS
    print(f"{successes:>6}/20  {rate:4.0%}  {interval.low:5.1%}  {interval.high:5.1%}  {verdict}")
