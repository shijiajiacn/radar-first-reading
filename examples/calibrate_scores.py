"""Calibrating the first report from scores alone; no radar data and no network. Simulated numbers.

    python examples/calibrate_scores.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firstreading.reporting import budget_threshold, crc_threshold, outcome, recording_scores

rng = np.random.default_rng(1)
END = 10 + 2.0 * np.arange(22)


def person():
    """22 overlapping windows: slowly varying confidence, more errors at low confidence."""
    z = 1 / (1 + np.exp(-(rng.normal(1, 1) + np.cumsum(rng.normal(0, 0.5, 22)))))
    return z, rng.random(22) < 0.7 * (1 - z) + 0.02


names = ("best window only", "running-maximum windows", "every window")
tally = {n: [] for n in names + ("ten checks, nine people",)}
for _ in range(2000):
    people = [person() for _ in range(30)]
    z, wrong = people[-1]
    scores = np.array([recording_scores(*p) for p in people[:-1]])
    cuts = {n: crc_threshold(scores[:, k], np.arange(29)) for k, n in enumerate(names)}
    cuts["ten checks, nine people"], _ = budget_threshold([p[0] for p in people[:9]],
                                                          lambda i, j: people[i][1][j], budget=10)
    for n, u in cuts.items():
        tally[n].append(outcome(z, wrong, np.zeros(22, bool), END, u))
print("First report on a new person, 2,000 simulated studies, budget 10%")
for n, r in tally.items():
    print(f"{n:25s} issued {np.mean([o['issued'] for o in r]):6.1%}   issued and wrong "
          f"{np.mean([o['wrong_high'] for o in r]):6.1%}   wait {np.mean([o['wait'] for o in r]):.1f} s")
