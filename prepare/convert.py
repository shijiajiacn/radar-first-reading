"""Shared steps of the converters."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
EDGES = np.linspace(0.3, 2.0, 7)     # six equal sections of the 0.3-2.0 m interval


def strongest_gates(cube, section):
    """In each section keep the gate with the largest cross-channel variance in this window. Radar only."""
    power = np.var(cube.astype(complex), axis=0).sum(-1)
    return np.array([np.argmax(np.where(section == k, power, -1.0)) for k in range(6)])


def rate_reference(peaks, fs, start, width=10.0):
    """60 / mean interval in [start, start + width) seconds, or NaN. `peaks` are sample numbers.

    An interval belongs to the window that contains its second peak. It is accepted if it lasts 0.33-1.50 s
    and lies within 30% of the local five-interval median. A window needs at least two accepted intervals,
    at most 20% rejected and a rate of 40-180 bpm.
    """
    peaks = np.asarray(peaks, int)
    if len(peaks) < 3:
        return np.nan
    rr, end = np.diff(peaks) / fs, peaks[1:] / fs      # integer difference first: ties at 30% are common
    median = np.array([np.median(rr[max(0, i - 2):i + 3]) for i in range(len(rr))])
    good = (rr >= 0.33) & (rr <= 1.5) & (np.abs(rr - median) <= 0.30 * median)
    inside = (end >= start) & (end < start + width)
    n, k = inside.sum(), (inside & good).sum()
    if k < 2 or n - k > 0.2 * n:
        return np.nan
    rate = 60.0 / rr[inside & good].mean()
    return rate if 40 <= rate <= 180 else np.nan
