import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def person_mean(values, person):
    _, i, n = np.unique(person, return_inverse=True, return_counts=True)
    return np.bincount(i, weights=np.asarray(values, float)) / n


def bootstrap(values, n=5000, seed=261215):
    """Person-level percentile interval; models and splits stay fixed."""
    values = np.asarray(values, float)
    draw = np.random.default_rng(seed).integers(len(values), size=(n, len(values)))
    return np.quantile(values[draw].mean(1), [0.025, 0.975])


def recordings(record, t, keep=None):
    """Index arrays of the recordings, each in chronological order."""
    index = np.arange(len(record)) if keep is None else np.flatnonzero(keep)
    index = index[np.lexsort((t[index], record[index]))]
    cut = np.flatnonzero(record[index][1:] != record[index][:-1]) + 1
    return np.split(index, cut) if len(index) else []
