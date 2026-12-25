"""Common window file used by every script.

cube      (N, 100, 6, C) complex64, 10 s at 10 Hz, six range gates, C channels
subject   (N,) person identifier, string
record    (N,) recording identifier, string
t         (N,) window start in s from the beginning of the recording, step 2 s
y         (N,) reference heart rate in bpm, NaN if invalid
state     (N,) optional: "Rest" or "Post-Exercise"
"""
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .features import window_features


def save_windows(path, **arrays):
    assert {"cube", "subject", "record", "t", "y"} <= set(arrays)
    n = len(arrays["cube"])
    assert all(len(v) == n for v in arrays.values()) and arrays["cube"].shape[1] == 100
    np.savez(path, **arrays)


def load_windows(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def worker_pool(workers):
    """Processes with one linear-algebra thread each; more threads than cores make the small SVDs very slow."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def _features(block):
    return np.stack([window_features(c) for c in block])


def feature_array(cube, workers=1, chunk=64):
    blocks = [cube[i:i + chunk] for i in range(0, len(cube), chunk)]
    if workers == 1:
        return np.concatenate([_features(b) for b in blocks])
    with worker_pool(workers) as pool:
        return np.concatenate(list(pool.map(_features, blocks)))
