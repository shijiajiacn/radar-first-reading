"""Reweighting of the current output distribution by recent output distributions."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax

from .features import GRID


def normalized(p, floor=1e-12):
    p = np.maximum(np.asarray(p, float), floor)
    return p / p.sum(1, keepdims=True)


def label_density(train_hr):
    """Smoothed density of the training references, mixed with 10% uniform mass."""
    y = train_hr[np.isfinite(train_hr)]
    p = np.exp(-0.5 * ((y[:, None] - GRID) / 5.0) ** 2).mean(0)
    return 0.9 * p / p.sum() + 0.1 / len(GRID)


def reweight(p, record, t, density, strength=0.5, hop=2.0, lags=5):
    """p_j * exp(strength * clip(log(0.2 + 0.8 A_j / density), -1.6, 2.3)), renormalized.

    A_j averages the previous one to five distributions, each smoothed by 3*sqrt(lag) bpm.
    """
    order = np.lexsort((t, record))
    r, ts, q = np.asarray(record)[order], np.asarray(t)[order], p[order]
    a, n = np.zeros_like(q, dtype=float), np.zeros((len(q), 1))
    for j in range(1, lags + 1):
        use = np.flatnonzero((r[j:] == r[:-j]) & np.isclose(ts[j:] - ts[:-j], hop * j)) + j
        if len(use):
            a[use] += gaussian_filter1d(q[use - j], 3.0 * np.sqrt(j), axis=1)
            n[use] += 1
    a /= np.maximum(n, 1)
    e = 0.2 + 0.8 * a / density
    e[n[:, 0] == 0] = 1.0
    e = np.clip(np.log(e), -1.6, 2.3)[np.argsort(order)]
    return softmax(np.log(np.maximum(p, 1e-12)) + strength * e, axis=1)


def point_estimate(p):
    return p @ GRID


def report_candidate(p):
    """Midpoint of the 10 contiguous bins with the largest mass, and that mass (ties: lowest rate)."""
    c = np.pad(normalized(p).cumsum(1), ((0, 0), (1, 0)))
    m = c[:, 10:] - c[:, :-10]
    j = m.argmax(1)
    return 44.5 + j, m[np.arange(len(m)), j]
