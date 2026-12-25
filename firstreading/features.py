"""Spatial spectral features of one 10 s radar window (100 slow-time samples at 10 Hz, any number of channels).

Every feature is a power spectrum read at each candidate rate h = 40..180 bpm and at 2h.
At 10 Hz the second harmonic folds above 150 bpm: 2h and 600 - 2h share one frequency bin.
"""
import numpy as np
from scipy.signal.windows import tukey

GRID = np.arange(40.0, 181.0)   # candidate heart rates (bpm)
NFFT = 600                      # one bin per bpm at 10 Hz


def spectrum(a):
    a = a - a.mean(0)
    return np.abs(np.fft.fft(a * tukey(len(a), 0.35)[:, None], NFFT, axis=0)) ** 2


def two_sided(a):
    s = spectrum(a)
    return 0.5 * (s + s[(-np.arange(NFFT)) % NFFT])


def modes(x):
    """Left singular vectors of the time-centered window and mode powers relative to the first."""
    u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    return u, (s / max(s[0], 1e-12)) ** 2


def read_grid(spec):
    """(600, K) spectra -> (2K, 141) log-spectra at h and 2h, each relative to its mean over h."""
    i = GRID.astype(int)
    v = np.concatenate([spec[i], spec[2 * i]], axis=1).T
    return np.log(np.maximum(v / np.maximum(v.mean(1, keepdims=True), 1e-24), 1e-5)).astype("f")


def mode_features(x):
    """First set (32 rows): mode-weighted powers and lag-one products."""
    u, p = modes(x)
    w = np.stack([p] + [p / (p + d) for d in (1e-2, 1e-3, 1e-4)], 1)
    g = (u[1:] * u[:-1].conj()) @ w
    scale = np.sqrt(((np.abs(u[1:]) ** 2) @ w) * ((np.abs(u[:-1]) ** 2) @ w))
    parts = [two_sided(u) @ w, spectrum(g.imag), spectrum(g.real), spectrum(np.angle(g + 1e-4 * scale))]
    return read_grid(np.stack(parts, axis=2).reshape(NFFT, -1))


def motion_features(x):
    """Second set (32 rows): raw, channel-equalized and differenced observations."""
    m = x - x.mean(0)
    rms = np.sqrt(np.mean(np.abs(m) ** 2, 0))
    z = m / np.maximum(rms, max(np.sqrt(np.mean(np.abs(m) ** 2)) * 0.05, 1e-15))
    parts = []
    for r in (m, z, np.diff(m, axis=0), np.diff(z, n=2, axis=0)):
        u, p = modes(r)
        w = np.stack([p, p / (p + 1e-2), p / (p + 1e-4), p / (p + max(np.median(p), 1e-10))], 1)
        parts.append(two_sided(u) @ w)
    return read_grid(np.column_stack(parts))


def window_features(cube):
    """(100, gates, channels) complex window -> (64, 141). Rows 0..31 are the first set."""
    x = np.asarray(cube).astype(complex).reshape(len(cube), -1)
    return np.vstack([mode_features(x), motion_features(x)])


def add_past(features, record, t, hop=2.0, lags=5):
    """Stack each window with the mean of up to `lags` preceding windows of the same recording.

    Uses past radar only. The first window of a recording is its own past.
    """
    order = np.lexsort((t, record))
    r, ts, a = np.asarray(record)[order], np.asarray(t)[order], features[order]
    assert (np.diff(ts)[r[1:] == r[:-1]] > 0).all(), "window times must increase within a recording"
    total, n = np.zeros_like(a), np.zeros((len(a), 1, 1), "f")
    for j in range(1, lags + 1):
        use = np.flatnonzero((r[j:] == r[:-j]) & np.isclose(ts[j:] - ts[:-j], hop * j)) + j
        total[use] += a[use - j]
        n[use] += 1
    past = total / np.maximum(n, 1)
    past[n[:, 0, 0] == 0] = a[n[:, 0, 0] == 0]
    return np.concatenate([features, past[np.argsort(order)]], axis=1)
