"""Controlled phase modulation of a recorded radar sequence. The imposed waveform is a test input, not chest motion."""
import numpy as np


def displacement(rate, amplitude, phi, psi, harmonic=0.35, n=300, fs=10.0, match_rms=False):
    """A [sin(theta) + b sin(2 theta + psi)] in mm. match_rms keeps the RMS of the waveform with b = 0.35."""
    theta = 2 * np.pi * rate / 60 * np.arange(n) / fs + phi
    if match_rms:
        amplitude = amplitude * np.sqrt((1 + 0.35 ** 2) / (1 + harmonic ** 2))
    return amplitude * (np.sin(theta) + harmonic * np.sin(2 * theta + psi))


def mirror_displacement(rate, amplitude, phi, psi, harmonic=0.35, n=300, fs=10.0):
    """As above, but h and 300 - h bpm share identical second-harmonic samples (10 Hz only).

    The harmonic phase is psi at the lower rate, which equals pi - psi at the mirrored rate.
    """
    t = np.arange(n) / fs
    low = min(rate, 300 - rate)
    return amplitude * (np.sin(2 * np.pi * rate / 60 * t + phi) + harmonic * np.sin(4 * np.pi * low / 60 * t + psi))


def modulate(cube, d, wavelength=5.0):
    """M + (X - M) exp(j 4 pi d / wavelength), M the per-channel complex mean; d and wavelength in mm."""
    x = np.asarray(cube).astype(complex)
    mean = x.mean(0, keepdims=True)
    return mean + (x - mean) * np.exp(4j * np.pi * d / wavelength).reshape((-1,) + (1,) * (x.ndim - 1))
