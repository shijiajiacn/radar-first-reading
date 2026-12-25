"""Cai et al. (doi:10.5281/zenodo.16900785), baseline trial of P01-P15 -> window file.

    python prepare/cai.py FOLDER cai_windows.npz      # FOLDER/P01/00.mat, FOLDER/P01/00.csv, ...
"""
import sys
from pathlib import Path

import numpy as np
from scipy import fft, io, signal

from convert import EDGES, rate_reference, strongest_gates
from firstreading.data import save_windows

ADC, FS_ADC, SLOPE = 256, 5.12e6, 66.590e12
RANGE = np.arange(ADC) * 299792458.0 * FS_ADC / (2 * SLOPE * ADC)
GATES = np.flatnonzero((RANGE >= 0.3) & (RANGE <= 2.0))
SECTION = np.digitize(RANGE[GATES], EDGES) - 1


def radar(path):
    """12 virtual channels, 100 frames/s, averaged over 10 frames; Hann range FFT."""
    x = io.loadmat(path, variable_names=["adcData"])["adcData"]
    x = x.reshape(12, x.shape[1] // ADC // 10, 10, ADC).mean(axis=2)
    x = fft.fft(x * signal.windows.hann(ADC, sym=False), axis=-1).transpose(1, 2, 0)
    return x[:, GATES].astype("complex64")


def pulses(path):
    with open(path, encoding="utf-8-sig") as f:
        assert f.readline().strip().endswith(",200 Hz") and f.readline().split(",")[0].strip() == "PPG"
        x = np.loadtxt(f, delimiter=",", usecols=[0])
    x = signal.sosfiltfilt(signal.butter(3, (0.5, 4.5), fs=200, btype="bandpass", output="sos"), x)
    spread = np.diff(np.percentile(x, [5.0, 95.0]))[0]
    return signal.find_peaks(x, distance=66, prominence=0.25 * spread)[0]


def main(root, target):
    out = {k: [] for k in ("cube", "subject", "record", "t", "y")}
    for person in (f"P{i:02d}" for i in range(1, 16)):
        x, peaks = radar(Path(root) / person / "00.mat"), pulses(Path(root) / person / "00.csv")
        for start in range(10, len(x) // 10 - 9, 2):      # the first 10 s show a fixation cross
            w = x[10 * start:10 * start + 100]
            out["cube"].append(w[:, strongest_gates(w, SECTION)])
            out["y"].append(rate_reference(peaks, 200.0, start))
            out["t"].append(float(start - 10))
            out["subject"].append(person)
            out["record"].append(person)
    save_windows(target, **{k: np.array(v) for k, v in out.items()})
    print(len(out["t"]), "windows; the paper uses 525")


if __name__ == "__main__":
    main(*sys.argv[1:3])
