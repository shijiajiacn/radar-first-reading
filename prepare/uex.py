"""UEX (doi:10.5281/zenodo.18599983) -> window file.

    python prepare/uex.py PATH/TO/db_records uex_windows.npz

The archive stores radar data as Python pickles. Unpickling can execute code, so open only files from the
official archive.
"""
import json
import pickle
import sys
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from convert import rate_reference
from firstreading.data import save_windows

EXCLUDED = ("P041", "Sitting", "Post-Exercise")   # ECG starts 25.0 s after the radar
FS = 50.0


def radar(path):
    data, ranges = pickle.loads(zlib.decompress(path.read_bytes()))
    ranges = np.ravel(ranges)
    keep = (ranges >= 0.30) & (ranges <= 2.0)
    assert keep.sum() == 6 and data.shape[1] == 8
    return data[:, :, keep].transpose(0, 2, 1)


def bandpass(x, fs):
    high = min(40.0 / (fs / 2), 0.999999)
    sos = signal.butter(4, [0.5 / (fs / 2), high], btype="band", output="sos")
    return signal.sosfiltfilt(sos, x)


def ecg_50hz(folder):
    table = pd.read_csv(folder / "movesense_ecg.csv")
    stamp = pd.to_datetime(table["Timestamp"]).to_numpy()
    fs = (len(stamp) - 1) / ((stamp[-1] - stamp[0]).astype("timedelta64[ns]").astype(float) / 1e9)
    x = bandpass(table["mV"].to_numpy(float), fs)
    ratio = Fraction(int(FS), int(round(fs))).limit_denominator(10000)
    up, down = ratio.numerator, ratio.denominator
    taps = min(1024, max(33, 8 * down + 1))
    fir = signal.firwin(taps + (taps % 2 == 0), 0.4 * up / down)
    x = signal.filtfilt(fir, [1.0], x, padlen=min(3 * (len(fir) - 1), len(x) - 1))
    return signal.resample_poly(x, up, down)


def r_peaks(folder):
    """R-peak sample numbers at 50 Hz, detected with NeuroKit2."""
    import neurokit2 as nk
    x = bandpass(ecg_50hz(folder), FS)
    _, info = nk.ecg_peaks(x, sampling_rate=int(FS), method="neurokit", correct_artifacts=False)
    return np.sort(np.asarray(info["ECG_R_Peaks"], int))


def main(root, target):
    out = {k: [] for k in ("cube", "subject", "record", "t", "y", "state")}
    for path in sorted(Path(root).glob("P[0-9][0-9][0-9]/*/*/radar_rFFTs.zlib")):
        subject, posture, state = path.relative_to(root).parts[:3]
        state = "Rest" if state.lower() == "rest" else "Post-Exercise"
        if (subject, posture, state) == EXCLUDED:
            continue
        period = float(json.loads((path.parent / "radar_chirpConfig.json").read_text())["PERIODICITY"])
        assert period == 100.0, "expected 10 frames per second"
        x, peaks = radar(path), r_peaks(path.parent)
        for start in range(0, len(x) // 10 - 9, 2):
            out["cube"].append(x[10 * start:10 * start + 100].astype("complex64"))
            out["y"].append(rate_reference(peaks, FS, start))
            out["t"].append(float(start))
            out["subject"].append(subject)
            out["record"].append("|".join((subject, posture, state)))
            out["state"].append(state)
    save_windows(target, **{k: np.array(v) for k, v in out.items()})
    print(len(out["t"]), "windows,", int(np.isfinite(out["y"]).sum()), "with a valid reference")
    print("the paper uses 9,659 and 9,045")


if __name__ == "__main__":
    main(*sys.argv[1:3])
