"""Twente (doi:10.4121/48acba04-96bc-4131-b52f-9e18458ad92b) -> window file. Extract the archive first.

    python prepare/twente.py PATH/TO/Human rest twente_rest.npz
    python prepare/twente.py PATH/TO/Human post twente_post.npz
"""
import sys
from pathlib import Path

import numpy as np

from convert import EDGES, strongest_gates
from firstreading.data import save_windows

SECOND = 10 * 2 * 128 * 4 * 250 * 4       # bytes: 20 frames x 128 chirps x 4 RX x 250 samples, int16 IQ
RANGE = np.arange(250) * 299792458 * 6.25e6 / (2 * 80e12 * 250)
GATES = np.flatnonzero((RANGE >= 0.3) & (RANGE <= 2))
SECTION = np.digitize(RANGE[GATES], EDGES) - 1


def files(root, state):
    if state == "rest":
        for n in range(1, 11):
            yield (n, 1, root / f"Radar data/Participant {n}/1. Distance Scenario/80 cm/1/data_Raw_0.bin",
                   root / f"HR_Ref_Values/Participant {n}/1. Distance Scenario/80 cm/R1.CSV")
    else:
        for n in (2, 3, 4, 6):
            for r in range(1, 5):
                yield (n, r, root / f"Radar data/Participant {n}/4. Elevated/80 cm/{r}/data_Raw_0.bin",
                       root / f"HR_Ref_Values/Participant {n}/4. Elevated/R{r}.CSV")


def radar(path):
    """First 60 s, averaged over 128 chirps and two frames (10 Hz); Hann range FFT."""
    seconds = []
    with open(path, "rb") as f:
        while len(seconds) < 60 and len(raw := f.read(SECOND)) == SECOND:
            v = np.frombuffer(raw, "<i2").reshape(-1, 4).astype("f")
            seconds.append((v[:, :2] + 1j * v[:, 2:]).reshape(10, 2, 128, 4, 250).mean(axis=(1, 2)))
    x = np.fft.fft(np.concatenate(seconds) * np.hanning(250), axis=2).transpose(0, 2, 1)
    return x[:, GATES]


def polar(path):
    rows = [line.split(b",") for line in path.read_bytes().splitlines()[3:]]
    return np.array([float(r[2]) for r in rows if len(r) > 2 and r[2].isdigit()])


def main(root, state, target):
    out = {k: [] for k in ("cube", "subject", "record", "t", "y")}
    for n, r, raw, ref in files(Path(root), state):
        x, y = radar(raw), polar(ref)
        for start in range(0, min(60, len(x) // 10, len(y)) - 9, 2):
            w = x[10 * start:10 * start + 100]
            out["cube"].append(w[:, strongest_gates(w, SECTION)].astype("complex64"))
            out["y"].append(y[start:start + 10].mean())
            out["t"].append(float(start))
            out["subject"].append(str(n))
            out["record"].append(f"{n}|{state}|{r}")
    save_windows(target, **{k: np.array(v) for k, v in out.items()})
    print(len(out["t"]), "windows; the paper uses 260 (rest) and 416 (post)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
