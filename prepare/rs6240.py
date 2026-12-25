"""RS6240 (doi:10.5281/zenodo.24036350) -> window file.

    python prepare/rs6240.py RAW_ARCHIVE.zip rs6240_windows.npz

RAW_ARCHIVE.zip is the raw-capture archive of the record; it holds one inner zip per experiment.
Experiments whose capture clock was not qualified by the data author are skipped (30 of 32 remain).
Subjects are numbered in archive order; no attempt is made to link them to other tables.
"""
import io
import json
import sys
import zipfile

import numpy as np
import pandas as pd

from convert import EDGES
from firstreading.data import save_windows

NS = 10 ** 9
BINS = np.arange(4, 26)                   # 0.08 m spacing, 0.32-2.00 m
SECTION = np.searchsorted(EDGES, BINS * 0.08, side="right") - 1
SECTION[np.isclose(BINS * 0.08, 2.0)] = 5


def window(ts, iq, start_ns):
    """100 half-open 100 ms averages; isolated empty bins are filled from their neighbors."""
    edge = np.searchsorted(ts, start_ns + np.arange(101, dtype="int64") * 100_000_000)
    n = np.diff(edge)
    part = iq[edge[0]:edge[-1]]
    total = np.pad(np.cumsum(part, axis=0, dtype=complex), ((1, 0), (0, 0), (0, 0)))
    x = np.diff(total[edge - edge[0]], axis=0) / np.maximum(n, 1)[:, None, None]
    empty = np.flatnonzero(n == 0)
    assert not np.any(np.diff(empty) == 1), "more than one consecutive empty bin"
    for j in empty:
        x[j] = x[1] if j == 0 else x[98] if j == 99 else 0.5 * (x[j - 1] + x[j + 1])
    power = np.var(x, axis=0).sum(axis=1)
    gates = [np.flatnonzero(SECTION == k)[np.argmax(power[SECTION == k])] for k in range(6)]
    return x[:, gates].astype("complex64")


def experiment(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        def read(name, depth=None):
            hit = [f for f in z.namelist() if f.endswith("/" + name) and (depth is None or f.count("/") == depth)]
            assert len(hit) == 1, name
            return z.read(hit[0])
        meta = json.loads(read("experiment.json", 1).decode("utf-8-sig"))
        if meta["synchronization"]["ads_clock_finalization"]["status"] != "QUALIFIED_POST_CAPTURE_CLOCK":
            return None
        with np.load(io.BytesIO(read("ads/ads_capture.npz")), allow_pickle=False) as p:
            formal = p["formal_window_mask"].astype(bool)
            mono, unix = (p[k][formal].astype("int64") for k in ("sample_mono_ns", "sample_unix_ns"))
        assert np.ptp(unix - mono) == 0
        ref = pd.read_csv(io.BytesIO(read("ads/hr_reference_10s.csv")))
        good = ref.quality_flag.eq("GOOD") & np.isfinite(ref.hr_reference_bpm)
        y = ref.hr_reference_bpm.where(good).set_axis((ref.window_start_unix_ns.to_numpy() - unix[0]) // NS)
        with np.load(io.BytesIO(read("radar/radar_capture.npz")), allow_pickle=False) as p:
            formal = p["formal_window_mask"].astype(bool)
            ts = p["pc_perf_counter_ns"][formal].astype("int64")
            iq = p["manual_real"][formal, :, 0][:, :, BINS].astype("f") \
                + 1j * p["manual_imag"][formal, :, 0][:, :, BINS].astype("f")
        return ts, iq.transpose(0, 2, 1), mono[0], y


def main(source, target):
    out = {k: [] for k in ("cube", "subject", "record", "t", "y")}
    starts = np.arange(0, 291, 2)
    with zipfile.ZipFile(source) as z:
        for i, name in enumerate(f for f in z.namelist() if f.lower().endswith(".zip")):
            item = experiment(z.read(name))
            if item is None:
                continue
            ts, iq, origin, y = item
            out["cube"] += [window(ts, iq, int(origin) + int(s) * NS) for s in starts]
            out["y"] += list(y.reindex(starts).to_numpy(float))
            out["t"] += list(starts.astype(float))
            out["subject"] += [f"E{i:02d}"] * len(starts)
            out["record"] += [f"E{i:02d}"] * len(starts)
    save_windows(target, **{k: np.array(v) for k, v in out.items()})
    print(len(out["t"]), "windows,", int(np.isfinite(out["y"]).sum()), "valid; the paper uses 4,380 and 4,350")


if __name__ == "__main__":
    main(*sys.argv[1:3])
