"""Response of held-out models to an imposed phase modulation of UEX recordings.

    python run/phase.py uex_windows.npz models/primary frequency.csv --probe frequency
    python run/phase.py uex_windows.npz models/primary mirror.csv --probe mirror
    ... --people P001 P002      # a quick partial run; without it 110 people, better on a multi-core server

frequency  eight rates, two amplitudes, one phase pair per recording, harmonic ratio 0.35.
mirror     125, 145, 155 and 175 bpm with four new phase pairs, with and without the second harmonic. At 145 and
           155 bpm the second-harmonic samples are identical, so only the fundamental differs.

Both scripts read the last of 11 windows (up to 30 s of radar). The imposed waveform is not a chest displacement.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from common import bootstrap, recordings
from train import load_model

from firstreading.data import load_windows, worker_pool
from firstreading.estimator import predict
from firstreading.features import add_past, window_features
from firstreading.history import normalized, point_estimate, reweight
from firstreading.probe import displacement, mirror_displacement, modulate

T = np.arange(11) * 2.0


def conditions(probe, record):
    """(phase, rate, amplitude, harmonic, displacement) list. Seeds are tied to the UEX recording number."""
    person, posture, state = record.split("|")
    number = 4 * (int(person[1:]) - 1) + 2 * (posture == "Sitting") + (state != "Rest")
    if probe == "frequency":
        phi, psi = np.random.default_rng(880101 + number).uniform(0, 2 * np.pi, 2)
        return [(0, h, a, 0.35, displacement(h, a, phi, psi))
                for h in (85, 125, 150, 155, 160, 165, 170, 175) for a in (0.12, 0.35)]
    angles = np.random.default_rng(301918 + number).uniform(0, 2 * np.pi, (4, 2))
    return [(k, h, a, b, mirror_displacement(h, a, *angles[k], harmonic=b))
            for k in range(4) for h in (125, 145, 155, 175) for a in (0.12, 0.35) for b in (0.35, 0.0)]


def features(job):
    """(conditions, 11, 64, 141); the unmodulated recording comes first."""
    x, waves = job
    return np.stack([[window_features(c[20 * k:20 * k + 100]) for k in range(11)]
                     for c in [x] + [modulate(x, d) for d in waves]])


def summarize(table, probe):
    keys = ["person", "record", "seed", "phase"]
    if probe == "frequency":
        steps = [(155, 175, 0.35)]
    else:
        steps = [(lo, hi, b) for lo, hi in ((145, 155), (125, 145), (155, 175)) for b in (0.35, 0.0)]
    wide = table[table.rate > 0].pivot(index=keys, columns=["rate", "amplitude", "harmonic"], values="reading")
    for low, high, b in steps:
        for a in (0.12, 0.35):
            v = (wide[high, a, b] - wide[low, a, b]).groupby(level="person").mean().to_numpy()
            lo, hi = bootstrap(v)
            print(f"{low} -> {high} bpm, A = {a} mm, b = {b}: {v.mean():+7.2f} bpm [{lo:.2f}, {hi:.2f}], "
                  f"{(v > 0).sum()} of {len(v)} people positive")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("windows")
    ap.add_argument("models")
    ap.add_argument("out")
    ap.add_argument("--probe", choices=["frequency", "mirror"], default="frequency")
    ap.add_argument("--people", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = load_windows(a.windows)
    held = {}
    for path in sorted(Path(a.models).glob("f*s*.npz")):
        with np.load(path) as f:
            for person in np.unique(d["subject"][f["test_index"]]):
                held.setdefault(str(person), []).append(path)
    items = [r for r in recordings(d["record"], d["t"], d["state"] == "Post-Exercise")
             if str(d["subject"][r[0]]) in (a.people or held)]
    names = [str(d["record"][r[0]]) for r in items]
    specs = [conditions(a.probe, n) for n in names]
    jobs = [(np.concatenate([d["cube"][r[k]] for k in (0, 5, 10)]), [s[-1] for s in sp])
            for r, sp in zip(items, specs)]
    rows, models = [], {}
    with worker_pool(a.workers) as pool:
        for name, spec, f in zip(names, specs, pool.map(features, jobs)):
            person = name.split("|")[0]
            record, t = np.repeat(np.arange(len(f)), 11), np.tile(T, len(f))
            x = add_past(f.reshape(-1, 64, 141), record, t)
            for path in held[person]:
                if path not in models:
                    models[path] = load_model(path)
                net, density, _ = models[path]
                p = reweight(normalized(predict(net, x)), record, t, density)
                for s, y in zip([(0, 0, 0.0, 0.0)] + [s[:-1] for s in spec], point_estimate(p).reshape(-1, 11)[:, -1]):
                    rows.append((person, name, path.stem[-1], *s, y))
    table = pd.DataFrame(rows, columns="person record seed phase rate amplitude harmonic reading".split())
    table.to_csv(a.out, index=False)
    summarize(table, a.probe)


if __name__ == "__main__":
    main()
