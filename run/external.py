"""Frozen UEX models on another radar system, with the UEX rest threshold and with limited reference checks.

    python run/external.py uex_windows.npz models/primary twente_rest.npz
    python run/external.py uex_windows.npz models/primary twente_post.npz --calibration twente_rest.npz
"""
import argparse
from pathlib import Path

import numpy as np
from common import person_mean, recordings
from evaluate import policies
from train import load_model

from firstreading.data import feature_array, load_windows
from firstreading.estimator import predict
from firstreading.features import add_past
from firstreading.history import normalized, point_estimate, report_candidate, reweight
from firstreading.reporting import average_over_calibration_sets, outcome, wrong_flags


def apply(d, model, workers=1, cache={}):
    net, density, history = model
    key = id(d)
    if key not in cache:
        cache[key] = feature_array(d["cube"], workers)
    x = add_past(cache[key], d["record"], d["t"]) if history else cache[key][:, :32]
    p = normalized(predict(net, x))
    if history:
        p = reweight(p, d["record"], d["t"], density)
    return (point_estimate(p), *report_candidate(p))


def by_person(d, c, z):
    out = {}
    for i in recordings(d["record"], d["t"]):
        t = d["t"][i]
        out.setdefault(str(d["subject"][i[0]]), []).append(
            (z[i], wrong_flags(c[i], d["y"][i]), ~np.isfinite(d["y"][i]), t - t[0] + 10))
    return out


def compare(calibration, test, floor, budget=10):
    """Direct use of the source threshold, and nine-person calibration with up to `budget` checks."""
    direct = {p: [outcome(z, w, u, e, floor) for z, w, u, e in r] for p, r in test.items()}
    direct = {p: {k: float(np.mean([o[k] for o in r])) for k in r[0]} for p, r in direct.items()}
    single = {p: r[0][:2] for p, r in calibration.items()}
    assert all(len(r) == 1 for r in calibration.values()), "calibration uses one recording per person"
    return direct, average_over_calibration_sets(single, test, floor, m=9, budget=budget)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("uex")
    ap.add_argument("models")
    ap.add_argument("target")
    ap.add_argument("--calibration", help="window file of the calibration people, if not the target itself")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    source, target = load_windows(a.uex), load_windows(a.target)
    cal = load_windows(a.calibration) if a.calibration else target
    paths = sorted(Path(a.models).glob("f*s*.npz"))
    errors, tables = [], ([], [])
    ok = np.isfinite(target["y"])
    for path in paths:
        fit = dict(np.load(path))
        _, cut = policies([fit], *(source[k] for k in ("subject", "record", "t", "y", "state")))
        floor = cut[0, "Rest"][1]
        model = load_model(path)
        mean, c, z = apply(target, model, a.workers)
        errors.append(person_mean(np.abs(mean - target["y"])[ok], target["subject"][ok]).mean())
        test = by_person(target, c, z)
        _, cc, cz = apply(cal, model, a.workers)
        for table, r in zip(tables, compare(by_person(cal, cc, cz), test, floor)):
            table += r.values()
    print(f"MAE {np.mean(errors):.2f} bpm, {len(paths)} models")
    for name, table in zip(("source threshold", "up to ten checks"), tables):
        print(f"{name:17s}", "  ".join(f"{k} {np.mean([r[k] for r in table]):.4f}" for k in table[0]))


if __name__ == "__main__":
    main()
