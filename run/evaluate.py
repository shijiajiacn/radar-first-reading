"""UEX point errors and first-report policies from the files written by run/train.py.

    python run/evaluate.py uex_windows.npz models/primary
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import bootstrap, person_mean, recordings

from firstreading.data import load_windows
from firstreading.reporting import crc_threshold, outcome, recording_scores, wrong_flags

POLICIES = {"offline peak": (0, True), "reuse peak threshold": (0, False),
            "all-window protection": (2, False), "first-report calibration": (1, False)}


def policies(fits, subject, record, t, y, state, alpha=0.10):
    """fits: iterable of dicts with cal_/test_ index, c and z. Returns {(scope, policy): {person: mean outcomes}}."""
    rows = defaultdict(lambda: defaultdict(list))
    thresholds = {}
    for number, f in enumerate(fits):
        for scope in ("Rest", "Post-Exercise", "Combined"):
            part = {}
            for name in ("cal", "test"):
                i = f[name + "_index"]
                keep = np.ones(len(i), bool) if scope == "Combined" else state[i] == scope
                part[name] = [(i[r], f[name + "_c"][r], f[name + "_z"][r]) for r in recordings(record[i], t[i], keep)]
            scores = np.array([recording_scores(z, wrong_flags(c, y[i])) for i, c, z in part["cal"]])
            people = [subject[i[0]] for i, _, _ in part["cal"]]
            cut = [crc_threshold(scores[:, k], people, alpha) for k in range(3)]
            thresholds[number, scope] = cut
            for i, c, z in part["test"]:
                for policy, (k, offline) in POLICIES.items():
                    o = outcome(z, wrong_flags(c, y[i]), ~np.isfinite(y[i]), t[i] + 10, cut[k], offline)
                    rows[scope, policy][subject[i[0]]].append(o)
    table = {}
    for key, by_person in rows.items():
        table[key] = {p: {k: float(np.mean([o[k] for o in v])) for k in v[0]} for p, v in by_person.items()}
    return table, thresholds


def point_errors(fits, subject, y, state, folds=10, seeds=3):
    """Person-weighted MAE and bias: averaged over seeds within a window, then within and across people."""
    mean = np.full((seeds, len(y)), np.nan)
    count = defaultdict(int)
    for f in fits:
        i = f["test_index"]
        s = count[int(i[0])]
        count[int(i[0])] += 1
        mean[s, i] = f["test_mean"]
    rest, ok = state == "Rest", np.isfinite(y) & np.isfinite(mean).all(0)     # tested by every seed
    groups = {"rest": rest, "post-exercise": ~rest, "post >= 100": ~rest & (y >= 100),
              "post < 100": ~rest & (y < 100), "post >= 120": ~rest & (y >= 120)}
    result = {}
    for name, g in groups.items():
        g = g & ok
        if not g.any():
            continue
        e = mean[:, g] - y[g]
        mae = person_mean(np.abs(e).mean(0), subject[g])
        result[name] = dict(people=len(mae), windows=int(g.sum()), mae=mae.mean(), interval=bootstrap(mae),
                            bias=person_mean(e.mean(0), subject[g]).mean(),
                            high=100 * person_mean((mean[:, g] >= 100).mean(0), subject[g]).mean())
    return result


def main(windows, folder):
    d = load_windows(windows)
    fits = [dict(np.load(p)) for p in sorted(Path(folder).glob("f*s*.npz"))]
    print(len(fits), "models")
    for name, r in point_errors(fits, d["subject"], d["y"], d["state"]).items():
        print(f"{name:14s} people {r['people']:3d}  windows {r['windows']:5d}  MAE {r['mae']:6.2f} "
              f"[{r['interval'][0]:.2f}, {r['interval'][1]:.2f}]  bias {r['bias']:7.2f}  read >= 100: {r['high']:.2f}%")
    table, _ = policies(fits, d["subject"], d["record"], d["t"], d["y"], d["state"])
    for (scope, policy), people in table.items():
        m = {k: np.mean([v[k] for v in people.values()]) for k in next(iter(people.values()))}
        print(f"{scope:14s} {policy:25s} issued {100 * m['issued']:6.2f}%  correct {100 * m['correct']:6.2f}%  "
              f"wrong {100 * m['wrong_low']:.2f}-{100 * m['wrong_high']:.2f}%  wait {m['wait']:.2f} s")


if __name__ == "__main__":
    main(*sys.argv[1:3])
