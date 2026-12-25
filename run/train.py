"""Cross-fitted training on UEX: 10 folds x 3 seeds. Use a GPU for the full run.

    python run/train.py uex_windows.npz models/ --device cuda
    python run/train.py uex_windows.npz models/ --estimator original --device cuda
    python run/train.py uex_windows.npz models/ --estimator js --device cuda       # or js_fh, paired
"""
import argparse
from pathlib import Path

import common  # noqa: F401
import numpy as np
import torch

from firstreading.data import feature_array, load_windows
from firstreading.estimator import RateNet, fit, predict, validation_weights
from firstreading.features import add_past
from firstreading.history import label_density, normalized, point_estimate, report_candidate, reweight
from firstreading.splits import person_splits

SUBSETS = ("0123", "4567", "0145", "2367", "0347", "1256")
PAIRED = {"paired": (0.0, 0.0), "js": (1.0, 0.0), "js_fh": (1.0, 0.3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("windows")
    ap.add_argument("out")
    ap.add_argument("--estimator", default="primary", choices=["primary", "original", *PAIRED])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=24)
    a = ap.parse_args()
    d = load_windows(a.windows)
    subject, record, t, y = d["subject"], d["record"], d["t"], d["y"]
    valid, rest = np.isfinite(y), d["state"] == "Rest"
    x = feature_array(d["cube"], a.workers)
    x = x[:, :32] if a.estimator == "original" else add_past(x, record, t)
    subsets = None
    if a.estimator in PAIRED:
        subsets = np.stack([add_past(feature_array(d["cube"][..., [int(c) for c in s]], a.workers), record, t)
                            for s in SUBSETS])
    js, false_high = PAIRED.get(a.estimator, (0.0, 0.0))
    out = Path(a.out) / a.estimator
    out.mkdir(parents=True, exist_ok=True)
    for sp in person_splits(subject):
        path = out / f"f{sp['fold']}s{sp['seed']}.npz"
        if sp["fold"] >= a.folds or path.exists():
            continue
        train, val = (np.flatnonzero(np.isin(subject, sp[k]) & valid) for k in ("train", "val"))
        cal, test = (np.flatnonzero(np.isin(subject, sp[k])) for k in ("calibration", "test"))
        select = dict(select="crps") if a.estimator == "original" else \
            dict(select="mae", val_weight=validation_weights(y[val], rest[val], subject[val]))
        net, info = fit(x, np.nan_to_num(y), train, val, sp["fold"], sp["seed"], subsets=subsets, js=js,
                        false_high=false_high, epochs=a.epochs, device=a.device, **select)
        density = label_density(y[train])
        result = dict(density=density, **{"w:" + k: v.cpu().numpy() for k, v in net.state_dict().items()})
        for name, ix in (("cal", cal), ("test", test)):
            p = normalized(predict(net, x[ix], a.device))
            if a.estimator != "original":
                p = reweight(p, record[ix], t[ix], density)
            c, z = report_candidate(p)
            result.update({name + "_index": ix, name + "_mean": point_estimate(p), name + "_c": c, name + "_z": z})
        np.savez_compressed(path, **result)
        print(path.name, info, flush=True)


def load_model(path):
    """Network, training-label density and whether output history is used."""
    with np.load(path) as f:
        state = {k[2:]: torch.as_tensor(f[k]) for k in f.files if k.startswith("w:")}
        density = f["density"]
    rows = state["body.0.weight"].shape[1] - 2
    net = RateNet(rows)
    net.load_state_dict(state)
    return net.eval(), density, rows == 128


if __name__ == "__main__":
    main()
