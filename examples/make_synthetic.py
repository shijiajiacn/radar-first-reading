"""Small synthetic window files with the layout of the real ones, to try every script without downloads.

    python examples/make_synthetic.py synthetic/

The signals are toy phase modulations. Results on them mean nothing beyond "the scripts run".
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firstreading.data import save_windows

rng = np.random.default_rng(0)


def recording(rate, channels, n=300):
    t = np.arange(n) / 10
    d = 0.3 * np.sin(2 * np.pi * rate / 60 * t + rng.uniform(0, 6)) + 0.1 * np.sin(4 * np.pi * rate / 60 * t)
    d = d + 2.0 * np.sin(2 * np.pi * rng.uniform(0.2, 0.3) * t)
    gain = (rng.normal(size=(6, channels, 2)) @ [1, 1j]) * np.array([0.1, 0.5, 1, 0.5, 0.2, 0.1])[:, None]
    noise = 0.1 * rng.normal(size=(n, 6, channels, 2)) @ [1, 1j]
    return np.exp(4j * np.pi * d / 5)[:, None, None] * gain + 2 + noise


def build(path, people, channels, states):
    out = {k: [] for k in ("cube", "subject", "record", "t", "y", "state")}
    for p in people:
        for state in states:
            rate = rng.uniform(55, 90) if state == "Rest" else rng.uniform(75, 150)
            x = recording(rate, channels)
            for k in range(11):
                out["cube"].append(x[20 * k:20 * k + 100].astype("complex64"))
                for key, v in zip(("subject", "record", "t", "y", "state"),
                                  (p, f"{p}|Lying|{state}", 2.0 * k, rate, state)):
                    out[key].append(v)
    save_windows(path, **{k: np.array(v) for k, v in out.items()})
    print(path)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    build(folder / "source.npz", [f"P{i:03d}" for i in range(1, 111)], 8, ["Rest", "Post-Exercise"])
    build(folder / "target.npz", [f"T{i:02d}" for i in range(1, 13)], 4, ["Rest"])
