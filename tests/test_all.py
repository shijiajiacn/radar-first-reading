"""python -m unittest discover tests        (about 20 s, no data needed)"""
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "prepare")]
from convert import rate_reference, strongest_gates  # noqa: E402
from firstreading import history, probe, reporting as rp  # noqa: E402
from firstreading.features import GRID, NFFT, add_past, two_sided, window_features  # noqa: E402
from firstreading.splits import person_splits  # noqa: E402

rng = np.random.default_rng(3)


def recording(n):
    return rng.integers(1, 12, n) / 12.0, rng.random(n) < 0.4          # ties are frequent


def cube(n=100, gates=6, channels=4):
    x = rng.normal(size=(n, gates, channels, 2)) @ [1, 1j]
    return x + 3 * np.exp(0.4j * np.sin(2 * np.pi * 1.3 * np.arange(n) / 10))[:, None, None]


class Reporting(unittest.TestCase):
    def test_first_report_score(self):
        """1{B > u} is the smallest nonincreasing bound of the first-report error; the other scores bracket B."""
        for _ in range(2000):
            z, wrong = recording(rng.integers(1, 12))
            top, b, every = rp.recording_scores(z, wrong)
            self.assertTrue(top <= b <= every)
            levels = np.unique(np.r_[-np.inf, z, 0.5])
            bad = []
            for u in levels:
                j = rp.first_report(z, u)
                bad.append(j is not None and wrong[j])
            for k, u in enumerate(levels):
                self.assertEqual(any(bad[k:]), b > u)

    def test_threshold_is_smallest(self):
        for _ in range(300):
            m = int(rng.integers(5, 40))
            person = np.repeat(np.arange(m), 2)
            b = np.where(rng.random(2 * m) < 0.3, -np.inf, rng.integers(0, 10, 2 * m) / 10)
            risk = lambda t: (1 + (b > t).reshape(m, 2).mean(1).sum()) / (m + 1)
            t = rp.crc_threshold(b, person)
            if np.isinf(t) and t > 0:
                self.assertGreater(1 / (m + 1), 0.10)
                continue
            self.assertLessEqual(risk(t), 0.10 + 1e-12)
            if np.isfinite(t):
                self.assertGreater(risk(np.nextafter(t, -np.inf)), 0.10)

    def test_budget_rule(self):
        """Without a budget the rule equals full calibration; a budget can only raise the threshold."""
        for _ in range(500):
            data = [recording(rng.integers(1, 10)) for _ in range(9)]
            z, wrong = [d[0] for d in data], [d[1] for d in data]
            read = lambda i, j: wrong[i][j]
            u, _ = rp.budget_threshold(z, read)
            self.assertEqual(u, rp.crc_threshold([rp.recording_scores(*d)[1] for d in data], np.arange(9)))
            last = np.inf
            for budget in range(0, 12):
                v, used = rp.budget_threshold(z, read, floor=0.2, budget=budget)
                self.assertTrue(max(u, 0.2) <= v <= last and used <= budget)
                last = v

    def test_exact_average(self):
        """Counting formula against enumeration of every nine-person calibration set."""
        for budget in (0, 3, 10, None):
            data = {p: recording(8) for p in range(12)}
            end = 10 + 2.0 * np.arange(8)
            no = np.zeros(8, bool)
            exact = rp.average_over_calibration_sets(data, {0: [(*data[0], no, end)]}, 0.3, 9, budget)[0]
            rows, checks = [], []
            for people in itertools.combinations(range(1, 12), 9):
                u, used = rp.budget_threshold([data[p][0] for p in people], lambda i, j: data[people[i]][1][j],
                                              0.3, budget)
                rows.append(rp.outcome(*data[0], no, end, u))
                checks.append(used)
            for key in rows[0]:
                self.assertAlmostEqual(exact[key], np.mean([r[key] for r in rows]), 12)
            self.assertAlmostEqual(exact["checks"], np.mean(checks), 12)

    def test_risk_control(self):
        """Exchangeable people: the mean wrong-first-report rate stays at or below 10%."""
        bad = []
        for _ in range(3000):
            data = [recording(8) for _ in range(30)]
            t = rp.crc_threshold([rp.recording_scores(*d)[1] for d in data[:29]], np.arange(29))
            bad.append(rp.recording_scores(*data[29])[1] > t)
        self.assertLess(np.mean(bad), 0.10 + 3 * np.sqrt(0.09 / len(bad)))


class Signal(unittest.TestCase):
    def test_folding(self):
        """2h and 600 - 2h carry the same two-sided power at 10 Hz."""
        s = two_sided(cube().reshape(100, -1))
        h = np.arange(121, 180)
        np.testing.assert_allclose(s[2 * h], s[NFFT - 2 * h], rtol=1e-9)

    def test_mirrored_harmonic(self):
        for low in (125, 145):
            a, b = (probe.mirror_displacement(h, 1.0, 0.0, 0.7) - np.sin(2 * np.pi * h / 60 * np.arange(300) / 10)
                    for h in (low, 300 - low))
            np.testing.assert_allclose(a, b, atol=1e-10)
        t = np.arange(300) / 10
        np.testing.assert_allclose(np.sin(4 * np.pi * 145 / 60 * t + 0.7), np.sin(4 * np.pi * 155 / 60 * t + np.pi - 0.7),
                                   atol=1e-10)

    def test_modulation(self):
        x = cube(300)
        y = probe.modulate(x, np.zeros(300))
        np.testing.assert_allclose(x, y, atol=1e-12)
        d = probe.displacement(155, 0.35, 0.1, 0.2)
        np.testing.assert_allclose(np.abs(probe.modulate(x, d) - x.mean(0)), np.abs(x - x.mean(0)), atol=1e-10)

    def test_feature_invariance(self):
        """A common complex gain does not matter; a fixed offset does not matter; different channel counts work."""
        x = cube()
        f = window_features(x)
        self.assertEqual(f.shape, (64, len(GRID)))
        np.testing.assert_allclose(window_features(x * (3 - 2j) + 5), f, atol=2e-3)
        self.assertEqual(window_features(cube(channels=12)).shape, f.shape)

    def test_past_only(self):
        """Changing later windows never changes an earlier input or output."""
        record, t = np.repeat(["b", "a"], 9), np.tile(np.arange(9) * 2.0, 2)
        x = rng.normal(size=(18, 3, 141)).astype("f")
        p = history.normalized(rng.random((18, 141)))
        density = history.label_density(rng.normal(80, 15, 300))
        x2, p2 = x.copy(), p.copy()
        x2[t > 8], p2[t > 8] = 0, 1 / 141
        early = t <= 8
        np.testing.assert_array_equal(add_past(x, record, t)[early], add_past(x2, record, t)[early])
        a, b = (history.reweight(q, record, t, density) for q in (p, p2))
        np.testing.assert_array_equal(a[early], b[early])
        np.testing.assert_allclose(a[t == 0], p[t == 0], atol=1e-12)

    def test_reference(self):
        beats = np.arange(0, 60 * 50, 40)                      # 75 bpm at 50 Hz
        self.assertAlmostEqual(rate_reference(beats, 50.0, 10), 75.0)
        self.assertTrue(np.isnan(rate_reference(beats[beats < 500], 50.0, 20)))

    def test_gates(self):
        x = 0.01 * cube(gates=12)
        x[:, 7] *= 1000
        self.assertEqual(strongest_gates(x, np.repeat(np.arange(6), 2))[3], 7)

    def test_splits(self):
        people = [f"P{i:03d}" for i in range(1, 111)]
        tested = []
        for s in person_splits(people, seeds=[0]):
            groups = [set(s[k]) for k in ("train", "val", "calibration", "test")]
            self.assertEqual([len(g) for g in groups], [60, 10, 29, 11])
            self.assertEqual(len(set.union(*groups)), 110)
            tested += list(s["test"])
        self.assertEqual(sorted(tested), people)

    def test_network_size(self):
        from firstreading.estimator import RateNet
        size = lambda rows: sum(p.numel() for p in RateNet(rows).parameters())
        self.assertEqual((size(128), size(32)), (37937, 22577))


if __name__ == "__main__":
    unittest.main()
