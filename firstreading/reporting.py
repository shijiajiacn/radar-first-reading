"""First-report calibration and limited reference checks. NumPy only, no radar needed.

A recording is a chronological list of scores z_j with a flag wrong_j (error above tolerance, or no
reference). With a constant threshold u the first report is the first window with z_j > u.
"""
import numpy as np


def strict_records(z):
    """True where a window exceeds every earlier score; only these windows can be a first report."""
    z = np.asarray(z, float)
    return z > np.r_[-np.inf, np.maximum.accumulate(z)[:-1]]


def wrong_flags(candidate, reference, tolerance=5.0):
    e = np.abs(np.asarray(candidate, float) - np.asarray(reference, float))
    return ~(e <= tolerance)


def recording_scores(z, wrong):
    """(B_top, B, B_all): largest wrong score in the best window only, in strict records, in every window.

    B > u if and only if the first report is wrong at some threshold v >= u, so 1{B > u} is the smallest
    nonincreasing bound of the first-report error. B_top <= B <= B_all.
    """
    z, wrong = np.asarray(z, float), np.asarray(wrong, bool)
    top = int(np.argmax(z))
    largest = lambda mask: float(z[mask].max()) if mask.any() else -np.inf
    return (float(z[top]) if wrong[top] else -np.inf), largest(wrong & strict_records(z)), largest(wrong)


def crc_threshold(scores, person, alpha=0.10):
    """Smallest t with (1 + sum_i mean_r 1{B_ir > t}) / (m + 1) <= alpha."""
    scores = np.asarray(scores, float)
    _, i, n = np.unique(person, return_inverse=True, return_counts=True)
    weight = 1.0 / n[i]
    for t in np.unique(np.r_[-np.inf, scores]):
        if (1.0 + weight[scores > t].sum()) / (len(n) + 1) <= alpha + 1e-12:
            return float(t)
    return np.inf


def first_report(z, threshold):
    """Index of the first report, or None."""
    hit = np.flatnonzero(np.asarray(z) > threshold)
    return int(hit[0]) if len(hit) else None


def outcome(z, wrong, unknown, end, threshold, offline=False):
    """Result of one recording. `end` is the end time of each window from the recording start.

    offline=True reads the best window after the recording instead of the first crossing.
    """
    j = first_report(z, threshold)
    if j is not None and offline:
        j = int(np.argmax(z))
    issued = j is not None
    return dict(issued=float(issued), wrong_low=float(issued and wrong[j] and not unknown[j]),
                wrong_high=float(issued and wrong[j]), correct=float(issued and not wrong[j]),
                wait=float(end[j] if issued and not offline else end[-1]))


def budget_threshold(recordings, read, floor=-np.inf, budget=None, alpha=0.10):
    """Descending-score reference checks (Algorithm 1), one recording per calibration person.

    recordings: list of score sequences; read(i, j) -> True if window j of person i is wrong or has no reference.
    Requires 1 <= (m + 1) * alpha < 2. Returns (threshold, number of checks).
    """
    if not 1 <= (len(recordings) + 1) * alpha + 1e-12 < 2:
        raise ValueError("the first-rank rule needs 1 <= (m + 1) * alpha < 2")
    queue = sorted((-z[j], i, j) for i, z in enumerate(recordings)
                   for j in np.flatnonzero(strict_records(z)) if z[j] > floor)
    for used, (s, i, j) in enumerate(queue):
        if budget is not None and used == budget:
            return float(-s), used
        if read(i, int(j)):
            return float(-s), used + 1
    return float(floor), len(queue)


def _subsets(counts, size, limit):
    """Number of `size`-subsets of persons whose counts sum to at most `limit` (None: no limit)."""
    if size < 0 or (limit is not None and limit < 0):
        return 0
    counts = [int(c) for c in counts]
    cap = sum(counts) if limit is None else min(limit, sum(counts))
    ways = [[0] * (cap + 1) for _ in range(size + 1)]
    ways[0][0] = 1
    for c in counts:
        for k in range(size, 0, -1):
            for s in range(cap, c - 1, -1):
                ways[k][s] += ways[k - 1][s - c]
    return sum(ways[size])


def average_over_calibration_sets(calibration, test, floor, m=9, budget=10):
    """Exact average, for each test person, over all m-person calibration sets drawn from the others.

    calibration: {person: (z, wrong)}, one recording each.
    test:        {person: [(z, wrong, unknown, end), ...]}; every test person is also in `calibration`.
    Returns {person: dict}, including the expected number of checks.
    """
    ids = sorted(calibration)
    if len(ids) <= m:
        raise ValueError("need more people than the calibration size")
    rec = {}
    for p in ids:
        z, wrong = (np.asarray(v) for v in calibration[p])
        keep = strict_records(z) & (z > floor)
        rec[p] = (z[keep], wrong[keep])
    result = {}
    for person, recordings in test.items():
        others = [p for p in ids if p != person]
        total = _subsets([0] * len(others), m, None)
        worst = {p: rec[p][0][rec[p][1]].max(initial=-np.inf) for p in others}

        def below(u):
            """Probability that the calibrated threshold is smaller than u."""
            if u <= floor:
                return 0.0
            return _subsets([(rec[p][0] >= u).sum() for p in others if worst[p] < u], m, budget) / total

        checks = 0
        for p in others:
            for s in rec[p][0]:
                if worst[p] > s:
                    continue
                ahead = (rec[p][0] > s).sum()
                # equal scores are read in the order of the person identifiers
                free = [(rec[o][0] >= s).sum() if o < p else (rec[o][0] > s).sum() for o in others
                        if o != p and (worst[o] < s if o < p else worst[o] <= s)]
                checks += _subsets(free, m - 1, None if budget is None else budget - 1 - int(ahead))
        rows = []
        for z, wrong, unknown, end in recordings:
            z, wrong, unknown, end = (np.asarray(v) for v in (z, wrong, unknown, end))
            k = strict_records(z)
            cdf = np.array([below(u) for u in z[k]])
            first = np.diff(np.r_[0.0, cdf])
            rows.append(dict(issued=cdf[-1], wrong_low=first[wrong[k] & ~unknown[k]].sum(),
                             wrong_high=first[wrong[k]].sum(), correct=first[~wrong[k]].sum(),
                             wait=first @ end[k] + (1 - cdf[-1]) * end[-1]))
        result[person] = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        result[person]["checks"] = checks / total
    return result
