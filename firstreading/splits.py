"""Person-disjoint splits: 60 training, 10 validation, 29 calibration and 11 test people per fold."""
import numpy as np


def person_splits(people, seeds=range(3), folds=10):
    ids = np.random.default_rng(261215).permutation(sorted(set(people)))
    if len(ids) != 110:
        raise ValueError("the published design uses the 110 UEX participants")
    for fold, test in enumerate(np.split(ids, folds)):
        for seed in seeds:
            pool = np.random.default_rng(8171 + fold * 101 + seed).permutation(ids[~np.isin(ids, test)])
            yield dict(fold=fold, seed=seed, train=pool[:60], val=pool[60:70], calibration=pool[70:], test=test)
