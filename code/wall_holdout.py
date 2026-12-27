"""Repeat the fixed nine-target comparisons on a separate paired sample."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from wall_network import MODELS, initialize
from wall_network_results import paired, statistics
from wall_network_trial import evaluate, make_truth, surveys, truth
from wall_response import STUDY
from wall_validation import rows


HOLDOUT = STUDY.parent / "holdout"
SEEDS = (9355101, 9355102, 9355103)  # Contours, instrument errors, random layouts.
LAYOUTS = ("U_9", "P_9", "X_9", "R_9")


def main(workers):
    HOLDOUT.mkdir(exist_ok=True)
    for key in MODELS:
        print(key, {name: surveys()[key][name]["ids"] for name in LAYOUTS[:-1]}, flush=True)
    with np.load(STUDY / "truth.npz") as original:
        previous = original["q"]
    summary, comparisons = [], []
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        make_truth(pool, directory=HOLDOUT, seeds=SEEDS[:2], placement_seed=SEEDS[2],
                   exclude=(previous,))
        z = truth(HOLDOUT)
        for key in MODELS:
            data = evaluate(pool, key, directory=HOLDOUT, names=LAYOUTS)
            summary.extend(statistics(key, data, z))
            comparisons.extend(paired(key, data))
    rows(HOLDOUT / "estimates.csv", summary)
    rows(HOLDOUT / "paired.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=28)
    with threadpool_limits(1):
        main(parser.parse_args().workers)
