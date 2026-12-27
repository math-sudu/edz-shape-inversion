"""Sensitivity to the mixed hidden layer and collocation on identical observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from threadpoolctl import threadpool_limits

from edzshape.wall_case import SEEDS
from wall_recovery import Experiment, RECOVERY, save


# Every fourth paired ray (all four members) and every fourth Sobol target.
INDICES = (0, 1, 2, 3, 16, 17, 18, 19, *range(32, 64, 4))
LAYOUTS = ("summary", "xy")


def initialize():
    global nets
    threadpool_limits(1)
    nets = {seed: Experiment(seed) for seed in SEEDS[1:]}


def repeat(i):
    records = []
    for seed, exp in nets.items():
        for name in LAYOUTS:
            row, path = exp.fit(name, i)
            records.append((dict(row, seed=seed), path))
    return records


def main(workers):
    RECOVERY.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        data = [fit for group in pool.map(repeat, INDICES) for fit in group]
        save(RECOVERY/"retraining.npz", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    main(parser.parse_args().workers)
