import csv
from pathlib import Path

import numpy as np

import central
import rappor
from rappor import top

EPS = [0.5, 1, 2, 4, 8]
SEEDS = range(10)
OUT = Path("results/results.csv")


def recall_at_10(est, true):
    return len(set(top(true, 10)) & set(top(est, 10))) / 10


def mae_top50(est, true):
    return float(np.mean([abs(est[c] - true[c]) for c in top(true, 50)]))


def score(name, eps, seed, est, true):
    return [name, eps, seed, recall_at_10(est, true), round(mae_top50(est, true), 2)]


def main():
    values, candidates, true_counts = rappor.load_data(Path("data"))
    true = {c: true_counts.get(c, 0) for c in candidates}

    with OUT.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["mechanism", "eps", "seed", "recall10", "mae50"])
        for eps in EPS:
            for seed in SEEDS:
                rappor_est = rappor.estimate(values, candidates, eps, np.random.default_rng(seed))
                central_est = central.estimate(values, candidates, eps, np.random.default_rng(seed))
                for row in (score("rappor", eps, seed, rappor_est, true),
                            score("central", eps, seed, central_est, true)):
                    writer.writerow(row)
                    print(*row, flush=True)


if __name__ == "__main__":
    main()
