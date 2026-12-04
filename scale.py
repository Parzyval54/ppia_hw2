import csv
from pathlib import Path

import numpy as np

import central
import rappor
from rappor import top
from run import mae_top50, recall_at_10

EPS = [1, 4]
FACTORS = [1, 2, 4, 8, 16]
SEEDS = range(5)
OUT = Path("results/scale.csv")


def rel_err_top50(est, true):
    return float(np.mean([abs(est[c] - true[c]) / true[c] for c in top(true, 50)]))


def score(name, eps, factor, n, seed, est, true):
    return [name, eps, factor, n, seed, recall_at_10(est, true),
            round(mae_top50(est, true), 2), round(rel_err_top50(est, true), 5)]


def main():
    values, candidates, true_counts = rappor.load_data(Path("data"))
    base = {c: true_counts.get(c, 0) for c in candidates}

    with OUT.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["mechanism", "eps", "factor", "users", "seed", "recall10", "mae50", "rel50"])
        for factor in FACTORS:
            scaled = values * factor
            true = {c: v * factor for c, v in base.items()}
            for eps in EPS:
                for seed in SEEDS:
                    rappor_est = rappor.estimate(scaled, candidates, eps, np.random.default_rng(seed))
                    central_est = central.estimate(scaled, candidates, eps, np.random.default_rng(seed))
                    rows = (score("rappor", eps, factor, len(scaled), seed, rappor_est, true),
                            score("central", eps, factor, len(scaled), seed, central_est, true))
                    if factor == 1 and eps == 4 and seed == 0:
                        assert rows[0][5:7] == [0.7, 1439.16], rows[0]
                    for row in rows:
                        writer.writerow(row)
                        print(*row, flush=True)


if __name__ == "__main__":
    main()
