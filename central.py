from collections import Counter
from pathlib import Path

import numpy as np

SENSITIVITY = 2


def estimate(values, candidates, eps, rng):
    true = Counter(values)
    counts = np.array([true[c] for c in candidates], dtype=float)
    noisy = counts + rng.laplace(scale=SENSITIVITY / eps, size=len(candidates))
    return dict(zip(candidates, np.maximum(noisy, 0).tolist()))


if __name__ == "__main__":
    import rappor

    values, candidates, true_counts = rappor.load_data(Path("data"))
    top50 = sorted(true_counts, key=true_counts.get, reverse=True)[:50]
    for eps in (0.5, 1, 4):
        est = estimate(values, candidates, eps, np.random.default_rng(0))
        mae = np.mean([abs(est[c] - true_counts[c]) for c in top50])
        print(f"eps = {eps}: MAE top-50 = {mae:.2f} (expected about 2/eps = {2 / eps:.2f})")
        assert mae < 3 * 2 / eps
