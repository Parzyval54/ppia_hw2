"""Step 2 - the differencing attack.

Why publishing exact counts is not enough. The platform publishes "number of
users per favourite category" every week. Bob knows Alice joined between week 1
and week 2, so he subtracts the two releases: the category that grew by one is
Alice's favourite.

We simulate one attack per draw of Alice's category, with the two releases
either exact (no DP) or protected by Laplace noise of scale 2/eps. The
sensitivity is 2, not 1, because replacing one user's value moves two bins by
one each - the same quantity RAPPOR protects.

Writes ``results/attack.csv`` and ``figures/fig1_attack.{png,pdf}``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 0
N_ATTACKS = 1000
# The plan asks for 0.05 to 10; we add 20 and 50 because the attack only becomes
# possible above eps ~ 15 (one user moves a single bin by one, so the noise has to
# be smaller than 1/ln(#categories) to stand out), and without those points the
# curve is flat at chance and the figure shows nothing.
EPSILONS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 10.0, 20.0, 50.0]
SENSITIVITY = 2.0  # replacing one user's value changes two bins by one each


def load_true_counts(path: Path) -> tuple[list[str], np.ndarray]:
    """Categories and their true user counts, ordered as in ``true_counts.json``."""
    with path.open(encoding="utf-8") as fh:
        counts = json.load(fh)
    return list(counts), np.array(list(counts.values()), dtype=float)


def attack_success(true_counts: np.ndarray, eps: float | None, n_attacks: int, rng) -> np.ndarray:
    """Boolean array: did argmax(week2 - week1) recover Alice's category?

    ``eps=None`` means the releases are exact (no DP at all).
    """
    n_categories = len(true_counts)
    # Alice's category is drawn from the real distribution: she is a typical user.
    alice = rng.choice(n_categories, size=n_attacks, p=true_counts / true_counts.sum())

    # No DP is the same code path with zero noise, so the two cases stay comparable.
    scale = 0.0 if eps is None else SENSITIVITY / eps
    week1 = true_counts + rng.laplace(0.0, scale, size=(n_attacks, n_categories))
    week2 = true_counts + rng.laplace(0.0, scale, size=(n_attacks, n_categories))
    week2[np.arange(n_attacks), alice] += 1.0  # Alice joins between the two weeks

    guess = np.argmax(week2 - week1, axis=1)
    return guess == alice


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    denominator = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-attacks", type=int, default=N_ATTACKS)
    args = parser.parse_args()

    counts_path = args.data_dir / "true_counts.json"
    if not counts_path.exists():
        print(f"missing {counts_path}, run data_prep.py first", file=sys.stderr)
        return 1

    categories, true_counts = load_true_counts(counts_path)
    rng = np.random.default_rng(args.seed)
    chance = 1.0 / len(categories)
    print(f"{len(categories)} categories, {int(true_counts.sum())} users, chance = {chance:.4f}")

    rows = []
    exact = attack_success(true_counts, None, args.n_attacks, rng)
    rows.append(
        {"eps": "inf", "success": exact.mean(), "ci_low": 1.0, "ci_high": 1.0,
         "n_attacks": args.n_attacks}
    )
    print(f"  no DP        success = {exact.mean():.3f}")

    for eps in EPSILONS:
        success = attack_success(true_counts, eps, args.n_attacks, rng)
        low, high = wilson_interval(int(success.sum()), args.n_attacks)
        rows.append(
            {"eps": eps, "success": success.mean(), "ci_low": low, "ci_high": high,
             "n_attacks": args.n_attacks}
        )
        print(f"  eps = {eps:5.2f}  success = {success.mean():.3f}  [{low:.3f}, {high:.3f}]")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    with (args.results_dir / "attack.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    # --- Figure 1: attack success rate vs epsilon -------------------------
    noisy = [r for r in rows if r["eps"] != "inf"]
    eps_values = np.array([float(r["eps"]) for r in noisy])
    means = np.array([float(r["success"]) for r in noisy])
    lows = np.array([float(r["ci_low"]) for r in noisy])
    highs = np.array([float(r["ci_high"]) for r in noisy])

    # Small physical size with large relative fonts: the PDF report includes it at
    # about 10 cm wide, so the text must be readable without scaling it up.
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5,
                         "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5})
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    ax.axvspan(0.5, 8.0, color="#e8eef5", label="ε range used for the RAPPOR sweep")
    ax.errorbar(
        eps_values, means, yerr=[means - lows, highs - means],
        marker="o", color="#1f4e79", capsize=3, lw=1.6,
        label=f"releases protected with Lap(2/ε), {args.n_attacks} attacks per ε",
    )
    ax.axhline(1.0, color="#c00000", ls="--", lw=1.2, label="no DP: attacker always wins")
    ax.axhline(chance, color="grey", ls=":", lw=1.2,
               label=f"random guess (1/{len(categories)} categories)")
    ax.set_xscale("log")
    ax.set_xlabel("privacy budget ε of each weekly release (log scale)")
    ax.set_ylabel("attacker success rate")
    ax.set_title("Differencing attack on weekly favourite-category counts")
    ax.set_ylim(-0.02, 1.08)
    ax.set_xticks(eps_values)
    ax.set_xticklabels([f"{e:g}" for e in eps_values], fontsize=7)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6.5, loc="center left")
    fig.tight_layout()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(args.figures_dir / f"fig1_attack.{suffix}", dpi=200)
    plt.close(fig)
    print(f"wrote {args.results_dir}/attack.csv and {args.figures_dir}/fig1_attack.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
