import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import central
import rappor
from rappor import top

STYLE = {"rappor": ("RAPPOR (local DP)", "#1f4e79"), "central": ("Laplace (central DP)", "#c00000")}


def figure2():
    runs = defaultdict(list)
    with open("results/results.csv") as fh:
        for r in csv.DictReader(fh):
            runs[(r["mechanism"], float(r["eps"]))].append((float(r["recall10"]), float(r["mae50"])))

    plt.rcParams.update({"font.size": 8.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for name, (label, color) in STYLE.items():
        eps = sorted(e for m, e in runs if m == name)
        scores = [np.array(runs[(name, e)]) for e in eps]
        for ax, col in ((ax1, 0), (ax2, 1)):
            ax.errorbar(eps, [s[:, col].mean() for s in scores], yerr=[s[:, col].std() for s in scores],
                        marker="o", ms=4, capsize=3, color=color, label=label)

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(eps)
        ax.set_xticklabels([f"{e:g}" for e in eps])
        ax.set_xlabel("privacy budget ε (log scale)")
        ax.grid(alpha=0.3, which="both")
    ax1.set_ylabel("recall@10")
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(fontsize=7, loc="lower right")
    ax2.set_yscale("log")
    ax2.set_ylabel("MAE on the top-50 categories (users)")
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(f"figures/fig2_ru_map.{suffix}", dpi=200)


def top10_table(eps=4.0, seed=0):
    values, candidates, true_counts = rappor.load_data(Path("data"))
    true = {c: true_counts.get(c, 0) for c in candidates}
    est_r = rappor.estimate(values, candidates, eps, np.random.default_rng(seed))
    est_c = central.estimate(values, candidates, eps, np.random.default_rng(seed))
    rank_r = {c: i for i, c in enumerate(top(est_r, len(candidates)), 1)}

    lines = []
    for i, c in enumerate(top(true, 10), 1):
        lines.append(f"{i} & {c} & {true[c]:,} & {est_c[c]:,.0f} & {est_r[c]:,.0f} ({rank_r[c]}) \\\\")
    lines.append("\\bottomrule")
    Path("results/top10_eps4.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    figure2()
    top10_table()
