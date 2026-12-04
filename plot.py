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


def figure3():
    runs = defaultdict(list)
    with open("results/scale.csv") as fh:
        for r in csv.DictReader(fh):
            runs[(r["mechanism"], int(r["eps"]), int(r["users"]))].append((float(r["recall10"]), float(r["rel50"])))

    plt.rcParams.update({"font.size": 8.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for name, (label, color) in STYLE.items():
        for eps, ls in ((1, "--"), (4, "-")):
            users = sorted(u for m, e, u in runs if m == name and e == eps)
            scores = [np.array(runs[(name, eps, u)]) for u in users]
            for ax, col in ((ax1, 0), (ax2, 1)):
                ax.errorbar(users, [s[:, col].mean() for s in scores], yerr=[s[:, col].std() for s in scores],
                            marker="o", ms=3.5, capsize=3, color=color, ls=ls, label=f"{label}, ε = {eps}")

    anchor = np.array(runs[("rappor", 4, users[0])])[:, 1].mean()
    ax2.plot(users, [anchor * (users[0] / u) ** 0.5 for u in users], color="grey", ls=":", label="∝ 1/√n")
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(users)
        ax.set_xticklabels([f"{u / 1e6:.2g}M" for u in users])
        ax.minorticks_off()
        ax.set_xlabel("number of users n (Vermont × 1, 2, 4, 8, 16)")
        ax.grid(alpha=0.3, which="both")
    ax1.set_ylabel("recall@10")
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(fontsize=6.5, loc="lower right")
    ax2.set_yscale("log")
    ax2.set_ylabel("relative error on the top-50 categories")
    ax2.legend(handles=ax2.get_lines()[-1:], fontsize=7, loc="lower left")
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(f"figures/fig3_scale.{suffix}", dpi=200)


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
    figure3()
    top10_table()
