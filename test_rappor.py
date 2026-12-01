"""Sanity checks for ``rappor.py`` (Person 2).

0. The privacy formulas invert each other, and the client flips bits at exactly
   the rates p*, q* that the server's de-biasing assumes.
1. No noise (f = 0, p = 0, q = 1): de-biasing returns the true Bloom bit counts
   exactly, decoding recovers the true top-10 in order and its counts to within
   2 %, and the decoder inverts its own model exactly. The residual of the
   end-to-end run is the decoder's cohort approximation (it assumes each
   category is spread over the cohorts in proportion to their size), not noise.
2. Unbiasedness: averaged over seeds at eps = 4, the least-squares estimate
   of no true top-10 category is significantly off the truth (t-test,
   Bonferroni over the 10 categories). The NNLS estimate of the same reports
   is reported next to it, because it is biased: about 16 % low at eps = 4
   (see ``rappor.decode``).

Writes ``results/rappor_eps.csv`` (f and eps_1 for each eps of the sweep) and
``results/rappor_checks.json`` (the numbers behind checks 1 and 2).

    python3 test_rappor.py                       # all checks, about 2.5 minutes
    python3 test_rappor.py --only 0 1            # the fast ones
    python3 test_rappor.py --only 2 --eps 1 --seeds 10
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.stats import t as t_dist

import rappor

SWEEP_EPSILONS = [0.5, 1.0, 2.0, 4.0, 8.0]


def check_formulas(results_dir: Path) -> dict:
    """Check 0: eps <-> f round trip, eps_1 <= eps, client flip rates."""
    rows = []
    for eps in SWEEP_EPSILONS:
        f = rappor.f_from_eps(eps)
        assert abs(rappor.eps_permanent(f) - eps) < 1e-9, "f_from_eps / eps_permanent disagree"
        eps1 = rappor.eps_one_report(f)
        assert 0 < eps1 < eps, "one report must cost less than the PRR bound"
        rows.append({"eps": eps, "f": round(f, 4), "eps_one_report": round(eps1, 4)})
    limit = rappor.eps_one_report(0.0)
    assert abs(limit - 2 * np.log(3)) < 1e-12

    # Empirical flip rates of the client on 2 x 4M bits, at eps = 4.
    rng = np.random.default_rng(1)
    f = rappor.f_from_eps(4.0)
    p_star, q_star = rappor.report_probabilities(f)
    n = 4_000_000
    sent_given_1 = rappor.instantaneous_rr(
        rappor.permanent_rr(np.ones(n, dtype=bool), f, rng), rappor.P_IRR, rappor.Q_IRR, rng).mean()
    sent_given_0 = rappor.instantaneous_rr(
        rappor.permanent_rr(np.zeros(n, dtype=bool), f, rng), rappor.P_IRR, rappor.Q_IRR, rng).mean()
    se = 0.5 / np.sqrt(n)
    assert abs(sent_given_1 - q_star) < 4 * se and abs(sent_given_0 - p_star) < 4 * se

    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "rappor_eps.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print("check 0: formulas")
    for r in rows:
        print(f"  eps = {r['eps']:>4g}   f = {r['f']:.4f}   eps_1 = {r['eps_one_report']:.3f}")
    print(f"  eps_1 is capped at 2 ln 3 = {limit:.3f} by p = 0.5, q = 0.75")
    print(f"  client at eps = 4: P(1|1) = {sent_given_1:.4f} (q* = {q_star:.4f}), "
          f"P(1|0) = {sent_given_0:.4f} (p* = {p_star:.4f})   PASS")
    return {"eps_table": rows, "eps1_cap": limit,
            "flip_rates": {"q_star": q_star, "observed_1": float(sent_given_1),
                           "p_star": p_star, "observed_0": float(sent_given_0)}}


def check_no_noise(values, candidates, true_full) -> dict:
    """Check 1: with f = 0, p = 0, q = 1 the pipeline must give back the truth.

    (a) End to end, real clients: de-biasing must return the true Bloom bit
        counts exactly, and decoding must recover the true top-10 in order.
        The decoder assumes each category is spread over the cohorts in
        proportion to their size; with random cohorts that holds only on
        average, and the small residual left is cohort sampling error.
    (b) The decoder alone: bit counts generated from its own model with the
        true counts must be decoded back to the true counts, to rounding.
    """
    rng = np.random.default_rng(0)
    cohorts, reports = rappor.client_reports(values, 0.0, rng, p=0.0, q=1.0)
    bit_counts, n_per_cohort = rappor.aggregate(cohorts, reports)
    t = rappor.debias(bit_counts, n_per_cohort, 0.0, p=0.0, q=1.0)

    # Independent route to the true Bloom bit counts: count users per
    # (cohort, candidate) and push the counts through the candidates' filters.
    index = {c: i for i, c in enumerate(candidates)}
    per_cohort = np.zeros((rappor.N_COHORTS, len(candidates)))
    np.add.at(per_cohort, (cohorts, [index[v] for v in values]), 1)
    ones = rappor.design_matrix(candidates, np.ones(rappor.N_COHORTS))   # 0/1 rows / J
    ones = ones.reshape(rappor.N_COHORTS, rappor.K_BITS, -1) * rappor.N_COHORTS
    expected = np.einsum("jkm,jm->jk", ones, per_cohort)
    assert np.array_equal(t, expected), "de-biased counts must equal the true Bloom bit counts"

    counts = rappor.decode(bit_counts, n_per_cohort, candidates, 0.0, p=0.0, q=1.0)
    est = dict(zip(candidates, counts.tolist()))
    true_top10, top50 = rappor.top(true_full, 10), rappor.top(true_full, 50)
    rel50 = [abs(est[c] - true_full[c]) / true_full[c] for c in top50]
    end_to_end = {
        "recall_at_10": len(set(true_top10) & set(rappor.top(est, 10))) / 10,
        "top10_order_kept": rappor.top(est, 10) == true_top10,
        "max_rel_error_top10": max(rel50[:10]),
        "median_rel_error_top50": float(np.median(rel50)),
        "max_rel_error_top50": max(rel50),
        "mae_top50": float(np.mean([abs(est[c] - true_full[c]) for c in top50])),
        "max_abs_error_all": float(max(abs(est[c] - true_full[c]) for c in candidates)),
        "sum": float(sum(est.values())),
    }

    # (b) decoder on its own model: y = X n_true, then NNLS must give n_true back.
    truth = np.array([true_full[c] for c in candidates], dtype=float)
    x = rappor.design_matrix(candidates, n_per_cohort)
    decoded, _ = nnls(x, x @ truth, maxiter=50 * x.shape[1])
    decoder_error = float(np.max(np.abs(decoded - truth)))

    print("check 1: no noise (f = 0, p = 0, q = 1)")
    print("  (a) de-biased bit counts == true Bloom bit counts, exactly")
    r = end_to_end
    print(f"      recall@10 = {r['recall_at_10']:.1f}, top-10 order kept: {r['top10_order_kept']}, "
          f"top-10 relative error max {100 * r['max_rel_error_top10']:.2f} %")
    print(f"      top-50 relative error median {100 * r['median_rel_error_top50']:.2f} % / max "
          f"{100 * r['max_rel_error_top50']:.2f} %, MAE top-50 {r['mae_top50']:.1f} users, "
          f"sum {r['sum']:.0f} (true {len(values)})")
    print(f"  (b) decoder on its own model: max error over all {len(candidates)} candidates "
          f"{decoder_error:.2e} users")

    assert r["recall_at_10"] == 1.0 and r["top10_order_kept"], "no noise must recover the top-10 in order"
    assert r["max_rel_error_top10"] < 0.02, "no noise must reproduce the top-10 to within 2 %"
    assert decoder_error < 1e-3, "the decoder must invert its own model exactly"
    print("  PASS")
    return {"end_to_end": end_to_end, "decoder_max_abs_error": decoder_error}


def check_unbiased(values, candidates, true_full, eps: float, n_seeds: int) -> dict:
    """Check 2: is the estimate unbiased for the big categories?

    The same reports are decoded twice per seed, by NNLS (the default) and by
    raw least squares, which is unbiased given the cohort sizes. The pipeline
    is correct if no true top-10 category's least-squares mean is
    significantly off: a two-sided t-test per category, Bonferroni-corrected
    over the 10 categories at a family-wise 5 %. That is what is asserted.
    NNLS is reported next to it: its non-negativity constraint biases the big
    categories low, and this check measures by how much.
    """
    true_top10, top50 = rappor.top(true_full, 10), rappor.top(true_full, 50)
    truth = np.array([true_full[c] for c in true_top10], dtype=float)
    f = rappor.f_from_eps(eps)
    runs = {d: np.zeros((n_seeds, 10)) for d in rappor.DECODERS}
    recalls = {d: [] for d in rappor.DECODERS}
    maes = {d: [] for d in rappor.DECODERS}
    sums = {d: [] for d in rappor.DECODERS}
    start = time.perf_counter()
    for seed in range(n_seeds):
        cohorts, reports = rappor.client_reports(values, f, np.random.default_rng(seed))
        bit_counts, n_per_cohort = rappor.aggregate(cohorts, reports)
        for d in rappor.DECODERS:
            counts = rappor.decode(bit_counts, n_per_cohort, candidates, f, decoder=d)
            est = dict(zip(candidates, counts.tolist()))
            runs[d][seed] = [est[c] for c in true_top10]
            recalls[d].append(len(set(true_top10) & set(rappor.top(est, 10))) / 10)
            maes[d].append(np.mean([abs(est[c] - true_full[c]) for c in top50]))
            sums[d].append(sum(est.values()))

    print(f"check 2: unbiasedness at eps = {eps:g}, {n_seeds} seeds, same reports for both "
          f"decoders ({time.perf_counter() - start:.0f} s)")
    print(f"  {'':<24}{'':>7}{'---------- NNLS ----------':>27}{'----------- OLS ----------':>29}")
    print(f"  {'category':<24}{'true':>7}{'mean':>8}{'sd':>7}{'bias':>7}{'z':>7}"
          f"{'mean':>9}{'sd':>7}{'bias':>7}{'z':>7}")
    stats = {}
    for d in rappor.DECODERS:
        mean, sd = runs[d].mean(axis=0), runs[d].std(axis=0, ddof=1)
        stats[d] = {"mean": mean, "sd": sd, "rel_bias": (mean - truth) / truth,
                    "z": (mean - truth) / (sd / np.sqrt(n_seeds))}
    table = []
    for i, c in enumerate(true_top10):
        n, o = stats["nnls"], stats["ols"]
        print(f"  {c:<24}{truth[i]:>7.0f}"
              f"{n['mean'][i]:>8.0f}{n['sd'][i]:>7.0f}{100 * n['rel_bias'][i]:>6.0f}%{n['z'][i]:>7.2f}"
              f"{o['mean'][i]:>9.0f}{o['sd'][i]:>7.0f}{100 * o['rel_bias'][i]:>6.0f}%{o['z'][i]:>7.2f}")
        table.append({"category": c, "true": int(truth[i]),
                      **{f"{d}_{key}": float(stats[d][key][i])
                         for d in rappor.DECODERS for key in ("mean", "sd", "rel_bias", "z")}})

    summary = {"eps": eps, "f": f, "eps_one_report": rappor.eps_one_report(f),
               "n_seeds": n_seeds, "top10": table}
    for d in rappor.DECODERS:
        s = stats[d]
        summary[d] = {
            "mean_rel_bias_top10": float(np.mean(s["rel_bias"])),
            "mean_rel_sd_top10": float(np.mean(s["sd"] / truth)),
            "max_abs_z": float(np.max(np.abs(s["z"]))),
            "recall_at_10_mean": float(np.mean(recalls[d])),
            "recall_at_10_sd": float(np.std(recalls[d], ddof=1)),
            "mae_top50_mean": float(np.mean(maes[d])),
            "mae_top50_sd": float(np.std(maes[d], ddof=1)),
            "sum_mean": float(np.mean(sums[d])),
        }
        print(f"  {d.upper():<4}: mean bias on the top-10 {100 * summary[d]['mean_rel_bias_top10']:+.1f} %, "
              f"per-run sd {100 * summary[d]['mean_rel_sd_top10']:.1f} %, max |z| "
              f"{summary[d]['max_abs_z']:.2f}; recall@10 {summary[d]['recall_at_10_mean']:.2f} +- "
              f"{summary[d]['recall_at_10_sd']:.2f}, MAE top-50 {summary[d]['mae_top50_mean']:.0f} +- "
              f"{summary[d]['mae_top50_sd']:.0f}, estimates sum to {summary[d]['sum_mean']:.0f} "
              f"(true {len(values)})")

    threshold = float(t_dist.ppf(1 - 0.05 / (2 * 10), n_seeds - 1))
    summary["t_threshold"] = threshold
    passed = summary["ols"]["max_abs_z"] < threshold
    print(f"  least squares: max |t| {summary['ols']['max_abs_z']:.2f} < {threshold:.2f} "
          f"(Bonferroni, 10 categories, family-wise 5 %, {n_seeds - 1} df): "
          f"{'PASS' if passed else 'FAIL'}")
    assert passed, "least squares must be unbiased: the pipeline itself is biased"
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--only", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--eps", type=float, default=4.0, help="eps of check 2")
    parser.add_argument("--seeds", type=int, default=20, help="seeds of check 2")
    args = parser.parse_args()

    values, candidates, true_counts = rappor.load_data(args.data_dir)
    true_full = {c: true_counts.get(c, 0) for c in candidates}

    out_path = args.results_dir / "rappor_checks.json"
    summary = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    if 0 in args.only:
        summary["formulas"] = check_formulas(args.results_dir)
    if 1 in args.only:
        summary["no_noise"] = check_no_noise(values, candidates, true_full)
    if 2 in args.only:
        summary.setdefault("unbiased", {})[f"{args.eps:g}"] = check_unbiased(
            values, candidates, true_full, args.eps, args.seeds)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"\nall requested checks passed, wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
