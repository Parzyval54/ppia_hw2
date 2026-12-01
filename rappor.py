"""Step 3 - RAPPOR, client and server (Person 2).

Every phone holds one private string, its user's favourite place category, and
sends the server a single 128-bit report built in three steps (Erlingsson,
Pihur and Korolova, CCS 2014):

1. Bloom filter. The string is hashed into ``k`` bits with ``h`` hash functions.
   The hash functions depend on the phone's cohort (one of ``J``, drawn once at
   install time), so two strings that collide in one cohort are told apart by
   the others.
2. Permanent randomized response (PRR). Each bit is set to 1 with probability
   f/2, to 0 with probability f/2, and kept otherwise. This is the step that
   carries the privacy guarantee; ``f`` is computed from epsilon.
3. Instantaneous randomized response (IRR). The bit that is sent is 1 with
   probability q if the PRR bit is 1 and with probability p if it is 0.

The server sees ``(cohort, report)`` and nothing else. It sums the reports per
cohort and bit, removes the known bias of the two randomisation steps, and
solves a non-negative least-squares problem against the Bloom filters of the
public candidate list, which gives one estimated count per candidate. NNLS is
biased low for the big categories; ``decoder="ols"`` gives the unbiased
least-squares alternative (see ``decode``).

Privacy. A string sets at most ``h`` bits, so replacing one user's value
changes at most ``2h`` Bloom bits, and the PRR is eps-LDP with

    eps = 2h * ln((1 - f/2) / (f/2))      <=>      f = 2 / (1 + exp(eps / 2h))

which is how ``f`` is set (``f_from_eps``). This is RAPPOR's eps_infinity: it
bounds what the server learns from any number of reports built on the same
PRR. The IRR is post-processing, so a single report is eps-LDP as well; its
exact one-report budget eps_1 is smaller (``eps_one_report``) and, with
p = 0.5 and q = 0.75, can never exceed 2 ln 3 = 2.20 however large eps is.

Fixed parameters, nothing tuned: k = 128, h = 2, J = 32, p = 0.5, q = 0.75.

Shared interface with ``central.py``:

    estimate(values, candidates, eps, rng) -> dict[category, estimated_count]

Run ``python3 rappor.py --eps 4`` for one run against the true counts, and
``python3 test_rappor.py`` for the sanity checks.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import nnls

SEED = 0
K_BITS = 128     # Bloom filter size, bits per report
N_HASHES = 2     # hash functions per cohort
N_COHORTS = 32   # cohorts, each with its own hash functions
P_IRR = 0.5      # P(send 1 | PRR bit is 0)
Q_IRR = 0.75     # P(send 1 | PRR bit is 1)
CHUNK = 16_384   # users simulated at once, keeps memory flat


# --------------------------------------------------------------------------
# privacy parameters
# --------------------------------------------------------------------------

def f_from_eps(eps: float, h: int = N_HASHES) -> float:
    """PRR noise level ``f`` that makes the permanent response eps-LDP."""
    if np.isinf(eps):
        return 0.0
    if eps <= 0:
        raise ValueError("eps must be positive")
    return float(2.0 / (1.0 + np.exp(eps / (2 * h))))


def eps_permanent(f: float, h: int = N_HASHES) -> float:
    """eps_infinity of the PRR, the inverse of ``f_from_eps``."""
    if f <= 0:
        return float("inf")
    return float(2 * h * np.log((1 - f / 2) / (f / 2)))


def report_probabilities(f: float, p: float = P_IRR, q: float = Q_IRR) -> tuple[float, float]:
    """``(p*, q*)``: probability that a sent bit is 1 when the Bloom bit is 0 / 1."""
    p_star = p + 0.5 * f * (q - p)
    q_star = q - 0.5 * f * (q - p)
    return p_star, q_star


def eps_one_report(f: float, p: float = P_IRR, q: float = Q_IRR, h: int = N_HASHES) -> float:
    """Exact LDP budget of a single report (PRR followed by IRR), RAPPOR's eps_1."""
    p_star, q_star = report_probabilities(f, p, q)
    if p_star <= 0 or q_star >= 1:
        return float("inf")
    return float(h * np.log(q_star * (1 - p_star) / (p_star * (1 - q_star))))


# --------------------------------------------------------------------------
# client (runs on the phone)
# --------------------------------------------------------------------------

def bloom_positions(value: str, cohort: int, k: int = K_BITS, h: int = N_HASHES) -> list[int]:
    """The ``h`` Bloom-filter positions of ``value`` in ``cohort`` (they may coincide).

    SHA-256 of ``"<cohort>:<value>"``, four bytes per hash function. Python's
    ``hash()`` is salted per process, so it would not be reproducible.
    """
    if h > 8:
        raise ValueError("SHA-256 gives at most 8 four-byte hash functions")
    digest = hashlib.sha256(f"{cohort}:{value}".encode("utf-8")).digest()
    return [int.from_bytes(digest[4 * t: 4 * t + 4], "big") % k for t in range(h)]


@functools.lru_cache(maxsize=8)
def bloom_table(strings: tuple[str, ...], k: int, h: int, n_cohorts: int) -> np.ndarray:
    """``(n_cohorts, len(strings), h)`` array of Bloom positions, cached."""
    table = np.empty((n_cohorts, len(strings), h), dtype=np.int64)
    for j in range(n_cohorts):
        for i, s in enumerate(strings):
            table[j, i] = bloom_positions(s, j, k, h)
    table.setflags(write=False)
    return table


def permanent_rr(bloom: np.ndarray, f: float, rng: np.random.Generator) -> np.ndarray:
    """Each bit: 1 with prob. f/2, 0 with prob. f/2, unchanged with prob. 1 - f."""
    u = rng.random(bloom.shape, dtype=np.float32)
    return np.where(u < f / 2, True, np.where(u < f, False, bloom))


def instantaneous_rr(prr: np.ndarray, p: float, q: float, rng: np.random.Generator) -> np.ndarray:
    """Each bit is sent as 1 with prob. q if the PRR bit is 1, p if it is 0."""
    u = rng.random(prr.shape, dtype=np.float32)
    return u < np.where(prr, q, p)


def client_reports(
    values: Sequence[str],
    f: float,
    rng: np.random.Generator,
    *,
    k: int = K_BITS,
    h: int = N_HASHES,
    n_cohorts: int = N_COHORTS,
    p: float = P_IRR,
    q: float = Q_IRR,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate every phone: returns ``(cohort per user, report bits per user)``.

    Each user is encoded from their own string; the client never sees the
    candidate list. The cohort is drawn uniformly, as at install time, and the
    PRR once per user, as it would be memoised on the phone; since each user
    reports once here, PRR and IRR run back to back.
    """
    values = np.asarray(values)
    n = len(values)
    distinct, value_idx = np.unique(values, return_inverse=True)
    table = bloom_table(tuple(distinct.tolist()), k, h, n_cohorts)

    cohorts = rng.integers(n_cohorts, size=n)
    reports = np.empty((n, k), dtype=bool)
    for start in range(0, n, CHUNK):
        rows = slice(start, min(start + CHUNK, n))
        m = rows.stop - rows.start
        bloom = np.zeros((m, k), dtype=bool)
        positions = table[cohorts[rows], value_idx[rows]]          # (m, h)
        bloom[np.repeat(np.arange(m), h), positions.ravel()] = True
        reports[rows] = instantaneous_rr(permanent_rr(bloom, f, rng), p, q, rng)
    return cohorts, reports


# --------------------------------------------------------------------------
# server
# --------------------------------------------------------------------------

def aggregate(cohorts: np.ndarray, reports: np.ndarray, n_cohorts: int = N_COHORTS):
    """Per-cohort bit sums ``c[j, i]`` and cohort sizes ``n[j]``."""
    bit_counts = np.zeros((n_cohorts, reports.shape[1]), dtype=np.int64)
    for j in range(n_cohorts):
        bit_counts[j] = reports[cohorts == j].sum(axis=0)
    n_per_cohort = np.bincount(cohorts, minlength=n_cohorts).astype(np.int64)
    return bit_counts, n_per_cohort


def debias(bit_counts: np.ndarray, n_per_cohort: np.ndarray, f: float,
           p: float = P_IRR, q: float = Q_IRR) -> np.ndarray:
    """Unbiased estimate of how many users in cohort ``j`` have Bloom bit ``i`` set.

    E[c] = p* n + (q* - p*) t, solved for t, with q* - p* = (1 - f)(q - p).
    """
    p_star, q_star = report_probabilities(f, p, q)
    return (bit_counts - p_star * n_per_cohort[:, None]) / (q_star - p_star)


def design_matrix(candidates: Sequence[str], n_per_cohort: np.ndarray,
                  k: int = K_BITS, h: int = N_HASHES) -> np.ndarray:
    """``(J*k, M)`` matrix: column d holds the Bloom bits of candidate d in every cohort.

    Each cohort's block is scaled by that cohort's share of users, so that the
    coefficients come out as total counts: a candidate with n_d users is
    expected to have n_d * n_j / N of them in cohort j.
    """
    n_cohorts = len(n_per_cohort)
    table = bloom_table(tuple(candidates), k, h, n_cohorts)
    m = len(candidates)
    x = np.zeros((n_cohorts, k, m))
    columns = np.arange(m)
    for t in range(h):
        x[np.arange(n_cohorts)[:, None], table[:, :, t], columns[None, :]] = 1.0
    x *= (n_per_cohort / n_per_cohort.sum())[:, None, None]
    return x.reshape(n_cohorts * k, m)


DECODERS = ("nnls", "ols")


def decode(bit_counts: np.ndarray, n_per_cohort: np.ndarray, candidates: Sequence[str],
           f: float, *, k: int = K_BITS, h: int = N_HASHES,
           p: float = P_IRR, q: float = Q_IRR, decoder: str = "nnls") -> np.ndarray:
    """Estimated count per candidate from the de-biased bit counts.

    ``"nnls"`` (the default, as planned) solves non-negative least squares.
    It ranks well but is biased low for the big categories: noise on the
    ~1,200 near-empty candidates can only push them above zero, and the mass
    they absorb is taken from the big categories they share Bloom bits with
    (check 2 of ``test_rappor.py`` measures it). ``"ols"`` is unconstrained
    least squares: unbiased given the cohort sizes, but it returns negative
    counts in the tail; clip them at zero, as the central baseline does, if
    counts are needed (clipping biases every category it touches upwards).
    """
    if decoder not in DECODERS:
        raise ValueError(f"decoder must be one of {DECODERS}")
    y = debias(bit_counts, n_per_cohort, f, p, q).ravel()
    x = design_matrix(candidates, n_per_cohort, k, h)
    if decoder == "nnls":
        counts, _ = nnls(x, y, maxiter=50 * x.shape[1])
        return counts
    return np.linalg.lstsq(x, y, rcond=None)[0]


# --------------------------------------------------------------------------
# shared interface
# --------------------------------------------------------------------------

def estimate(
    values: Sequence[str],
    candidates: Sequence[str],
    eps: float,
    rng: np.random.Generator,
    *,
    f: float | None = None,
    k: int = K_BITS,
    h: int = N_HASHES,
    n_cohorts: int = N_COHORTS,
    p: float = P_IRR,
    q: float = Q_IRR,
    decoder: str = "nnls",
) -> dict[str, float]:
    """RAPPOR end to end: one report per user, then the server's estimate per candidate.

    ``f`` overrides the value computed from ``eps`` (the no-noise check passes
    ``f=0, p=0, q=1``); ``decoder`` is ``"nnls"`` (default) or ``"ols"``, see
    ``decode``. Everything else is fixed by the module constants.
    """
    if f is None:
        f = f_from_eps(eps, h)
    cohorts, reports = client_reports(values, f, rng, k=k, h=h, n_cohorts=n_cohorts, p=p, q=q)
    bit_counts, n_per_cohort = aggregate(cohorts, reports, n_cohorts)
    counts = decode(bit_counts, n_per_cohort, candidates, f, k=k, h=h, p=p, q=q, decoder=decoder)
    return dict(zip(candidates, counts.tolist()))


# --------------------------------------------------------------------------
# helpers for the command line and the checks
# --------------------------------------------------------------------------

def load_data(data_dir: Path) -> tuple[list[str], list[str], dict[str, int]]:
    """``(values, candidates, true_counts)`` as written by ``data_prep.py``."""
    with (data_dir / "favourites.csv").open(encoding="utf-8", newline="") as fh:
        values = [row["category"] for row in csv.DictReader(fh)]
    with (data_dir / "candidates.json").open(encoding="utf-8") as fh:
        candidates = json.load(fh)
    with (data_dir / "true_counts.json").open(encoding="utf-8") as fh:
        true_counts = json.load(fh)
    return values, candidates, true_counts


def top(counts: dict[str, float], n: int) -> list[str]:
    """The ``n`` largest categories, ties broken by name so the order is stable."""
    return [c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--eps", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--decoder", choices=DECODERS, default="nnls")
    args = parser.parse_args()

    values, candidates, true_counts = load_data(args.data_dir)
    f = f_from_eps(args.eps)
    print(f"{len(values)} users, {len(candidates)} candidates")
    print(f"eps = {args.eps:g}: f = {f:.4f}, one-report eps_1 = {eps_one_report(f):.3f}, "
          f"k = {K_BITS}, h = {N_HASHES}, J = {N_COHORTS}, p = {P_IRR}, q = {Q_IRR}, "
          f"decoder = {args.decoder}")

    start = time.perf_counter()
    est = estimate(values, candidates, args.eps, np.random.default_rng(args.seed),
                   decoder=args.decoder)
    print(f"estimate() took {time.perf_counter() - start:.1f} s")

    true_full = {c: true_counts.get(c, 0) for c in candidates}
    true_top10, est_top10 = top(true_full, 10), top(est, 10)
    print(f"\n{'rank':>4}  {'true top-10':<24}{'true':>8}{'RAPPOR':>9}   estimated top-10")
    for r, (t, e) in enumerate(zip(true_top10, est_top10), 1):
        print(f"{r:>4}  {t:<24}{true_full[t]:>8}{est[t]:>9.0f}   {e} ({est[e]:.0f})")

    top50 = top(true_full, 50)
    recall = len(set(true_top10) & set(est_top10)) / 10
    mae = np.mean([abs(est[c] - true_full[c]) for c in top50])
    nonzero = sum(v > 0 for v in est.values())
    print(f"\nrecall@10 = {recall:.1f}, MAE top-50 = {mae:.0f}, "
          f"{nonzero} candidates with a positive estimate, "
          f"estimates sum to {sum(est.values()):.0f} (true {len(values)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
