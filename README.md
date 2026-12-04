# PPIA HW2 - RAPPOR on Vermont reviews

Local differential privacy on Google-Local reviews: every user has one private
value (the place category they review most) and their phone sends it to the
server protected with RAPPOR. We then measure how well the server recovers the
top-10 categories as a function of epsilon.

## Layout

| File | Owner | What it does |
| --- | --- | --- |
| `data_prep.py` | Maxime Henry | raw dumps -> `favourites.csv`, `candidates.json`, `true_counts.json` |
| `attack.py` | Maxime Henry | differencing attack on weekly counts, Figure 1 |
| `rappor.py` | Laszlo Kosa | RAPPOR client + server |
| `test_rappor.py` | Laszlo Kosa | sanity checks of `rappor.py` -> `results/rappor_*` |
| `central.py` | Ivan Radovanovic | central-DP baseline (Laplace on the true histogram) |
| `run.py` | Ivan Radovanovic | epsilon/seed sweep of both mechanisms -> `results/results.csv` |
| `scale.py` | Ivan Radovanovic | same at eps = 1, 4 on Vermont replicated x1..x16 -> `results/scale.csv` |
| `plot.py` | Ivan Radovanovic | Figure 2 (r-u map), Figure 3 (scaling), top-10 table `results/top10_eps4.tex` |
| `slides/make_slides.py` | Ivan Radovanovic | builds `slides/PPIA_HW2_presentation.pptx` from the figures and table |

Shared function shape so the pieces fit:

```python
estimate(values, candidates, eps, rng) -> dict[category, estimated_count]
```

## Raw data

The raw files (`review-Vermont.json`, `meta-Vermont.json`, JSON Lines) are not
committed. Put them in `raw_data/` or pass `--raw-dir`:

```bash
python3 data_prep.py --raw-dir ../            # files one level up
python3 attack.py
```

`data/` holds the outputs of `data_prep.py` and is committed, so Persons 2 and 3
do not need the raw dumps.

## What `data_prep.py` produces

| File | Content |
| --- | --- |
| `data/favourites.csv` | `user_idx,category`, 288,178 rows, real `user_id` dropped |
| `data/candidates.json` | 1,306 categories from `meta-Vermont.json` (public list) |
| `data/true_counts.json` | 1,199 categories with >= 1 user, counts sum to 288,178 |

Raw -> output: 852,203 reviews, 10,293 dropped for a missing `user_id`, 192 for a
place without a category, 11,243 places (48 duplicate `gmap_id` in the meta
file, last one wins), 1,306 distinct categories.

Top favourite categories (seed 0): Restaurant 14,034, American restaurant 13,865,
Pizza restaurant 10,822, Hotel 10,747, Grocery store 7,884.

The proposal quotes Restaurant 13,338 / American restaurant 13,001 / Pizza
restaurant 10,207. Same data, same ordering: the gap comes from tie-breaking.
28.1% of users have a tie, and the proposal's numbers are reproduced exactly by
breaking ties deterministically on the first category seen in the review file
(13,339 / 13,003 / 10,208), while we break them uniformly at random as the plan
asks. Random tie-breaking moves the top counts by up to ~5% and the ordering
only for Restaurant vs American restaurant, which are 1.2% apart.

## Figure 1

`attack.py` simulates the differencing attack on weekly favourite-category
counts: Alice joins between week 1 and week 2, so `week2 - week1` has a 1 on her
category and the attacker takes the argmax. Each release is either exact or
carries Laplace noise of scale `2/eps` (sensitivity 2, because replacing one
user's value moves two bins).

Over the epsilon range used for the RAPPOR sweep the attack is at chance level:
0.1% at eps <= 2, 0.4% at 4, 2.9% at 8, against 1/1199 = 0.08% for a random guess.
It only becomes reliable above eps ~ 15 (71% at 20, 100% at 50). We therefore
extend the plan's grid (0.05 to 10) by eps = 20 and 50, otherwise the curve is a
flat line at zero and shows nothing.

The simulation was cross-checked against a second, independent implementation
(uniform Alice, fresh generator per eps): 0.008 vs 0.004 at eps = 4, 0.061 vs
0.061 at 10, 0.735 vs 0.708 at 20.

## RAPPOR (`rappor.py`)

```python
from pathlib import Path
import numpy as np, rappor
values, candidates, true_counts = rappor.load_data(Path("data"))
est = rappor.estimate(values, candidates, eps=4.0, rng=np.random.default_rng(0))
```

Client: each user hashes their category into a 128-bit Bloom filter (h = 2
SHA-256-based hash functions, one set per cohort, J = 32 cohorts drawn
uniformly), applies the permanent randomized response with
`f = 2 / (1 + exp(eps / 2h))`, then the instantaneous one with p = 0.5,
q = 0.75. Server: per-cohort bit sums, de-biased, then NNLS against the Bloom
filters of the 1,306 candidates. Parameters fixed, nothing tuned. One run takes
about 4.5 s; `python3 rappor.py --eps 4` prints it against the truth.

`f` is calibrated on RAPPOR's eps_infinity (the bound that survives any number
of reports). Our users send one report, whose exact cost eps_1 is lower and
capped at 2 ln 3 = 2.2 by p and q:

| eps | 0.5 | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- |
| f | 0.938 | 0.876 | 0.755 | 0.538 | 0.238 |
| eps_1 (one report) | 0.13 | 0.27 | 0.52 | 0.99 | 1.65 |

`python3 test_rappor.py` (about 2.5 min) runs the sanity checks and writes
`results/rappor_eps.csv` and `results/rappor_checks.json`:

- **0, formulas**: eps <-> f round trip, and the client's empirical flip rates
  match the p*, q* the server de-biases with.
- **1, no noise** (f = 0, p = 0, q = 1): de-biased bit counts equal the true
  Bloom bit counts exactly; the decoder inverts its own model to 4e-11 users;
  end to end the top-10 comes back in order, every count within 1.1 %. The
  residual (top-50 median 1.1 %) is the decoder's assumption that each
  category is spread over the cohorts in proportion to their size.
- **2, unbiasedness** (20 seeds at eps = 4): raw least squares on the same
  reports is unbiased (max |t| 2.40, Bonferroni threshold 3.17). **NNLS is not**:
  -16 % on the top-10 at eps = 4 (-2 % Hotel to -30 % Diner), -44 % at eps = 1,
  -8 % at eps = 8 (10 seeds each, `--eps 1 --seeds 10`). Non-negativity keeps
  the positive noise of the ~1,000 small candidates (NNLS counts sum to 371k for
  288k users) and the big categories sharing their bits pay for it.

NNLS stays the default because it ranks better: recall@10 0.23 / 0.77 / 0.86
against 0.13 / 0.70 / 0.81 for least squares at eps = 1 / 4 / 8. If the top-10
table wants unbiased counts, `estimate(..., decoder="ols")` gives least squares
(negative in the tail; clip at 0 like the central baseline if needed).

## Report

`report/main.tex` follows the course template `PPIA HOMEWORK 2.odt`: same eight
section titles, same order, same character caps. `report/limits.py` checks the
caps by parsing the .tex, so the claim is verifiable rather than asserted:

```
section                                        chars  limit  status
The setting                                     1492   1500  ok (8 left)
The data                                        2309   4000  ok (1691 left)
Utility                                         1298      -  free
Risks and threats                               2208      -  free
Implementing privacy-preserving solutions       4125   9000  ok (4875 left)
Discussion, conclusion and open challenges      1091   1500  ok (409 left)
GenAI disclosure                                 363      -  free
Group members contribution                       434      -  free
```

All eight sections are written: 1-4 by Maxime Henry, Section 5 RAPPOR by Laszlo Kosa,
the rest of Section 5 (results, population scaling) and Sections 6-8 by Ivan Radovanovic.
Floats are excluded from the counts, since they are not prose. The report is 7 pages
with three figures and three tables in addition to the template's text.

```bash
cd report && python3 limits.py         # character counts against the caps
cd report && pdflatex main.tex         # run twice; main.pdf is committed, so this is optional
```

## Reproducing

```bash
python3 data_prep.py --raw-dir ../   # ~7 s, writes data/
python3 attack.py                    # writes figures/fig1_attack.* + results/attack.csv
python3 test_rappor.py               # ~2.5 min, writes results/rappor_eps.csv + rappor_checks.json
python3 test_rappor.py --only 2 --eps 1 --seeds 10   # NNLS bias at eps = 1 (and 8)
python3 central.py                   # self-check: top-50 error ~ 2/eps
python3 run.py                       # ~2 min, writes results/results.csv
python3 scale.py                     # ~20 min, writes results/scale.csv
python3 plot.py                      # writes figures/fig2_*, figures/fig3_*, results/top10_eps4.tex
python3 slides/make_slides.py        # writes slides/PPIA_HW2_presentation.pptx
```

Requires numpy, scipy and matplotlib (and python-pptx for the slides). Everything is seeded with
`numpy.random.default_rng(seed)`; no global seeds, no Python `hash()`.
