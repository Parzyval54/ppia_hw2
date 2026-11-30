# PPIA HW2 - RAPPOR on Vermont reviews

Local differential privacy on Google-Local reviews: every user has one private
value (the place category they review most) and their phone sends it to the
server protected with RAPPOR. We then measure how well the server recovers the
top-10 categories as a function of epsilon.

## Layout

| File | Owner | What it does |
| --- | --- | --- |
| `data_prep.py` | Person 1 | raw dumps -> `favourites.csv`, `candidates.json`, `true_counts.json` |
| `attack.py` | Person 1 | differencing attack on weekly counts, Figure 1 |
| `rappor.py` | Person 2 | RAPPOR client + server |
| `central.py` | Person 3 | central-DP baseline (Laplace on the true histogram) |
| `run.py` | Person 3 | epsilon/seed sweep -> `results.csv`, Figure 2, top-10 table |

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

## Report

`report/main.tex` follows the course template `PPIA HOMEWORK 2.odt`: same eight
section titles, same order, same character caps. `report/limits.py` checks the
caps by parsing the .tex, so the claim is verifiable rather than asserted:

```
section                                        chars  limit  status
The setting                                     1492   1500  ok (8 left)
The data                                        2309   4000  ok (1691 left)
Utility                                         1290      -  free
Risks and threats                               2192      -  free
Implementing privacy-preserving solutions        141   9000  ok (8859 left)  + todo
Discussion, conclusion and open challenges       141   1500  ok (1359 left)  + todo
GenAI disclosure                                 141      -  free  + todo
Group members contribution                       141      -  free  + todo
```

Sections 1-4 are written (Person 1); sections 5-8 are red `\todo` placeholders
for Person 2 (RAPPOR) and Person 3 (results, r-u map, discussion, disclosure,
contributions). Nothing marked TODO should survive into the submitted PDF. Floats
and `\todo` text are excluded from the counts, since neither is prose.

The template maxima are generous: 1,500 + 4,000 + 9,000 + 1,500 characters of
prose plus three floats runs well past six pages, so the binding constraint is
the page target, not the caps. Sections 1-4 and the three floats end near the top
of page 4. At about 2,550 characters per page, the 2.85 pages left hold roughly
7,100 characters, of which Figure 2 and the top-10 table take about 1,300: that
is Section 5 about 3,800, Section 6 about 1,100, Sections 7-8 about 600, and a
quarter page of bibliography. Those budgets are written into each TODO.

```bash
cd report && python3 limits.py         # character counts against the caps
cd report && latexmk -pdf main.tex     # main.pdf is committed, so this is optional
```

## Reproducing

```bash
python3 data_prep.py --raw-dir ../   # ~7 s, writes data/
python3 attack.py                    # writes figures/fig1_attack.* + results/attack.csv
```

Requires numpy, scipy and matplotlib. Everything is seeded with
`numpy.random.default_rng(seed)`; no global seeds, no Python `hash()`.
