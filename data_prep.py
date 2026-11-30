"""Step 1 - data preparation.

Turns the raw Vermont Google-Local dumps into the single table every other step
is built on: one favourite place category per user.

Outputs (in --out-dir, default ``data/``):

``favourites.csv``
    ``user_idx,category`` - one row per user, the real ``user_id`` is dropped
    here and never used again.
``candidates.json``
    every distinct category found in ``meta-Vermont.json`` (the public list the
    server matches against, built from the places, not from the users' answers).
``true_counts.json``
    ``category -> number of users``, the ground truth used only for evaluation.

Each user sends exactly one report about one value, so protecting "one report"
is the same as protecting "one person": no contribution bounding, no composition.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

SEED = 0


def load_place_categories(meta_path: Path) -> dict[str, str | None]:
    """Map ``gmap_id -> first category`` of the place (``None`` if it has none)."""
    place_category: dict[str, str | None] = {}
    with meta_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            place = json.loads(line)
            categories = place.get("category") or []
            place_category[place["gmap_id"]] = categories[0] if categories else None
    return place_category


def count_user_categories(
    review_path: Path, place_category: dict[str, str | None]
) -> tuple[collections.Counter, collections.Counter]:
    """Count ``(user_id, category)`` pairs and how many reviews had to be dropped."""
    counts: collections.Counter = collections.Counter()
    stats: collections.Counter = collections.Counter()
    with review_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            review = json.loads(line)
            stats["reviews"] += 1
            user_id = review.get("user_id")
            if not user_id:
                stats["dropped_no_user_id"] += 1
                continue
            gmap_id = review.get("gmap_id")
            if gmap_id not in place_category:
                stats["dropped_unknown_place"] += 1
                continue
            category = place_category[gmap_id]
            if category is None:
                stats["dropped_place_without_category"] += 1
                continue
            counts[(user_id, category)] += 1
    return counts, stats


def pick_favourites(counts: collections.Counter, seed: int = SEED) -> dict[str, str]:
    """For each user, the category they reviewed most; ties broken at random."""
    by_user: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    for (user_id, category), n in counts.items():
        by_user[user_id].append((category, n))

    rng = np.random.default_rng(seed)
    favourites: dict[str, str] = {}
    # Sorted user order keeps the tie-breaking reproducible: the random draw for
    # user k does not depend on the order the review file happened to be in.
    for user_id in sorted(by_user):
        candidates = by_user[user_id]
        best = max(n for _, n in candidates)
        tied = [category for category, n in candidates if n == best]
        favourites[user_id] = tied[0] if len(tied) == 1 else tied[rng.integers(len(tied))]
    return favourites


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("raw_data"),
        help="directory holding review-Vermont.json and meta-Vermont.json",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=SEED, help="tie-breaking seed")
    args = parser.parse_args()

    review_path = args.raw_dir / "review-Vermont.json"
    meta_path = args.raw_dir / "meta-Vermont.json"
    for path in (review_path, meta_path):
        if not path.exists():
            print(f"missing raw file: {path}", file=sys.stderr)
            return 1

    print(f"reading {meta_path} ...")
    place_category = load_place_categories(meta_path)
    candidates = sorted({c for c in place_category.values() if c is not None})
    print(f"  {len(place_category)} places, {len(candidates)} distinct categories")

    print(f"reading {review_path} ...")
    counts, stats = count_user_categories(review_path, place_category)
    print(
        f"  {stats['reviews']} reviews, dropped: "
        f"{stats['dropped_no_user_id']} without user_id, "
        f"{stats['dropped_unknown_place']} unknown place, "
        f"{stats['dropped_place_without_category']} place without category"
    )

    favourites = pick_favourites(counts, seed=args.seed)
    true_counts = collections.Counter(favourites.values())
    n_users = len(favourites)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    with (args.out_dir / "favourites.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["user_idx", "category"])
        for user_idx, user_id in enumerate(favourites):
            writer.writerow([user_idx, favourites[user_id]])

    with (args.out_dir / "candidates.json").open("w", encoding="utf-8") as fh:
        json.dump(candidates, fh, indent=1)

    ordered_counts = dict(true_counts.most_common())
    with (args.out_dir / "true_counts.json").open("w", encoding="utf-8") as fh:
        json.dump(ordered_counts, fh, indent=1)

    # --- checks -----------------------------------------------------------
    assert sum(ordered_counts.values()) == n_users, "counts must sum to #users"
    assert favourites and set(favourites.values()) <= set(candidates)

    print(f"\n{n_users} users, {len(ordered_counts)} categories with at least one user")
    print(f"wrote {args.out_dir}/favourites.csv, candidates.json, true_counts.json")
    print("\ntop 10 favourite categories:")
    for category, n in list(ordered_counts.items())[:10]:
        print(f"  {n:6d}  {category}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
