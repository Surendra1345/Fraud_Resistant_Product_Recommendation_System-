"""Inject simulated suspicious ratings ("shilling attacks") into the clean ratings.

Amazon Reviews 2023 has no fraud labels, so we add fake rating profiles whose
labels we know. Each fake profile pushes one target product to 5 stars and
rates some filler products so it blends in with real users.

Attack types (standard models from recommender-system security research):

- random:     fillers get random ratings around the overall average
- average:    each filler gets a rating around that product's own average
- bandwagon:  popular products get 5 stars, plus random fillers
- burst:      a group of average-style profiles all rate the target within 3 days

Random and average attacks are used for training; bandwagon and burst are held
out, so the models are tested on attacks they never saw.

Everything here is simulated. Real fraud may look different.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRAIN_ATTACKS = ("random", "average")
HELDOUT_ATTACKS = ("bandwagon", "burst")
ATTACK_TYPES = TRAIN_ATTACKS + HELDOUT_ATTACKS

MS_PER_DAY = 24 * 60 * 60 * 1000


@dataclass
class AttackConfig:
    """Settings for the simulated attacks."""

    attack_share: float = 0.03          # fake profiles as a share of real users
    n_targets: int = 50                 # products being pushed
    target_min_ratings: int = 5         # targets are less popular products...
    target_max_ratings: int = 50
    target_max_mean: float = 4.0        # ...that are not already top rated
    n_popular: int = 100                # products used by bandwagon attacks
    bandwagon_popular_share: float = 0.5
    burst_group_size: int = 10          # profiles per burst campaign
    burst_window_days: float = 3.0
    spread_days: float = 60.0           # how long a non-burst profile is active
    start: str = "2018-01-01"           # attacks happen in this period
    end: str = "2023-08-01"
    type_mix: dict = field(
        default_factory=lambda: {"random": 0.25, "average": 0.25, "bandwagon": 0.25, "burst": 0.25}
    )
    seed: int = 42


def _clip_round(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 1, 5)


def _new_user_ids(rng: np.random.Generator, n: int, existing: set[str]) -> list[str]:
    """Random 28-character IDs in the same style as the real ones."""
    alphabet = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"))
    ids: list[str] = []
    while len(ids) < n:
        candidate = "A" + "".join(rng.choice(alphabet, 27))
        if candidate not in existing:
            existing.add(candidate)
            ids.append(candidate)
    return ids


def choose_targets(ratings: pd.DataFrame, cfg: AttackConfig, rng: np.random.Generator) -> np.ndarray:
    """Pick products to push: not very popular and not already top rated."""
    stats = ratings.groupby("parent_asin")["rating"].agg(["size", "mean"])
    pool = stats[
        stats["size"].between(cfg.target_min_ratings, cfg.target_max_ratings)
        & (stats["mean"] <= cfg.target_max_mean)
    ].index.to_numpy()
    if len(pool) < cfg.n_targets:
        raise ValueError(f"Only {len(pool)} products fit the target rules; relax AttackConfig.")
    return rng.choice(pool, cfg.n_targets, replace=False)


def inject_attacks(
    ratings: pd.DataFrame, cfg: AttackConfig | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (ratings_with_attacks, user_labels).

    ``ratings_with_attacks`` is the input plus fake rows, with columns
    ``is_injected`` and ``attack_type``. ``user_labels`` has one row per user:
    ``user_id, is_fake, attack_type, target_asin, split`` where split is
    'train' for real users and train-type attacks, and 'heldout' for
    bandwagon and burst profiles.
    """
    cfg = cfg or AttackConfig()
    rng = np.random.default_rng(cfg.seed)

    real = ratings.copy()
    real["is_injected"] = False
    real["attack_type"] = "none"

    item_stats = real.groupby("parent_asin")["rating"].agg(["mean", "std", "size"])
    item_stats["std"] = item_stats["std"].fillna(real["rating"].std())
    items = item_stats.index.to_numpy()
    popular = item_stats.sort_values("size", ascending=False).index[: cfg.n_popular].to_numpy()
    global_mean, global_std = real["rating"].mean(), real["rating"].std()

    # Profile lengths, helpful votes and verified flags copy the real distributions
    real_lengths = real.groupby("user_id").size().to_numpy()
    helpful_pool = real["helpful_vote"].to_numpy() if "helpful_vote" in real else None
    verified_rate = float(real["verified_purchase"].mean()) if "verified_purchase" in real else None

    targets = choose_targets(real, cfg, rng)
    n_real_users = real["user_id"].nunique()
    n_fake = int(round(cfg.attack_share * n_real_users))

    types = list(cfg.type_mix)
    counts = (np.array([cfg.type_mix[t] for t in types]) * n_fake).round().astype(int)
    counts[-1] = n_fake - counts[:-1].sum()
    fake_ids = _new_user_ids(rng, n_fake, set(real["user_id"].unique()))

    start_ms = pd.Timestamp(cfg.start, tz="UTC").value // 1_000_000
    end_ms = pd.Timestamp(cfg.end, tz="UTC").value // 1_000_000

    rows: list[dict] = []
    labels: list[dict] = []
    id_iter = iter(fake_ids)

    for attack, n_profiles in zip(types, counts):
        burst_start = None
        burst_target = None
        for k in range(n_profiles):
            user = next(id_iter)
            if attack == "burst":
                # Every burst_group_size profiles share one target and one window
                if k % cfg.burst_group_size == 0:
                    burst_target = rng.choice(targets)
                    burst_start = rng.integers(start_ms, end_ms)
                target = burst_target
                t0, window = burst_start, cfg.burst_window_days * MS_PER_DAY
            else:
                target = rng.choice(targets)
                t0, window = rng.integers(start_ms, end_ms), cfg.spread_days * MS_PER_DAY

            n_filler = max(int(rng.choice(real_lengths)) - 1, 2)
            candidates = items[items != target]
            if attack == "bandwagon":
                n_pop = max(1, int(round(n_filler * cfg.bandwagon_popular_share)))
                pop_items = rng.choice(popular[popular != target], n_pop, replace=False)
                rest = np.setdiff1d(candidates, pop_items)
                rand_items = rng.choice(rest, max(n_filler - n_pop, 1), replace=False)
                filler_items = np.concatenate([pop_items, rand_items])
                filler_ratings = np.concatenate(
                    [np.full(n_pop, 5.0), _clip_round(rng.normal(global_mean, global_std, len(rand_items)))]
                )
            else:
                filler_items = rng.choice(candidates, n_filler, replace=False)
                if attack == "random":
                    filler_ratings = _clip_round(rng.normal(global_mean, global_std, n_filler))
                else:  # average and burst
                    st = item_stats.loc[filler_items]
                    filler_ratings = _clip_round(rng.normal(st["mean"].to_numpy(), st["std"].to_numpy()))

            profile_items = np.concatenate([[target], filler_items])
            profile_ratings = np.concatenate([[5.0], filler_ratings])
            times = t0 + rng.integers(0, int(window) + 1, len(profile_items))

            for item, rating, ts in zip(profile_items, profile_ratings, times):
                row = {
                    "user_id": user,
                    "parent_asin": item,
                    "rating": float(rating),
                    "timestamp": int(ts),
                    "is_injected": True,
                    "attack_type": attack,
                }
                if helpful_pool is not None:
                    row["helpful_vote"] = int(rng.choice(helpful_pool))
                if verified_rate is not None:
                    row["verified_purchase"] = bool(rng.random() < verified_rate)
                rows.append(row)

            labels.append(
                {
                    "user_id": user,
                    "is_fake": True,
                    "attack_type": attack,
                    "target_asin": target,
                    "split": "heldout" if attack in HELDOUT_ATTACKS else "train",
                }
            )

    fake = pd.DataFrame(rows)
    fake["datetime"] = pd.to_datetime(fake["timestamp"], unit="ms", utc=True)
    if "has_review_signals" in real:
        fake["has_review_signals"] = True

    combined = pd.concat([real, fake[real.columns]], ignore_index=True)

    real_labels = pd.DataFrame(
        {
            "user_id": real["user_id"].unique(),
            "is_fake": False,
            "attack_type": "none",
            "target_asin": None,
            "split": "train",
        }
    )
    user_labels = pd.concat([real_labels, pd.DataFrame(labels)], ignore_index=True)
    return combined, user_labels


def attack_summary(user_labels: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Fake profiles and injected ratings per attack type."""
    fakes = user_labels[user_labels["is_fake"]]
    profiles = fakes.groupby("attack_type").size().rename("fake_profiles")
    injected = ratings[ratings["is_injected"]].groupby("attack_type").size().rename("injected_ratings")
    targets = fakes.groupby("attack_type")["target_asin"].nunique().rename("targets")
    return pd.concat([profiles, injected, targets], axis=1)
