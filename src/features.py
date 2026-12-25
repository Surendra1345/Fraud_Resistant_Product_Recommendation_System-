"""Rating-behaviour features for every user.

Each user becomes one row. Features use only ratings, timestamps, helpful votes
and verified purchase; no review text (no NLP).

Feature groups:

- rating stats:  n_ratings, mean_rating, std_rating, share_5star, share_1star
- deviation:     rdma, wdma, mean_abs_dev, max_push_dev
- similarity:    degsim (average similarity to the user's 10 nearest users), length_var
- time:          active_span_days, median_gap_days, max_ratings_one_day, ratings_per_active_day
- reliability:   verified_share, mean_helpful

Several are standard features from shilling-attack detection research:
RDMA (rating deviation from mean agreement), WDMA (weighted deviation from
mean agreement), DegSim (degree of similarity with top neighbours) and
LengthVar (length variance).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

MS_PER_DAY = 24 * 60 * 60 * 1000

FEATURE_GROUPS = {
    "rating_stats": ["n_ratings", "mean_rating", "std_rating", "share_5star", "share_1star"],
    "deviation": ["rdma", "wdma", "mean_abs_dev", "max_push_dev"],
    "similarity": ["degsim", "length_var"],
    "time": ["active_span_days", "median_gap_days", "max_ratings_one_day", "ratings_per_active_day"],
    "reliability": ["verified_share", "mean_helpful"],
}
FEATURE_COLUMNS = [col for group in FEATURE_GROUPS.values() for col in group]


def rating_stats(ratings: pd.DataFrame) -> pd.DataFrame:
    df = ratings[["user_id", "rating"]].assign(
        is_5=lambda d: d["rating"] == 5, is_1=lambda d: d["rating"] == 1
    )
    g = df.groupby("user_id")
    return pd.DataFrame(
        {
            "n_ratings": g.size(),
            "mean_rating": g["rating"].mean(),
            "std_rating": g["rating"].std().fillna(0.0),
            "share_5star": g["is_5"].mean(),
            "share_1star": g["is_1"].mean(),
        }
    )


def deviation_features(ratings: pd.DataFrame) -> pd.DataFrame:
    """How far each user's ratings sit from each product's average.

    rdma: mean of |r - product mean| / product rating count
    wdma: mean of |r - product mean| / product rating count squared
    mean_abs_dev: mean of |r - product mean|
    max_push_dev: largest (r - product mean), high when a user pushes a weak product
    """
    item = ratings.groupby("parent_asin")["rating"].agg(item_mean="mean", item_n="size")
    df = ratings[["user_id", "parent_asin", "rating"]].join(item, on="parent_asin")
    dev = df["rating"] - df["item_mean"]
    df = df.assign(
        abs_dev=dev.abs(),
        push_dev=dev,
        rdma_term=dev.abs() / df["item_n"],
        wdma_term=dev.abs() / df["item_n"] ** 2,
    )
    g = df.groupby("user_id")
    return pd.DataFrame(
        {
            "rdma": g["rdma_term"].mean(),
            "wdma": g["wdma_term"].mean(),
            "mean_abs_dev": g["abs_dev"].mean(),
            "max_push_dev": g["push_dev"].max(),
        }
    )


def similarity_features(ratings: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """degsim: average cosine similarity to the k most similar users.

    Uses a sparse user x product matrix of mean-centred ratings, so fake
    profiles that copy each other's pattern get high values.
    length_var: how unusual the profile length is compared with all users.
    """
    users, user_idx = np.unique(ratings["user_id"].to_numpy(), return_inverse=True)
    _, item_idx = np.unique(ratings["parent_asin"].to_numpy(), return_inverse=True)
    centred = ratings["rating"].to_numpy() - ratings.groupby("user_id")["rating"].transform("mean").to_numpy()
    # A tiny constant keeps users with all-equal ratings from becoming zero vectors
    values = centred + 1e-3
    matrix = sparse.csr_matrix((values, (user_idx, item_idx)))

    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(matrix)
    distances, _ = nn.kneighbors(matrix)
    degsim = 1.0 - distances[:, 1:].mean(axis=1)  # column 0 is the user itself

    lengths = np.bincount(user_idx)
    mean_len = lengths.mean()
    length_var = np.abs(lengths - mean_len) / np.sum((lengths - mean_len) ** 2)

    return pd.DataFrame({"degsim": degsim, "length_var": length_var}, index=pd.Index(users, name="user_id"))


def time_features(ratings: pd.DataFrame) -> pd.DataFrame:
    df = ratings[["user_id", "timestamp"]].sort_values(["user_id", "timestamp"])
    df["day"] = df["timestamp"] // MS_PER_DAY
    df["gap_days"] = df.groupby("user_id")["timestamp"].diff() / MS_PER_DAY
    g = df.groupby("user_id")
    span = (g["timestamp"].max() - g["timestamp"].min()) / MS_PER_DAY
    per_day = df.groupby(["user_id", "day"]).size()
    active_days = per_day.groupby("user_id").size()
    return pd.DataFrame(
        {
            "active_span_days": span,
            "median_gap_days": g["gap_days"].median().fillna(0.0),
            "max_ratings_one_day": per_day.groupby("user_id").max(),
            "ratings_per_active_day": g.size() / active_days,
        }
    )


def reliability_features(ratings: pd.DataFrame) -> pd.DataFrame:
    g = ratings.groupby("user_id")
    out = pd.DataFrame(index=g.size().index)
    out["verified_share"] = (
        g["verified_purchase"].mean() if "verified_purchase" in ratings else np.nan
    )
    out["mean_helpful"] = g["helpful_vote"].mean() if "helpful_vote" in ratings else np.nan
    return out


def build_user_features(ratings: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """All user features in one table, one row per user, columns FEATURE_COLUMNS."""
    parts = [
        rating_stats(ratings),
        deviation_features(ratings),
        similarity_features(ratings, k=k),
        time_features(ratings),
        reliability_features(ratings),
    ]
    features = pd.concat(parts, axis=1)
    features.index.name = "user_id"
    return features[FEATURE_COLUMNS]
