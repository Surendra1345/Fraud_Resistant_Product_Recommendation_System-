"""Step 4: collaborative filtering, with and without the suspicious ratings.

Three classic collaborative filtering models, all built only from who rated
what and how (no review text):

* User-based kNN: each user borrows the ratings of the ``k`` users whose
  ratings look most like theirs (cosine similarity). This is the model that
  shilling attacks are designed to fool, because fake profiles copy normal
  rating patterns to become "neighbours" of real users.
* Item-based kNN: products are similar when the same users rate them. Each
  product keeps its ``k`` most similar products (cosine similarity on the
  rating matrix). A user's score for a product is the sum of the similarities
  to the products they already rated, weighted by their rating.
* TruncatedSVD: matrix factorisation of the user x product rating matrix into
  ``n_components`` hidden factors.

A "most popular" list is kept as a simple baseline.

The experiment trains every model three times:

* ``no_attack``: only genuine ratings (the world before the fake accounts).
* ``attacked``: genuine ratings plus the injected fake ratings.
* ``cleaned``: the attacked data minus every rating the detector from step 3
  marked as suspicious.

Each genuine evaluation user hides their latest positive rating (4 or 5
stars). We then check whether that product comes back in the user's top 10
(HitRate@10, Precision@10, NDCG@10), how often the boosted products
(the attack targets) push their way into the top 10, and how much of each
top 10 still matches the list the same user would get with no attack.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

SEED = 42
TOP_N = 10
POSITIVE_RATING = 4.0

SCENARIOS = ["no_attack", "attacked", "cleaned"]
SCENARIO_LABELS = {
    "no_attack": "No attack (genuine ratings only)",
    "attacked": "Attacked (raw ratings)",
    "cleaned": "Attacked, then cleaned by our detector",
}


# --------------------------------------------------------------------------- data


@dataclass
class Index:
    """Maps user ids and product ids to matrix rows and columns."""

    users: pd.Index
    items: pd.Index

    def user_pos(self, ids) -> np.ndarray:
        return self.users.get_indexer(ids)

    def item_pos(self, ids) -> np.ndarray:
        return self.items.get_indexer(ids)


def make_index(ratings: pd.DataFrame) -> Index:
    """One shared index for every scenario, so results line up."""
    return Index(
        users=pd.Index(ratings["user_id"].unique()),
        items=pd.Index(ratings["parent_asin"].unique()),
    )


def rating_matrix(ratings: pd.DataFrame, index: Index) -> sparse.csr_matrix:
    """Sparse user x product matrix holding the star ratings."""
    rows = index.user_pos(ratings["user_id"])
    cols = index.item_pos(ratings["parent_asin"])
    shape = (len(index.users), len(index.items))
    m = sparse.csr_matrix(
        (ratings["rating"].to_numpy(dtype=np.float32), (rows, cols)), shape=shape
    )
    m.sum_duplicates()
    return m


def holdout_split(
    ratings: pd.DataFrame, n_users: int | None = 20_000, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hide each sampled genuine user's latest positive rating.

    Returns ``(train_ratings, test)``. ``train_ratings`` still holds every
    injected rating and every rating of users who are not sampled; ``test``
    has one row per evaluation user (user_id, parent_asin).
    """
    genuine = ratings[~ratings["is_injected"]]
    positives = genuine[genuine["rating"] >= POSITIVE_RATING]
    latest = positives.sort_values("timestamp").groupby("user_id").tail(1)
    # keep users who still have at least 2 ratings left to learn from
    counts = genuine.groupby("user_id").size()
    latest = latest[latest["user_id"].map(counts) >= 3]
    if n_users is not None and n_users < len(latest):
        latest = latest.sample(n=n_users, random_state=seed)
    test = latest[["user_id", "parent_asin"]].reset_index(drop=True)
    train = ratings.drop(index=latest.index)
    return train, test


def scenario_ratings(train: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """The training ratings each scenario is allowed to see."""
    if scenario == "no_attack":
        return train[~train["is_injected"]]
    if scenario == "attacked":
        return train
    if scenario == "cleaned":
        return train[~train["suspicious_rating"]]
    raise ValueError(f"unknown scenario {scenario!r}")


# --------------------------------------------------------------------------- models


class Popularity:
    """Recommends the products with the most ratings (baseline)."""

    name = "Most popular"

    def fit(self, R: sparse.csr_matrix) -> "Popularity":
        self.counts_ = np.asarray((R > 0).sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, R: sparse.csr_matrix, users: np.ndarray) -> np.ndarray:
        return np.tile(self.counts_, (len(users), 1))


class UserKNN:
    """User-based collaborative filtering with the k most similar users."""

    name = "User-based kNN"

    def __init__(self, k: int = 50):
        self.k = k

    def fit(self, R: sparse.csr_matrix) -> "UserKNN":
        self.R_ = R
        self.users_ = normalize(R.astype(np.float32))  # user vectors
        return self

    def neighbours(self, users: np.ndarray) -> sparse.csr_matrix:
        """Sparse (len(users) x all users) matrix of the k best similarities."""
        sim = (self.users_[users] @ self.users_.T).toarray()
        sim[np.arange(len(users)), users] = 0.0  # not themselves
        k = min(self.k, sim.shape[1] - 1)
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        vals = np.clip(np.take_along_axis(sim, top, axis=1), 0, None)
        return sparse.csr_matrix(
            (vals.ravel(), (np.repeat(np.arange(len(users)), k), top.ravel())),
            shape=(len(users), sim.shape[1]),
        )

    def score(self, R: sparse.csr_matrix, users: np.ndarray) -> np.ndarray:
        return (self.neighbours(users) @ self.R_).toarray()


class ItemKNN:
    """Item-based collaborative filtering with the k most similar products."""

    name = "Item-based kNN"

    def __init__(self, k: int = 50, chunk: int = 2000):
        self.k = k
        self.chunk = chunk

    def fit(self, R: sparse.csr_matrix) -> "ItemKNN":
        items = normalize(R.T.tocsr().astype(np.float32))  # product vectors
        n = items.shape[0]
        rows, cols, vals = [], [], []
        for start in range(0, n, self.chunk):
            stop = min(start + self.chunk, n)
            sim = (items[start:stop] @ items.T).toarray()
            sim[np.arange(stop - start), np.arange(start, stop)] = 0.0  # not itself
            k = min(self.k, n - 1)
            top = np.argpartition(-sim, k, axis=1)[:, :k]
            top_vals = np.take_along_axis(sim, top, axis=1)
            keep = top_vals > 0
            rows.append(np.repeat(np.arange(start, stop), k)[keep.ravel()])
            cols.append(top.ravel()[keep.ravel()])
            vals.append(top_vals.ravel()[keep.ravel()])
        self.sim_ = sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, n),
        )
        return self

    def score(self, R: sparse.csr_matrix, users: np.ndarray) -> np.ndarray:
        return (R[users] @ self.sim_.T).toarray()

    def similar(self, item_pos: int, n: int = 10) -> pd.Series:
        """Most similar product positions to one product, best first."""
        row = self.sim_.getrow(item_pos)
        order = np.argsort(-row.data)[:n]
        return pd.Series(row.data[order], index=row.indices[order])


class SVDRecommender:
    """Matrix factorisation with TruncatedSVD on the rating matrix."""

    name = "TruncatedSVD"

    def __init__(self, n_components: int = 50, seed: int = SEED):
        self.n_components = n_components
        self.seed = seed

    def fit(self, R: sparse.csr_matrix) -> "SVDRecommender":
        self.svd_ = TruncatedSVD(n_components=self.n_components, random_state=self.seed)
        self.user_factors_ = self.svd_.fit_transform(R).astype(np.float32)
        self.item_factors_ = self.svd_.components_.astype(np.float32)
        return self

    def score(self, R: sparse.csr_matrix, users: np.ndarray) -> np.ndarray:
        return self.user_factors_[users] @ self.item_factors_


MODELS = {
    "popular": Popularity,
    "user_knn": UserKNN,
    "item_knn": ItemKNN,
    "svd": SVDRecommender,
}


# --------------------------------------------------------------------------- top-N


def top_n(
    model, R: sparse.csr_matrix, users: np.ndarray, n: int = TOP_N, batch: int = 1000
) -> np.ndarray:
    """Top-n product positions per user, leaving out products already rated."""
    out = np.empty((len(users), n), dtype=np.int64)
    for start in range(0, len(users), batch):
        u = users[start : start + batch]
        scores = model.score(R, u).astype(np.float32)
        seen = R[u].tocoo()
        scores[seen.row, seen.col] = -np.inf
        part = np.argpartition(-scores, n, axis=1)[:, :n]
        order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
        out[start : start + batch] = np.take_along_axis(part, order, axis=1)
    return out


def ranking_metrics(recs: np.ndarray, test_items: np.ndarray) -> dict:
    """HitRate@N, Precision@N and NDCG@N with one hidden product per user."""
    n = recs.shape[1]
    hit_pos = recs == test_items[:, None]
    hits = hit_pos.any(axis=1)
    rank = hit_pos.argmax(axis=1)  # 0-based rank where it was found
    ndcg = np.where(hits, 1.0 / np.log2(rank + 2), 0.0)
    return {
        f"HitRate@{n}": hits.mean(),
        f"Precision@{n}": hits.mean() / n,
        f"NDCG@{n}": ndcg.mean(),
    }


def target_exposure(recs: np.ndarray, target_pos: np.ndarray) -> dict:
    """How far the boosted products get into people's top-N lists."""
    in_top = np.isin(recs, target_pos)
    per_user = in_top.sum(axis=1)
    n = recs.shape[1]
    return {
        f"users_with_boosted_in_top{n}_%": 100 * (per_user > 0).mean(),
        f"boosted_slots_per_1000_lists": 1000 * per_user.mean(),
        "boosted_products_reaching_top": int(np.unique(recs[in_top]).size),
    }


def overlap_with(recs: np.ndarray, reference: np.ndarray) -> float:
    """Average share of each top-N list that also appears in ``reference``."""
    n = recs.shape[1]
    same = [len(np.intersect1d(a, b, assume_unique=True)) for a, b in zip(recs, reference)]
    return float(np.mean(same) / n)


# --------------------------------------------------------------------------- experiment


def run_experiment(
    ratings: pd.DataFrame,
    target_asins,
    n_users: int | None = 20_000,
    models=("popular", "user_knn", "item_knn", "svd"),
    seed: int = SEED,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Train each model on each scenario and score it on the same users.

    Returns ``(results, fitted)`` where ``results`` has one row per
    (model, scenario) and ``fitted`` keeps the trained models and matrices.
    """
    train, test = holdout_split(ratings, n_users=n_users, seed=seed)
    index = make_index(ratings)
    users = index.user_pos(test["user_id"])
    test_items = index.item_pos(test["parent_asin"])
    target_pos = index.item_pos(pd.Index(target_asins))

    rows, fitted = [], {"index": index, "test": test}
    for scenario in SCENARIOS:
        R = rating_matrix(scenario_ratings(train, scenario), index)
        fitted[("matrix", scenario)] = R
        for key in models:
            model = MODELS[key]().fit(R)
            recs = top_n(model, R, users)
            fitted[(key, scenario)] = model
            fitted[("recs", key, scenario)] = recs
            row = {"model": model.name, "scenario": scenario}
            row.update(ranking_metrics(recs, test_items))
            row.update(target_exposure(recs, target_pos))
            reference = fitted.get(("recs", key, "no_attack"), recs)
            row["same_as_no_attack_%"] = 100 * overlap_with(recs, reference)
            rows.append(row)
            if verbose:
                print(f"{model.name:15s} {scenario:10s} done")
    return pd.DataFrame(rows), fitted


# --------------------------------------------------------------------------- safer picks


def safer_similar_products(
    asin: str,
    knn: ItemKNN,
    index: Index,
    reliability: pd.DataFrame,
    products: pd.DataFrame | None = None,
    n: int = 5,
    min_reliability: float = 80.0,
    min_ratings: int = 5,
    min_clean_rating: float = 3.5,
) -> pd.DataFrame:
    """Similar products to ``asin`` that our detector rates as Reliable.

    "Similar" means rated by the same people. A pick must be Reliable, have at
    least ``min_ratings`` clean ratings and a clean average of at least
    ``min_clean_rating`` stars.

    ``knn`` should be trained on the cleaned ratings, so fake co-ratings do not
    make products look similar. Product titles (if ``products`` is given) are
    for display only.
    """
    pos = index.item_pos([asin])[0]
    if pos < 0:
        raise KeyError(f"{asin} is not in the dataset")
    sims = knn.similar(pos, n=200)
    cand = pd.DataFrame({"parent_asin": index.items[sims.index], "similarity": sims.to_numpy()})
    cand = cand.join(
        reliability[["reliability", "verdict", "clean_mean", "clean_n"]], on="parent_asin"
    )
    cand = cand[
        (cand["reliability"] >= min_reliability)
        & (cand["clean_n"] >= min_ratings)
        & (cand["clean_mean"] >= min_clean_rating)
    ]
    if products is not None and "title" in products.columns:
        titles = products.set_index("parent_asin")["title"] if "parent_asin" in products.columns else products["title"]
        cand.insert(1, "title", cand["parent_asin"].map(titles))
    return cand.head(n).reset_index(drop=True)
