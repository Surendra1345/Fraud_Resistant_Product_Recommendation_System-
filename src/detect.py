"""Suspicious-user detection with Isolation Forest and Random Forest.

Input: the user feature table from ``src.features`` joined with the labels from
``src.inject_attacks`` (columns ``is_fake``, ``attack_type``, ``split``).

- Isolation Forest is unsupervised: it never sees the labels.
- Random Forest is supervised: it learns from genuine users and the random and
  average attacks, using the features plus the Isolation Forest score.
- Bandwagon and burst attacks are never used for training. They form a separate
  "unseen attacks" test set.

All labels are simulated, so every result is "suspicious pattern found",
not proven fraud.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.features import FEATURE_COLUMNS, FEATURE_GROUPS
from src.inject_attacks import HELDOUT_ATTACKS, TRAIN_ATTACKS

SEED = 42
IF_SCORE = "if_score"
RF_FEATURES = FEATURE_COLUMNS + [IF_SCORE]

# Isolation Forest looks only at how far ratings deviate from product averages
# and how they are timed: the behaviour attacks change. Rating counts and
# averages mostly describe the normal variety of real shoppers, which hides
# the attackers among unusual-but-genuine users.
IF_FEATURES = FEATURE_GROUPS["deviation"] + FEATURE_GROUPS["time"]


# --------------------------------------------------------------------------- splits


@dataclass
class Splits:
    train: pd.DataFrame
    test_seen: pd.DataFrame     # held-out genuine users + random/average fakes not used in training
    test_unseen: pd.DataFrame   # the same held-out genuine users + bandwagon/burst fakes


def make_splits(data: pd.DataFrame, test_size: float = 0.3, seed: int = SEED) -> Splits:
    genuine = data[~data["is_fake"]]
    seen = data[data["is_fake"] & data["attack_type"].isin(TRAIN_ATTACKS)]
    unseen = data[data["is_fake"] & data["attack_type"].isin(HELDOUT_ATTACKS)]

    g_train, g_test = train_test_split(genuine, test_size=test_size, random_state=seed)
    s_train, s_test = train_test_split(
        seen, test_size=test_size, random_state=seed, stratify=seen["attack_type"]
    )
    return Splits(
        train=pd.concat([g_train, s_train]),
        test_seen=pd.concat([g_test, s_test]),
        test_unseen=pd.concat([g_test, unseen]),
    )


# --------------------------------------------------------------------------- metrics


def evaluate(y_true, y_pred, scores) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel()
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "true_pos": int(tp),
        "false_pos": int(fp),
        "false_neg": int(fn),
        "true_neg": int(tn),
    }


def recall_by_attack(df: pd.DataFrame, flagged: pd.Series) -> pd.Series:
    fakes = df[df["is_fake"]]
    return flagged.loc[fakes.index].groupby(fakes["attack_type"]).mean().rename("recall")


# --------------------------------------------------------------------------- Isolation Forest


def _signed_log1p(X):
    """Compress long tails (counts, days) so a few extreme genuine users don't dominate."""
    return np.sign(X) * np.log1p(np.abs(X))


def fit_isolation_forest(
    train: pd.DataFrame, columns: list[str] = IF_FEATURES, contamination: float | None = None
):
    """Fit on the features only; labels are used only to set the expected share.

    Pipeline: signed log transform, standard scaling, Isolation Forest.
    """
    if contamination is None:
        contamination = float(train["is_fake"].mean())
    model = make_pipeline(
        FunctionTransformer(_signed_log1p),
        StandardScaler(),
        IsolationForest(n_estimators=300, contamination=contamination, random_state=SEED, n_jobs=-1),
    )
    model.fit(train[columns])
    model.feature_names_used_ = list(columns)
    return model


def isolation_scores(model, df: pd.DataFrame) -> pd.Series:
    """Higher means more unusual."""
    cols = model.feature_names_used_
    return pd.Series(-model.score_samples(df[cols]), index=df.index, name=IF_SCORE)


def isolation_flags(model, df: pd.DataFrame) -> pd.Series:
    cols = model.feature_names_used_
    return pd.Series(model.predict(df[cols]) == -1, index=df.index, name="if_flag")


# --------------------------------------------------------------------------- Random Forest


def tune_random_forest(
    X: pd.DataFrame, y: pd.Series, cv_folds: int = 5
) -> tuple[RandomForestClassifier, pd.DataFrame]:
    """Small grid search with stratified k-fold cross-validation, scored by F1."""
    grid = {"max_depth": [None, 15], "min_samples_leaf": [1, 5]}
    search = GridSearchCV(
        RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        grid,
        scoring="f1",
        cv=StratifiedKFold(cv_folds, shuffle=True, random_state=SEED),
        n_jobs=1,
    )
    search.fit(X, y)
    results = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score"]]
    return search.best_estimator_, results.sort_values("mean_test_score", ascending=False)


def choose_threshold(y_true, probs, min_precision: float = 0.9) -> float:
    """Lowest threshold whose precision is at least min_precision (most recall).

    Falls back to 0.5 if no threshold reaches that precision.
    """
    precision, _, thresholds = precision_recall_curve(y_true, probs)
    ok = np.where(precision[:-1] >= min_precision)[0]
    return float(thresholds[ok[0]]) if len(ok) else 0.5


def out_of_fold_probs(model: RandomForestClassifier, X, y, cv_folds: int = 5) -> np.ndarray:
    """Probabilities for training users from models that never saw them."""
    cv = StratifiedKFold(cv_folds, shuffle=True, random_state=SEED)
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]


def feature_importance(model: RandomForestClassifier, columns=RF_FEATURES) -> pd.Series:
    return pd.Series(model.feature_importances_, index=columns).sort_values(ascending=False)


# --------------------------------------------------------------------------- campaign detector

CAMPAIGN_FEATURES = ["co_burst", "active_span_days"]
CAMPAIGN_SCORE = "campaign_score"


def fit_campaign_model(train: pd.DataFrame, columns: list[str] = CAMPAIGN_FEATURES,
                       false_alarm_rate: float = 0.001):
    """Isolation Forest trained on genuine training users only (novelty detection).

    It learns what normal group timing looks like: how many short-lived
    accounts usually rate the same product within 3 days, and how long
    accounts stay active. The flag threshold is set so that only
    ``false_alarm_rate`` (0.1%) of genuine training users would be flagged.
    It uses no fake labels beyond leaving the known fakes out of training,
    so it can catch coordinated campaigns of a type it never saw.
    """
    genuine = train.loc[~train["is_fake"], columns]
    model = make_pipeline(
        FunctionTransformer(_signed_log1p),
        StandardScaler(),
        IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1),
    )
    model.fit(genuine)
    model.feature_names_used_ = list(columns)
    model.threshold_ = float(np.quantile(-model.score_samples(genuine), 1 - false_alarm_rate))
    return model


def campaign_scores(model, df: pd.DataFrame) -> pd.Series:
    """Higher means the account's group timing looks more like a coordinated campaign."""
    cols = model.feature_names_used_
    return pd.Series(-model.score_samples(df[cols]), index=df.index, name=CAMPAIGN_SCORE)


def campaign_flags(model, df: pd.DataFrame) -> pd.Series:
    return (campaign_scores(model, df) >= model.threshold_).rename("campaign_flag")


def combined_flags(rf_probs, rf_threshold: float, campaign_flag) -> np.ndarray:
    """Final decision: suspicious if the Random Forest or the campaign detector says so."""
    return (np.asarray(rf_probs) >= rf_threshold) | np.asarray(campaign_flag, dtype=bool)


# --------------------------------------------------------------------------- reasons

REASON_TEXT = {
    "n_ratings": "rated {value:.0f} products",
    "mean_rating": "average rating {value:.2f} stars",
    "std_rating": "rating spread {value:.2f}",
    "share_5star": "{value:.0%} of ratings are 5 stars",
    "share_1star": "{value:.0%} of ratings are 1 star",
    "rdma": "ratings sit far from each product's average (RDMA {value:.3f})",
    "wdma": "unusual ratings on rarely rated products (WDMA {value:.4f})",
    "mean_abs_dev": "ratings differ from product averages by {value:.2f} stars on average",
    "max_push_dev": "rated one product {value:.2f} stars above its average",
    "degsim": "rating pattern very similar to other accounts (similarity {value:.2f})",
    "length_var": "unusual number of ratings for one account",
    "active_span_days": "all ratings within {value:.0f} days",
    "median_gap_days": "usually {value:.1f} days between ratings",
    "max_ratings_one_day": "{value:.0f} ratings on a single day",
    "ratings_per_active_day": "{value:.1f} ratings per active day",
    "verified_share": "{value:.0%} verified purchases",
    "mean_helpful": "{value:.1f} helpful votes per review",
    IF_SCORE: "flagged as unusual by Isolation Forest (score {value:.2f})",
    "co_burst": "rated a product within 3 days of {value:.0f} short-lived accounts (a coordinated burst)",
}


def reason_directions(train: pd.DataFrame, columns=RF_FEATURES) -> pd.Series:
    """+1 if fakes tend to have higher values than genuine users, -1 if lower."""
    fake_med = train.loc[train["is_fake"], columns].median()
    real_med = train.loc[~train["is_fake"], columns].median()
    return np.sign(fake_med - real_med).replace(0, 1)


def explain_users(
    df: pd.DataFrame,
    genuine_reference: pd.DataFrame,
    importance: pd.Series,
    directions: pd.Series,
    top_features: int = 8,
    n_reasons: int = 3,
) -> pd.Series:
    """Top reasons per user, as plain sentences.

    Among the most important features, pick the ones where the user is most
    extreme compared with genuine users, in the direction fakes tend to go.
    """
    cols = list(importance.index[:top_features])
    ref = genuine_reference[cols]
    # Percentile of each value among genuine users, flipped so higher = more suspicious
    pct = pd.DataFrame(index=df.index)
    for col in cols:
        sorted_ref = np.sort(ref[col].to_numpy())
        p = np.searchsorted(sorted_ref, df[col].to_numpy(), side="right") / len(sorted_ref)
        pct[col] = p if directions[col] > 0 else 1 - p
    weighted = pct * importance[cols]
    reasons = []
    for idx in df.index:
        best = weighted.loc[idx].sort_values(ascending=False).index[:n_reasons]
        reasons.append("; ".join(REASON_TEXT[c].format(value=df.at[idx, c]) for c in best))
    return pd.Series(reasons, index=df.index, name="reasons")


def score_users(
    all_users: pd.DataFrame,
    rf: RandomForestClassifier,
    threshold: float,
    campaign_model,
    train: pd.DataFrame,
    oof_train_probs=None,
) -> pd.DataFrame:
    """Final verdict for every user: Random Forest or campaign detector, with reasons.

    ``all_users`` needs the RF features (with the IF score) and ``co_burst``.
    Training users get their out-of-fold probabilities when given, so their
    scores come from models that never saw them.
    """
    p = pd.Series(rf.predict_proba(all_users[RF_FEATURES])[:, 1], index=all_users.index)
    if oof_train_probs is not None:
        p.loc[train.index] = oof_train_probs
    out = all_users[["is_fake", "attack_type", "split"]].assign(p_suspicious=p)
    out[CAMPAIGN_SCORE] = campaign_scores(campaign_model, all_users)
    out["campaign_flag"] = out[CAMPAIGN_SCORE] >= campaign_model.threshold_
    out["rf_flag"] = out["p_suspicious"] >= threshold
    out["flagged"] = out["rf_flag"] | out["campaign_flag"]

    importance = feature_importance(rf)
    directions = reason_directions(train)
    genuine_ref = train[~train["is_fake"]]
    flagged = all_users.loc[out.index[out["flagged"]]]
    reasons = explain_users(flagged, genuine_ref, importance, directions)
    burst = out.loc[flagged.index, "campaign_flag"]
    burst_text = flagged["co_burst"].map(lambda v: REASON_TEXT["co_burst"].format(value=v))
    reasons = reasons.where(~burst, burst_text + "; " + reasons)
    out.loc[flagged.index, "reasons"] = reasons
    return out


# --------------------------------------------------------------------------- products


def wilson_interval(k, n, z: float = 1.96):
    """95% Wilson confidence interval for a share k / n (works well for small n)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / denom, (centre + margin) / denom


def product_reliability(
    ratings: pd.DataFrame, user_scores: pd.DataFrame, threshold: float | None = None
) -> pd.DataFrame:
    """Reliability per product from the suspicious users behind its ratings.

    ``user_scores`` has index user_id and a boolean ``flagged`` column (or
    ``p_suspicious``, compared with ``threshold``).

    The suspicious share gets a 95% confidence interval, and
    reliability = 100 x (1 - its lower end). So a small product with 2
    suspicious ratings out of 8 is not called suspicious on such thin
    evidence, while a product with 55 out of 61 clearly is.
    """
    df = ratings[["user_id", "parent_asin", "rating", "timestamp"]].copy()
    if "flagged" in user_scores.columns:
        df["flagged"] = df["user_id"].map(user_scores["flagged"]).fillna(False).astype(bool)
    else:
        df["flagged"] = df["user_id"].map(user_scores["p_suspicious"]).fillna(0) >= threshold
    df["rating_if_clean"] = df["rating"].where(~df["flagged"])
    g = df.groupby("parent_asin")
    out = pd.DataFrame(
        {
            "n_ratings": g.size(),
            "n_suspicious": g["flagged"].sum(),
            "raw_mean": g["rating"].mean(),
            "clean_mean": g["rating_if_clean"].mean(),
            "clean_n": g["rating_if_clean"].count(),
        }
    )
    out["suspicious_share"] = out["n_suspicious"] / out["n_ratings"]
    low, high = wilson_interval(out["n_suspicious"], out["n_ratings"])
    out["suspicious_low"] = low
    out["suspicious_high"] = high
    out["reliability"] = (100 * (1 - out["suspicious_low"])).round(1)
    out["rating_gap"] = out["raw_mean"] - out["clean_mean"]
    out["verdict"] = pd.cut(
        out["reliability"],
        bins=[-0.1, 49.99, 79.99, 100],
        labels=["Highly suspicious", "Some suspicious activity", "Reliable"],
    )
    return out
