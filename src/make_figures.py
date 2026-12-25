"""Save the report's charts to docs/figures/ (run after python -m src.pipeline).

    python -m src.make_figures
"""

from __future__ import annotations

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import detect as dt
from src import load_data as ld

FIG_DIR = ld.PROJECT_ROOT / "docs" / "figures"
MODELS_DIR = ld.PROJECT_ROOT / "models"
SCENARIO_ORDER = [
    "No attack (genuine ratings only)",
    "Attacked (raw ratings)",
    "Attacked, then cleaned by our detector",
]


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)
    print("Saved", FIG_DIR / name)


def target_ratings() -> None:
    clean = ld.load_processed()
    attacked = pd.read_pickle(ld.PROCESSED_DIR / "ratings_with_attacks.pkl")
    labels = pd.read_csv(ld.PROCESSED_DIR / "user_labels.csv")
    targets = set(labels.loc[labels["is_fake"], "target_asin"])
    before = clean[clean["parent_asin"].isin(targets)].groupby("parent_asin")["rating"].mean()
    after = attacked[attacked["parent_asin"].isin(targets)].groupby("parent_asin")["rating"].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(before, bins=20, binrange=(1, 5), color="grey", label="before attack", ax=ax)
    sns.histplot(after, bins=20, binrange=(1, 5), color="crimson", label="after attack", ax=ax)
    ax.set(title="Average rating of the 50 target products", xlabel="Average stars", ylabel="Products")
    ax.legend()
    _save(fig, "target_ratings.png")


def feature_importance() -> None:
    with open(MODELS_DIR / "random_forest.pkl", "rb") as f:
        saved = pickle.load(f)
    imp = dt.feature_importance(saved["model"], saved["features"]).head(10)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(x=imp.values, y=imp.index, color="steelblue", ax=ax)
    ax.set(title="Random Forest: 10 most important features", xlabel="Importance", ylabel="")
    _save(fig, "feature_importance.png")


def recall_by_attack() -> None:
    data = pd.read_pickle(ld.PROCESSED_DIR / "user_features.pkl")
    splits = dt.make_splits(data)
    with open(MODELS_DIR / "isolation_forest.pkl", "rb") as f:
        iso = pickle.load(f)
    with open(MODELS_DIR / "random_forest.pkl", "rb") as f:
        saved = pickle.load(f)
    rows = []
    for name, df in {"seen": splits.test_seen, "unseen": splits.test_unseen}.items():
        df = df.assign(**{dt.IF_SCORE: dt.isolation_scores(iso, df)})
        flags = pd.Series(
            saved["model"].predict_proba(df[saved["features"]])[:, 1] >= saved["threshold"],
            index=df.index,
        )
        rows.append(dt.recall_by_attack(df, flags))
    recall = pd.concat(rows).groupby(level=0).first().reindex(["random", "average", "bandwagon", "burst"])
    fig, ax = plt.subplots(figsize=(6, 4))
    colours = ["steelblue", "steelblue", "darkorange", "darkorange"]
    ax.bar(recall.index, recall.values * 100, color=colours)
    for i, v in enumerate(recall.values * 100):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center")
    ax.set(title="Fake accounts caught, by attack type", ylabel="Recall (%)", ylim=(0, 125))
    ax.text(0.5, 114, "seen in training", ha="center", color="steelblue")
    ax.text(2.5, 114, "never seen in training", ha="center", color="darkorange")
    _save(fig, "recall_by_attack.png")


def verdicts() -> None:
    rel = pd.read_pickle(ld.PROCESSED_DIR / "product_reliability.pkl")
    table = rel.groupby("attacked")["verdict"].value_counts().unstack(0).fillna(0)
    table.columns = ["genuine products", "boosted products"]
    share = table / table.sum() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    share.T.plot.barh(stacked=True, ax=ax, color=["crimson", "orange", "seagreen"])
    ax.set(title="Product verdicts", xlabel="% of products", ylabel="")
    ax.legend(title="", bbox_to_anchor=(1, 1))
    _save(fig, "verdicts.png")


def boosted_exposure() -> None:
    rec = pd.read_csv(ld.PROCESSED_DIR / "recommendation_metrics.csv")
    rec = rec[rec["model"].isin(["User-based kNN", "Item-based kNN"])]
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(
        data=rec, x="model", y="boosted_slots_per_1000_lists", hue="scenario",
        hue_order=SCENARIO_ORDER, palette=["grey", "crimson", "seagreen"], ax=ax,
    )
    ax.set(title="Boosted products in real users' top-10 lists", xlabel="",
           ylabel="Slots per 1,000 lists")
    ax.legend(title="")
    _save(fig, "boosted_exposure.png")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    target_ratings()
    feature_importance()
    recall_by_attack()
    verdicts()
    boosted_exposure()


if __name__ == "__main__":
    main()
