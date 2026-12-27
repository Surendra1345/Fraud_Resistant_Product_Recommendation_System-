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
    """Share of fake accounts caught, Random Forest alone vs with the campaign detector."""
    data = pd.read_pickle(ld.PROCESSED_DIR / "user_features.pkl")
    splits = dt.make_splits(data)
    with open(MODELS_DIR / "isolation_forest.pkl", "rb") as f:
        iso = pickle.load(f)
    with open(MODELS_DIR / "random_forest.pkl", "rb") as f:
        saved = pickle.load(f)
    with open(MODELS_DIR / "campaign_model.pkl", "rb") as f:
        campaign = pickle.load(f)
    rf_only, final = [], []
    for df in (splits.test_seen, splits.test_unseen):
        df = df.assign(**{dt.IF_SCORE: dt.isolation_scores(iso, df)})
        p = saved["model"].predict_proba(df[saved["features"]])[:, 1]
        rf_only.append(dt.recall_by_attack(df, pd.Series(p >= saved["threshold"], index=df.index)))
        both = dt.combined_flags(p, saved["threshold"], dt.campaign_flags(campaign, df))
        final.append(dt.recall_by_attack(df, pd.Series(both, index=df.index)))
    order = ["random", "average", "bandwagon", "burst"]
    table = pd.DataFrame({
        "Random Forest only": pd.concat(rf_only).groupby(level=0).first().reindex(order),
        "With campaign detector (final)": pd.concat(final).groupby(level=0).first().reindex(order),
    }) * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    table.plot.bar(ax=ax, color=["#9AA6B6", "#0072B2"], rot=0, width=0.75)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f%%", fontsize=9, padding=2)
    ax.set(title="Fake accounts caught, by attack type", ylabel="Recall (%)", xlabel="", ylim=(0, 118))
    ax.axvline(1.5, color="#5A6676", linestyle=":", linewidth=1)
    ax.text(0.5, 110, "seen in training", ha="center", color="#5A6676", fontsize=9)
    ax.text(2.5, 110, "never seen in training", ha="center", color="#5A6676", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9, frameon=False)
    _save(fig, "recall_by_attack.png")
    print(table.round(1))


def verdicts() -> None:
    """Verdicts for boosted and genuine products, in the website's colour-blind-safe colours."""
    rel = pd.read_pickle(ld.PROCESSED_DIR / "product_reliability.pkl")
    order = ["Highly suspicious", "Some suspicious activity", "Reliable"]
    counts = rel.groupby("attacked")["verdict"].value_counts().unstack(0).reindex(order).fillna(0).astype(int)
    counts.columns = ["genuine products", "boosted products"]
    counts = counts[["boosted products", "genuine products"]]
    share = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(9, 3.2))
    share.T.plot.barh(stacked=True, ax=ax, color=["#D55E00", "#E69F00", "#0072B2"], width=0.6)
    for y, (label, row) in enumerate(counts.T.iterrows()):
        left, small = 0.0, []
        for verdict in order:
            n, width = row[verdict], share.loc[verdict, label]
            if n and width > 8:
                ax.text(left + width / 2, y, f"{n:,}", va="center", ha="center",
                        color="white", fontsize=10, fontweight="bold")
            elif n:
                small.append(f"{n:,} {verdict.lower().replace(' activity', '')}")
            left += width
        if small:
            ax.text(101.5, y, " + ".join(small), va="center", ha="left", fontsize=9, color="#1F2937")
    ax.invert_yaxis()
    ax.set(title="Product verdicts", xlabel="% of products", ylabel="", xlim=(0, 100))
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False, fontsize=9)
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
