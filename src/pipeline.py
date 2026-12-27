"""Download the data and rebuild every result in one go.

The notebooks explain each step with charts. This module runs the same steps
without charts, so a fresh machine (for example Google Colab on a phone) can
get every file a notebook needs:

    python -m src.pipeline              # everything, up to the SQLite database
    python -m src.pipeline --upto clean # stop after a given step

Each step is skipped when its output files already exist, so running it again
is quick. Steps, in order:

    raw        download the dataset files (about 930 MB, once)
    clean      notebook 01: clean ratings, review signals, product names
    features   notebook 02: simulated attacks and user features
    isolation  notebook 03: Isolation Forest
    detection  notebook 04: Random Forest, user scores, product reliability
    recommend  notebook 05: collaborative filtering results, item kNN model
    database   SQLite database for the demo (notebook 06)
"""

from __future__ import annotations

import argparse
import pickle
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from src import load_data as ld

MODELS_DIR = ld.PROJECT_ROOT / "models"
BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"
DOWNLOADS = {
    ld.RATINGS_FILE: f"{BASE_URL}/benchmark/5core/rating_only/Video_Games.csv.gz",
    ld.META_FILE: f"{BASE_URL}/raw/meta_categories/meta_Video_Games.jsonl.gz",
    ld.REVIEWS_FILE: f"{BASE_URL}/raw/review_categories/Video_Games.jsonl.gz",
}

STEPS = ["raw", "clean", "features", "isolation", "detection", "recommend", "database"]
OUTPUTS = {
    "raw": [ld.RATINGS_FILE],
    "clean": [ld.PROCESSED_FILE, ld.PRODUCTS_FILE],
    "features": [
        ld.PROCESSED_DIR / "ratings_with_attacks.pkl",
        ld.PROCESSED_DIR / "user_labels.csv",
        ld.PROCESSED_DIR / "user_features.pkl",
    ],
    "isolation": [MODELS_DIR / "isolation_forest.pkl"],
    "detection": [
        MODELS_DIR / "random_forest.pkl",
        MODELS_DIR / "campaign_model.pkl",
        ld.PROCESSED_DIR / "user_scores.pkl",
        ld.PROCESSED_DIR / "product_reliability.pkl",
        ld.PROCESSED_DIR / "ratings_scored.pkl",
        ld.PROCESSED_DIR / "detection_metrics.csv",
    ],
    "recommend": [
        ld.PROCESSED_DIR / "recommendation_metrics.csv",
        MODELS_DIR / "item_knn_cleaned.pkl",
    ],
    "database": [ld.DATASET_DIR / "fraud_results.db"],
}


def _done(step: str) -> bool:
    if step == "raw":
        # The two big files are needed only when their small extracts (kept in git) are missing
        reviews_ok = ld.REVIEW_SIGNALS_FILE.exists() or ld.REVIEWS_FILE.exists()
        meta_ok = ld.PRODUCT_META_EXTRACT.exists() or ld.META_FILE.exists()
        return reviews_ok and meta_ok and all(Path(p).exists() for p in OUTPUTS["raw"])
    if step == "features" and all(Path(p).exists() for p in OUTPUTS[step]):
        # older feature files lack the co_burst column used by the campaign detector
        return "co_burst" in pd.read_pickle(ld.PROCESSED_DIR / "user_features.pkl").columns
    if step == "database":
        from src import build_db

        return build_db.has_all_tables()  # rebuilds an older database without the UI tables
    return all(Path(p).exists() for p in OUTPUTS[step])


def _download(url: str, path: Path, attempts: int = 8) -> None:
    """Download to ``<name>.part`` and rename only when complete.

    A dropped connection is retried up to ``attempts`` times, carrying on from
    where it stopped, so a slow or unstable network can still finish. An
    unfinished download is never mistaken for a whole file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    print(f"Downloading {path.name} ...", flush=True)
    for attempt in range(1, attempts + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                resumed = have and response.status == 206
                with open(tmp, "ab" if resumed else "wb") as out:
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
            tmp.replace(path)
            return
        except urllib.error.HTTPError as err:
            if err.code == 416:  # nothing left to fetch: the .part file is already whole
                tmp.replace(path)
                return
            if attempt == attempts:
                raise
        except (OSError, urllib.error.URLError):
            if attempt == attempts:
                raise
        wait = min(60, 5 * attempt)
        print(f"  connection dropped, retrying in {wait} s (attempt {attempt + 1} of {attempts}) ...", flush=True)
        time.sleep(wait)


# --------------------------------------------------------------------------- steps


def step_raw() -> None:
    for path, url in DOWNLOADS.items():
        if path == ld.REVIEWS_FILE and ld.REVIEW_SIGNALS_FILE.exists():
            continue  # the small extract in git is used instead (about 800 MB saved)
        if path == ld.META_FILE and ld.PRODUCT_META_EXTRACT.exists():
            continue  # the small extract in git is used instead (about 100 MB saved)
        if not path.exists():
            _download(url, path)


def step_clean() -> None:
    ratings, _ = ld.preprocess_ratings(ld.load_ratings())
    pairs = set(zip(ratings["user_id"], ratings["parent_asin"]))
    ratings = ld.add_review_signals(ratings, ld.get_review_signals(pairs=pairs))
    products = ld.get_product_meta(asins=set(ratings["parent_asin"]))
    ld.save_processed(products, ld.PRODUCTS_FILE)
    ld.save_processed(ratings)


def step_features() -> None:
    from src import features as ft
    from src import inject_attacks as ia

    ratings = ld.load_processed()
    attacked, user_labels = ia.inject_attacks(ratings, ia.AttackConfig())
    data = ft.build_user_features(attacked).join(user_labels.set_index("user_id"))
    attacked.to_pickle(ld.PROCESSED_DIR / "ratings_with_attacks.pkl")
    user_labels.to_csv(ld.PROCESSED_DIR / "user_labels.csv", index=False)
    data.to_pickle(ld.PROCESSED_DIR / "user_features.pkl")


def step_isolation() -> None:
    from src import detect as dt

    data = pd.read_pickle(ld.PROCESSED_DIR / "user_features.pkl")
    iso = dt.fit_isolation_forest(dt.make_splits(data).train)
    MODELS_DIR.mkdir(exist_ok=True)
    with open(MODELS_DIR / "isolation_forest.pkl", "wb") as f:
        pickle.dump(iso, f)


def step_detection() -> None:
    """Same steps as notebook 04, without the charts."""
    from src import detect as dt

    data = pd.read_pickle(ld.PROCESSED_DIR / "user_features.pkl")
    splits = dt.make_splits(data)
    with open(MODELS_DIR / "isolation_forest.pkl", "rb") as f:
        iso = pickle.load(f)
    for df in (splits.train, splits.test_seen, splits.test_unseen):
        df[dt.IF_SCORE] = dt.isolation_scores(iso, df)
    X_train, y_train = splits.train[dt.RF_FEATURES], splits.train["is_fake"]

    rf, _ = dt.tune_random_forest(X_train, y_train)
    oof = dt.out_of_fold_probs(rf, X_train, y_train)
    threshold = dt.choose_threshold(y_train, oof, min_precision=0.9)
    campaign = dt.fit_campaign_model(splits.train)

    results = {}
    for name, df in {"seen attacks": splits.test_seen, "unseen attacks": splits.test_unseen}.items():
        p = rf.predict_proba(df[dt.RF_FEATURES])[:, 1]
        final = dt.combined_flags(p, threshold, dt.campaign_flags(campaign, df))
        results[name] = dt.evaluate(df["is_fake"], final, p)
        results[name + " (Random Forest only)"] = dt.evaluate(df["is_fake"], p >= threshold, p)

    all_users = pd.concat(
        [splits.train, splits.test_seen, splits.test_unseen[splits.test_unseen["is_fake"]]]
    )
    all_users = all_users[~all_users.index.duplicated()]
    user_scores = dt.score_users(all_users, rf, threshold, campaign, splits.train, oof)

    ratings = pd.read_pickle(ld.PROCESSED_DIR / "ratings_with_attacks.pkl")
    ratings = ratings.join(user_scores[["p_suspicious"]], on="user_id")
    ratings["suspicious_rating"] = ratings["user_id"].map(user_scores["flagged"]).fillna(False).astype(bool)
    products = dt.product_reliability(ratings, user_scores)
    labels = pd.read_csv(ld.PROCESSED_DIR / "user_labels.csv")
    products["attacked"] = products.index.isin(set(labels.loc[labels["is_fake"], "target_asin"]))

    with open(MODELS_DIR / "random_forest.pkl", "wb") as f:
        pickle.dump({"model": rf, "threshold": threshold, "features": dt.RF_FEATURES}, f)
    with open(MODELS_DIR / "campaign_model.pkl", "wb") as f:
        pickle.dump(campaign, f)
    user_scores.to_pickle(ld.PROCESSED_DIR / "user_scores.pkl")
    products.to_pickle(ld.PROCESSED_DIR / "product_reliability.pkl")
    ratings.to_pickle(ld.PROCESSED_DIR / "ratings_scored.pkl")
    pd.DataFrame(results).T.to_csv(ld.PROCESSED_DIR / "detection_metrics.csv")


def step_recommend() -> None:
    from src import recommend as rc

    ratings = pd.read_pickle(ld.PROCESSED_DIR / "ratings_scored.pkl")
    reliability = pd.read_pickle(ld.PROCESSED_DIR / "product_reliability.pkl")
    targets = reliability.index[reliability["attacked"]]
    results, fitted = rc.run_experiment(ratings, targets, n_users=20_000, verbose=False)
    results["scenario"] = results["scenario"].map(rc.SCENARIO_LABELS)
    results.to_csv(ld.PROCESSED_DIR / "recommendation_metrics.csv", index=False)
    with open(MODELS_DIR / "item_knn_cleaned.pkl", "wb") as f:
        pickle.dump({"model": fitted[("item_knn", "cleaned")], "index": fitted["index"]}, f)


def step_database() -> None:
    from src import build_db

    build_db.build_database()


RUNNERS = {
    "raw": step_raw,
    "clean": step_clean,
    "features": step_features,
    "isolation": step_isolation,
    "detection": step_detection,
    "recommend": step_recommend,
    "database": step_database,
}


def ensure(upto: str = "database") -> None:
    """Run every step up to ``upto`` whose outputs are missing."""
    if upto not in STEPS:
        raise ValueError(f"upto must be one of {STEPS}")
    ld.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    rebuilt = False  # once a step runs, every later step runs too, so results stay consistent
    for step in STEPS[: STEPS.index(upto) + 1]:
        if not rebuilt and _done(step):
            print(f"{step:10s} already done")
            continue
        rebuilt = True
        start = time.time()
        print(f"{step:10s} running ...", flush=True)
        RUNNERS[step]()
        print(f"{step:10s} done in {time.time() - start:.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the data and build every result.")
    parser.add_argument("--upto", default="database", choices=STEPS)
    ensure(parser.parse_args().upto)


if __name__ == "__main__":
    main()
