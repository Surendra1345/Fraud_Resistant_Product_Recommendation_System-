"""Load and preprocess the Amazon Reviews 2023 Video Games data.

Only rating behaviour and product metadata are used. Review text is never
read, because the project uses no NLP.

Expected files in ``dataset/`` (see README, "Dataset"):

- ``Video_Games.csv.gz``            5-core ratings: user_id, parent_asin, rating, timestamp
- ``Video_Games.train.csv.gz`` etc. 5-core timestamp split (optional)
- ``Video_Games.jsonl.gz``          full reviews, used only for helpful_vote and verified_purchase (optional)
- ``meta_Video_Games.jsonl.gz``     product metadata, used for display names and price (optional)

Run from the project root:

    python -m src.load_data                 # ratings only
    python -m src.load_data --reviews --meta
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Set FRAUD_DATASET_DIR to keep the data somewhere other than ./dataset
DATASET_DIR = Path(os.environ.get("FRAUD_DATASET_DIR", PROJECT_ROOT / "dataset"))
PROCESSED_DIR = DATASET_DIR / "processed"

RATINGS_FILE = DATASET_DIR / "Video_Games.csv.gz"
SPLIT_FILES = {
    split: DATASET_DIR / f"Video_Games.{split}.csv.gz" for split in ("train", "valid", "test")
}
REVIEWS_FILE = DATASET_DIR / "Video_Games.jsonl.gz"
META_FILE = DATASET_DIR / "meta_Video_Games.jsonl.gz"
REVIEW_SIGNALS_FILE = DATASET_DIR / "review_signals.csv.gz"
PRODUCT_META_EXTRACT = DATASET_DIR / "product_meta.csv.gz"   # small extract of META_FILE, kept in git
PROCESSED_FILE = PROCESSED_DIR / "ratings_clean.pkl"
PRODUCTS_FILE = PROCESSED_DIR / "products.pkl"

RATING_COLUMNS = ["user_id", "parent_asin", "rating", "timestamp"]
META_COLUMNS = [
    "parent_asin",
    "title",
    "main_category",
    "store",
    "price",
    "average_rating",
    "rating_number",
]


def _require(path: Path) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} was not found. Download it first: see the 'Dataset' section of the README."
        )


def _read_jsonl_gz(path: Path):
    """Yield one dict per line of a gzipped JSON Lines file."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_ratings(path: Path = RATINGS_FILE) -> pd.DataFrame:
    """Load the 5-core ratings file and add a UTC datetime column."""
    _require(path)
    df = pd.read_csv(
        path,
        usecols=lambda c: c in RATING_COLUMNS,
        dtype={"user_id": str, "parent_asin": str, "rating": "float64", "timestamp": "int64"},
    )
    missing = set(RATING_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    df = df[RATING_COLUMNS].copy()
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def load_split(split: str) -> pd.DataFrame:
    """Load one part of the official timestamp split: 'train', 'valid' or 'test'."""
    if split not in SPLIT_FILES:
        raise ValueError(f"split must be one of {list(SPLIT_FILES)}")
    return load_ratings(SPLIT_FILES[split])


def preprocess_ratings(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the ratings and return (clean_df, report).

    Steps: drop rows with missing values, keep ratings between 1 and 5, and keep
    only the latest rating when a user rated the same product more than once.
    """
    report = {"rows_in": len(df)}

    df = df.dropna(subset=RATING_COLUMNS)
    report["dropped_missing"] = report["rows_in"] - len(df)

    before = len(df)
    df = df[df["rating"].between(1, 5)]
    report["dropped_bad_rating"] = before - len(df)

    before = len(df)
    df = df.sort_values("timestamp").drop_duplicates(["user_id", "parent_asin"], keep="last")
    report["dropped_duplicates"] = before - len(df)

    df = df.reset_index(drop=True)
    report["rows_out"] = len(df)
    return df, report


def load_review_signals(
    path: Path = REVIEWS_FILE, pairs: set[tuple[str, str]] | None = None
) -> pd.DataFrame:
    """Read helpful_vote and verified_purchase from the full review file.

    The review text and title are skipped on purpose (no NLP). When ``pairs`` is
    given, only those (user_id, parent_asin) pairs are kept, which keeps memory low.
    """
    _require(path)
    rows = []
    for rec in _read_jsonl_gz(path):
        key = (rec.get("user_id"), rec.get("parent_asin"))
        if pairs is not None and key not in pairs:
            continue
        rows.append(
            {
                "user_id": key[0],
                "parent_asin": key[1],
                "helpful_vote": rec.get("helpful_vote", rec.get("helpful_votes", 0)),
                "verified_purchase": rec.get("verified_purchase"),
                "review_timestamp": rec.get("timestamp", rec.get("sort_timestamp")),
            }
        )
    signals = pd.DataFrame(
        rows,
        columns=["user_id", "parent_asin", "helpful_vote", "verified_purchase", "review_timestamp"],
    )
    signals = signals.sort_values("review_timestamp").drop_duplicates(
        ["user_id", "parent_asin"], keep="last"
    )
    return signals.drop(columns="review_timestamp").reset_index(drop=True)


def get_review_signals(pairs: set[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Return review signals, using the small cached file when it exists.

    The full review file is large (about 800 MB), so the first run extracts the
    two numeric fields once into ``review_signals.csv.gz`` and later runs read that.
    """
    if REVIEW_SIGNALS_FILE.exists():
        signals = pd.read_csv(
            REVIEW_SIGNALS_FILE,
            dtype={"user_id": str, "parent_asin": str, "helpful_vote": "int64", "verified_purchase": bool},
        )
        if pairs is not None:
            keys = pd.Series(list(zip(signals["user_id"], signals["parent_asin"])))
            signals = signals[keys.isin(pairs).to_numpy()].reset_index(drop=True)
        return signals
    signals = load_review_signals(pairs=pairs)
    REVIEW_SIGNALS_FILE.parent.mkdir(parents=True, exist_ok=True)
    # write to a temporary file first, so an interrupted run never leaves a half file
    tmp = REVIEW_SIGNALS_FILE.with_name(REVIEW_SIGNALS_FILE.name + ".part")
    signals.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(REVIEW_SIGNALS_FILE)
    return signals


def add_review_signals(ratings: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    """Join helpful_vote and verified_purchase onto the ratings.

    Ratings with no matching review get helpful_vote 0, verified_purchase False,
    and has_review_signals False, so they can be counted in the analysis.
    """
    merged = ratings.merge(signals, on=["user_id", "parent_asin"], how="left", indicator=True)
    merged["has_review_signals"] = merged["_merge"] == "both"
    merged = merged.drop(columns="_merge")
    merged["helpful_vote"] = merged["helpful_vote"].fillna(0).astype("int64")
    merged["verified_purchase"] = merged["verified_purchase"].fillna(False).astype(bool)
    return merged


def load_product_meta(path: Path = META_FILE, asins: set[str] | None = None) -> pd.DataFrame:
    """Read product metadata. The title is kept only to show product names."""
    _require(path)
    rows = []
    for rec in _read_jsonl_gz(path):
        if asins is not None and rec.get("parent_asin") not in asins:
            continue
        rows.append({col: rec.get(col) for col in META_COLUMNS})
    meta = pd.DataFrame(rows, columns=META_COLUMNS)
    meta["price"] = pd.to_numeric(meta["price"], errors="coerce")
    return meta.drop_duplicates("parent_asin").reset_index(drop=True)


def get_product_meta(asins: set[str] | None = None) -> pd.DataFrame:
    """Return product metadata, using the small extract in git when it exists.

    The full metadata file is about 100 MB, so the repo carries
    ``product_meta.csv.gz`` (the same columns, for the products in the dataset).
    Without it, the full file is read and the extract is written for next time.
    """
    if PRODUCT_META_EXTRACT.exists():
        meta = pd.read_csv(PRODUCT_META_EXTRACT, dtype={"parent_asin": str, "title": str, "main_category": str, "store": str})
        meta["title"] = meta["title"].fillna("")  # CSV reads an empty title back as missing
        if asins is not None:
            meta = meta[meta["parent_asin"].isin(asins)]
        return meta.reset_index(drop=True)
    meta = load_product_meta(asins=asins)
    tmp = PRODUCT_META_EXTRACT.with_name(PRODUCT_META_EXTRACT.name + ".part")
    meta.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(PRODUCT_META_EXTRACT)
    return meta


def summarize(df: pd.DataFrame) -> dict:
    """Basic size and shape of a ratings table."""
    n_users = df["user_id"].nunique()
    n_products = df["parent_asin"].nunique()
    n_ratings = len(df)
    return {
        "ratings": n_ratings,
        "users": n_users,
        "products": n_products,
        "first_rating": df["datetime"].min(),
        "last_rating": df["datetime"].max(),
        "mean_rating": round(float(df["rating"].mean()), 3),
        "ratings_per_user_median": float(df.groupby("user_id").size().median()),
        "ratings_per_product_median": float(df.groupby("parent_asin").size().median()),
        "matrix_density": n_ratings / (n_users * n_products) if n_users and n_products else 0.0,
    }


def save_processed(df: pd.DataFrame, path: Path = PROCESSED_FILE) -> Path:
    """Save as a pickle, via a temporary file so a half-written file is never left."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    df.to_pickle(tmp, compression=None)
    tmp.replace(path)
    return path


def load_processed(path: Path = PROCESSED_FILE) -> pd.DataFrame:
    _require(path)
    return pd.read_pickle(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load and clean the Video Games ratings.")
    parser.add_argument("--reviews", action="store_true", help="add helpful_vote and verified_purchase")
    parser.add_argument("--meta", action="store_true", help="also save product metadata")
    args = parser.parse_args()

    ratings, report = preprocess_ratings(load_ratings())
    print("Cleaning:", report)

    if args.reviews:
        pairs = set(zip(ratings["user_id"], ratings["parent_asin"]))
        ratings = add_review_signals(ratings, get_review_signals(pairs=pairs))
        print("Ratings with review signals:", int(ratings["has_review_signals"].sum()))

    if args.meta:
        products = get_product_meta(asins=set(ratings["parent_asin"]))
        save_processed(products, PRODUCTS_FILE)
        print(f"Saved {len(products)} products to {PRODUCTS_FILE}")

    for key, value in summarize(ratings).items():
        print(f"{key}: {value}")
    print("Saved clean ratings to", save_processed(ratings))


if __name__ == "__main__":
    main()
