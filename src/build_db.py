"""Store the results in one SQLite database for the demo.

SQLite is built into Python (``sqlite3``), so nothing extra is installed.
The database is ``dataset/fraud_results.db`` and holds:

    products             one row per product: name, reliability, verdict,
                         raw and cleaned average rating
    suspicious_users     users either model flagged, with their reasons
    product_reasons      for each product, the most common reasons among the
                         flagged users who rated it
    similar_products     up to 50 similar products per product (item kNN
                         trained on the cleaned ratings)
    detection_metrics    precision, recall, F1 and ROC-AUC from notebook 04
    recommendation_metrics  results from notebook 05
    product_signals      per-product signals for the website's detection breakdown
    typical_signals      what those signals look like for a typical Reliable product
    account_map          three behaviour features per account, for the UI's
                         3D chart (active span, gap between ratings, largest
                         push above a product's average) and whether it was flagged
    product_ratings      who rated what, and whether that rating was flagged

Run from the project root after notebooks 01 to 05 (or ``python -m src.pipeline``):

    python -m src.build_db
"""

from __future__ import annotations

import pickle
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src import load_data as ld
from src.detect import REASON_TEXT

DB_FILE = ld.DATASET_DIR / "fraud_results.db"
MODELS_DIR = ld.PROJECT_ROOT / "models"


def _products_table() -> pd.DataFrame:
    reliability = pd.read_pickle(ld.PROCESSED_DIR / "product_reliability.pkl")
    meta = pd.read_pickle(ld.PRODUCTS_FILE).set_index("parent_asin")
    out = reliability.join(meta[["title", "store", "price"]], how="left")
    out["verdict"] = out["verdict"].astype(str)
    out["title"] = out["title"].fillna("(no name in metadata)")
    out = out.reset_index().rename(columns={"index": "parent_asin"})
    cols = [
        "parent_asin", "title", "store", "price", "n_ratings", "n_suspicious",
        "suspicious_share", "suspicious_low", "suspicious_high", "reliability", "verdict",
        "raw_mean", "clean_mean", "clean_n", "rating_gap", "attacked",
    ]
    return out[cols]


SIGNAL_INFO = {
    "median_rater_days": "Typical rater's account age (days active)",
    "short_share": "Raters active for under a week",
    "max_burst": "Biggest burst of short-lived accounts in 3 days",
    "five_star_share": "Ratings that are 5 stars",
}


def _product_signals_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-product signals for the website's detection breakdown, plus typical values."""
    from src.features import SHORT_LIVED_DAYS, rating_bursts

    ratings = pd.read_pickle(ld.PROCESSED_DIR / "ratings_scored.pkl")
    features = pd.read_pickle(ld.PROCESSED_DIR / "user_features.pkl")
    scores = pd.read_pickle(ld.PROCESSED_DIR / "user_scores.pkl")
    span = features["active_span_days"]
    bursts = rating_bursts(ratings, span)

    df = ratings[["user_id", "parent_asin", "rating"]].copy()
    df["span"] = df["user_id"].map(span)
    df["short"] = df["span"] < SHORT_LIVED_DAYS
    df["five"] = df["rating"] == 5
    for col in ("flagged", "rf_flag", "campaign_flag", "p_suspicious"):
        df[col] = df["user_id"].map(scores[col]) if col in scores.columns else np.nan
    g = df.groupby("parent_asin")
    flagged = df[df["flagged"].fillna(False).astype(bool)].groupby("parent_asin")
    out = pd.DataFrame({
        "median_rater_days": g["span"].median(),
        "short_share": g["short"].mean(),
        "five_star_share": g["five"].mean(),
        "max_burst": bursts.groupby("parent_asin")["burst_short"].max(),
        "flagged_by_rf": flagged["rf_flag"].sum(),
        "flagged_by_burst": flagged["campaign_flag"].sum(),
        "mean_score_flagged": df[df["rf_flag"].fillna(False).astype(bool)].groupby("parent_asin")["p_suspicious"].mean(),
    })
    out[["flagged_by_rf", "flagged_by_burst"]] = out[["flagged_by_rf", "flagged_by_burst"]].fillna(0).astype(int)

    reliability = pd.read_pickle(ld.PROCESSED_DIR / "product_reliability.pkl")
    reference = out.loc[reliability.index[reliability["verdict"] == "Reliable"]]
    typical = pd.DataFrame({
        "signal": list(SIGNAL_INFO),
        "label": list(SIGNAL_INFO.values()),
        "typical": [reference[c].median() for c in SIGNAL_INFO],
        "low": [reference[c].quantile(0.05) for c in SIGNAL_INFO],
        "high": [reference[c].quantile(0.95) for c in SIGNAL_INFO],
    })
    return out.reset_index().rename(columns={"index": "parent_asin"}), typical


def _suspicious_users_table() -> pd.DataFrame:
    scores = pd.read_pickle(ld.PROCESSED_DIR / "user_scores.pkl")
    flagged = scores[scores["flagged"]].reset_index().rename(columns={"index": "user_id"})
    return flagged[["user_id", "p_suspicious", "reasons", "is_fake", "attack_type"]]


# Short labels for the warning signs, used when summing them up per product
SIGN_LABELS = {
    "n_ratings": "unusual number of ratings",
    "mean_rating": "unusual average rating",
    "std_rating": "unusual rating spread",
    "share_5star": "almost only 5-star ratings",
    "share_1star": "many 1-star ratings",
    "rdma": "ratings far from product averages",
    "wdma": "unusual ratings on rarely rated products",
    "mean_abs_dev": "ratings far from product averages",
    "max_push_dev": "pushed one product far above its average",
    "degsim": "rating pattern copies other accounts",
    "length_var": "unusual number of ratings",
    "active_span_days": "account active for only a short time",
    "median_gap_days": "ratings given in quick succession",
    "max_ratings_one_day": "many ratings on a single day",
    "ratings_per_active_day": "many ratings per active day",
    "verified_share": "few verified purchases",
    "mean_helpful": "few helpful votes",
    "if_score": "unusual behaviour overall (Isolation Forest)",
    "co_burst": "part of a coordinated burst of new accounts",
}
_SIGN_PATTERNS = [
    (re.compile("^" + re.sub(r"\\\{value[^}]*\\\}", ".*", re.escape(text)) + "$"), key)
    for key, text in REASON_TEXT.items()
]


def reason_to_sign(reason: str) -> str:
    """Turn one user reason sentence into its short warning-sign label."""
    for pattern, key in _SIGN_PATTERNS:
        if pattern.match(reason):
            return SIGN_LABELS.get(key, reason)
    return reason


def _product_reasons_table(users: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Most common warning signs among the flagged users behind each product."""
    ratings = pd.read_pickle(ld.PROCESSED_DIR / "ratings_scored.pkl")
    sus = ratings.loc[ratings["suspicious_rating"], ["user_id", "parent_asin"]]
    sus = sus.merge(users[["user_id", "reasons"]], on="user_id")
    sus["reason"] = sus["reasons"].str.split("; ")
    sus = sus.explode("reason")
    sus["reason"] = sus["reason"].map(reason_to_sign)
    sus = sus.drop_duplicates(["parent_asin", "user_id", "reason"])
    counts = sus.groupby(["parent_asin", "reason"]).size().rename("n_users").reset_index()
    counts = counts.sort_values(["parent_asin", "n_users"], ascending=[True, False])
    counts["rank"] = counts.groupby("parent_asin").cumcount() + 1
    return counts[counts["rank"] <= top]


def _similar_products_table() -> pd.DataFrame:
    with open(MODELS_DIR / "item_knn_cleaned.pkl", "rb") as f:
        saved = pickle.load(f)
    sim = saved["model"].sim_.tocoo()
    items = saved["index"].items
    df = pd.DataFrame(
        {
            "parent_asin": items[sim.row],
            "similar_asin": items[sim.col],
            "similarity": sim.data.astype(float),
        }
    )
    df = df.sort_values(["parent_asin", "similarity"], ascending=[True, False])
    df["rank"] = df.groupby("parent_asin").cumcount() + 1
    return df


def _account_map_table() -> pd.DataFrame:
    features = pd.read_pickle(ld.PROCESSED_DIR / "user_features.pkl")
    scores = pd.read_pickle(ld.PROCESSED_DIR / "user_scores.pkl")
    cols = ["active_span_days", "median_gap_days", "max_push_dev"]
    out = features[cols].join(scores[["p_suspicious", "flagged"]], how="inner")
    return out.reset_index().rename(columns={"index": "user_id"})


def _product_ratings_table() -> pd.DataFrame:
    ratings = pd.read_pickle(ld.PROCESSED_DIR / "ratings_scored.pkl")
    return ratings[["user_id", "parent_asin", "rating", "suspicious_rating"]].rename(
        columns={"suspicious_rating": "suspicious"}
    )


def build_database(path: Path = DB_FILE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    users = _suspicious_users_table()
    tables = {
        "products": _products_table(),
        "suspicious_users": users,
        "product_reasons": _product_reasons_table(users),
        "similar_products": _similar_products_table(),
        "detection_metrics": pd.read_csv(ld.PROCESSED_DIR / "detection_metrics.csv")
        .rename(columns={"Unnamed: 0": "test_set"}),
        "recommendation_metrics": pd.read_csv(ld.PROCESSED_DIR / "recommendation_metrics.csv"),
        "account_map": _account_map_table(),
        "product_ratings": _product_ratings_table(),
    }
    signals, typical = _product_signals_table()
    tables["product_signals"] = signals
    tables["typical_signals"] = typical
    with sqlite3.connect(path) as conn:
        for name, df in tables.items():
            df.to_sql(name, conn, index=False)
        conn.executescript(
            """
            CREATE UNIQUE INDEX idx_products_asin ON products(parent_asin);
            CREATE INDEX idx_products_title ON products(title);
            CREATE INDEX idx_reasons_asin ON product_reasons(parent_asin);
            CREATE INDEX idx_similar_asin ON similar_products(parent_asin);
            CREATE UNIQUE INDEX idx_account_user ON account_map(user_id);
            CREATE INDEX idx_ratings_asin ON product_ratings(parent_asin);
            CREATE UNIQUE INDEX idx_signals_asin ON product_signals(parent_asin);
            """
        )
    for name, df in tables.items():
        print(f"{name:24s} {len(df):>9,} rows")
    print("Saved", path)
    return path


# --------------------------------------------------------------------------- queries


REQUIRED_TABLES = {
    "products", "product_reasons", "similar_products", "account_map", "product_ratings",
    "product_signals", "typical_signals",
}


def has_all_tables(path: Path = DB_FILE) -> bool:
    """True when the database exists and holds every table the demo and UI use."""
    if not Path(path).exists():
        return False
    with sqlite3.connect(path) as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return REQUIRED_TABLES <= names


def connect(path: Path = DB_FILE) -> sqlite3.Connection:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run python -m src.build_db first.")
    return sqlite3.connect(path)


def search_products(conn: sqlite3.Connection, text: str, limit: int = 10) -> pd.DataFrame:
    """Products whose name contains every word in ``text``, most rated first.

    A product id (ASIN) also works.
    """
    words = [w for w in text.strip().split() if w]
    if not words:
        return pd.DataFrame()
    where = " AND ".join(["title LIKE ?"] * len(words))
    params = [f"%{w}%" for w in words]
    sql = f"""
        SELECT parent_asin, title, verdict, reliability, n_ratings, raw_mean, clean_mean
        FROM products
        WHERE parent_asin = ? OR ({where})
        ORDER BY n_ratings DESC
        LIMIT ?
    """
    return pd.read_sql_query(sql, conn, params=[text.strip(), *params, limit])


ASIN_IN_LINK = re.compile(r"/(?:dp|gp/product|product-reviews)/([A-Z0-9]{10})")


def find_products(conn: sqlite3.Connection, query: str, limit: int = 10) -> pd.DataFrame:
    """Search by product name, product id, or a pasted Amazon product link.

    A link works only when that product is in the dataset; nothing is fetched
    from the internet.
    """
    match = ASIN_IN_LINK.search(query)
    return search_products(conn, match.group(1) if match else query, limit=limit)


def product_report(conn: sqlite3.Connection, asin: str) -> dict:
    """Verdict, ratings before and after cleaning, and why, in plain sentences."""
    row = pd.read_sql_query("SELECT * FROM products WHERE parent_asin = ?", conn, params=[asin])
    if row.empty:
        raise KeyError(f"{asin} is not in the database")
    signs = pd.read_sql_query(
        "SELECT reason, n_users FROM product_reasons WHERE parent_asin = ? ORDER BY rank",
        conn,
        params=[asin],
    )
    report = row.iloc[0].to_dict()
    why = []
    if report["n_suspicious"] == 0:
        why.append("None of its ratings come from accounts flagged as suspicious.")
    else:
        why.append(
            f"{report['n_suspicious']} of its {report['n_ratings']} ratings "
            f"({report['suspicious_share']:.0%}) come from accounts flagged as suspicious."
        )
        if "suspicious_low" in report and pd.notna(report.get("suspicious_low")):
            why.append(
                f"With 95% confidence, between {report['suspicious_low']:.0%} and "
                f"{report['suspicious_high']:.0%} of its ratings are suspicious; the score uses the lower end."
            )
        if pd.notna(report["clean_mean"]) and abs(report["rating_gap"]) >= 0.05:
            direction = "falls" if report["rating_gap"] > 0 else "rises"
            why.append(
                f"Without those ratings, its average {direction} from "
                f"{report['raw_mean']:.2f} to {report['clean_mean']:.2f} stars."
            )
        if not signs.empty:
            listed = "; ".join(f"{r.reason} ({r.n_users} accounts)" for r in signs.itertuples())
            why.append(f"Most common warning signs among those accounts: {listed}.")
    report["why"] = why
    report["warning_signs"] = signs
    return report


def safer_picks(
    conn: sqlite3.Connection,
    asin: str,
    n: int = 5,
    min_reliability: float = 80.0,
    min_ratings: int = 5,
    min_clean_rating: float = 3.5,
) -> pd.DataFrame:
    """Similar products that are Reliable and well rated (same rules as notebook 05)."""
    sql = """
        SELECT p.parent_asin, p.title, s.similarity, p.reliability, p.verdict,
               p.clean_mean, p.clean_n
        FROM similar_products s
        JOIN products p ON p.parent_asin = s.similar_asin
        WHERE s.parent_asin = ?
          AND p.reliability >= ? AND p.clean_n >= ? AND p.clean_mean >= ?
        ORDER BY s.similarity DESC
        LIMIT ?
    """
    return pd.read_sql_query(
        sql, conn, params=[asin, min_reliability, min_ratings, min_clean_rating, n]
    )


if __name__ == "__main__":
    build_database()
