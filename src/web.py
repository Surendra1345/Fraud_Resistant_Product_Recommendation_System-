"""TrustLens website: a local site for checking products, using only Python's standard library.

    python -m src.web              # opens http://localhost:8000
    python -m src.web --port 8080 --no-browser

The server is Python's built-in ``http.server`` (no Flask or other framework).
It serves the page in ``src/web_static/`` and a small JSON API that reads the
SQLite database built by ``python -m src.pipeline``:

    GET /api/search?q=...      products matching a name or a pasted Amazon link
    GET /api/product/<id>      verdict, reasons, safer picks and the raters' positions
    GET /api/accounts          a sample of all accounts for the 3D map
    GET /api/examples          example products for the chips under the search box
    GET /api/summary           headline numbers for the "How it works" section

Only products in the Amazon Reviews 2023 Video Games dataset can be checked.
Nothing is fetched from Amazon or any other site.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import threading
from contextlib import closing
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd

from src import build_db as db

STATIC_DIR = Path(__file__).resolve().parent / "web_static"
EXAMPLE_QUERIES = [
    ("Havit RGB Mechanical", "B07P1Y3TKB"),
    ("Super Console X Cube", "B09PRCZRJZ"),
    ("Minecraft", "minecraft"),
    ("Esimen Head Strap", "B08HJY2MH3"),
]


# Products are compared with Reliable products of about the same size (number of ratings).
SIZE_BANDS = [(1, 10), (10, 30), (30, 100), (100, 300), (300, 10**9)]

# Words that say little about what a product is, ignored when spotting near-duplicates.
_FILLER = {
    "for", "and", "the", "with", "compatible", "edition", "pack", "set", "new", "black", "white",
    "version", "game", "games", "video", "accessories", "accessory", "nintendo", "playstation",
    "xbox", "switch", "one", "pc", "ps4", "ps5", "series", "standard", "of", "to", "in", "by",
}


def _title_words(title: str) -> set:
    words = re.findall(r"[a-z0-9]+", str(title or "").lower())
    return {w for w in words[:14] if len(w) > 2 and w not in _FILLER}


def near_duplicate(title_a: str, store_a: str, title_b: str, store_b: str) -> bool:
    """True when two listings look like the same item: a pick like that tells a shopper nothing new."""
    a, b = _title_words(title_a), _title_words(title_b)
    if not a or not b:
        return False
    overlap = len(a & b) / len(a | b)
    same_store = bool(store_a) and str(store_a).strip().lower() == str(store_b or "").strip().lower()
    return overlap >= 0.5 or (same_store and overlap >= 0.25)


# --------------------------------------------------------------------------- data


def _clean(value):
    """Make numpy and pandas values JSON-safe (NaN becomes null)."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) else f
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _xyz(df: pd.DataFrame) -> dict:
    """Account positions for the 3D map: log days active, log days between ratings, push."""
    return {
        "x": np.round(np.log10(df["active_span_days"].to_numpy() + 1), 3).tolist(),
        "y": np.round(np.log10(df["median_gap_days"].to_numpy() + 0.01), 3).tolist(),
        "z": np.round(df["max_push_dev"].to_numpy(), 3).tolist(),
    }


class Store:
    """Answers the API's questions from the SQLite database."""

    def __init__(self, db_path: Path = db.DB_FILE, n_background: int = 5000, seed: int = 42):
        if not db.has_all_tables(db_path):
            raise SystemExit(
                f"{db_path} is missing or out of date. Run `python -m src.pipeline` first "
                "(it downloads the data and builds everything)."
            )
        self.db_path = Path(db_path).resolve()
        conn = self.conn()  # kept open for start-up queries, closed below
        accounts = pd.read_sql_query("SELECT * FROM account_map", conn)
        normal = accounts[accounts["flagged"] == 0].sample(n_background, random_state=seed)
        flagged = accounts[accounts["flagged"] == 1]
        self.accounts = {"normal": _xyz(normal), "flagged": _xyz(flagged),
                         "counts": {"normal_total": int((accounts["flagged"] == 0).sum()),
                                    "normal_shown": len(normal), "flagged": len(flagged)}}
        self.examples = []
        for label, query in EXAMPLE_QUERIES:
            found = db.find_products(conn, query, limit=1)
            if not found.empty:
                row = found.iloc[0]
                self.examples.append({"label": label, "asin": row["parent_asin"], "verdict": row["verdict"]})
        self.summary = self._summary(conn)
        self.typical = _clean(pd.read_sql_query("SELECT * FROM typical_signals", conn).to_dict("records"))
        self.typical_by_size = self._typical_by_size(conn)
        conn.close()

    @staticmethod
    def _typical_by_size(conn) -> list:
        """Normal ranges of each warning sign among Reliable products of a similar size.

        Big products naturally collect more short-lived raters and bigger 3-day groups, so a
        product is compared with others that have about as many ratings.
        """
        df = pd.read_sql_query(
            "SELECT s.*, p.n_ratings FROM product_signals s JOIN products p USING (parent_asin)"
            " WHERE p.verdict = 'Reliable'", conn,
        )
        bands = []
        for lo, hi in SIZE_BANDS:
            part = df[(df["n_ratings"] >= lo) & (df["n_ratings"] < hi)]
            rows = []
            for signal in db.SIGNAL_INFO:
                col = part[signal].dropna()
                if len(col):
                    rows.append({"signal": signal, "typical": float(col.median()),
                                 "low": float(col.quantile(0.05)), "high": float(col.quantile(0.95))})
            label = f"{lo:,} to {hi - 1:,} ratings" if hi < 10**9 else f"{lo:,} or more ratings"
            bands.append({"low": lo, "high": hi, "label": label, "n_products": len(part), "signals": rows})
        return bands

    def typical_for(self, n_ratings: int) -> dict:
        for band in self.typical_by_size:
            if band["low"] <= n_ratings < band["high"] and band["signals"]:
                return band
        return {"label": "all sizes", "signals": self.typical}

    def conn(self) -> sqlite3.Connection:
        """A fresh read-only connection (each request runs in its own thread)."""
        return sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True)

    def _summary(self, conn) -> dict:
        verdicts = pd.read_sql_query(
            "SELECT verdict, COUNT(*) AS n, SUM(attacked) AS boosted FROM products GROUP BY verdict", conn
        )
        detection = pd.read_sql_query("SELECT * FROM detection_metrics", conn)
        rec = pd.read_sql_query(
            "SELECT scenario, boosted_slots_per_1000_lists AS boosted FROM recommendation_metrics"
            " WHERE model = 'User-based kNN'", conn
        )
        return _clean({
            "products": int(verdicts["n"].sum()),
            "verdicts": verdicts.to_dict("records"),
            "detection": detection.to_dict("records"),
            "user_knn_boosted": rec.to_dict("records"),
        })

    def search(self, query: str) -> list:
        with closing(self.conn()) as conn:
            found = db.find_products(conn, query, limit=8)
        cols = ["parent_asin", "title", "verdict", "reliability", "n_ratings"]
        return _clean(found[cols].to_dict("records")) if not found.empty else []

    def product(self, asin: str) -> dict | None:
        with closing(self.conn()) as conn:
            return self._product(conn, asin)

    def _picks(self, conn, asin: str, report: dict, n: int = 6) -> list:
        """Safer similar picks, without near-copies of the product, each with why it was suggested."""
        me = conn.execute("SELECT title, store FROM products WHERE parent_asin = ?", [asin]).fetchone()
        title, store = (me or (report.get("title"), None))
        cand = pd.read_sql_query(
            "SELECT p.parent_asin, p.title, p.store, s.similarity, p.reliability, p.verdict, p.clean_mean, p.clean_n"
            " FROM similar_products s JOIN products p ON p.parent_asin = s.similar_asin"
            " WHERE s.parent_asin = ? AND p.reliability >= 80 AND p.clean_n >= 5 AND p.clean_mean >= 3.5"
            " ORDER BY s.similarity DESC LIMIT 40", conn, params=[asin],
        )
        if cand.empty:
            return []
        keep = cand[[not near_duplicate(title, store, t, st) for t, st in zip(cand["title"], cand["store"])]].head(n)
        # shoppers with genuine ratings who rated both products
        mine = {u for (u,) in conn.execute(
            "SELECT user_id FROM product_ratings WHERE parent_asin = ? AND suspicious = 0", [asin])}
        shared = {}
        for pick in keep["parent_asin"]:
            theirs = conn.execute(
                "SELECT user_id FROM product_ratings WHERE parent_asin = ? AND suspicious = 0", [pick]).fetchall()
            shared[pick] = sum(1 for (u,) in theirs if u in mine)
        keep = keep.assign(
            shared_raters=keep["parent_asin"].map(shared).fillna(0).astype(int),
            same_maker=[bool(store) and str(st or "").strip().lower() == str(store).strip().lower() for st in keep["store"]],
        )
        return keep.drop(columns=["store"]).to_dict("records")

    def _product(self, conn, asin: str) -> dict | None:
        try:
            report = db.product_report(conn, asin)
        except KeyError:
            return None
        signs = report.pop("warning_signs")
        report["warning_signs"] = signs.to_dict("records")
        picks = self._picks(conn, asin, report)
        raters = pd.read_sql_query(
            "SELECT a.* FROM product_ratings p JOIN account_map a ON a.user_id = p.user_id"
            " WHERE p.parent_asin = ?", conn, params=[asin],
        )
        signals = pd.read_sql_query("SELECT * FROM product_signals WHERE parent_asin = ?", conn, params=[asin])
        return _clean({
            "product": report,
            "signals": signals.iloc[0].to_dict() if len(signals) else {},
            "typical": self.typical_for(int(report.get("n_ratings") or 0))["signals"],
            "typical_label": self.typical_for(int(report.get("n_ratings") or 0))["label"],
            "picks": picks,
            "raters": {
                "normal": _xyz(raters[raters["flagged"] == 0]),
                "flagged": _xyz(raters[raters["flagged"] == 1]),
            },
        })


# --------------------------------------------------------------------------- server


class Handler(SimpleHTTPRequestHandler):
    store: Store = None  # set in serve()

    def log_message(self, fmt, *args):  # quieter console
        if not str(args[0]).startswith("GET /api/"):
            super().log_message(fmt, *args)

    def _json(self, payload, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return super().do_GET()
        try:
            if url.path == "/api/search":
                q = parse_qs(url.query).get("q", [""])[0].strip()
                return self._json({"query": q, "results": self.store.search(q) if q else []})
            if url.path.startswith("/api/product/"):
                asin = unquote(url.path.rsplit("/", 1)[-1]).strip()
                data = self.store.product(asin)
                return self._json(data) if data else self._json({"error": "not found"}, 404)
            if url.path == "/api/accounts":
                return self._json(self.store.accounts)
            if url.path == "/api/examples":
                return self._json(self.store.examples)
            if url.path == "/api/summary":
                return self._json(self.store.summary)
            return self._json({"error": "unknown endpoint"}, 404)
        except Exception as exc:  # keep the server running and tell the page
            return self._json({"error": str(exc)}, 500)


def serve(port: int = 8000, open_browser: bool = True, host: str = "127.0.0.1") -> None:
    Handler.store = Store()
    handler = partial(Handler, directory=str(STATIC_DIR))
    server = ThreadingHTTPServer((host, port), handler)
    url = f"http://localhost:{port}/"
    print(f"TrustLens is running at {url}  (press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the TrustLens website locally.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = parser.parse_args()
    serve(args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
