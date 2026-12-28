# Fraud-Resistant Product Recommendation System Using Machine Learning

Detects suspicious rating behaviour on Amazon products and recommends products using only ratings judged reliable.

Classic machine learning only: Isolation Forest, Random Forest and collaborative filtering. No NLP and no deep learning.

> The system flags **suspicious patterns, not proven fraud**. Detection accuracy is measured on simulated attacks injected into real data.

**Results in one line:** 97% of fake accounts from attack types the models never saw are caught (F1 0.96), all 50 boosted products are flagged while only 7 of 25,562 genuine products get a warning, and cleaning brings boosted products in real users' top-10 lists from 11.2 back to 3.8 per 1,000 lists (3.6 with no attack), with recommendation quality unchanged.

- **Website (TrustLens):** run `python -m src.web` and open http://localhost:8000 (see [Website](#website-trustlens))
- **Product checker (UI):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Surendra1345/Fraud_Resistant_Product_Recommendation_System-/blob/dev/notebooks/07_product_checker.ipynb)
- **Try the demo:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Surendra1345/Fraud_Resistant_Product_Recommendation_System-/blob/dev/notebooks/06_demo.ipynb)
- **Project report:** [docs/report.md](docs/report.md)
- **Viva notes:** [docs/viva_notes.md](docs/viva_notes.md)

## Problem statement

Shoppers and recommendation systems both rely on star ratings, but ratings can be manipulated: a product may get a sudden burst of 5-star ratings from new or one-off accounts. Standard collaborative filtering treats every rating as genuine, so manipulated products climb the rankings and get recommended. This project detects suspicious rating behaviour, measures how reliable each product's ratings are, and builds recommendations only from reliable ratings.

## Approach

1. Load Amazon Reviews 2023 ratings for the Video Games category (5-core).
2. Inject simulated attacks (fake rating profiles) so there are known suspicious ratings to learn from and test against.
3. Engineer rating-behaviour features for each user.
4. **Isolation Forest** scores every user for unusual behaviour, without labels.
5. **Random Forest** classifies users as suspicious or normal, using the features and the Isolation Forest score.
6. Each product gets a reliability score and a cleaned average rating.
7. **Collaborative filtering** recommends similar and personalised products from reliable ratings only.
8. A Jupyter demo notebook shows the results for any product or user.

## Tech stack

| Technology | Purpose |
| --- | --- |
| Python | Main programming language |
| Pandas | Loading, cleaning and feature engineering |
| NumPy | Numerical calculations |
| Scikit-learn | Isolation Forest, Random Forest, collaborative filtering, metrics |
| Matplotlib | Evaluation and demo charts |
| Seaborn | Exploratory data analysis |
| SQLite | Stored results for the demo (built into Python) |
| Jupyter Notebook | Experiments and the demo |

## Project structure

```
Fraud_Resistant_Product_Recommendation_System/
├── dataset/         # data files (not in git; see Dataset below)
├── notebooks/       # 01_data_analysis ... 05_recommendations, 06_demo, 07_product_checker
├── src/
│   ├── load_data.py       # load and clean the ratings
│   ├── inject_attacks.py  # simulated fake rating profiles with labels
│   ├── features.py        # rating-behaviour features per user
│   ├── detect.py          # Isolation Forest, Random Forest, reasons, product reliability
│   ├── recommend.py       # collaborative filtering, raw vs cleaned ratings, safer picks
│   ├── build_db.py        # SQLite database of results, product search and reports
│   ├── pipeline.py        # download the data and rebuild every result in one command
│   ├── make_figures.py    # charts for the report
│   ├── ui.py              # product checker UI (ipywidgets + 3D Matplotlib)
│   ├── web.py             # TrustLens website: built-in Python web server and JSON API
│   └── web_static/        # the website's page, styles, script and bundled Plotly
├── docs/            # report.md, viva_notes.md, figures/
├── models/          # saved models (not in git)
├── requirements.txt
└── README.md
```


## Dataset

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) from McAuley Lab, UCSD. This project uses the Video Games category: its 5-core file is dense enough for collaborative filtering and small enough to run on a laptop. The pipeline works on any category's 5-core files; only the file names change.

| File | Size | Needed | Download |
| --- | --- | --- | --- |
| `Video_Games.csv.gz` | 12.8 MB | Yes | [5-core ratings](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/Video_Games.csv.gz) |
| `Video_Games.train.csv.gz`, `.valid`, `.test` | 18.7 MB total | For evaluation | [train](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/timestamp_w_his/Video_Games.train.csv.gz), [valid](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/timestamp_w_his/Video_Games.valid.csv.gz), [test](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/timestamp_w_his/Video_Games.test.csv.gz) |
| `meta_Video_Games.jsonl.gz` | 103 MB | For product names | [metadata](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Video_Games.jsonl.gz) |
| `Video_Games.jsonl.gz` | 814 MB | For helpful votes and verified purchase | [full reviews](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Video_Games.jsonl.gz) |

Put the files in `dataset/`, or set `FRAUD_DATASET_DIR` to the folder that holds them. From the full review file, only `helpful_vote` and `verified_purchase` are read; the review text is never used.

**You don't need the two big files.** The repo already includes two small extracts made from them: `dataset/review_signals.csv.gz` (14 MB, the helpful votes and verified-purchase flags) and `dataset/product_meta.csv.gz` (product names, makers and prices for the 25,612 products). With these, `python -m src.pipeline` downloads only the 13 MB ratings file. Downloads that drop are retried and resumed automatically.

**5-core data at a glance** (checked Dec 25, 2026)

| | Value |
| --- | --- |
| Ratings | 814,586 |
| Users | 94,762 |
| Products | 25,612 |
| Dates | Oct 22, 1999 to Sep 2, 2023 |
| Mean rating | 4.27 (64% are 5 stars) |
| Verified purchases | 77% |
| Official split | 736,827 train / 34,510 valid / 43,249 test |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.pipeline           # downloads the data and builds every result (about 15 minutes the first time)
jupyter notebook notebooks/06_demo.ipynb
```

The notebooks run in order, 01 to 06, and each one explains its step with charts; 06 is the demo. `python -m src.pipeline` runs the same steps without charts and skips any step whose files already exist. `python -m src.pipeline --upto clean` stops after a given step.

## Run it on your phone (Google Colab)

Tap a badge to open a notebook in Google Colab, then tap **Runtime > Run all**. The first code cell downloads the code and data and builds what that notebook needs, so the first run takes 15 to 20 minutes. Nothing needs installing.

| Notebook | Open |
| --- | --- |
| **07 Product checker: search or paste a link, 3D verdict screen (start here)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Surendra1345/Fraud_Resistant_Product_Recommendation_System-/blob/dev/notebooks/07_product_checker.ipynb) |
| 06 Demo: the same checks, step by step | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Surendra1345/Fraud_Resistant_Product_Recommendation_System-/blob/dev/notebooks/06_demo.ipynb) |
| 05 Recommendations (needs every step before it, so it builds the most) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Surendra1345/Fraud_Resistant_Product_Recommendation_System-/blob/dev/notebooks/05_recommendations.ipynb) |
| 04 Random Forest and product reliability | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Surendra1345/Fraud_Resistant_Product_Recommendation_System-/blob/dev/notebooks/04_random_forest_and_reliability.ipynb) |
| 03 Isolation Forest | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Surendra1345/Fraud_Resistant_Product_Recommendation_System-/blob/dev/notebooks/03_isolation_forest.ipynb) |
| 02 Attacks and features | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Surendra1345/Fraud_Resistant_Product_Recommendation_System-/blob/dev/notebooks/02_attacks_and_features.ipynb) |
| 01 Data analysis | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Surendra1345/Fraud_Resistant_Product_Recommendation_System-/blob/dev/notebooks/01_data_analysis.ipynb) |

Colab opens the notebooks from the `dev` branch, so a change shows up there once its pull request is merged. Each notebook opens in its own Colab session, and Colab deletes the files when the session ends.

## Simulated attacks and features

Amazon Reviews 2023 has no fraud labels, so `src/inject_attacks.py` adds fake rating profiles whose labels we know. Each profile pushes one weak product to 5 stars and rates filler products to blend in.

| Attack | Fillers | Used for |
| --- | --- | --- |
| Random | random ratings around the overall average | training |
| Average | each product's own average rating | training |
| Bandwagon | popular products rated 5, plus random fillers | held-out testing |
| Burst | groups of 10 profiles rate the same target within 3 days | held-out testing |

Defaults: 3% fake profiles (2,843), 50 target products, profile lengths and helpful-vote and verified-purchase values copied from real users. On the Video Games data this adds 23,741 ratings and lifts the target products' average from 3.59 to 4.71 stars.

`src/features.py` turns every user into 17 features in five groups: rating stats, deviation from product averages (including RDMA and WDMA), similarity to other users (DegSim, profile length variance), timing (active span, gaps, ratings per day) and reliability (verified share, helpful votes).

## Workflow

- `dev` is the default branch. Nobody commits to it directly.
- Every change gets its own branch from `dev` and a pull request into `dev`.

## Results

### Detecting suspicious users (Video Games, simulated attacks)

Test sets hold 30% of genuine users the models never trained on. "Seen" adds random and average attacks; "unseen" adds bandwagon and burst attacks, which were never used for training.

| Model | Test set | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest (no labels) | seen | 0.02 | 0.02 | 0.02 | 0.86 |
| Isolation Forest (no labels) | unseen | 0.07 | 0.02 | 0.03 | 0.85 |
| Random Forest + IF score | seen | 0.88 | 0.99 | 0.93 | 1.00 |
| Random Forest + IF score | unseen | 0.93 | 0.50 | 0.65 | 0.87 |
| **Final: Random Forest + campaign detector** | seen | 0.83 | 0.99 | 0.90 | 1.00 |
| **Final: Random Forest + campaign detector** | unseen | 0.94 | 0.97 | **0.96** | 0.87 |

- Isolation Forest ranks users reasonably (ROC-AUC 0.85) but its top flags are mostly unusual genuine shoppers, so on its own it is not precise.
- Random Forest alone catches 99% of seen attacks and 95% of unseen bandwagon attacks, but only 5% of burst profiles: each burst account looks like a genuine one-session shopper.
- The **campaign detector** looks at the group instead: `co_burst` counts the largest group of short-lived accounts (active for under a week) that rated the same product within 3 days as this account. An Isolation Forest trained only on genuine users learns normal group timing, with a threshold that flags at most 0.1% of genuine training users. It never saw a burst attack, yet it lifts burst recall to almost 100% and unseen-attack F1 from 0.65 to 0.96. The cost is a little precision on seen attacks (0.88 to 0.83).
- The most important Random Forest features are timing (active span, gaps between ratings, ratings per day) and deviation from product averages (WDMA, RDMA).

![Recall by attack type](docs/figures/recall_by_attack.png)

### Product reliability

A product's suspicious share gets a 95% confidence interval (Wilson), and reliability = 100 × (1 − its lower end), so small products are not flagged on thin evidence.

| | Reliable | Some suspicious activity | Highly suspicious |
| --- | --- | --- | --- |
| 50 boosted products | 0 | 4 | 46 |
| 25,562 genuine products | 25,555 | 7 | 0 |

Before this change, 804 genuine products (3.1%) got "Some suspicious activity", mostly small products with 2 flagged ratings out of about 8.

### Recommendations with and without the suspicious ratings

Every model is trained on genuine ratings only (**no attack**), on genuine plus fake ratings (**attacked**), and on the attacked data minus every rating the detector flagged (**cleaned**). 20,000 genuine users each hide their latest 4 or 5 star rating. Cleaning removes 98% of fake ratings and 0.3% of genuine ones.

| Model | NDCG@10 no attack / attacked / cleaned | Boosted products in top 10, per 1,000 lists | Top 10 unchanged vs no attack, attacked / cleaned |
| --- | --- | --- | --- |
| User-based kNN (k=50) | 0.040 / 0.041 / 0.040 | 3.6 / 11.2 / 3.8 | 96.8% / 97.3% |
| Item-based kNN (k=50) | 0.038 / 0.039 / 0.038 | 18.2 / 0.2 / 14.2 | 89.2% / 97.7% |
| TruncatedSVD (50 factors) | 0.023 / 0.023 / 0.023 | 0 / 0 / 0 | 88.9% / 95.4% |
| Most popular | 0.015 / 0.015 / 0.015 | 0 / 0 / 0 | 100% / 100% |

- **User-based kNN**, the model shilling attacks are designed to fool, shows boosted products three times as often after the attack. Cleaning brings that back to almost exactly the no-attack level.
- **Item-based kNN** and **TruncatedSVD** are hurt differently: the attack changes about one in nine of their recommendations. Cleaning restores most of them (97.7% and 95.4% of each top 10 match the no-attack lists).
- Recommendation quality (NDCG@10) stays the same after cleaning.
![Boosted products in top-10 lists](docs/figures/boosted_exposure.png)

- For any product, `safer_similar_products` lists similar products (item kNN on cleaned ratings) that are Reliable and well rated.

### Results database (SQLite)

`python -m src.build_db` stores the results in `dataset/fraud_results.db`, using SQLite, which is built into Python.

| Table | Rows | What it holds |
| --- | --- | --- |
| `products` | 25,612 | name, reliability score, verdict, average rating before and after cleaning |
| `suspicious_users` | 3,059 | flagged users with their three reasons |
| `product_reasons` | 41,856 | the most common warning signs among each product's flagged raters |
| `similar_products` | 1,240,575 | up to 50 similar products per product (item kNN on cleaned ratings) |
| `product_signals`, `typical_signals` | 25,612, 4 | per-product signals for the website's detection breakdown, and their typical values |
| `account_map` | 97,605 | three behaviour features per account, for the UI's 3D chart |
| `product_ratings` | 838,327 | who rated what, and whether that rating was flagged |
| `detection_metrics`, `recommendation_metrics` | 4, 12 | results from notebooks 04 and 05 |

`search_products`, `product_report` and `safer_picks` in `src/build_db.py` answer the demo's questions with SQL: find a product by name, explain its verdict in plain sentences, and list Reliable similar products.

### Demo (notebook 06)

Type a product name, or paste an Amazon link to a product in the dataset, and the demo shows its verdict and reliability score, why (share of ratings from flagged accounts, the average with and without them, the most common warning signs), and up to 5 safer similar products. Example output for a boosted product:

```
Havit RGB Mechanical Gaming Keyboard Blue Switch LED Backlit Wired Keyboards 104 Keys with...
Verdict: HIGHLY SUSPICIOUS  (reliability 20 / 100)
 - 55 of its 61 ratings (90%) come from accounts flagged as suspicious.
 - With 95% confidence, between 80% and 95% of its ratings are suspicious; the score uses the lower end.
 - Without those ratings, its average falls from 4.92 to 4.17 stars.
 - Most common warning signs among those accounts: account active for only a short time (55 accounts); ...
```

### Website (TrustLens)

A real website for the project, running on your own computer. It uses Python's built-in web server (`http.server`), so there is nothing extra to install and no Flask.

```bash
python -m src.pipeline   # once: downloads the data and builds dataset/fraud_results.db
python -m src.web        # starts the site and opens http://localhost:8000
```

On a Mac, use `python3` in place of `python`. Press Ctrl+C in the terminal to stop the site. `python -m src.web --port 8080` uses another port.

What it shows, top to bottom (each section is numbered and has an (i) tip that explains it):

- **In short:** one plain sentence you can act on, such as "Be careful: 55 of its 61 ratings come from accounts that look fake. Its real rating is about 4.17 stars, not 4.92." It also shows how much evidence there is (low, medium or high certainty) and warns when a product has too few ratings to be sure.
- **1. Verdict and score:** the reliability gauge out of 100 and what the score band means.
- **2. What its real rating is:** 3D bars of the rating everyone sees and the rating from genuine accounts only, with the most common warning signs.
- **3. How sure we are, and why:** the likely share of suspicious ratings drawn over the Reliable, Some and Highly suspicious zones; how many accounts each model flagged; and four warning signs, each shown against the normal range for genuine products of a similar size.
- **4. Who rated it, in 3D:** a rotatable map of every account (drag to turn, pinch or + and − to zoom). Fake-looking accounts form orange clouds, and a caption says whether this product's raters sit inside them.
- **5. Safer similar picks:** Reliable, well-rated products that the same genuine shoppers also rated, without near-copies of the product, each saying how strong the link is. Tap one to open its result.
- **How it works:** the method in three steps and the headline results in plain words.

Colours follow the colour-blind-safe Okabe-Ito palette (blue Reliable, orange Some suspicious activity, vermilion Highly suspicious), and each verdict also has its own symbol (✓, !, ✕), so colour is never the only clue. There is a light and a dark mode, and the layout works on phone widths. The 3D map is drawn with the browser's built-in canvas, with no chart library, WebGL or internet connection needed, so it shows the same in Safari, Chrome and Firefox. The site was checked in WebKit, the engine behind Safari. Only products in the dataset can be checked; a pasted link is matched by its product id and the page itself is never opened.

### Product checker UI (notebook 07)

An app-style screen inside Jupyter, so it also runs in Google Colab on a phone. Search a product or paste an Amazon link (dataset products only), then see:

- a verdict card with a **3D ring gauge** for the reliability score,
- **3D bars** of the average rating with and without suspicious ratings, and the warning signs in plain words,
- a **3D map of every account** (days active, days between ratings, largest push above a product's average), where flagged accounts stand apart and the product's own raters are highlighted,
- safer similar picks as cards, each with a button to check it next.

Colours follow the colour-blind-safe Okabe-Ito palette: blue for Reliable, orange for Some suspicious activity, vermilion for Highly suspicious. The UI draws its own light panel, so it reads the same in light and dark mode. It is built with ipywidgets (Jupyter's own widgets, already in Colab) and Matplotlib's 3D toolkit.

## Limits

- Results are measured on simulated attacks; real fraud may look different.
- The detector misses most burst profiles, so some fake ratings stay in the cleaned data.
- "Similar products" come from rating patterns only, so on sparse data some picks are only loosely related.
- The demo uses the Amazon dataset, not live Amazon or Flipkart pages. Flipkart is not included because no public Flipkart dataset with user IDs and rating timestamps was found.

## Dataset credit

Hou, Y., Li, J., He, Z., Yan, A., Chen, X., and McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952.
