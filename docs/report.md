# Fraud-Resistant Product Recommendation System Using Machine Learning

**Project report** · Individual project · Classic machine learning only (no NLP, no deep learning)

## Abstract

Online shops rank and recommend products using star ratings, and those ratings can be manipulated by fake accounts. This project builds a system that detects suspicious rating behaviour, scores how reliable each product's ratings are, and recommends products using only ratings judged reliable. It uses 814,586 real ratings from the Amazon Reviews 2023 Video Games dataset, with 2,843 simulated fake profiles injected so that the right answers are known. An unsupervised **Isolation Forest** scores how unusual each account is, and a supervised **Random Forest** flags suspicious accounts using 17 rating-behaviour features plus that score. The Random Forest reaches an F1 of 0.93 on attack types it was trained on and catches 95% of an attack type it never saw (bandwagon), but only 5% of coordinated burst attacks. All 50 boosted products are flagged, and no genuine product is marked Highly suspicious. In a **collaborative filtering** recommender, the attack tripled how often boosted products appeared in real users' top-10 lists. Removing the flagged ratings brought this close to the no-attack level, with recommendation quality (NDCG@10) unchanged.

## 1. Introduction

Shoppers trust a product's average rating, and recommender systems treat every rating as an honest signal. A seller can exploit both by creating accounts that give their product five stars. This is called a **shilling attack** (Lam and Riedl, 2004). The fake accounts usually rate some other products too ("filler" ratings) so they look like normal shoppers.

Collaborative filtering is especially exposed, because it recommends what similar users liked. If fake accounts look similar to real users, the boosted product gets recommended to those real users.

This project answers three questions:

1. Can classic machine learning tell fake rating accounts from genuine ones, including attack types it was not trained on?
2. Can those results be turned into a simple reliability score for each product, with reasons a shopper can understand?
3. Does removing the suspicious ratings protect the recommendations real users see?

## 2. Problem statement

Given a set of (user, product, rating, time) records:

- flag accounts whose rating behaviour looks manipulated,
- give every product a reliability score and a verdict (Reliable, Some suspicious activity, Highly suspicious) with plain-English reasons,
- recommend products, and suggest safer similar products, using only reliable ratings.

The system flags **suspicious patterns, not proven fraud**.

## 3. Dataset

**Amazon Reviews 2023** (Hou et al., 2024), Video Games category, 5-core version (every user and product has at least 5 ratings).

| | Value |
| --- | --- |
| Ratings | 814,586 |
| Users | 94,762 |
| Products | 25,612 |
| Dates | Oct 22, 1999 to Sep 2, 2023 |
| Mean rating | 4.27 (64% are 5 stars) |
| Verified purchases | 77% |

Only rating behaviour is used: user, product, stars, time, plus two numbers from the review files (helpful votes and verified purchase). Review text is never read. Product titles are used only to display names in the demo.

### 3.1 Why simulated attacks

Real fraud labels are not public. The standard approach in recommender-system security research is to inject fake profiles with known labels (Mobasher et al., 2007). Four attack types were added, 50 target products each:

| Attack | How the fake profile rates | Used for |
| --- | --- | --- |
| Random | target 5 stars; fillers random around the overall average | training |
| Average | target 5 stars; each filler near that product's own average | training |
| Bandwagon | target 5 stars; popular products 5 stars; random fillers | testing only |
| Burst | groups of 10 average-style profiles rate the target within 3 days | testing only |

- 2,843 fake profiles (3% of real users), 23,741 fake ratings, a median of 6 ratings per profile.
- Targets are less popular products (5 to 50 ratings) with an average of 4.0 stars or less, the kind a seller would want to push.
- After the attack, the average rating of the targets rose from **3.59 to 4.71** stars (Figure 1).
- Bandwagon and burst attacks are **held out**: the models never see them during training, which tests whether detection generalises.

![Figure 1](figures/target_ratings.png)

*Figure 1. Average rating of the 50 target products before and after the attack.*

## 4. Methodology

The pipeline has seven steps, each in its own notebook (01 to 06) and also runnable in one command (`python -m src.pipeline`).

### 4.1 Features (17 per account)

| Group | Features | Idea |
| --- | --- | --- |
| Rating statistics | number of ratings, mean, spread, share of 5-star and 1-star ratings | fake accounts rate few products, mostly 5 stars |
| Deviation | RDMA, WDMA, mean absolute deviation, largest push above a product's average | fake ratings sit far from what everyone else thinks (Chirita et al., 2005; Burke et al., 2006) |
| Similarity | DegSim (average similarity to the 10 most similar accounts), LengthVar | fake profiles copy each other and normal rating patterns |
| Timing | active span, median gap between ratings, most ratings in one day, ratings per active day | fake accounts rate many products in a short time |
| Reliability | share of verified purchases, helpful votes per review | real buyers are more often verified and get helpful votes |

### 4.2 Train and test split

Users are split 70/30, stratified. Training: 67,328 users (995 fake, random and average attacks only). Two test sets share the same 30% of genuine users:

- **seen**: 28,856 users, 427 fakes from random and average attacks;
- **unseen**: 29,850 users, 1,421 fakes from bandwagon and burst attacks.

### 4.3 Isolation Forest (unsupervised)

Isolation Forest (Liu et al., 2008) isolates unusual points with random splits; points that are isolated quickly are anomalies. It needs no labels, which matters because real platforms rarely have them.

- Input: deviation and timing features, signed log transform, then standard scaling.
- 300 trees, contamination set to the expected share of fakes.
- On all 17 features it ranked poorly (ROC-AUC 0.66 to 0.68). Counts and averages mostly describe the normal variety of real shoppers, so the model was limited to the features attacks actually change.

### 4.4 Random Forest (supervised)

Random Forest (Breiman, 2001) is trained on the 17 features plus the Isolation Forest score.

- `class_weight="balanced"` because only 1.5% of training users are fake.
- 5-fold grid search over tree depth and leaf size, scored by F1 (best: unlimited depth, leaf size 1, cross-validated F1 0.961).
- The decision threshold (0.22) is chosen from out-of-fold predictions as the lowest threshold that keeps precision at 90% or more, to catch as many fakes as possible without many false alarms.

### 4.5 Reasons

For each flagged account, the three reasons are the important features where that account is most extreme compared with genuine users, in the direction fakes tend to go. Example from the data: "all ratings within 48 days; usually 2.5 days between ratings; flagged as unusual by Isolation Forest (score 0.48)".

### 4.6 Product reliability

reliability = 100 × (1 − share of the product's ratings from flagged accounts)

| Score | Verdict |
| --- | --- |
| 80 to 100 | Reliable |
| 50 to 79 | Some suspicious activity |
| below 50 | Highly suspicious |

Each product also gets its average rating with and without the suspicious ratings, and the most common warning signs among its flagged raters.

### 4.7 Collaborative filtering

Four recommenders, each trained on three versions of the data:

- **No attack**: genuine ratings only.
- **Attacked**: genuine plus fake ratings.
- **Cleaned**: attacked, minus every rating from an account the Random Forest flagged.

| Model | How it works |
| --- | --- |
| Most popular | baseline: the most rated products |
| User-based kNN | borrows ratings from the 50 most similar users (cosine) |
| Item-based kNN | products are similar when the same people rate them (Sarwar et al., 2001); 50 neighbours each |
| TruncatedSVD | matrix factorisation with 50 hidden factors |

Evaluation: 20,000 genuine users each hide their latest 4 or 5 star rating. Metrics: HitRate@10, Precision@10 and NDCG@10 (Järvelin and Kekäläinen, 2002) for quality; boosted products per 1,000 top-10 lists for attack impact; the share of each top 10 that matches the no-attack list for distortion.

### 4.8 Demo and storage

Results are stored in a SQLite database (`dataset/fraud_results.db`). The demo notebook searches products by name or pasted Amazon link (dataset products only), shows the verdict, score and reasons with a chart, and lists up to five similar products that are Reliable, have at least 5 clean ratings and a clean average of 3.5 stars or more.

### 4.9 Tools

Python, Pandas, NumPy, scikit-learn (Pedregosa et al., 2011), Matplotlib, Seaborn, SQLite and Jupyter Notebook.

## 5. Results

### 5.1 Detecting suspicious accounts

| Model | Test set | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Isolation Forest (no labels) | seen | 0.02 | 0.02 | 0.02 | 0.86 |
| Isolation Forest (no labels) | unseen | 0.07 | 0.02 | 0.03 | 0.85 |
| Random Forest + IF score | seen | 0.88 | 0.99 | 0.93 | 1.00 |
| Random Forest + IF score | unseen | 0.93 | 0.50 | 0.65 | 0.87 |

- On seen attacks the Random Forest finds 423 of 427 fakes with 57 false alarms among 28,429 genuine users (0.2%).
- On unseen attacks, recall depends on the attack type (Figure 2): 95% of bandwagon profiles are caught, but only 5% of burst profiles.
- Isolation Forest ranks accounts well (ROC-AUC 0.85) but its own flags are imprecise: many unusual accounts are simply unusual real shoppers. Its value is as a score for the Random Forest. In this data, adding that score does not change the Random Forest's F1.

![Figure 2](figures/recall_by_attack.png)

*Figure 2. Share of fake accounts caught by the Random Forest, by attack type.*

The most important features are timing features and deviation from product averages (Figure 3).

![Figure 3](figures/feature_importance.png)

*Figure 3. Random Forest feature importance.*

### 5.2 Product reliability

| | Reliable | Some suspicious activity | Highly suspicious |
| --- | --- | --- | --- |
| 50 boosted products | 0 | 11 | 39 |
| 25,562 genuine products | 24,758 | 804 (3.1%) | 0 |

Every boosted product is flagged, and no genuine product is called Highly suspicious (Figure 4). The most boosted product, a mechanical keyboard, gets a reliability of 10/100: 55 of its 61 ratings come from flagged accounts, and without them its average falls from 4.92 to 4.17 stars.

![Figure 4](figures/verdicts.png)

*Figure 4. Verdicts for boosted and genuine products.*

### 5.3 Recommendations

Cleaning removes 74% of fake ratings and 0.11% of genuine ratings.

| Model | NDCG@10 no attack / attacked / cleaned | Boosted products per 1,000 top-10 lists | Top 10 unchanged vs no attack, attacked / cleaned |
| --- | --- | --- | --- |
| User-based kNN | 0.040 / 0.041 / 0.040 | 3.6 / 11.2 / 4.7 | 96.8% / 97.4% |
| Item-based kNN | 0.038 / 0.039 / 0.038 | 18.2 / 0.2 / 7.8 | 89.2% / 95.1% |
| TruncatedSVD | 0.023 / 0.023 / 0.023 | 0 / 0 / 0 | 88.9% / 96.7% |
| Most popular | 0.015 / 0.015 / 0.015 | 0 / 0 / 0 | 100% / 100% |

![Figure 5](figures/boosted_exposure.png)

*Figure 5. How often boosted products reach real users' top-10 lists.*

## 6. Discussion

- **User-based kNN is the model shilling attacks target**, and the experiment shows it: fake profiles become "neighbours" of real users, so boosted products appear three times as often. Cleaning removes most of that effect.
- **Other recommenders are hurt differently.** In item-based kNN the fake ratings make boosted products look *less* similar to what real users rate, so they drop out of lists. TruncatedSVD never recommends these small products at all. Yet the attack still changes about one in nine of their recommendations, and cleaning restores most of them. Measuring how much each list changes is therefore as important as counting boosted products.
- **Cleaning is safe for quality**: NDCG@10 is the same in all three versions, because only 0.11% of genuine ratings are removed.
- **Burst attacks are the weak spot.** Each burst profile rates only a few products and looks like a genuine one-off shopper, so account-level features cannot separate them. The signal is at the product level (many ratings for one product within a few days), which is the natural next step.
- **Timing features dominate.** Simulated profiles are active for a short time; a smarter attacker could spread ratings out, so timing alone should not be trusted on real data.

## 7. Limitations

- Attacks are simulated; real fraud may look different, and the numbers measure performance on these attack models only.
- The demo works only for products in the Video Games dataset; nothing is fetched from live Amazon or Flipkart. Flipkart is not included because no public Flipkart dataset with user ids and rating times was found.
- About a quarter of fake ratings (mostly burst) remain after cleaning.
- "Similar products" come from rating patterns only, so on sparse data some suggestions are loosely related.

## 8. Conclusion

Classic machine learning on rating behaviour alone can detect most simulated fake accounts, including an attack type it never trained on, and can turn those detections into product reliability scores with understandable reasons. Removing the flagged ratings protects collaborative filtering from the attack's main effect without lowering recommendation quality. The pipeline works on any Amazon Reviews 2023 category.

## 9. Future work

- Product-level burst detection (ratings per product per 3-day window) to catch coordinated campaigns.
- Testing on a dataset with real spam labels, such as YelpCHI.
- Rating-prediction metrics such as prediction shift, alongside top-10 metrics.

## References

- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Burke, R., Mobasher, B., Williams, C., and Bhaumik, R. (2006). Classification features for attack detection in collaborative recommender systems. *Proceedings of ACM KDD*.
- Chirita, P.-A., Nejdl, W., and Zamfir, C. (2005). Preventing shilling attacks in online recommender systems. *Proceedings of the ACM Workshop on Web Information and Data Management*.
- Hou, Y., Li, J., He, Z., Yan, A., Chen, X., and McAuley, J. (2024). Bridging language and items for retrieval and recommendation. arXiv:2403.03952.
- Järvelin, K., and Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems*, 20(4), 422–446.
- Lam, S. K., and Riedl, J. (2004). Shilling recommender systems for fun and profit. *Proceedings of WWW*.
- Liu, F. T., Ting, K. M., and Zhou, Z.-H. (2008). Isolation forest. *Proceedings of IEEE ICDM*.
- Mobasher, B., Burke, R., Bhaumik, R., and Williams, C. (2007). Toward trustworthy recommender systems: an analysis of attack models and algorithm robustness. *ACM Transactions on Internet Technology*, 7(4).
- Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Sarwar, B., Karypis, G., Konstan, J., and Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. *Proceedings of WWW*.
