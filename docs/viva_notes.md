# Viva notes

Short answers to the questions examiners usually ask, with the numbers to quote. The full write-up is in [report.md](report.md).

## The 30-second pitch

> Fake accounts can push a product's star rating up and get it recommended. My project detects suspicious rating behaviour with Isolation Forest and Random Forest, gives every product a reliability score with reasons, and shows that recommending from the cleaned ratings protects real users. On real Amazon data with simulated attacks, it caught 97% of fake accounts from attack types it never trained on, flagged every boosted product while warning about only 7 of 25,562 genuine ones, and cleaning brought boosted products in users' top-10 lists from 11.2 back to 3.8 per 1,000 lists, almost the 3.6 with no attack.

## Demo order (about 3 minutes)

1. Open `06_demo.ipynb` (or the Colab badge in the README).
2. Search "mechanical keyboard": popular keyboards show as Reliable.
3. Section 3: the lowest-scored product (Transworld Surf), reliability 14/100, 91 of 98 ratings from flagged accounts, average 4.92 falls to 3.86.
4. Show its safer picks.
5. Section 6: the results tables.

## Likely questions

**Why did you inject fake ratings instead of using real fraud data?**
Amazon doesn't publish fraud labels. Injecting attacks with known labels is the standard method in recommender security research (Mobasher et al., 2007), and it lets me measure precision and recall exactly. I also held two attack types out of training to test on attacks the model never saw.

**What are the four attack types?**
Random (fillers random around the overall average), average (fillers near each product's own average), bandwagon (popular products get 5 stars to look like a fan), burst (groups of 10 accounts rate the target within 3 days). Each pushes one target to 5 stars. Random and average are for training; bandwagon and burst are test-only.

**Why Isolation Forest?**
It needs no labels, which matches the real world where fraud labels are rare. It finds accounts that are easy to separate from the rest with random splits.

**Isolation Forest's F1 is only 0.02 to 0.03. Isn't that bad?**
Its flags alone are imprecise, because many unusual accounts are just unusual real shoppers. But it ranks accounts well (ROC-AUC 0.85). I use its score as an extra input to the Random Forest. I also tested the Random Forest without it: F1 was the same, so I report that honestly.

**Why Random Forest?**
It handles features on different scales without scaling, captures interactions, resists overfitting by averaging many trees, and gives feature importance, which I use for the reasons.

**How did you deal with class imbalance?**
Only 1.5% of training users are fake. I used `class_weight="balanced"`, stratified splits, F1 for the grid search, and picked the threshold (0.22) from out-of-fold predictions so precision stays at 90% or more.

**Why not just use accuracy?**
Predicting "genuine" for everyone would be 98.5% accurate and catch nothing. Precision says how many flags are right, recall says how many fakes are caught, F1 balances them.

**What are RDMA, WDMA and DegSim?**
RDMA: average distance of an account's ratings from each product's average, scaled by how many ratings the product has. WDMA: the same, but weighting rarely rated products more, since attacks target them. DegSim: average similarity to the account's 10 most similar accounts; fake profiles copy each other. These come from Chirita et al. (2005) and Burke et al. (2006).

**Which features matter most?**
Timing: active span (0.33 importance), median gap between ratings (0.18), the Isolation Forest score (0.14) and ratings per active day (0.13), then WDMA and RDMA.

**Why does the Random Forest miss burst attacks, and how did you fix it?**
Each burst profile rates only a handful of products and looks like a genuine one-time shopper, so the Random Forest catches only 5%. The giveaway is the group: many brand-new accounts rating the same product within 3 days. I added a feature, `co_burst`, the largest group of short-lived accounts (active under a week) that rated a product within 3 days of this account. A second Isolation Forest, trained only on genuine users, learns what normal looks like on `co_burst` and days active, with a threshold that flags at most 0.1% of genuine training users. It never saw a burst attack, yet burst recall goes to almost 100% and unseen F1 from 0.65 to 0.96.

**Isn't that cheating, since you knew burst attacks were coming?**
The detector is trained without any attack labels, only on genuine users, and its threshold comes from genuine users too. It describes coordination in general (groups of new accounts acting together), not the burst attack's exact settings. Real review rings work the same way, which is why platforms look for it.

**How is the reliability score computed?**
Take the share of the product's ratings from flagged accounts, put a 95% Wilson confidence interval around it, and score 100 × (1 − the lower end). 80+ is Reliable, 50 to 79 Some suspicious activity, below 50 Highly suspicious.

**Why use the lower end of a confidence interval?**
A small product with 2 flagged ratings out of 8 would score 75 on the plain share, even though those 2 could easily be mistakes. The lower end asks "how much suspicious activity are we sure of?". It cut false warnings on genuine products from 804 to 7, and every boosted product stayed flagged (46 Highly, 4 Some).

**Why do 7 genuine products still get "Some suspicious activity"?**
Enough of their ratings come from genuine accounts flagged by mistake (about 0.3% of genuine accounts) that even the cautious lower end is above 20%. None reaches Highly suspicious.

**A product with 5 ratings scores 100. Is that trustworthy?**
Only weakly. The website says "Low certainty" and "Too few ratings to be sure" for any product with fewer than 10 ratings, because one or two fake ratings would change the picture. Certainty is High when there are at least 30 ratings and the 95% range of the suspicious share is narrow.

**Why compare a product's signals with products of a similar size?**
Big products naturally collect more short-lived raters and bigger 3-day groups just by chance. Comparing Minecraft (457 ratings) with typical 5-rating products would wrongly call it unusual, so each product is compared with Reliable products in the same size band (1 to 9, 10 to 29, 30 to 99, 100 to 299, 300 or more ratings).

**What collaborative filtering did you use?**
User-based kNN, item-based kNN (50 neighbours, cosine similarity), TruncatedSVD with 50 factors, and a most-popular baseline. Each is trained on genuine-only, attacked, and cleaned ratings.

**How did you evaluate recommendations?**
20,000 genuine users each hide their latest 4 or 5 star rating. HitRate@10, Precision@10 and NDCG@10 measure whether it comes back in their top 10. I also count boosted products in top-10 lists and how much each list changes compared with no attack.

**What is NDCG@10?**
It rewards finding the hidden product near the top of the list: 1 at rank 1, less at lower ranks, 0 outside the top 10, averaged over users.

**Why is item-based kNN's boosted count lower after the attack?**
The fake ratings add many unrelated co-ratings to the boosted products, which makes them look less similar to what real users rate. The attack still changed about one in nine of its recommendations, and cleaning restored most of them. User-based kNN is the model these attacks are designed to fool, and there the attack tripled boosted exposure.

**Then why does item-based kNN show boosted products more often after cleaning (0.2 to 14.2)?**
Cleaning is meant to undo the attack, not to hide the products. These boosted products are real products that genuine users also rate, and with no attack at all item kNN shows them 18.2 times per 1,000 lists. Cleaning moves the number back toward that (14.2), and 97.7% of each cleaned top 10 matches the no-attack list, against 89.2% under attack.

**Does cleaning hurt recommendation quality?**
No. NDCG@10 is the same in all three versions, because cleaning removes 98% of fake ratings but only 0.3% of genuine ones.

**Why SQLite?**
It's built into Python, needs no server, and lets the demo answer questions with plain SQL: search by name, look up a product's verdict and reasons, list safer similar products.

**Can it check a live Amazon or Flipkart product?**
No. It works on products in the dataset. A pasted Amazon link works if that product is in the dataset; the product id is read from the link and the page is never opened. Flipkart has no public dataset with user ids and rating times.

**Why no NLP or deep learning?**
The project scope is classic machine learning on rating behaviour. Rating behaviour is harder to fake convincingly at scale than review text, and the models stay explainable.

**What would you do with more time?**
Catch slower campaigns spread over weeks, test on real labelled data such as YelpCHI, and add rating-prediction metrics such as prediction shift.

## Numbers to remember

| | |
| --- | --- |
| Real ratings / users / products | 814,586 / 94,762 / 25,612 |
| Fake profiles / ratings | 2,843 / 23,741 |
| Target average before / after attack | 3.59 / 4.71 stars |
| Random Forest alone, F1 seen / unseen | 0.93 / 0.65 |
| Final (with campaign detector), F1 seen / unseen | 0.90 / 0.96 |
| Burst recall, Random Forest alone / final | 5% / almost 100% |
| Boosted products flagged | 50 of 50 (46 Highly, 4 Some) |
| Genuine products with a warning | 7 of 25,562 (none Highly) |
| Fake / genuine ratings removed by cleaning | 98% / 0.3% |
| Boosted per 1,000 top-10 lists, user kNN | 3.6 no attack, 11.2 attacked, 3.8 cleaned |
