# Viva notes

Short answers to the questions examiners usually ask, with the numbers to quote. The full write-up is in [report.md](report.md).

## The 30-second pitch

> Fake accounts can push a product's star rating up and get it recommended. My project detects suspicious rating behaviour with Isolation Forest and Random Forest, gives every product a reliability score with reasons, and shows that recommending from the cleaned ratings protects real users. On real Amazon data with simulated attacks, every boosted product was flagged, no genuine product was called highly suspicious, and cleaning brought boosted products in users' top-10 lists from 11.2 back to 4.7 per 1,000 lists, close to the 3.6 with no attack.

## Demo order (about 3 minutes)

1. Open `06_demo.ipynb` (or the Colab badge in the README).
2. Search "mechanical keyboard": popular keyboards show as Reliable.
3. Section 3: the most boosted product, reliability 10/100, 55 of 61 ratings from flagged accounts, average 4.92 falls to 4.17.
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

**Why does burst detection fail?**
Each burst profile rates only a handful of products and looks like a genuine one-time shopper. The signal is at the product level: many ratings for one product within 3 days. Adding a product-level burst check is my main future work.

**How is the reliability score computed?**
100 × (1 − share of the product's ratings from flagged accounts). 80+ is Reliable, 50 to 79 Some suspicious activity, below 50 Highly suspicious.

**Why do 804 genuine products get "Some suspicious activity"?**
A few of their ratings come from genuine accounts that the model flagged by mistake (57 false alarms in the seen test set). That's 3.1% of genuine products, and none reaches Highly suspicious.

**What collaborative filtering did you use?**
User-based kNN, item-based kNN (50 neighbours, cosine similarity), TruncatedSVD with 50 factors, and a most-popular baseline. Each is trained on genuine-only, attacked, and cleaned ratings.

**How did you evaluate recommendations?**
20,000 genuine users each hide their latest 4 or 5 star rating. HitRate@10, Precision@10 and NDCG@10 measure whether it comes back in their top 10. I also count boosted products in top-10 lists and how much each list changes compared with no attack.

**What is NDCG@10?**
It rewards finding the hidden product near the top of the list: 1 at rank 1, less at lower ranks, 0 outside the top 10, averaged over users.

**Why is item-based kNN's boosted count lower after the attack?**
The fake ratings add many unrelated co-ratings to the boosted products, which makes them look less similar to what real users rate. The attack still changed about one in nine of its recommendations, and cleaning restored most of them. User-based kNN is the model these attacks are designed to fool, and there the attack tripled boosted exposure.

**Does cleaning hurt recommendation quality?**
No. NDCG@10 is the same in all three versions, because cleaning removes 74% of fake ratings but only 0.11% of genuine ones.

**Why SQLite?**
It's built into Python, needs no server, and lets the demo answer questions with plain SQL: search by name, look up a product's verdict and reasons, list safer similar products.

**Can it check a live Amazon or Flipkart product?**
No. It works on products in the dataset. A pasted Amazon link works if that product is in the dataset; the product id is read from the link and the page is never opened. Flipkart has no public dataset with user ids and rating times.

**Why no NLP or deep learning?**
The project scope is classic machine learning on rating behaviour. Rating behaviour is harder to fake convincingly at scale than review text, and the models stay explainable.

**What would you do with more time?**
Product-level burst detection, testing on real labelled data such as YelpCHI, and rating-prediction metrics such as prediction shift.

## Numbers to remember

| | |
| --- | --- |
| Real ratings / users / products | 814,586 / 94,762 / 25,612 |
| Fake profiles / ratings | 2,843 / 23,741 |
| Target average before / after attack | 3.59 / 4.71 stars |
| Random Forest F1, seen / unseen attacks | 0.93 / 0.65 |
| Recall: random, average, bandwagon, burst | 99%, 99.5%, 95%, 5% |
| Boosted products flagged | 50 of 50 (39 Highly, 11 Some) |
| Genuine products Highly suspicious | 0 |
| Fake / genuine ratings removed by cleaning | 74% / 0.11% |
| Boosted per 1,000 top-10 lists, user kNN | 3.6 no attack, 11.2 attacked, 4.7 cleaned |
