# Phase 2 — Discussion Preparation

Each member must be able to explain **their own notebook** line by line, and everyone must be able to explain the
**shared pre-processing**. Read the questions, try to answer them out loud *without* looking, then check the answer.
All numbers are from the executed notebooks.

---

## Part A — Everyone (shared pre-processing)

**Q: Which data did you use, and where does it come from?**
The whole Phase 1 warehouse: `FactCarListing` joined with `DimSource`, `DimVehicle` and `DimLocation`, exported to
`Data/carswarehouse.csv`. 47,362 listings = 38,531 Belarus (`Cars.csv`, USD) + 8,831 Egypt (EGP). The export matches
the live warehouse exactly (same row count, same total price and mileage).

**Q: Why is there a `build_dataset.py` if the warehouse already merges the data?**
The warehouse keeps each source's spelling (`mechanical` vs `Manual`, `gasoline` vs `Gas`, Russian region names). The script aligns the values so the same thing has one name, and keeps only the columns both sources have.

**Q: Why do you have 47,185 cars and not 47,362?**
177 listings are equal to another listing in every column we keep (except the ID), so for the algorithms they are the same
car counted twice. Be honest if asked: in the full warehouse export only 40 of them match in all the other columns too;
the rest differ in columns we do not use (number of photos, days listed), and 58 are 0 km cars that could be different new
cars. It is 0.4 % of the data.

**Q: How did you handle missing values?**
Only `Engine_CC` was missing, for 10 electric cars. Numbers are filled with the median (robust to extreme values),
text with the most frequent value.

**Q: Is it binary or multi-class? Why not regression on the price?**
Multi-class, 3 classes. Price is in two currencies (USD and EGP) and two markets, so the raw price cannot be compared
across countries. We rank each car's price inside its own country and cut it into thirds: Budget / Mid / Premium
(~33 % each). Limits: Belarus ≤ $2,999 / ≤ $7,300; Egypt ≤ 230,000 / ≤ 430,000 EGP. Regression would fit a continuous price, but
(1) one regression over USD and EGP prices mainly learns the country, (2) the price is very skewed (1 to 6,200,000) so
RMSE is dominated by a few expensive cars, and (3) our question is the price level in each market. The bands make the
target categorical, so the brief says: two classification algorithms.

**Q: How did you handle categorical attributes?**
One-hot encoding with `drop_first=True` (the dropped column is implied when all others are 0) → 219 features.
`Model` (1,428 values) was dropped: too many columns and mostly explained by Brand. `Currency` is identical to Country.

**Q: Why normalisation, and why fit the scaler on the training set only?**
Mileage goes up to 1,000,000 while year varies by ~80, so in a distance the mileage would decide everything.
`StandardScaler` gives every column mean 0 and standard deviation 1. Fitting it on the test cars too would leak
information from the test set into training.

**Q: What about outliers?**
We used the IQR rule per country (`outlier_table()` in `preprocessing.py` prints the counts). Most flagged values are real (classic cars, big engines, 399 brand-new cars with 0 km).
Two groups look like placeholders: 216 Belarus cars with 999,999 / 1,000,000 km and 10 Belarus prices under $100.
We kept them: price is only used as a rank, the tree is not affected by extreme values, and they are ~0.5 % of the data.
Their visible effect is in clustering (they stretch the old-car cluster).

**Q: Why are `Price` and `PricePct` removed from the classification inputs?**
The label is made from the price. If the price were an input, the model would just read the answer (data leakage).

**Q: Why 80/20 only for classification?**
Classification predicts a known label, so it must be tested on unseen cars. Clustering and Apriori have no label to
predict; they are judged with internal measures (silhouette etc. / support, confidence, lift) on all the data.

---

## Part B — Pola (Frequent Pattern Mining: Apriori)

**Q: Explain Apriori in your own words.**
Find frequent single items (L₁) → join frequent (k−1)-itemsets into k-candidates → prune candidates with an infrequent
subset → count support → keep frequent ones (Lₖ) → repeat. Then make rules A ⇒ B from each frequent itemset and keep
those with enough confidence.

**Q: What is the Apriori property and where do you see it in your output?**
Every subset of a frequent itemset is frequent, so a candidate with an infrequent subset can be dropped without counting.
At k = 3: 991 candidates → 730 after pruning; at k = 4: 1,145 → 536.

**Q: Define support, confidence and lift. Which one matters most here, and why?**
Support = how common; confidence = P(B | A); lift = confidence / support(B). Lift, because `Country=Belarus` (81 %)
and `Fuel=Petrol` (69 %) give high confidence after almost anything with no real link (lift ≈ 1). 315 rules with
lift ≤ 1.05 were removed.

**Q: How did you choose min_support = 0.05 and min_confidence = 0.6?**
By trials: 0.03 → 2,706 itemsets / 8,231 rules (too many, rare and noisy); 0.20 → 82 / 116 (only obvious facts);
0.05 → 1,243 / 3,480, a balance.

**Q: How do you know your implementation is correct?**
It reproduces a small worked example exactly, and on the car data it returns the same 1,243 itemsets with identical supports as
`mlxtend` (0.10 s vs 0.72 s in the saved run, about 7× faster; times depend on the machine).

**Q: How did you turn numbers into items?**
Cut into ranges: Year (<2000, 2000–2009, 2010–2015, 2016+), Engine (<1,400, 1,400–2,000, >2,000 cc),
Km (<100k, 100k–250k, >250k). Be ready to say that other cut points could give different rules.

**Q: Give your best rule for each band.**
Budget: Hatchback + Year<2000 ⇒ Budget (conf 96 %, lift 2.9; the best Budget rule reaches 97 %). Premium: Belarus + Automatic + 2010–2015 ⇒ Premium (95 %).
Mid: Engine_Mid + Km_High + 2000–2009 ⇒ Mid (69 %) — Mid has only 26 weak rules.

**Q: What does lift 7.9 mean in `Egypt + Premium ⇒ Petrol + Automatic + Year 2016+`?**
Among Egyptian premium cars, this combination appears 7.9 times more often than in the data overall.

**Q: Limitations?**
Banding choices change the rules; one value per attribute (profiles, not baskets); rare patterns (brands, Egypt) fall
below 5 %; rules show co-occurrence, not cause.

---

## Part C — Amin (Clustering: K-Means vs AGNES)

**Q: Explain K-Means and AGNES.**
K-Means: choose k centres → assign each car to the nearest → move centres to the mean → repeat until stable.
AGNES: every car starts as its own cluster → repeatedly merge the two closest → dendrogram → cut it at k.

**Q: Which attributes did you cluster on, and why not all 219?**
Year, Engine_CC, Kilometers_Driven, PricePct (standardised). PricePct instead of price because of the two currencies.
The 219 sparse one-hot columns would dominate the distance.

**Q: How did you choose k?**
Elbow curve + silhouette for k = 2..10: silhouette peaks at k = 3 (0.389), Davies-Bouldin is lowest there (0.932).
Solutions with a cluster smaller than 2 % of the cars were ignored.

**Q: Explain the silhouette, Davies-Bouldin and Calinski-Harabasz.**
Silhouette (−1..1, higher better): own-cluster closeness vs nearest other cluster. Davies-Bouldin (lower better):
similarity of each cluster to its closest one. Calinski-Harabasz (higher better): between-cluster / within-cluster spread.

**Q: Why was AGNES built on 10,000 cars? Is that fair?**
The full distance matrix needs ~8.9 GB. The sample is representative (means within ±0.011), the clusters were then
extended to all 47,185 cars (96.4 % of sample cars kept their cluster), and both models were scored on all cars.

**Q: What is the difference between single, complete and average link?**
They define the distance between two clusters: single = the closest pair of cars, complete = the farthest pair,
average = the mean of all pairs.

**Q: Which linkage and k did you choose for AGNES?**
I tried k = 2 and k = 3 with each linkage (silhouette, cluster sizes on the 10,000 sample):
single 0.669 (9,999 + 1) / 0.565 (9,998 + 1 + 1); complete 0.349 (9,272 + 728) / 0.323 (9,243 + 728 + 29);
average 0.656 (9,999 + 1) / 0.479 (9,888 + 111 + 1). Complete link with k = 2 is the only one where every cluster has at
least 2 % of the cars.

**Q: Single link had a silhouette of 0.669 — why didn't you choose it?**
Its clusters were 9,999 cars and 1 car: it only cuts off outliers (chaining). A metric must be read with the cluster sizes.

**Q: Which algorithm is better, and why?**
K-Means (k = 3) against AGNES (complete link, k = 2): silhouette 0.390 vs 0.340, Davies-Bouldin 0.932 vs 1.122,
Calinski-Harabasz 27,905 vs 9,977. It also wins at the same k (k = 2: 0.363 vs 0.340; k = 3: 0.390 vs 0.233). It runs on all
cars directly, while AGNES needs ~9 GB and a sample.

**Q: Do the two algorithms find the same clusters?**
No, the Adjusted Rand Index is 0.22 (1 = identical, 0 = like chance). AGNES only separates the large-engine cars (4,570) from
the other 42,615. K-Means finds a similar large-engine group and also splits the rest into old and newer cars.

**Q: The price was an input. Isn't it obvious that the clusters match the price bands?**
Partly, yes. So I ran K-Means again without PricePct: it still finds old, newer and large-engine cars (ARI 0.72 with the
original). The old cluster is 57 % Budget instead of 65 %, the large-engine one stays 71 % Premium.

**Q: Describe the three clusters.**
Old, high-mileage, cheap (≈1998, 302k km, 65 % Budget); newer mainstream (≈2013, 130k km, 34 % Egyptian, mostly
Mid/Premium); large-engine (≈3.3 L, 82 % automatic, 42 % SUV, 71 % Premium).

**Q: Limitations?**
Silhouette ~0.39 = overlapping clusters; only 4 attributes; skewed mileage (216 placeholder values at 1,000,000 km);
AGNES on a sample.

---

## Part D — Mazen (Classification: Decision Tree vs KNN)

**Q: Explain the Decision Tree and information gain.**
Entropy measures how mixed the bands are at a node. Information gain = entropy before − weighted entropy after a split.
The tree splits on the highest gain and repeats until leaves are pure or a stopping rule applies.

**Q: Why did the default tree overfit, and how did you fix it?**
Depth 49, 5,531 leaves: 99.9 % train vs 83.5 % test. GridSearchCV (criterion fixed to entropy) chose max_depth 16: 92.3 % train,
macro-F1 0.840 test, gap 16 → 8 points.

**Q: Entropy vs Gini?**
Both measure impurity; Gini avoids the logarithm and usually gives very similar trees. We use information gain
(entropy), so we kept entropy only. With Gini the tuned tree would reach macro-F1 0.850, almost the same as 0.840.

**Q: Explain KNN. Why is it slow?**
Stores all training cars; for a new car finds the k closest and takes the majority band. Every prediction compares the
car with all 37,748 training cars (about 4–15 s for the test set, depending on the machine, vs about 0.02 s for the tree).

**Q: Why Manhattan and distance weighting?**
CV showed Manhattan beats Euclidean for every k (with many 0/1 columns, Euclidean squares lots of small differences);
distance weighting lets closer neighbours count more. Tuned: k = 51 → macro-F1 0.752 (+6 points).

**Q: Show that normalisation matters.**
KNN on unscaled data: macro-F1 0.663 vs 0.692 scaled.

**Q: Why macro-F1 as the main metric?**
It averages F1 over the 3 bands equally, so a model can't hide a weak band. Accuracy is also fine here because the bands
are balanced.

**Q: What does the confusion matrix tell you?**
Mid is the hardest band (tree F1 0.76, KNN 0.66). Budget ↔ Premium mix-ups: tree 20, KNN 187 out of 9,437.

**Q: Which classifier is better, and why?**
Decision Tree: macro-F1 0.840 vs 0.752, CV 0.833 vs 0.738, far fewer Budget ↔ Premium mistakes (20 vs 187), much faster,
readable. Root split: Year ≤ 2001; Year has 46 % of the importance.

**Q: Does the tree work for both countries?**
Yes: macro-F1 0.841 in Belarus and 0.836 in Egypt. But the leading attributes differ: a tree trained only on Belarus uses
Year (59 %) and engine size (14 %); one trained only on Egypt uses transmission (28 %), then Year (23 %).

**Q: What is cross-validation and why use it?**
The training set is split into 5 parts; each part is used once for validation. It tunes settings without touching the
test set, and shows how stable a model is (tree ± 0.003).

**Q: Limitations?**
Artificial band limits; 219 one-hot features hurt KNN (curse of dimensionality); one 80/20 split (supported by CV).
