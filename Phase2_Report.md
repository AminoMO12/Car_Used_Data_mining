# Data Mining & Warehousing — Phase 2 (Data Mining) Report

**Module:** 26CSIS01H — Data Mining and Warehouse
**Dataset:** the Phase 1 data warehouse (`UsedCarWarehouseDB` star schema) — 47,362 used-car listings from Belarus and Egypt
**Group:** Pola Emad (239571) · Amin Mohamed (247525) · Mazen Moatazbellah (244979)

> All numbers and figures below come from the executed notebooks in `DataMining/`; the figures are exported to
> `figures/`. For the Word/PDF version, paraphrase the explanations in your own words.

---

## 1. Introduction

Phase 1 integrated two used-car sources (Belarus in USD, Egypt in EGP) into a SQL Server star schema with
SSIS. In Phase 2 we mine **the data of that warehouse** (the fact table joined with its three dimensions) to
answer three questions:

1. **Which car attributes occur together, and what goes with each price level?** — Frequent Pattern Mining
2. **What natural market segments exist?** — Clustering
3. **Can we predict a car's price band from its attributes?** — Classification

### Work split (one category per member)

| Member                 | Category                | Algorithm(s)                                          | Source in the course             |
| ---------------------- | ----------------------- | ----------------------------------------------------- | -------------------------------- |
| **Pola Emad**          | Frequent Pattern Mining | **Apriori** (hand-written, verified with mlxtend)     | Lab 5, Association Rules lecture |
| **Amin Mohamed**       | Clustering              | **K-Means** vs **AGNES** (agglomerative hierarchical) | Clustering lab, Lecture 7        |
| **Mazen Moatazbellah** | Classification          | **Decision Tree** vs **K-Nearest Neighbours**         | Lab 4, Lectures 8–9              |

**Group work (all three members):** the pre-processing (`preprocessing.py`), the shared evaluation helpers
(`evaluation.py`) and this report. **Individual work:** each member's notebook (`<Name>_DM.ipynb`) with the
implementation, metrics, comparisons, visualizations and critical analysis, and its trial log
(`<Name>_trials.csv`). Section 6 documents each member's contribution.

### The chosen algorithms in detail

**Apriori — frequent pattern mining (Pola Emad)** [1], [2]
Apriori finds all *frequent itemsets* (sets of items whose support ≥ `min_support`) level by level:
1. Count every single item and keep the frequent ones → L₁.
2. **Join:** combine frequent (k−1)-itemsets that share their first k−2 items into candidate k-itemsets Cₖ.
3. **Prune:** delete every candidate that has an infrequent (k−1)-subset. This uses the **Apriori property** —
   every subset of a frequent itemset must itself be frequent — so these candidates are removed without
   scanning the data.
4. Scan the data, count the support of the remaining candidates and keep the frequent ones → Lₖ; repeat until
   no new itemset is frequent.

From every frequent itemset I, rules A ⇒ (I − A) are generated and kept when their **confidence**
(P(B | A)) ≥ `min_confidence`; **lift** = confidence / support(B) measures how much more often the items occur
together than by chance. *Why Apriori:* it is the method of the lab, every step (join, prune, count) can be shown
and checked, and the data (47k transactions, 135 items) is small enough that its repeated scans are not a
problem. It was written by hand and verified against the `mlxtend` library [3].

**K-Means — partitioning clustering (Amin Mohamed)** [1], [4]
1. Choose k and pick k starting centres.
2. Assign every car to its nearest centre (Euclidean distance).
3. Move each centre to the mean of its cars.
4. Repeat 2–3 until the assignments stop changing.

K-Means minimises the within-cluster sum of squares (*inertia*). It is fast (linear in the number of cars),
which matters for 47k cars, but k must be given, it prefers round clusters of similar size, it is sensitive
to scale and outliers, and the result depends on the starting centres (handled with 10 restarts, `n_init=10`).

**AGNES — agglomerative hierarchical clustering (Amin Mohamed)** [1], [5]
AGNES starts with every car as its own cluster and repeatedly **merges the two closest clusters** until one
cluster remains; the merges form a tree (dendrogram) that is cut to obtain k clusters. The **linkage** defines
"closest": *single* (closest pair of members — can form long chains), *complete* (farthest pair — compact
clusters), *average* (mean of all pairs) and *Ward* (merge that increases the within-cluster variance least
[5]). AGNES needs no k in advance and shows the whole hierarchy, but it needs the full n × n distance matrix
(O(n²) memory) and a merge can never be undone. *Why this pair:* K-Means (partitioning) and AGNES
(hierarchical) are the two families taught in the clustering lab and make opposite assumptions, so comparing
them tests which kind of structure the data has.

**Decision Tree — classification (Mazen Moatazbellah)** [1], [6]
The tree is built top-down: at each node the **entropy** E = −Σ pᵢ log₂ pᵢ of the price bands is computed,
every attribute/split value is tried, and the split with the highest **information gain** (largest drop in
impurity; Gini impurity 1 − Σ pᵢ² is the alternative) is chosen. This repeats until the leaves are pure or a
stopping rule (maximum depth, minimum cars per leaf) applies; a car is classified by following the tests to a
leaf. Trees need no scaling, handle mixed attributes and can be read as rules, but a fully grown tree
memorises the training data, so it must be pruned.

**K-Nearest Neighbours — classification (Mazen Moatazbellah)** [1], [7]
KNN is a *lazy* learner: it stores the training cars and, for a new car, finds the k closest ones (Euclidean
or Manhattan distance) and predicts their majority band (optionally weighting closer neighbours more). It
assumes nothing about the shape of the class boundary, but it needs normalised attributes, it is slow at
prediction time (every car is compared with every training car) and it suffers in high-dimensional one-hot
spaces. *Why this pair:* an eager, rule-based learner versus a lazy, distance-based one — the two
classification approaches of Lab 4.

All models except the hand-written Apriori use scikit-learn [8].

---

## 2. Dataset — the output of Phase 1

Phase 2 mines the data warehouse built in Phase 1. The SSIS package `UsedCarWarehouseETL` extracted both sources
into `UsedCarSourceDB.dbo.AllCarListings`, transformed them (conditional splits to filter invalid rows,
first-letter capitalisation of `SourceName`, splitting `RegionName` into `RegionNamePart`/`RegionTypePart`,
replacing spaces with `_` in `BodyType`) and loaded the **star schema** in `UsedCarWarehouseDB`:

| Table            | Content                                                                                                           |
| ---------------- | ----------------------------------------------------------------------------------------------------------------- |
| `FactCarListing` | one row per listing: price, odometer, photos, views, days listed, warranty, exchangeable, 10 feature flags + keys |
| `DimSource`      | source file name and currency (USD / EGP)                                                                         |
| `DimVehicle`     | make, model, body type, transmission, fuel, engine type, engine size, year, colour, drivetrain                    |
| `DimLocation`    | country, region, city, region name/type parts                                                                     |

The fact table joined with its three dimensions was exported to `Data/carswarehouse.csv`:

| Property        | Value                                                                                                                                                                        |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rows × columns  | **47,362 × 42**                                                                                                                                                              |
| Sources         | `Cars.csv` — Belarus, **38,531** listings, prices in **USD** (years 1942–2019) · `Egypt-Used-Car-Price.csv` — Egypt, **8,831** listings, prices in **EGP** (years 1964–2023) |
| Attributes used | `Market` (country), `Brand`, `Body`, `Transmission`, `Fuel`, `Engine_CC`, `Year`, `Color`, `Kilometers_Driven`, `Price`                                                      |
| Dropped         | warehouse keys; `ModelName` (≈ 1,400 values); `SourceName`/`CurrencyCode` (same as the country); 23 attributes that exist in only one source                                 |

**Why the warehouse output and not a raw file?** Phase 2 has to build on Phase 1: the warehouse already holds
both sources in one consistent schema, so the patterns of two markets can be mined together. Its integration
also creates the main pre-processing challenges below (two currencies, different spellings, source-specific
columns).

---

## 3. Data Flow

```mermaid
flowchart TD
    A["Source CSVs<br/>Cars.csv (Belarus, USD) + Egypt-Used-Car-Price.csv (EGP)"] --> B["SSIS ETL (Phase 1)<br/>filter · capitalise · split · replace spaces"]
    B --> C["UsedCarWarehouseDB — star schema<br/>FactCarListing + DimSource, DimVehicle, DimLocation"]
    C --> D["Data/carswarehouse.csv<br/>fact ⋈ 3 dimensions, 47,362 rows"]
    D --> E["preprocessing.py<br/>duplicates · missing values · unify spellings · PriceBand per market · encode · scale"]
    E --> F["Pola — Frequent Pattern Mining<br/>items = attribute values → Apriori"]
    E --> G["Amin — Clustering<br/>Year, Engine, Km, PricePosition, standardised → K-Means / AGNES"]
    E --> H["Mazen — Classification<br/>80/20 stratified split → Decision Tree / KNN"]
    F --> I["support · confidence · lift"]
    G --> J["silhouette · Davies-Bouldin · Calinski-Harabasz"]
    H --> K["macro-F1 · accuracy · ROC-AUC · confusion matrix"]
    I --> L["comparison → critical analysis → report"]
    J --> L
    K --> L
```

_(Redraw this in draw.io / PowerPoint for the Word version.)_

---

## 4. Pre-processing

Output of `python DataMining/preprocessing.py`:

1. **Duplicates:** 40 duplicate listings (identical in every attribute) removed.
2. **Missing values:** the warehouse stores `NULL` for attributes a source does not have.
   - **23 columns exist in only one source** and are 100 % empty for the other market (photos, views, days
     listed, warranty, exchangeable, the 10 feature flags, engine type, drivetrain and region only in Belarus;
     city only in Egypt). Filling them would invent data for a whole market, so they are **dropped**.
   - **Invalid values are treated as missing:** 10 placeholder prices below 100 USD (e.g. 1 USD) are removed;
     216 odometer placeholders (999,999 / 1,000,000 km) and 7 impossible engine sizes (< 600 cc) are filled
     with the **median of the same market**; the 10 electric cars get 0 cc (an electric motor has no cylinder
     volume). The median is used because the numeric attributes are strongly skewed.
   - Result: **47,312 cars** (38,481 Belarus, 8,831 Egypt).
3. **Inconsistent categories (data integration):** the two sources write the same value differently —
   `Automatic`/`automatic`, `Manual`/`mechanical`, Egyptian `Gas` (= petrol) vs `gasoline`, `Natural Gas` vs
   `gas`, `Gray`/`Light grey`/`grey`, `Mercedes`/`Mercedes-Benz`, Cyrillic `ВАЗ` = Lada, `4X4`/`suv`,
   `universal` = `wagon`. All text is lower-cased and mapped to one spelling: 89 brands, 12 body types,
   5 fuels, 12 colours.
4. **Multi-class?** **Yes.** `Price` is continuous **and in two currencies**, so it is cut into tertiles
   **inside each market** → `PriceBand` = **Budget / Mid / Premium**:

   | Market        | Budget    | Mid               | Premium   |
   | ------------- | --------- | ----------------- | --------- |
   | Belarus (USD) | ≤ 2,999   | 2,999 – 7,300     | > 7,300   |
   | Egypt (EGP)   | ≤ 230,000 | 230,000 – 433,333 | > 433,333 |

   This gives a balanced 3-class problem (33.5 / 33.4 / 33.1 %) and needs **no exchange rate** (the Egyptian
   pound changed value strongly in the period of the data). `Price` and the derived `PricePosition` are removed
   from the classification inputs to avoid leakage.

5. **Categorical attributes:** `Market, Brand, Body, Transmission, Fuel, Color` → **one-hot encoding**
   (`drop_first=True`) → **119 features**. For frequent pattern mining each value becomes an item instead
   (e.g. `Body=suv`).
6. **Normalization:** ranges differ enormously — Year 1942–2023, Engine_CC 0–8,000, Kilometers 0–≈1,000,000,
   Price 100 USD–6,200,000 EGP. Distance-based methods (K-Means, AGNES, KNN) use **StandardScaler** (fitted on
   the training data only for classification). The Decision Tree uses unscaled data (its splits are
   scale-invariant).

**Split for classification:** 80/20, stratified on price band _and_ market → train 37,849 / test 9,463,
`random_state = 42`, 5-fold CV for tuning.

**Per-category data:**

- _Frequent pattern mining:_ 47,312 transactions × 135 items (categorical values, `PriceBand`, and the numeric
  attributes cut into bands: `Year<=1999 / 2000_2009 / 2010_2015 / 2016+`, `Engine_Small (<1400cc) / Mid /
Large (>2000cc)`, `Km_Low (<100k) / Mid / High (>250k)`).
- _Clustering:_ `Year, Engine_CC, Kilometers_Driven` and `PricePosition` (percentile of the price inside its
  market, which makes USD and EGP prices comparable), standardised.

---

## 5. Evaluation metrics and why

| Category          | Main metric                                     | Also reported                                                                              | Justification                                                                                                                                                                                      |
| ----------------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Frequent patterns | **Lift** [1] (with support & confidence thresholds) | number of itemsets/rules, itemset size                                                     | support = how common, confidence = how reliable; lift is needed because very common items (`Market=belarus`, 81 %) give high confidence but little information (lift ≈ 1)                          |
| Clustering        | **Silhouette**                                  | Davies-Bouldin, Calinski-Harabasz, smallest cluster size, Adjusted Rand Index              | no labels → internal measures of cohesion and separation; cluster size guards against "clusters" of a few outliers; silhouette is estimated on 10,000 cars because it needs all pairwise distances |
| Classification    | **Macro-F1**                                    | accuracy, macro precision/recall, one-vs-rest ROC-AUC, confusion matrix, train-vs-test gap | treats the three bands equally; confusion matrix shows _which_ bands are mixed; the gap reveals overfitting                                                                                        |

**Definitions and sources.** *Silhouette* [9]: for each car, (b − a) / max(a, b), where a is the mean
distance to its own cluster and b to the nearest other cluster (−1 … 1). *Davies-Bouldin* [10]: the average,
over clusters, of the worst ratio (spread of cluster i + spread of cluster j) / distance between their centres
(lower = better). *Calinski-Harabasz* [11]: between-cluster dispersion / within-cluster dispersion, scaled by
the number of objects and clusters (higher = better). *Adjusted Rand Index* [12]: agreement of two partitions
corrected for chance (1 = identical, 0 = random). *Support, confidence, lift* [1], [2] and *precision, recall,
F1, ROC-AUC* [1] are defined in the course textbook.

---

## 6. Member chapters

### 6.1 Frequent Pattern Mining — Apriori (Pola Emad)

**Implementation** (`Pola_DM.ipynb`, own functions `apriori_lab()` and `rules_lab()`, NumPy/pandas).
Apriori was written step by step as in Lab 5 (L₁ → join → prune → count → Lₖ, then rule generation). It reproduces the lab's worked example exactly and returns the **same 1,281 itemsets with
identical supports** as `mlxtend` (0.3 s vs 1.3 s). Data: 47,312 transactions × 135 items, 10 items per car.

**Effect of the thresholds** (rules at min confidence 0.6):

| min_support                     | itemsets  | rules     |
| ------------------------------- | --------- | --------- |
| 0.03                            | 2,777     | 8,951     |
| **0.05 (chosen, ≥ 2,366 cars)** | **1,281** | **3,765** |
| 0.10                            | 389       | 961       |
| 0.20                            | 92        | 136       |

The level table shows the pruning at work: at k = 3, 955 joined candidates are cut to 714 before counting;
at k = 4, 1,053 → 543.

**Redundancy.** `Market=belarus` (81 % of cars) and `Fuel=gasoline` (69 %) appear in many copies of the same
rule. 341 rules have lift ≤ 1.05 and 2,072 more are redundant (adding one item raises confidence by less than
1 point); **1,352 rules** remain.

**Patterns per price band** (bands are relative to each market):

| Rule                                               | Support | Confidence | Lift |
| -------------------------------------------------- | ------- | ---------- | ---- |
| Hatchback + Year≤1999 ⇒ **Budget**                 | 0.067   | **0.964**  | 2.87 |
| Gasoline + Manual + Year≤1999 ⇒ **Budget**         | 0.166   | 0.892      | 2.66 |
| Belarus + Automatic + Year 2010–2015 ⇒ **Premium** | 0.079   | **0.949**  | 2.87 |
| SUV ⇒ **Premium**                                  | 0.106   | 0.781      | 2.36 |
| Engine_Mid + Km_High + Year 2000–2009 ⇒ **Mid**    | 0.064   | 0.690      | 2.07 |

After filtering, Budget has 27 rules, Premium 27 and **Mid 17, with at most 71 % confidence** — the middle band
is the least distinctive. The highest-lift rules (up to 7.9) describe the **Egyptian market**:
`Km_Low + Egypt ⇒ Year 2016+ + Automatic + Gasoline` (lift 7.4) — Egyptian listings are much newer than the
Belarusian ones, a pattern visible only because the warehouse integrated both sources.

![Figure 1: Support of the 25 most frequent items (red line = min_support 0.05)](figures/pola_1_item_support.png)
*Figure 1: Support of the 25 most frequent items (red line = min_support 0.05)*

![Figure 2: Candidates joined, kept after pruning and frequent per level k; frequent itemsets by size](figures/pola_2_apriori_levels.png)
*Figure 2: Candidates joined, kept after pruning and frequent per level k; frequent itemsets by size*

![Figure 3: Number of itemsets and rules for different support and confidence thresholds](figures/pola_3_thresholds.png)
*Figure 3: Number of itemsets and rules for different support and confidence thresholds*

![Figure 4: Support–confidence map of the 3,765 rules, coloured by lift](figures/pola_4_rule_scatter.png)
*Figure 4: Support–confidence map of the 3,765 rules, coloured by lift*

![Figure 5: Most confident rules for each price band](figures/pola_5_band_rules.png)
*Figure 5: Most confident rules for each price band*

![Figure 6: Lift between single items (rules A ⇒ B)](figures/pola_6_lift_heatmap.png)
*Figure 6: Lift between single items (rules A ⇒ B)*


### 6.2 Clustering — K-Means vs AGNES (Amin Mohamed)

**Implementation** (`Amin_DM.ipynb`, scikit-learn `KMeans`, SciPy `linkage`/`fcluster`). Input: `Year`,
`Engine_CC`, `Kilometers_Driven` and `PricePosition`, standardised. Trials: K-Means default k = 3; k = 2…10
with elbow, silhouette and Davies-Bouldin; final model. AGNES: dendrograms of the four linkages; single link
(the lab's first method); all four linkages × k = 2…8; best model with every cluster ≥ 2 % of the cars; AGNES
forced to the same k as K-Means. 7 trials are logged in `Amin_trials.csv`.

K-Means runs on all 47,312 cars. AGNES needs the full distance matrix (≈ 9 GB for 47k cars), so it runs on a
fixed random sample of **10,000 cars**, and all models below are compared **on that same sample**:

| Model                                          | k   | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Smallest cluster |
| ---------------------------------------------- | --- | ------------ | ---------------- | ------------------- | ---------------- |
| **K-Means** (k by silhouette)                  | 3   | 0.395        | 0.941            | **6,213**           | 1,233            |
| AGNES, complete link (best with cluster ≥ 2 %) | 2   | **0.457**    | **0.782**        | 1,082               | 231              |
| AGNES, complete link at same k                 | 3   | 0.376        | 0.778            | 637                 | 38               |

- **Choosing k:** silhouette peaks at k = 3 (0.395; 0.371 at k = 2, 0.325 at k = 4); Davies-Bouldin is also
  lowest there — the hand-picked default k = 3 was confirmed.
- **Linkages:** single link scores the highest silhouette (0.736) but its smallest "cluster" is **1 car**
  (chaining); average link isolates 1–45 cars. The best "useful" AGNES (complete, k = 2) only separates
  **231 large-engine luxury cars** from the other 9,769 — its higher silhouette and Davies-Bouldin come from
  that tiny, very distinct group. Only Ward gives balanced clusters (silhouette 0.377 at k = 3).
- **Agreement:** Adjusted Rand Index 0.05 — AGNES isolates rare cars, K-Means divides the whole market.
- **K-Means segments:** old high-mileage cheap cars (22,358; ≈ 1998, 295k km, 14 % automatic, 65 % Budget),
  recent mainstream cars (19,014; ≈ 2013, 127k km, 59 % Premium, holds 75 % of the Egyptian cars) and
  large-engine cars (5,940; 3.3 L, 42 % SUVs, 72 % Premium).

![Figure 7: K-Means: inertia (elbow), silhouette and Davies-Bouldin for k = 2…10](figures/amin_1_choose_k.png)
*Figure 7: K-Means: inertia (elbow), silhouette and Davies-Bouldin for k = 2…10*

![Figure 8: AGNES dendrograms for single, complete, average and Ward linkage (300 cars)](figures/amin_2_dendrograms.png)
*Figure 8: AGNES dendrograms for single, complete, average and Ward linkage (300 cars)*

![Figure 9: AGNES: silhouette and smallest cluster for each linkage and k](figures/amin_3_linkages.png)
*Figure 9: AGNES: silhouette and smallest cluster for each linkage and k*

![Figure 10: K-Means vs AGNES on the same 10,000 cars: silhouette, Davies-Bouldin, Calinski-Harabasz](figures/amin_4_metric_bars.png)
*Figure 10: K-Means vs AGNES on the same 10,000 cars: silhouette, Davies-Bouldin, Calinski-Harabasz*

![Figure 11: K-Means vs AGNES clusters in the first two principal components](figures/amin_5_pca.png)
*Figure 11: K-Means vs AGNES clusters in the first two principal components*

![Figure 12: Price-band mix per cluster (label used only after clustering)](figures/amin_6_priceband_mix.png)
*Figure 12: Price-band mix per cluster (label used only after clustering)*

![Figure 13: Attribute distribution per K-Means cluster](figures/amin_7_boxplots.png)
*Figure 13: Attribute distribution per K-Means cluster*


### 6.3 Classification — Decision Tree vs KNN (Mazen Moatazbellah)

**Implementation** (`Mazen_DM.ipynb`, scikit-learn `DecisionTreeClassifier`, `KNeighborsClassifier`,
`GridSearchCV`). Trees use the unscaled data, KNN the standardised data (scaler fitted on the training set).
Trials: default tree (entropy, no limit); depth 2…25 vs train accuracy / CV-F1 / test-F1; grid search over
criterion × max_depth × min_samples_leaf (5-fold CV, macro-F1). KNN default (k = 5); KNN without scaling;
k = 1…71 × Euclidean/Manhattan × uniform/distance weighting; grid search; refit on all training cars. 6 trials
are logged in `Mazen_trials.csv`.

| Model                                         | Train acc | Test acc  | Macro-precision | Macro-recall | **Macro-F1** | ROC-AUC   |
| --------------------------------------------- | --------- | --------- | --------------- | ------------ | ------------ | --------- |
| Decision Tree (default, entropy, no limit)    | 0.998     | 0.835     | 0.834           | 0.835        | 0.834        | 0.877     |
| **Decision Tree (tuned: Gini, max_depth 16)** | 0.920     | **0.842** | **0.844**       | **0.842**    | **0.843**    | 0.907     |
| KNN (default, k = 5, Euclidean)               | 0.840     | 0.758     | 0.759           | 0.758        | 0.758        | 0.895     |
| KNN (tuned: k = 21, Manhattan, distance)      | 0.998     | 0.781     | 0.780           | 0.781        | 0.780        | **0.921** |

- 5-fold CV macro-F1: Decision Tree **0.838 ± 0.006**, KNN **0.784 ± 0.003**.
- **Overfitting:** the default tree (depth 58, 5,935 leaves) has a 16-point train/test gap; test F1 peaks
  around depth 15, so pruning to depth 16 improved F1 and halved the gap (7.8 points).
- **Normalisation matters for KNN:** without scaling macro-F1 drops from 0.758 to 0.655.
- KNN was tuned on a stratified sample of 10,000 training cars (a full search on 37,849 cars would take about
  an hour), then refitted on all training cars; Manhattan beat Euclidean for every k.
- Per band (tree F1): Budget 0.88, Premium 0.87, **Mid 0.77** (KNN: 0.83 / 0.83 / 0.69). The tree confuses
  Budget with Premium 25 times in 9,463 cars, KNN 109 times.
- Tree's most important attributes: **Year** (root split ≤ 2000, 47 %), Engine_CC (14 %), Market (7 %),
  Kilometers (6 %), Transmission (4 %), then brands.
- KNN ranks probabilities slightly better (ROC-AUC 0.921 vs 0.907) but classifies worse.
- Prediction time for the test set: tree ≈ 24 ms, KNN ≈ 7.4 s.

![Figure 14: Decision Tree: train accuracy, CV macro-F1 and test macro-F1 vs max_depth](figures/mazen_1_depth.png)
*Figure 14: Decision Tree: train accuracy, CV macro-F1 and test macro-F1 vs max_depth*

![Figure 15: Top three levels of the tuned Decision Tree](figures/mazen_2_tree.png)
*Figure 15: Top three levels of the tuned Decision Tree*

![Figure 16: Decision Tree: the 15 most important attributes](figures/mazen_3_importance.png)
*Figure 16: Decision Tree: the 15 most important attributes*

![Figure 17: KNN: CV macro-F1 vs k for each distance and weighting](figures/mazen_4_choose_k.png)
*Figure 17: KNN: CV macro-F1 vs k for each distance and weighting*

![Figure 18: Test-set metrics of the four classifiers](figures/mazen_5_metric_bars.png)
*Figure 18: Test-set metrics of the four classifiers*

![Figure 19: Confusion matrices of the tuned Decision Tree and KNN](figures/mazen_6_confusion.png)
*Figure 19: Confusion matrices of the tuned Decision Tree and KNN*

![Figure 20: One-vs-rest ROC curves of the tuned Decision Tree and KNN](figures/mazen_7_roc.png)
*Figure 20: One-vs-rest ROC curves of the tuned Decision Tree and KNN*

![Figure 21: 5-fold cross-validation macro-F1 of the tuned models](figures/mazen_8_cv.png)
*Figure 21: 5-fold cross-validation macro-F1 of the tuned models*


---

## 7. Critical analysis

**Which algorithm suits the data — and why**

- **Clustering → K-Means.** It runs on all 47,312 cars, its k = 3 is confirmed by silhouette and
  Davies-Bouldin, it has a 6× higher Calinski-Harabasz, and it gives three balanced, interpretable segments.
  AGNES scores a higher silhouette only by splitting off 231 luxury cars (or single outliers with
  single/average link) — a reminder that silhouette and Davies-Bouldin must be read together with the cluster
  sizes — and its O(n²) memory forced it onto a 10,000-car sample.
- **Classification → Decision Tree.** 6 macro-F1 points above KNN, stable across folds, ≈ 300× faster and
  readable. KNN is hurt by the 119-dimensional one-hot space, needs scaling and tuning, and is only better at
  ranking probabilities (ROC-AUC).
- **Frequent patterns → Apriori with lift and redundancy filtering.** Clear, actionable rules for Budget and
  Premium; the method showed that confidence alone is misleading when one item (here `Market=belarus`,
  81 %) is very common.

**Consistent findings across the three categories**

- **Age, engine size and transmission drive the relative price** — the tree's root split is the year, the
  strongest Budget rules are "old + manual", and the clusters are ordered by age and price.
- **The Mid price band is the hardest to characterise** — only weak association rules (≤ 71 % confidence),
  the lowest classification F1 for both models, and Mid cars spread over all clusters. Mid cars sit between
  two thresholds, so small price differences move them across a band.
- **The two markets differ** — Egyptian listings are newer, low-mileage automatics (highest-lift rules;
  75 % of them fall in the "recent mainstream" cluster; `Market` is the third most important attribute of
  the tree). This could only be found because Phase 1 integrated both sources into one warehouse.

**Failures and their meaning**

- A fully grown tree memorises the data (16-point gap); pruning is necessary.
- Silhouettes around 0.4 mean reasonable but overlapping clusters; hierarchical clustering on its own mainly
  finds outliers in this data.
- Association rules show co-occurrence, not causation, and depend on the chosen bands and thresholds.

**Limitations:** the warehouse integrates two sources with different attributes, so 23 source-specific
attributes had to be dropped; the price bands are relative to each market (no exchange rate) and balanced by
construction; Belarus (81 % of the cars) dominates the patterns; the markets cover different years; AGNES,
silhouette and KNN tuning had to use samples because of their quadratic cost; one 80/20 split (supported by
5-fold CV).

---

## 8. Conclusion

Phase 2 mined the **Phase 1 data warehouse** — 47,312 cleaned listings from Belarus and Egypt. Pre-processing
handled the integration problems of the two sources (duplicates, source-specific missing attributes,
placeholder values, different spellings, two currencies) and turned the price into a balanced 3-class
`PriceBand` inside each market. All three analyses agree that a car's **age, engine size, mileage and
transmission** decide where it sits in its market: old manual cars form a clear budget segment (rules with up
to 96 % confidence, a 65 %-Budget cluster, Budget F1 0.88), recent automatics and SUVs form the premium end,
and the middle of the market is the least distinct. The most suitable algorithms are **K-Means** for
segmentation, the **pruned Decision Tree** for predicting the price band (macro-F1 0.843), and **Apriori
evaluated by lift** for describing attribute combinations.

---

## References

[1] J. Han, M. Kamber, and J. Pei, *Data Mining: Concepts and Techniques*, 3rd ed. Waltham, MA, USA: Morgan
Kaufmann, 2011.

[2] R. Agrawal and R. Srikant, "Fast algorithms for mining association rules," in *Proc. 20th Int. Conf. Very
Large Data Bases (VLDB)*, Santiago, Chile, 1994, pp. 487–499.

[3] S. Raschka, "MLxtend: Providing machine learning and data science utilities and extensions to Python's
scientific computing stack," *J. Open Source Softw.*, vol. 3, no. 24, p. 638, 2018.

[4] J. MacQueen, "Some methods for classification and analysis of multivariate observations," in *Proc. 5th
Berkeley Symp. Math. Statist. Probab.*, vol. 1, 1967, pp. 281–297.

[5] J. H. Ward, "Hierarchical grouping to optimize an objective function," *J. Amer. Statist. Assoc.*,
vol. 58, no. 301, pp. 236–244, 1963.

[6] J. R. Quinlan, "Induction of decision trees," *Mach. Learn.*, vol. 1, no. 1, pp. 81–106, 1986.

[7] T. Cover and P. Hart, "Nearest neighbor pattern classification," *IEEE Trans. Inf. Theory*, vol. 13,
no. 1, pp. 21–27, Jan. 1967.

[8] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12,
pp. 2825–2830, 2011.

[9] P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster
analysis," *J. Comput. Appl. Math.*, vol. 20, pp. 53–65, 1987.

[10] D. L. Davies and D. W. Bouldin, "A cluster separation measure," *IEEE Trans. Pattern Anal. Mach.
Intell.*, vol. PAMI-1, no. 2, pp. 224–227, Apr. 1979.

[11] T. Caliński and J. Harabasz, "A dendrite method for cluster analysis," *Commun. Statist.*, vol. 3,
no. 1, pp. 1–27, 1974.

[12] L. Hubert and P. Arabie, "Comparing partitions," *J. Classification*, vol. 2, no. 1, pp. 193–218, 1985.
